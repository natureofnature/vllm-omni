// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Adapted from inclusionAI/Ming (MIT), front/text_segment_cut.py.
// Copyright (c) 2025 inclusionAI. See LICENSE.Ming and the model NOTICE.

//! Semantic length, protected placeholders, candidate order, oversized
//! clauses and short-tail merging for Ming. A Chinese character counts as
//! one unit, as does each contiguous ASCII word. Digits have zero weight.

use super::frontend::{bare_lexeme, Feed};
use pyo3::prelude::*;
use regex::Regex;
use std::sync::LazyLock;

const TAIL: usize = 5;
const DOT: &str = "##DOT##";
static DECIMAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(\d)\.(\d)").unwrap());
static INITIALS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([A-Z])\.([A-Z])").unwrap());
static CLAUSE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[，、；。！？,;!?]|\s+[-•·]").unwrap());
static UNIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\s+|[，、；。！？,;!?]|[\u4e00-\u9fa5]|[a-zA-Z]+|[^a-zA-Z\u4e00-\u9fa5]+").unwrap()
});

fn length(text: &str) -> usize {
    let mut latin = false;
    let mut count = 0;
    for ch in text.chars() {
        let next = ch.is_ascii_alphabetic();
        count += usize::from(matches!(ch, '\u{4e00}'..='\u{9fa5}') || (next && !latin));
        latin = next;
    }
    count
}

fn whitespace(ch: char) -> bool {
    ch.is_ascii_whitespace() || ch == '\x0b'
}
fn valid(text: &str) -> bool {
    text.chars()
        .any(|ch| !whitespace(ch) && !ch.is_ascii_punctuation())
}
fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

#[derive(Default)]
struct Protected<'a>(Vec<(String, &'a str)>);

impl<'a> Protected<'a> {
    fn protect(&mut self, feed: &mut Feed<'_, '_>, text: &'a str) -> PyResult<String> {
        let mut prefix = "MINGPROTECTEDTOKEN".to_owned();
        while text.contains(&prefix) {
            prefix.push('X');
        }
        let mut parts = String::with_capacity(text.len());
        let mut at = 0;
        for (start, end) in feed.lexemes(text)? {
            parts.push_str(&text[at..start]);
            let lexeme = bare_lexeme(&text[start..end]);
            let suffix: String = format!("{:x}", self.0.len())
                .bytes()
                .map(|b| {
                    if b.is_ascii_digit() {
                        char::from(b'A' + (b - b'0'))
                    } else {
                        char::from(b)
                    }
                })
                .collect();
            let marker = format!("{prefix}{suffix}Z");
            parts.push_str(&marker);
            self.0.push((marker, lexeme));
            at = start + lexeme.len();
        }
        parts.push_str(&text[at..]);
        let mut processed = DECIMAL.replace_all(&parts, "${1}##DOT##${2}").into_owned();
        for _ in 0..3 {
            let std::borrow::Cow::Owned(next) = INITIALS.replace_all(&processed, "${1}##DOT##${2}")
            else {
                break;
            };
            processed = next;
        }
        Ok(processed.replace('\n', " ").replace("。，", "。"))
    }
    fn restore(&self, mut text: String) -> String {
        for (marker, word) in &self.0 {
            text = text.replace(marker, word);
        }
        text.replace(DOT, ".")
    }
}

fn split_long(text: &str, max: usize) -> Vec<String> {
    // Keep delimiters with the preceding clause, including a leading run.
    let mut clauses = Vec::new();
    let mut at = 0;
    for span in CLAUSE.find_iter(text) {
        if at == span.start() && !clauses.is_empty() {
            let last = clauses.pop().unwrap_or("");
            clauses.push(&text[at - last.len()..span.end()]);
        } else {
            clauses.push(&text[at..span.end()]);
        }
        at = span.end();
    }
    if at < text.len() {
        clauses.push(&text[at..]);
    }

    let mut output = Vec::new();
    let mut current = String::new();
    let flush = |output: &mut Vec<String>, current: &mut String| {
        if !current.is_empty() {
            output.push(std::mem::take(current));
        }
    };
    for clause in clauses {
        let size = length(clause);
        if size > max {
            flush(&mut output, &mut current);
            for word in UNIT.find_iter(clause) {
                let token = word.as_str();
                if length(&current) + length(token) > max {
                    flush(&mut output, &mut current);
                }
                current.push_str(token);
            }
            flush(&mut output, &mut current);
        } else {
            if length(&current) + size > max {
                flush(&mut output, &mut current);
            }
            current.push_str(clause);
        }
    }
    flush(&mut output, &mut current);
    output
}

fn append(out: &mut Vec<String>, item: &str, max: usize) {
    let text = item.trim_start_matches(|c| matches!(c, '，' | ',' | ':' | ';') || whitespace(c));
    if !valid(text) {
        return;
    }
    if let Some(last) = out.last_mut() {
        let n = length(text);
        if length(last) + n <= max && !(last.ends_with(['。', '！', '？']) && n < TAIL) {
            if !last.ends_with(' ') && text.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                last.push(' ');
            }
            last.push_str(text);
            return;
        }
    }
    out.push(text.to_owned());
}

fn sentence(out: &mut Vec<String>, text: &str, max: usize) {
    let mut clauses: Vec<String> = Vec::new();
    for piece in text.split_inclusive(['，', ';', '；']) {
        let part = strip(piece);
        if valid(part) {
            clauses.push(part.to_owned());
        } else if let Some(last) = clauses.last_mut() {
            last.push_str(part);
        }
    }
    let mut pieces = clauses.into_iter().peekable();
    while let Some(clause) = pieces.next() {
        let n = length(&clause);
        if n < TAIL {
            if let Some(next) = pieces.peek() {
                let pair = format!("{clause}{next}");
                if length(&pair) <= max {
                    append(out, &pair, max);
                    pieces.next();
                    continue;
                }
            }
        }
        if n <= max {
            append(out, &clause, max);
        } else {
            for piece in split_long(&clause, max) {
                append(out, &piece, max);
            }
        }
    }
}

pub(super) fn segment(feed: &mut Feed<'_, '_>, text: &str, max: usize) -> PyResult<Vec<String>> {
    if !valid(text) {
        return Ok(Vec::new());
    }
    let mut protected = Protected::default();
    let prepared = protected.protect(feed, text)?;
    if length(&prepared) <= max {
        return Ok(vec![protected.restore(prepared)]);
    }
    let normalized: String = prepared
        .chars()
        .map(|ch| match ch {
            '.' => '。',
            '!' => '！',
            '?' => '？',
            ',' => '，',
            _ => ch,
        })
        .collect();
    let mut out = Vec::new();
    for raw in normalized.split_inclusive(['。', '！', '？']) {
        let text = strip(raw);
        if text.ends_with(['。', '！', '？']) {
            sentence(&mut out, text, max);
        } else {
            sentence(&mut out, &format!("{text}。"), max);
        }
    }
    Ok(out.into_iter().map(|s| protected.restore(s)).collect())
}
