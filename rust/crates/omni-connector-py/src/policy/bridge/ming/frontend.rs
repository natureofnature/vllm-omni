// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! rust_full owns prefix trimming and fragment boundaries. The model
//! supplies lexical queries, markup filtering and punctuation. Keep the
//! thresholds in sync with the frozen NativeMingTextFrontend control.

use super::*;

use pyo3::exceptions::{PyIndexError, PyValueError};

const LEXICON: &str = "vllm_omni.model_executor.models.ming_flash_omni.front_toolkit";
const NUMBER: &str = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)[。！？.!?，,；;：:、]*";

pub(super) struct Tools {
    lexer: Py<PyModule>,
}

impl Tools {
    pub fn load(py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            lexer: py.import(LEXICON)?.unbind(),
        })
    }
}

pub(super) struct Feed<'a, 'py> {
    pub py: Python<'py>,
    pub tools: &'a Tools,
    pub counts: &'a mut Metrics,
}

impl Feed<'_, '_> {
    pub(super) fn lexemes(&mut self, text: &str) -> PyResult<Vec<(usize, usize)>> {
        let lexer = self.tools.lexer.bind(self.py);
        let mut spans = self.counts.measure(Tool::Lexemes, || {
            lexer
                .getattr("PROTECTED_LEXEME")?
                .call_method1("finditer", (text,))?
                .try_iter()?
                .map(|m| m?.call_method0("span")?.extract::<(usize, usize)>())
                .collect::<PyResult<Vec<_>>>()
        })?;
        // Regex returns Unicode code-point indices. Convert once in order
        // for the mixed-script pass as well as the ASCII lexical run.
        let mut chars = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()));
        let mut position = 0;
        let mut byte = chars.next().unwrap_or(0);
        for (start, end) in &mut spans {
            for at in [start, end] {
                if *at < position {
                    return Err(PyValueError::new_err("overlapping Ming lexemes"));
                }
                if *at > position {
                    byte = chars
                        .nth(*at - position - 1)
                        .ok_or_else(|| PyValueError::new_err("invalid Ming lexical offsets"))?;
                    position = *at;
                }
                *at = byte;
            }
        }
        Ok(spans)
    }
}

pub(super) fn bare_lexeme(value: &str) -> &str {
    if value
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("http://"))
        || value
            .get(..8)
            .is_some_and(|s| s.eq_ignore_ascii_case("https://"))
    {
        value.trim_end_matches(['.', '!', '?'])
    } else {
        value
    }
}

pub(super) struct Frontend {
    pub max: usize,
    scrubber: Option<Py<PyAny>>,
    prefix: Option<String>,
    ascii: String,
    url: bool,
    space: String,
    buffer: Vec<String>,
    count: usize,
}

impl Frontend {
    pub fn new(feed: &mut Feed<'_, '_>, max: usize, scrub: bool) -> PyResult<Self> {
        let scrubber = if scrub {
            Some(
                feed.counts
                    .measure(Tool::Scrubber, || {
                        feed.tools
                            .lexer
                            .bind(feed.py)
                            .getattr("WebMarkupScrubber")?
                            .call0()
                    })?
                    .unbind(),
            )
        } else {
            None
        };
        Ok(Self {
            max,
            scrubber,
            prefix: Some(String::new()),
            ascii: String::new(),
            url: false,
            space: String::new(),
            buffer: Vec::new(),
            count: 0,
        })
    }

    pub fn scrub(&self) -> bool {
        self.scrubber.is_some()
    }

    // Only synchronous replay can retry a failed build on the same stream.
    // The live pump owns the only cursor and poisons a failed epoch.
    pub fn fork(&self, py: Python<'_>, counts: &mut Metrics) -> PyResult<Self> {
        let scrubber = if let Some(obj) = &self.scrubber {
            let result = counts.measure(Tool::Copy, || {
                py.import("copy")?.getattr("deepcopy")?.call1((obj,))
            })?;
            if result.is(obj.bind(py)) {
                return Err(PyValueError::new_err(
                    "Ming replay requires an independent markup scrubber",
                ));
            }
            Some(result.unbind())
        } else {
            None
        };
        Ok(Self {
            max: self.max,
            scrubber,
            prefix: self.prefix.clone(),
            ascii: self.ascii.clone(),
            url: self.url,
            space: self.space.clone(),
            buffer: self.buffer.clone(),
            count: self.count,
        })
    }

    pub fn feed(
        &mut self,
        feed: &mut Feed<'_, '_>,
        mut text: String,
        finished: bool,
    ) -> PyResult<Vec<String>> {
        let py = feed.py;
        if let Some(scrub) = &self.scrubber {
            text = feed.counts.measure(Tool::Scrub, || {
                scrub
                    .bind(py)
                    .call_method1("feed", (text, finished))?
                    .extract()
            })?;
        }
        if let Some(mut prefix) = self.prefix.take() {
            prefix.push_str(&text);
            let start = PyString::new(py, &prefix).call_method0("lstrip")?;
            let value = start.extract::<&str>()?;
            if !finished && value.len() <= 16 && value.bytes().all(|b| b.is_ascii_alphabetic()) {
                self.prefix = Some(value.to_owned());
                return Ok(Vec::new());
            }
            text = strip_tag(value).unwrap_or(value).to_owned();
        }
        let mut out = Vec::new();
        for ch in text.chars() {
            let whitespace = if ch.is_ascii() {
                matches!(ch,'\t'..='\r'|'\u{001c}'..=' ')
            } else {
                predicate(py, ch, "isspace")?
            };
            if whitespace && ch != '\n' {
                self.flush_ascii(feed, &mut out)?;
                self.space.push(ch);
                continue;
            }
            if !self.space.is_empty() {
                let space = std::mem::take(&mut self.space);
                self.token(feed, space, &mut out)?;
            }
            if self.ascii.ends_with(',') && !self.url && !predicate(py, ch, "isdigit")? {
                self.flush_ascii(feed, &mut out)?;
            }
            if ch.is_ascii() && !whitespace {
                let decimal = self.ascii.as_bytes().last().is_some_and(u8::is_ascii_digit);
                self.ascii.push(ch);
                if ch == '/' {
                    let bytes = &self.ascii[self.ascii.len().saturating_sub(8)..];
                    self.url |= bytes.to_ascii_lowercase().ends_with("http://")
                        || bytes.eq_ignore_ascii_case("https://");
                }
                if !self.url && (matches!(ch, '!' | '?') || ch == ',' && !decimal) {
                    self.flush_ascii(feed, &mut out)?;
                }
                continue;
            }
            self.flush_ascii(feed, &mut out)?;
            self.token(feed, ch.to_string(), &mut out)?;
        }
        if finished {
            self.flush_ascii(feed, &mut out)?;
            let space = std::mem::take(&mut self.space);
            self.token(feed, space, &mut out)?;
            if !self.buffer.is_empty() && has_text(py, &self.buffer)? {
                self.emit(feed, &mut out, true)?;
            }
        }
        Ok(out)
    }

    fn flush_ascii(&mut self, feed: &mut Feed<'_, '_>, out: &mut Vec<String>) -> PyResult<()> {
        if self.ascii.is_empty() {
            return Ok(());
        }
        self.url = false;
        let text = std::mem::take(&mut self.ascii);
        let runs = feed.lexemes(&text)?;
        let mut start = 0;
        for (low, high) in runs {
            self.words(feed, &text[start..low], out)?;
            let value = &text[low..high];
            let bare = bare_lexeme(value);
            self.buffer.push(bare.to_owned());
            for punct in value[bare.len()..].chars() {
                self.token(feed, punct.to_string(), out)?;
            }
            start = high;
        }
        self.words(feed, &text[start..], out)
    }

    fn words(
        &mut self,
        feed: &mut Feed<'_, '_>,
        text: &str,
        out: &mut Vec<String>,
    ) -> PyResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        let tokens = feed.counts.measure(Tool::Words, || {
            feed.tools
                .lexer
                .bind(feed.py)
                .getattr("tokenize_mixed_text_iterator")?
                .call1((vec![text],))?
                .try_iter()?
                .map(|v| v?.extract::<String>())
                .collect::<PyResult<Vec<_>>>()
        })?;
        for token in tokens {
            self.token(feed, token, out)?;
        }
        Ok(())
    }

    fn token(
        &mut self,
        feed: &mut Feed<'_, '_>,
        mut token: String,
        out: &mut Vec<String>,
    ) -> PyResult<()> {
        let Some(last) = token.chars().next_back() else {
            return Ok(());
        };
        let min = if self.count == 0 { 12 } else { 8 };
        let n = self.buffer.len();
        if last == '\n' {
            if n == 0 {
                return Ok(());
            }
            if self.buffer.iter().any(|s| s.chars().any(chinese)) {
                if chinese(self.last()?) {
                    self.buffer.push("，".into());
                }
            } else {
                token.pop();
                if token.ends_with(|ch: char| ch.is_ascii_alphabetic()) {
                    token.push('.');
                }
                self.buffer.push(token);
            }
            if self.buffer.len() >= min {
                self.emit(feed, out, false)?;
            }
            return Ok(());
        }
        let boundary = match last {
            '！' | '？' | '。' | '!' | '?' => n >= min,
            '，' | ',' => n >= 12,
            '.' => n >= min && !self.last()?.is_ascii_digit(),
            _ => false,
        };
        self.buffer.push(token);
        if boundary {
            self.emit(feed, out, false)?;
        }
        Ok(())
    }

    fn last(&self) -> PyResult<char> {
        self.buffer
            .last()
            .and_then(|s| s.chars().next_back())
            .ok_or_else(|| PyIndexError::new_err("string index out of range"))
    }

    fn emit(
        &mut self,
        feed: &mut Feed<'_, '_>,
        out: &mut Vec<String>,
        final_flush: bool,
    ) -> PyResult<()> {
        let py = feed.py;
        let lexer = feed.tools.lexer.bind(py);
        let buffered = self.buffer.concat();
        let mut text = feed.counts.measure(Tool::Markdown, || {
            lexer.getattr("strip_markdown_code")?.call1((buffered,))
        })?;
        if final_flush {
            let number = feed.counts.measure(Tool::Number, || {
                py.import("regex")?
                    .call_method1("fullmatch", (NUMBER, text.call_method0("strip")?))
            })?;
            if number.is_none() {
                text = feed
                    .counts
                    .measure(Tool::Period, || lexer.getattr("add_period")?.call1((text,)))?;
            }
        }
        let fragments = segment::segment(feed, text.extract::<&str>()?, self.max)?;
        self.count += fragments.len();
        out.extend(fragments);
        self.buffer.clear();
        Ok(())
    }
}

fn chinese(ch: char) -> bool {
    matches!(ch, '\u{4e00}'..='\u{9fff}')
}

fn predicate(py: Python<'_>, ch: char, method: &str) -> PyResult<bool> {
    let mut bytes = [0u8; 4];
    PyString::new(py, ch.encode_utf8(&mut bytes))
        .call_method0(method)?
        .is_truthy()
}
fn has_text(py: Python<'_>, buffer: &[String]) -> PyResult<bool> {
    for ch in buffer.iter().flat_map(|word| word.chars()) {
        if ch.is_ascii_alphanumeric() || (!ch.is_ascii() && predicate(py, ch, "isalnum")?) {
            return Ok(true);
        }
    }
    Ok(false)
}
