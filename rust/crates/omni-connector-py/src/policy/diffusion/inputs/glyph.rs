// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ming Flash's ByT5 conditioning. Quoted spans are considered by
//! delimiter family, in the same order as the model's prompt parser.
use super::*;

fn paired(text: &str) -> bool {
    let mut spans = text.split('\'').skip(1);
    while let Some(inner) = spans.next() {
        if spans.next().is_none() {
            return false;
        }
        let weight: usize = inner
            .chars()
            .map(|c| {
                if ('\u{4e00}'..='\u{9fff}').contains(&c) {
                    3
                } else {
                    1
                }
            })
            .sum();
        if weight >= 20 {
            return false;
        }
    }
    true
}

fn implicit(text: &str) -> Option<String> {
    let normalized;
    let text = if text.contains('\'') && paired(text) {
        normalized = text.replace('\'', "\"");
        &normalized
    } else {
        text
    };
    let mut last = None;
    let mut count = 0;
    for (open, close) in [('"', '"'), ('‘', '’'), ('“', '”')] {
        for mut line in text.split('\n') {
            while let Some((_, rest)) = line.split_once(open) {
                let Some((matched, tail)) = rest.split_once(close) else {
                    break;
                };
                count += 1;
                last = Some(matched);
                line = tail;
            }
        }
    }
    let last = last?;
    if count == 1 {
        let prefix = text.split(['"', '‘', '“']).next()?.to_lowercase();
        if ["remove", "delete", "erase"]
            .iter()
            .any(|kw| prefix.contains(kw))
        {
            return None;
        }
    }
    Some(format!("Text \"{last}\". "))
}

fn format_explicit(text: &str) -> String {
    if text.starts_with("Text ") {
        text.to_owned()
    } else {
        format!("Text \"{text}\". ")
    }
}

pub(super) fn texts(
    args: &Bound<'_, PyAny>,
    prompt: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<String>> {
    if let Ok(params) = args.cast::<PyDict>() {
        let explicit = get(params, "byte5_text")?;
        if let Ok(word) = explicit.cast::<PyString>() {
            return Ok(vec![format_explicit(word.to_str()?)]);
        }
        if let Ok(entries) = explicit.cast::<PyList>() {
            let mut result = Vec::new();
            for item in entries.iter() {
                if let Ok(word) = item.cast::<PyString>() {
                    result.push(format_explicit(word.to_str()?));
                }
            }
            if !result.is_empty() {
                return Ok(result);
            }
        }
    }
    if let Some(prompt) = prompt {
        if let Ok(text) = get(prompt, "prompt")?.cast::<PyString>() {
            return Ok(implicit(text.to_str()?).into_iter().collect());
        }
    }
    Ok(Vec::new())
}
