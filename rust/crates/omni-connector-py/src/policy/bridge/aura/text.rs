// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use regex::{NoExpand, Regex};
use std::sync::LazyLock;

fn whitespace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}
pub(super) fn strip(text: &str) -> &str {
    text.trim_matches(whitespace)
}

fn completion<'py>(source: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let outputs = attr(source, "outputs")?;
    if let Ok(rows) = outputs.cast::<PyList>() {
        if !rows.is_empty() {
            return rows.get_item(0);
        }
    }
    Ok(source.clone())
}

pub(super) fn output(source: &Bound<'_, PyAny>) -> PyResult<String> {
    let result = completion(source)?;
    for key in ["cumulative_text", "text"] {
        let value = attr(&result, key)?;
        if let Ok(text) = value.cast::<PyString>() {
            if key == "text" || !text.is_empty()? {
                return Ok(text.to_str()?.to_owned());
            }
        }
    }
    let raw = attr(&result, "multimodal_output")?;
    if let Ok(mm) = raw.cast::<PyDict>() {
        for key in ["text", "transcript", "asr_text"] {
            if let Some(value) = first(mm, key)? {
                if let Ok(text) = value.cast::<PyString>() {
                    return Ok(text.to_str()?.to_owned());
                }
            }
        }
    }
    Ok(String::new())
}

pub(super) fn transcript(source: &Bound<'_, PyAny>, info: &Bound<'_, PyDict>) -> PyResult<String> {
    if get(info, "is_speech")?.is(pyo3::types::PyBool::new(info.py(), false)) {
        return Ok(String::new());
    }
    let raw = output(source)?;
    let mut text = strip(&raw);
    if let Some((_, body)) = text.split_once("<asr_text>") {
        text = strip(body)
    }
    if text.to_lowercase().starts_with("language ") {
        let rest = text["language ".len()..].trim_start_matches(whitespace);
        text = rest.find(whitespace).map_or("", |pos| strip(&rest[pos..]));
    }
    Ok(text.to_owned())
}

// The Python regex engine also accepts capital dotted I in this tag.
// Match the open/closed blocks in two passes to preserve partial output.
static COMPLETE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<[tT][hH][iIİ][nN][kKK]>.*?</[tT][hH][iIİ][nN][kKK]>").unwrap()
});
static INCOMPLETE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<[tT][hH][iIİ][nN][kKK]>.*\z").unwrap());
static CHATML: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<\|(?:im_end|im_start|endoftext)\|>").unwrap());
static LABEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<\|object_ref_(?:start|end)\|>").unwrap());
static BOX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)<\|box_start\|>.*?<\|box_end\|>").unwrap());
static BOX_TAIL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<\|box(?:_start(?:\|.*)?)?\n?\z").unwrap());

fn assistant(text: &str) -> String {
    let complete = COMPLETE.replace_all(text, NoExpand(""));
    let result = INCOMPLETE
        .replace(&complete, NoExpand(""))
        .replace("</think>", "");
    let cleaned = CHATML.replace_all(&result, NoExpand(""));
    let result = LABEL.replace_all(&cleaned, NoExpand(""));
    let trimmed = strip(&result);
    strip(trimmed.strip_prefix("<|respond|>").unwrap_or(trimmed)).to_owned()
}

pub(super) fn spoken(source: &Bound<'_, PyAny>, close: bool) -> PyResult<Option<String>> {
    let raw = output(source)?;
    let full = assistant(strip(&raw));
    if close {
        return Ok(Some(String::new()));
    }
    let quiet = assistant(&full);
    if full != "<|respond|>" && (quiet.is_empty() || quiet == "<|silent|>") {
        return Ok(None);
    }
    let text = full
        .split_once("<tool_call>")
        .map_or(full.as_str(), |(prefix, _)| prefix);
    let clean = BOX
        .replace_all(text, NoExpand(""))
        .replace("<|box_end|>", "");
    // Python $ can match before one final newline. It is stripped below.
    let clean = BOX_TAIL.replace(&clean, NoExpand(""));
    let result = strip(&clean);
    Ok((!result.is_empty()).then(|| result.to_owned()))
}

// Use the public checkpoint-specific control IDs. Some V1 specials are
// ordinary payload IDs in V2 and must survive a V2 wrapper.
pub(super) fn token_ids(source: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let py = source.py();
    let raw = attr(&completion(source)?, "cumulative_token_ids")?;
    let Ok(values) = raw.cast::<PyList>() else {
        return Ok(Vec::new());
    };
    let ids = values
        .iter()
        .filter(|v| v.is_instance_of::<pyo3::types::PyInt>())
        .map(|v| v.extract::<i64>())
        .collect::<PyResult<Vec<_>>>()?;
    if ids.is_empty() {
        return Ok(ids);
    }
    let ctl = py.import("vllm_omni.model_executor.models.aura_omni.control_tokens")?;
    let profile = ctl.call_method1("profile_for_token_ids", (&ids,))?;
    let start = profile.getattr("im_start_id")?.extract::<i64>()?;
    let end = profile.getattr("im_end_id")?.extract::<i64>()?;
    let respond = profile.getattr("respond_id")?.extract::<Option<i64>>()?;
    let nl = ctl.getattr("QWEN_NEWLINE_ID")?.extract::<i64>()?;
    let mut prefix = ctl
        .call_method1("chatml_prefix", (&profile,))?
        .extract::<Vec<i64>>()?;
    let mut body = ids.strip_prefix(prefix.as_slice()).unwrap_or(&ids);
    if !body.is_empty() && body.first().copied() == respond {
        body = &body[1..]
    }
    if let Some(pos) = body.iter().position(|id| *id == end) {
        body = &body[..pos]
    }
    while body.last().is_some_and(|id| [start, end, nl].contains(id)) {
        body = &body[..body.len() - 1]
    }
    if body.is_empty() {
        return Ok(Vec::new());
    }
    prefix.extend_from_slice(body);
    prefix.extend(
        ctl.call_method1("chatml_suffix", (&profile,))?
            .extract::<Vec<i64>>()?,
    );
    Ok(prefix)
}
