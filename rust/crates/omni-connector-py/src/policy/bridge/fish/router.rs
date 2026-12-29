// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Complete clauses only. Incremental routing of partial model outputs
//! remains part of the model's duplex plugin.

use super::*;

/// Python's str.strip includes the four ASCII information separators.
pub(super) fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

fn routed(mut text: &str) -> String {
    if text.contains("</think>") || strip(text).starts_with("<think>") {
        let Some((_, rest)) = text.split_once("</think>") else {
            return String::new();
        };
        text = rest.trim_start_matches('\n');
    }
    let mut out = String::with_capacity(text.len());
    while !text.is_empty() {
        let next = [("<think>", "</think>"), ("<tool_call>", "</tool_call>")]
            .iter()
            .filter_map(|(open, close)| text.find(open).map(|pos| (pos, *open, *close)))
            .min_by_key(|t| t.0);
        let Some((pos, open, close)) = next else {
            out.push_str(text);
            break;
        };
        out.push_str(&text[..pos]);
        let Some((_, rest)) = text[pos + open.len()..].split_once(close) else {
            break;
        };
        text = rest.trim_start_matches('\n');
    }
    out
}

fn sanitize(py: Python<'_>, mut text: &str) -> PyResult<String> {
    let mut output = String::with_capacity(text.len());
    while let Some((prefix, suffix)) = text.split_once("<|") {
        output.push_str(prefix);
        let Some((token, rest)) = suffix.split_once('>') else {
            output.push_str("<|");
            output.push_str(suffix);
            text = "";
            break;
        };
        let filtered = if let Some(tag) = token.strip_suffix('|') {
            if let Some(number) = tag.strip_prefix("speaker:") {
                !PyString::new(py, number)
                    .call_method0("isdecimal")?
                    .is_truthy()?
            } else {
                !matches!(tag, "" | "phoneme_start" | "phoneme_end")
            }
        } else {
            false
        };
        if !filtered {
            output.push_str("<|");
            output.push_str(token);
            output.push('>');
        }
        text = rest;
    }
    output.push_str(text);
    Ok(strip(&output).to_owned())
}

pub(super) fn spoken(source: &Bound<'_, PyAny>, fish_tags: bool) -> PyResult<String> {
    let outputs = attr(source, "outputs")?;
    let raw = if outputs.is_truthy()? {
        attr(&outputs.get_item(0)?, "text")?
    } else if source.is_instance_of::<PyDict>() {
        get(source, "text")?
    } else {
        return Ok(String::new());
    };
    if !raw.is_truthy()? {
        return Ok(String::new());
    }
    let text = raw.str()?.to_str()?.to_owned();
    let text = if attr(source, "from_partial_router")?.is_truthy()? {
        text
    } else {
        routed(&text)
    };
    if fish_tags {
        sanitize(source.py(), strip(&text))
    } else {
        Ok(strip(&text).to_owned())
    }
}

fn info<'py>(item: &Bound<'py, PyDict>) -> PyResult<Option<Bound<'py, PyDict>>> {
    Ok(item
        .get_item("additional_information")?
        .and_then(|v| v.cast_into::<PyDict>().ok()))
}

pub(super) fn metadata<'py>(
    source: &Bound<'py, PyAny>,
    prompt: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(prompt) = prompt {
        if let Ok(item) = prompt.cast::<PyDict>() {
            if let Some(info) = info(item)? {
                return Ok(info);
            }
        } else if let Ok(items) = prompt.cast::<PyList>() {
            let request = attr(source, "request_id")?;
            for item in items {
                if let Ok(item) = item.cast::<PyDict>() {
                    if request.is_none() || get(item, "request_id")?.eq(&request)? {
                        if let Some(info) = info(item)? {
                            return Ok(info);
                        }
                    }
                }
            }
        }
    }
    Ok(PyDict::new(source.py()))
}

pub(super) fn closing(source: &Bound<'_, PyAny>, info: &Bound<'_, PyDict>) -> PyResult<bool> {
    if attr(source, "close_only")?.is_truthy()?
        || (source.is_instance(&source.py().import("collections.abc")?.getattr("Mapping")?)?
            && get(source, "close_only")?.is_truthy()?)
    {
        return Ok(true);
    }
    scalar(get(info, "fish_tts_close_only")?)?.is_truthy()
}
