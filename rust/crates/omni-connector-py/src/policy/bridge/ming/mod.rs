// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The Ming3 and Flash thinkers share a completed-text handoff. The
//! streaming thinker uses the same controls on its first spoken fragment.

mod frontend;
mod metrics;
mod segment;

pub(in crate::policy) use metrics::Metrics;
use metrics::Tool;
mod stream;
mod voice;

pub(in crate::policy) use stream::stream;

use super::context::{Call, EngineProcessor};
use crate::policy::{attr, ops::get, InputTransform};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

#[derive(Clone)]
struct Talker;

pub(in crate::policy) fn input() -> Box<dyn InputTransform> {
    Box::new(Talker)
}

fn transcript(output: &Bound<'_, PyAny>) -> PyResult<String> {
    let text = attr(output, "text")?;
    if !text.is_truthy()? {
        return Ok(String::new());
    }
    // The ASR language tag is metadata. A real tab must follow the
    // 1..=16 ASCII letters. Preserve any whitespace outside this grammar.
    let text = text.cast::<PyString>()?;
    let value = text.to_str()?;
    // Completed answers match regex \s (Unicode White_Space), unlike
    // Python str.lstrip in the streaming prefix (also U+001C..U+001F).
    Ok(strip_tag(value.trim_start_matches(char::is_whitespace))
        .unwrap_or(value)
        .to_owned())
}

fn strip_tag(value: &str) -> Option<&str> {
    let len = value.bytes().take_while(u8::is_ascii_alphabetic).count();
    ((1..=16).contains(&len) && value.as_bytes().get(len) == Some(&b'\t'))
        .then(|| &value[len + 1..])
}

fn controls<'py>(
    py: Python<'py>,
    prompt: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(item) = prompt {
        let mapping = item.is_instance_of::<PyDict>()
            || item.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)?;
        // A top-level text prompt always belongs to the thinker.
        let info = if mapping {
            get(item, "additional_information")?
        } else {
            attr(item, "additional_information")?
        };
        if info.is_truthy()? {
            return if mapping && !info.is_instance_of::<PyDict>() {
                py.get_type::<PyDict>().call1((info,))
            } else {
                Ok(info)
            };
        }
    }
    Ok(PyDict::new(py).into_any())
}

impl EngineProcessor for Talker {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let py = input.sources.py();
        let out = PyList::empty(py);
        for (index, source) in input.sources.try_iter()?.enumerate() {
            let text = transcript(&source?.getattr("outputs")?.get_item(0)?)?;
            let prompt = match input.prompt.and_then(|p| p.cast::<PyList>().ok()) {
                Some(list) if index < list.len() => Some(list.get_item(index)?),
                None if index == 0 => input.prompt.cloned(),
                _ => None,
            };
            let controls = controls(py, prompt.as_ref())?;
            let row = PyDict::new(py);
            row.set_item("prompt_token_ids", vec![0])?;
            row.set_item(
                "additional_information",
                voice::condition(&text, &controls, None)?,
            )?;
            out.append(row)?;
        }
        Ok(out)
    }
}
