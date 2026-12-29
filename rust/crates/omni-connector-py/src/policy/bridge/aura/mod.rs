// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! ASR → AURA → Talker input bridges. Only the Talker and Code2Wav
//! exchange worker payloads. The duplex plugin owns committed history.

mod asr;
pub(in crate::policy) mod judge;
mod length;
mod speech;
mod text;

use super::context::{Call, EngineProcessor, Guard};
use crate::policy::{attr, ops::get, InputTransform};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::collections::HashMap;

const SETTINGS: &str = "vllm_omni.model_executor.stage_input_processors.aura_omni";

pub(in crate::policy) fn asr() -> Box<dyn InputTransform> {
    Box::new(asr::Asr)
}
pub(in crate::policy) fn speech() -> Box<dyn InputTransform> {
    Box::new(speech::Speech::default())
}

fn paired<'py>(
    guard: &Guard<'py>,
    prompt: Option<&Bound<'py, PyAny>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    // Zip by position first, then match request IDs. A scalar prompt
    // belongs to only the first row, unlike JoyAI's broadcast semantics.
    let mut prompts = HashMap::new();
    if let Some(value) = prompt {
        let items = if let Ok(list) = value.cast::<PyList>() {
            list.clone()
        } else {
            PyList::new(value.py(), [value])?
        };
        for ((_, req), item) in guard.rows.iter().zip(items.iter()) {
            prompts.insert(
                req,
                item.cast_into::<PyDict>()
                    .unwrap_or_else(|_| PyDict::new(value.py())),
            );
        }
    }
    Ok(guard
        .rows
        .iter()
        .map(|(source, req)| {
            prompts
                .get(req)
                .cloned()
                .unwrap_or_else(|| PyDict::new(source.py()))
        })
        .collect())
}

fn additional<'py>(prompt: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let info = get(prompt, "additional_information")?;
    if info.is_truthy()? {
        Ok(info.cast_into::<PyDict>()?)
    } else {
        Ok(PyDict::new(prompt.py()))
    }
}

fn first<'py>(info: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = get(info, key)?;
    if let Ok(values) = value.cast::<PyList>() {
        if values.is_empty() {
            return Ok(None);
        }
        return Ok(Some(values.get_item(0)?));
    }
    Ok((!value.is_none()).then_some(value))
}

fn flag(info: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    let Some(value) = first(info, key)? else {
        return Ok(false);
    };
    if let Ok(raw) = value.cast::<PyString>() {
        return Ok(matches!(
            text::strip(raw.to_str()?).to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ));
    }
    value.is_truthy()
}

// Forwarded user prompts may be untagged. The duplex plugin emits raw
// scalar identifiers. A stable context alone does not make an older
// prompt current, and a callback can also remove or replace a tag.
const TAGS: [&str; 4] = ["session_id", "aura_session_id", "epoch", "turn_id"];

struct Owners<'py>(Vec<Vec<Bound<'py, PyAny>>>);

impl<'py> Owners<'py> {
    fn capture(guard: &Guard<'py>, prompts: &[Bound<'py, PyDict>]) -> PyResult<Self> {
        let mut owners = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let info = additional(prompt)?;
            let mut stamps = Vec::with_capacity(TAGS.len());
            for tag in TAGS {
                let value = get(&info, tag)?;
                let session = matches!(tag, "session_id" | "aura_session_id");
                let owner = guard.owner(if session { "session_id" } else { tag })?;
                if !owner.is_none()
                    && !value.is_none()
                    && (!value.get_type().is(owner.get_type()) || !value.eq(&owner)?)
                {
                    let field = if session {
                        "a different duplex session"
                    } else {
                        "an earlier duplex turn or epoch"
                    };
                    return Err(PyRuntimeError::new_err(format!(
                        "stale AURA prompt for {field}"
                    )));
                }
                stamps.push(value);
            }
            owners.push(stamps);
        }
        Ok(Self(owners))
    }
    fn check(&self, guard: &Guard<'py>, input: Call<'_, 'py>) -> PyResult<()> {
        self.check_prompts(&paired(guard, input.prompt)?)
    }

    fn check_prompts(&self, prompts: &[Bound<'py, PyDict>]) -> PyResult<()> {
        for (prompt, stamps) in prompts.iter().zip(&self.0) {
            let info = additional(prompt)?;
            for (key, stamp) in TAGS.iter().zip(stamps) {
                if !get(&info, key)?.is(stamp) {
                    return Err(PyRuntimeError::new_err(
                        "stale AURA prompt tags after a callback",
                    ));
                }
            }
        }
        Ok(())
    }
}
