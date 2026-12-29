// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! JoyAI engine edges stage complete prompt rows. Model-specific action
//! parsing, tokenization and visual turn ordering stay with the model.

mod speech;
mod vision;

use super::context::{Call, EngineProcessor, Guard};
use super::models::{first, strip, whitespace};
use crate::policy::{attr, ops::get, InputTransform};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString};

pub(in crate::policy) fn asr() -> Box<dyn InputTransform> {
    Box::new(vision::Asr)
}
pub(in crate::policy) fn talker() -> Box<dyn InputTransform> {
    Box::new(speech::Talker)
}

fn client_error(py: Python<'_>, reason: &str) -> PyErr {
    match py
        .import("vllm_omni.errors")
        .and_then(|module| module.call_method1("OmniClientError", (reason,)))
    {
        Ok(error) => PyErr::from_value(error),
        Err(error) => error,
    }
}

fn prompt<'py>(input: Call<'_, 'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
    if let Some(value) = input.prompt {
        let item = if let Ok(items) = value.cast::<PyList>() {
            if index >= items.len() {
                return Ok(PyDict::new(value.py()));
            }
            items.get_item(index)?
        } else {
            value.clone()
        };
        if let Ok(dict) = item.cast_into::<PyDict>() {
            return Ok(dict);
        }
    }
    Ok(PyDict::new(input.sources.py()))
}

fn output(source: &Bound<'_, PyAny>) -> PyResult<String> {
    let row = source.getattr("outputs")?.get_item(0)?;
    let mut answer = attr(&row, "cumulative_text")?;
    if !answer.is_truthy()? {
        answer = row.getattr("text")?
    }
    match answer.cast::<PyString>() {
        Ok(value) => Ok(value.to_str()?.to_owned()),
        Err(_) => Ok(String::new()),
    }
}

// A model call may synchronously re-enter a session. Fence replacement of
// the metadata object and the selected scalar values. Visual content and
// working lists are private snapshots; never compare pixels or tensors.
struct PromptStamp<'py>(Vec<Option<Bound<'py, PyAny>>>);

impl<'py> PromptStamp<'py> {
    fn capture(input: Call<'_, 'py>, count: usize, keys: &[&str]) -> PyResult<Self> {
        let mut stamps = Vec::new();
        for index in 0..count {
            let request = prompt(input, index)?;
            let raw = get(&request, "additional_information")?;
            if let Ok(info) = raw.cast::<PyDict>() {
                for key in keys {
                    stamps.push(first(info, key)?);
                }
            }
            stamps.push(Some(raw));
        }
        Ok(Self(stamps))
    }
    fn check(&self, input: Call<'_, 'py>, count: usize, keys: &[&str]) -> PyResult<()> {
        let current = Self::capture(input, count, keys)?;
        if current.0.len() != self.0.len()
            || self.0.iter().zip(current.0).any(|(a, b)| match (a, b) {
                (Some(a), Some(b)) => !a.is(b),
                (None, None) => false,
                _ => true,
            })
        {
            return Err(PyRuntimeError::new_err(
                "stale JoyAI prompt after a metadata change",
            ));
        }
        Ok(())
    }
}
