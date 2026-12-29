// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Fish Realtime stage 0 hands spoken text to stage 2. The independent
//! turn controller has no role in payload delivery. Tokenizers and the
//! public model prompt-size APIs define the model-specific token layouts.

mod qwen;
mod router;
mod tools;
mod voice;

use crate::policy::{attr, ops::get, InputTransform};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::sync::Arc;
use tools::{Cache, Tools};

#[derive(Clone, Copy, PartialEq)]
enum Backend {
    S2,
    Drama,
    Qwen,
}

#[derive(Clone)]
struct Fish {
    backend: Backend,
    cache: Arc<Cache>,
}

fn processor(backend: Backend) -> Box<dyn InputTransform> {
    Box::new(Fish {
        backend,
        cache: Arc::default(),
    })
}
pub(in crate::policy) fn s2() -> Box<dyn InputTransform> {
    processor(Backend::S2)
}
pub(in crate::policy) fn drama() -> Box<dyn InputTransform> {
    processor(Backend::Drama)
}
pub(in crate::policy) fn qwen() -> Box<dyn InputTransform> {
    processor(Backend::Qwen)
}

fn scalar(value: Bound<'_, PyAny>) -> PyResult<Bound<'_, PyAny>> {
    if let Ok(list) = value.cast::<PyList>() {
        if list.len() == 1 {
            return list.get_item(0);
        }
    }
    Ok(value)
}

fn as_int<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value.py().import("builtins")?.call_method1("int", (value,))
}

fn prompt<'py>(ids: &Bound<'py, PyAny>, info: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(ids.py());
    result.set_item("prompt_token_ids", ids)?;
    result.set_item("additional_information", info)?;
    Ok(result)
}

fn placeholders<'py>(
    token: i32,
    size: &Bound<'py, PyAny>,
    info: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let ids = PyList::new(size.py(), [token])?.call_method1("__mul__", (as_int(size)?,))?;
    prompt(&ids, info)
}

impl InputTransform for Fish {
    fn invocation(&self) -> Option<Box<dyn InputTransform>> {
        Some(Box::new(self.clone()))
    }

    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        _streaming: bool,
        _new_prompt_len: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let result = PyList::empty(sources.py());
        for source in sources.try_iter()? {
            let source = source?;
            let info = router::metadata(&source, prompt)?;
            let close = router::closing(&source, &info)?;
            let text = if close {
                String::new()
            } else {
                router::spoken(&source, self.backend == Backend::S2)?
            };
            if text.is_empty() && !close {
                continue;
            }
            let request = match self.backend {
                Backend::S2 => voice::s2(
                    &info,
                    &text,
                    close,
                    self.cache.tools(self.backend, &info)?.as_ref(),
                ),
                Backend::Drama => voice::drama(
                    &info,
                    &text,
                    close,
                    self.cache.tools(self.backend, &info)?.as_ref(),
                ),
                Backend::Qwen => qwen::build(&info, &text, close, &self.cache),
            }?;
            result.append(request)?;
        }
        Ok(result)
    }
}
