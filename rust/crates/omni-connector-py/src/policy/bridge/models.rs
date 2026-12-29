// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Model primitive adapters shared across speech handoffs.

use crate::policy::{attr, ops::get};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyList};

pub(super) struct Tools {
    pub tokenizer: Py<PyAny>,
    pub languages: Option<Py<PyDict>>,
    pub dialects: Option<Py<PyDict>>,
}

impl Tools {
    pub fn new(tokenizer: Bound<'_, PyAny>) -> Self {
        Self {
            tokenizer: tokenizer.unbind(),
            languages: None,
            dialects: None,
        }
    }

    pub fn configured(
        tokenizer: Bound<'_, PyAny>,
        cfg: &Bound<'_, PyAny>,
        from_file: bool,
    ) -> PyResult<Self> {
        let mapping = tokenizer
            .py()
            .import("collections.abc")?
            .getattr("Mapping")?;
        Self::tables(tokenizer, cfg, from_file, &mapping)
    }

    pub fn tables(
        tokenizer: Bound<'_, PyAny>,
        cfg: &Bound<'_, PyAny>,
        from_file: bool,
        mapping: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let py = tokenizer.py();
        let table = |key| -> PyResult<Option<Py<PyDict>>> {
            let val = if from_file {
                get(cfg, key)?
            } else {
                attr(cfg, key)?
            };
            if val.is_instance(mapping)? {
                Ok(Some(
                    py.import("builtins")?
                        .call_method1("dict", (val,))?
                        .cast_into::<PyDict>()?
                        .unbind(),
                ))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            tokenizer: tokenizer.unbind(),
            languages: table("codec_language_id")?,
            dialects: table("spk_is_dialect")?,
        })
    }
}

pub(super) fn as_int<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    value.py().import("builtins")?.call_method1("int", (value,))
}

pub(super) fn length<'py>(
    info: &Bound<'py, PyDict>,
    task: &str,
    tools: &Tools,
) -> PyResult<Bound<'py, PyAny>> {
    let py = info.py();
    let tokenizer = tools.tokenizer.clone_ref(py);
    let tokenize =
        PyCFunction::new_closure(py, None, None, move |args, _| -> PyResult<Py<PyAny>> {
            let py = args.py();
            let opts = PyDict::new(py);
            opts.set_item("padding", false)?;
            Ok(tokenizer
                .bind(py)
                .call((args.get_item(0)?,), Some(&opts))?
                .get_item("input_ids")?
                .unbind())
        })?;
    let kw = PyDict::new(py);
    for (key, table) in [
        ("codec_language_id", &tools.languages),
        ("spk_is_dialect", &tools.dialects),
    ] {
        kw.set_item(key, table.as_ref().map(|v| v.bind(py).copy()).transpose()?)?;
    }
    estimate(info, task, tokenize, &kw)
}

pub(super) fn estimate<'py>(
    info: &Bound<'py, PyDict>,
    task: &str,
    tokenize: Bound<'py, PyCFunction>,
    kw: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = info.py();
    kw.set_item("task_type", task)?;
    kw.set_item("additional_information", info)?;
    kw.set_item("tokenize_prompt", tokenize)?;
    py.import("vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder")?
        .getattr("Qwen3TTSPromptEmbedsBuilder")?
        .call_method(
            "estimate_prompt_len_from_additional_information",
            (),
            Some(kw),
        )
}

/// Python also treats the four ASCII information separators as whitespace.
pub(super) fn whitespace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}
pub(super) fn strip(text: &str) -> &str {
    text.trim_matches(whitespace)
}

/// AURA and JoyAI both take the first list item, even an explicit None.
pub(super) fn first<'py>(
    info: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = get(info, key)?;
    if let Ok(values) = value.cast::<PyList>() {
        if values.is_empty() {
            return Ok(None);
        }
        return Ok(Some(values.get_item(0)?));
    }
    Ok((!value.is_none()).then_some(value))
}
