// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::super::models::as_int;
use super::*;
use pyo3::types::PyInt;
use std::sync::Arc;

#[derive(Default, Clone)]
pub(super) struct Speech(Arc<length::Cache>);

impl EngineProcessor for Speech {
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        let guard = Guard::capture(input)?;
        let prompts = paired(&guard, input.prompt)?;
        let owners = Owners::capture(&guard, &prompts)?;
        guard.check()?;
        let result = PyList::empty(input.sources.py());
        for ((source, _), prompt) in guard.rows.iter().zip(prompts) {
            let info = additional(&prompt)?;
            let close = get(&info, "aura_tts_close_only")?.is_truthy()?;
            let output = text::spoken(source, close)?
                .map(|speech| build(source, &info, &speech, close, &self.0))
                .transpose()?;
            if let Some(row) = output {
                result.append(row)?
            }
        }
        // There is no worker reservation on this engine-only edge.
        // Silence and tool-only rows leave the duplex plugin's state alone.
        owners.check(&guard, input)?;
        guard.check()?;
        Ok(result)
    }
}

fn option<'py>(
    source: &Bound<'py, PyDict>,
    key: &str,
    default: &str,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(first(source, key)?.unwrap_or_else(|| PyString::new(source.py(), default).into_any()))
}

fn speaker<'py>(source: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let value = option(source, "tts_speaker", "Vivian")?;
    let Ok(raw) = value.cast::<PyString>() else {
        return Ok(value);
    };
    let trimmed = text::strip(raw.to_str()?);
    let mut chars = trimmed.chars();
    if let Some(first) = chars.next() {
        if !trimmed.contains('_') {
            let name = format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase());
            return Ok(PyString::new(value.py(), &name).into_any());
        }
    }
    Ok(PyString::new(value.py(), trimmed).into_any())
}

fn build<'py>(
    source: &Bound<'py, PyAny>,
    info: &Bound<'py, PyDict>,
    text: &str,
    close: bool,
    cache: &length::Cache,
) -> PyResult<Bound<'py, PyDict>> {
    let py = info.py();
    let task = option(info, "tts_task_type", "Base")?;
    let base = task.eq("Base")?;
    let x_vector = flag(info, "tts_x_vector_only_mode")?;
    let mut reference = first(info, "tts_ref_code_length")?
        .filter(|v| v.is_instance_of::<PyInt>())
        .map(|value| as_int(&value))
        .transpose()?;
    let audio = if base {
        first(info, "tts_ref_audio")?
    } else {
        None
    };
    if base && !x_vector && reference.is_none() {
        if let Some(item) = &audio {
            reference = length::reference(item)?
                .map(|n| n.into_pyobject(py).map(|v| v.into_any()))
                .transpose()?
        }
    }
    let ids = text::token_ids(source)?;
    let use_ids = flag(info, "tts_pass_token_ids")? && !ids.is_empty();
    let id_len = use_ids.then_some(ids.len());
    let out = PyDict::new(py);
    out.set_item("task_type", PyList::new(py, [&task])?)?;
    out.set_item(
        "language",
        PyList::new(py, [option(info, "tts_language", "English")?])?,
    )?;
    out.set_item(
        "instruct",
        PyList::new(py, [option(info, "tts_instruct", "")?])?,
    )?;
    if close {
        out.set_item("max_new_tokens", vec![1])?;
    } else if let Some(limit) = first(info, "tts_max_new_tokens")? {
        out.set_item("max_new_tokens", PyList::new(py, [as_int(&limit)?])?)?;
    } else {
        out.set_item("max_new_tokens", vec![2048])?;
    }
    if use_ids {
        let builder =
            py.import("vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder")?;
        out.set_item(
            builder.getattr("PRECOMPUTED_TEXT_IDS_KEY")?,
            PyList::new(py, [ids])?,
        )?;
    } else {
        out.set_item("text", vec![text])?;
    }
    if let Some(frames) = reference {
        out.set_item("ref_code_length", PyList::new(py, [frames])?)?;
    }
    if base {
        let missing =
            || PyValueError::new_err("AURA Base TTS requires tts_ref_audio and tts_ref_text.");
        let audio = audio.ok_or_else(missing)?;
        if !audio.is_truthy()? {
            return Err(missing());
        }
        let transcript = first(info, "tts_ref_text")?.ok_or_else(missing)?;
        if !transcript.is_truthy()? {
            return Err(missing());
        }
        out.set_item("ref_audio", PyList::new(py, [audio])?)?;
        out.set_item("ref_text", PyList::new(py, [transcript])?)?;
        out.set_item("x_vector_only_mode", vec![x_vector])?;
    } else if task.eq("CustomVoice")? {
        out.set_item("speaker", PyList::new(py, [speaker(info)?])?)?;
    }

    let length = if close {
        1
    } else {
        let task = task.str()?;
        let name = task.to_str()?;
        let exact = if use_ids {
            None
        } else {
            cache.official(info, &out, name)?
        };
        match exact {
            Some(n) => n,
            None => length::fallback(info, &out, name, text, id_len)?,
        }
    };
    py.import(SETTINGS)?.getattr("logger")?.call_method1(
        "info",
        (
            "[aura2tts] text_len=%d prompt_len=%d close_only=%s",
            text.chars().count(),
            length,
            close,
        ),
    )?;
    let length = if length == 0 { 1 } else { length };
    let result = PyDict::new(py);
    result.set_item(
        "prompt_token_ids",
        PyList::new(py, [0])?.call_method1("__mul__", (length,))?,
    )?;
    result.set_item("additional_information", &out)?;
    result.set_item("model_intermediate_buffer", out.copy()?)?;
    result.set_item("multi_modal_data", py.None())?;
    result.set_item("mm_processor_kwargs", py.None())?;
    Ok(result)
}
