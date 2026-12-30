// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Nemotron VoiceChat uses the thinker timeline on both routes. Its offline
//! edge is carried by an engine prompt. Streaming moves cumulative text and
//! then either a prefix or the causal codec's newly observed suffix.

mod codec;
mod prompt;
mod thinker;

use super::{
    attr,
    ops::{additional, get, long_tensor, numel, packet, rows, slice, Torch},
    Config, InputTransform, Payload, StagePolicy, Step,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList};
use std::collections::HashMap;

pub(super) const THINKER: &str =
    "vllm_omni.model_executor.stage_input_processors.nemotron_voicechat.thinker2talker_async_chunk";
pub(super) const TALKER: &str =
    "vllm_omni.model_executor.stage_input_processors.nemotron_voicechat.talker2code2wav_async_chunk";
pub(super) const FULL: &str =
    "vllm_omni.model_executor.stage_input_processors.nemotron_voicechat.talker2code2wav_full_payload";

pub(super) fn thinker_input() -> Box<dyn InputTransform> {
    Box::new(prompt::Source::Thinker)
}
pub(super) fn talker_input() -> Box<dyn InputTransform> {
    Box::new(prompt::Source::Talker)
}

fn int(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    value.py().get_type::<PyInt>().call1((value,))?.extract()
}

fn native(extra: &Bound<'_, PyDict>) -> PyResult<bool> {
    get(extra, "native_talker")?.is_truthy()
}

fn speaker_len(hf: &Bound<'_, PyAny>) -> PyResult<usize> {
    if !hf.hasattr("talker_init_len")? {
        return Ok(37);
    }
    Ok(int(&hf.getattr("talker_init_len")?)?.max(1) as usize)
}

// Validate the worker's inbound-primary settings locally and also check the
// actual source's settings during graph verification. Missing flags are false.
pub(super) fn validate(
    model: &Bound<'_, PyAny>,
    extra: &Bound<'_, PyDict>,
    source: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let hf = model.getattr("hf_config")?;
    let enabled = attr(&hf, "use_native_talker")?.is_truthy()?;
    if native(extra)? != enabled
        || source
            .map(native)
            .transpose()?
            .is_some_and(|v| v != enabled)
    {
        return Err(PyValueError::new_err(
            "NemotronVoiceChat streaming native_talker must match the resolved Talker use_native_talker",
        ));
    }
    if enabled {
        // The native backbone parks at each segment boundary. A normal
        // streaming request cannot park and would outrun the text timeline.
        if !attr(model, "session_mode")?.eq("duplex")? {
            return Err(PyValueError::new_err(
                "NemotronVoiceChat native Talker requires duplex for async chunks",
            ));
        }
        let length = attr(&hf, "async_chunk_prewarm_prompt_len")?;
        if length.is_none() || int(&length)? != speaker_len(&hf)? as i64 {
            return Err(PyValueError::new_err(
                "NemotronVoiceChat duplex async_chunk_prewarm_prompt_len must equal talker_init_len",
            ));
        }
    }
    Ok(())
}

pub(super) fn construct(path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let torch = config.model.py().import("torch")?.unbind();
    match path {
        THINKER => Ok(Box::new(thinker::Timeline::new(
            torch,
            native(config.extra)?,
        ))),
        TALKER | FULL => {
            let cadence = if path == TALKER {
                Some(
                    config
                        .extra
                        .get_item("codec_chunk_frames")?
                        .as_ref()
                        .map(int)
                        .transpose()?
                        .unwrap_or(13)
                        .max(1) as usize,
                )
            } else {
                None
            };
            Ok(Box::new(codec::Wave::new(torch, cadence)))
        }
        _ => Err(PyValueError::new_err(
            "invalid NemotronVoiceChat worker processor",
        )),
    }
}

// Streaming chooses the first live mapping, even when empty. Full prompt
// trimming instead searches every source in its own fixed precedence order.
fn request_info<'py>(request: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    for name in [
        "model_intermediate_buffer",
        "additional_information",
        "additional_information_cpu",
    ] {
        let info = attr(request, name)?;
        if info.is_instance_of::<PyDict>() || info.hasattr("entries")? {
            return Ok(info);
        }
    }
    Ok(request.py().None().into_bound(request.py()))
}

fn info_get<'py>(source: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(data) = source.cast::<PyDict>() {
        if let Some(value) = data.get_item(key)? {
            return Ok(value);
        }
        return get(&get(source, "meta")?, key);
    }
    if source.hasattr("entries")? {
        let value = additional(source, key)?;
        if !value.is_none() {
            return Ok(value);
        }
        return additional(source, &format!("meta.{key}"));
    }
    Ok(source.py().None().into_bound(source.py()))
}

fn pad_id(info: &Bound<'_, PyAny>) -> PyResult<i64> {
    let reported = info_get(info, "nvc_text_pad_id")?;
    if reported.is_none() {
        Ok(12)
    } else {
        int(&reported)
    }
}

fn tokens(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    value.try_iter()?.map(|item| int(&item?)).collect()
}

fn timeline<'py>(
    py: Python<'py>,
    logical: usize,
    pad: i64,
    generated: &[i64],
) -> PyResult<Bound<'py, PyList>> {
    let ids = PyList::new(py, [pad])?
        .call_method1("__mul__", (logical,))?
        .cast_into::<PyList>()?;
    ids.call_method1("extend", (generated,))?;
    Ok(ids)
}
