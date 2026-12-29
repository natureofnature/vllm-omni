// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

pub(super) fn entries<'py>(request: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    attr(&attr(request, "additional_information")?, "entries")
}

pub(super) fn list<'py>(entries: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    attr(&get(entries, name)?, "list_data")
}

fn sequence(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>()
}

/// Both forms cross engine IPC. Do not tokenize raw text from the worker.
pub(super) fn text_count(meta: &Bound<'_, PyDict>, entries: &Bound<'_, PyAny>) -> PyResult<()> {
    let entry = get(entries, "_qwen3_tts_text_ids")?;
    if entry.is_none() {
        return Ok(());
    }
    let ids = attr(&entry, "list_data")?;
    let count = if sequence(&ids) && !ids.is_empty()? {
        let first = ids.get_item(0)?;
        if ids.len()? == 1 && sequence(&first) {
            first.len()?
        } else {
            ids.len()?
        }
    } else {
        let shape = attr(&entry, "tensor_shape")?;
        if attr(&entry, "tensor_data")?.is_none()
            || !shape.is_instance_of::<PyList>()
            || shape.is_empty()?
        {
            return Ok(());
        }
        shape
            .extract::<Vec<usize>>()?
            .into_iter()
            .try_fold(1_usize, usize::checked_mul)
            .ok_or_else(|| PyValueError::new_err("text tensor shape overflows token count"))?
    };
    if count > 0 {
        meta.set_item("request_text_tokens", count)?;
    }
    Ok(())
}

pub(super) fn voice(packet: &Bound<'_, PyDict>, entries: &Bound<'_, PyAny>) -> PyResult<()> {
    let speaker = list(entries, "speaker")?;
    if speaker.is_instance_of::<PyList>() && !speaker.is_empty()? {
        packet.set_item(
            "speaker",
            speaker
                .get_item(0)?
                .str()?
                .call_method0("lower")?
                .call_method0("strip")?,
        )?;
    }
    let language = list(entries, "language")?;
    if language.is_instance_of::<PyList>() && !language.is_empty()? {
        packet.set_item("language", language)?;
    }
    Ok(())
}

const STAMP: &str = "joyai_finish_on_next_stop";

fn stamped(info: &Bound<'_, PyAny>) -> PyResult<bool> {
    if info.is_none() {
        return Ok(false);
    }
    let dotted = "meta.joyai_finish_on_next_stop";
    if info.is_instance_of::<PyDict>() {
        return Ok(get(&get(info, "meta")?, STAMP)?.eq(1)?
            || get(info, STAMP)?.eq(1)?
            || get(info, dotted)?.eq(1)?);
    }
    let fields = attr(info, "entries")?;
    for key in [dotted, STAMP] {
        if attr(&get(&fields, key)?, "scalar_data")?.eq(1)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn segment(meta: &Bound<'_, PyDict>, request: &Bound<'_, PyAny>) -> PyResult<()> {
    if attr(request, "_joyai_finish_on_next_stop")?.is_truthy()?
        || stamped(&attr(request, "additional_information")?)?
        || stamped(&attr(request, "model_intermediate_buffer")?)?
    {
        meta.set_item(STAMP, true)?;
    }
    Ok(())
}
