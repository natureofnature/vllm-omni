// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::super::models::length;
use super::*;

fn option(info: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    match info.get_item(key)? {
        Some(value) => Ok(value.str()?.to_str()?.to_owned()),
        None => Ok(default.to_owned()),
    }
}

pub(super) fn build<'py>(
    info: &Bound<'py, PyDict>,
    text: &str,
    close: bool,
    cache: &Cache,
) -> PyResult<Bound<'py, PyDict>> {
    let py = info.py();
    let task = option(info, "tts_task_type", "CustomVoice")?;
    let out = PyDict::new(py);
    out.set_item("task_type", vec![&task])?;
    out.set_item("language", vec![option(info, "tts_language", "Auto")?])?;
    out.set_item("instruct", vec![option(info, "tts_instruct", "")?])?;
    out.set_item("text", vec![text])?;
    if close {
        out.set_item("max_new_tokens", vec![1])?;
        out.set_item("fish_tts_close_only", vec![true])?;
    } else if let Some(limit) = info.get_item("tts_max_new_tokens")? {
        out.set_item("max_new_tokens", PyList::new(py, [as_int(&limit)?])?)?;
    } else {
        out.set_item("max_new_tokens", vec![2048])?;
    }
    if task == "Base" {
        for (key, target) in [("tts_ref_audio", "ref_audio"), ("tts_ref_text", "ref_text")] {
            let value = get(info, key)?;
            if !value.is_none() {
                out.set_item(target, PyList::new(py, [value])?)?;
            }
        }
        out.set_item(
            "x_vector_only_mode",
            vec![get(info, "tts_x_vector_only_mode")?.is_truthy()?],
        )?;
    } else {
        out.set_item("speaker", vec![option(info, "tts_speaker", "Vivian")?])?;
    }
    let tools = cache.tools(Backend::Qwen, info)?;
    placeholders(0, &length(&out, &task, &tools)?, &out)
}
