// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::types::PyCFunction;

fn option(info: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    match info.get_item(key)? {
        Some(value) => Ok(value.str()?.to_str()?.to_owned()),
        None => Ok(default.to_owned()),
    }
}

fn length<'py>(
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
    kw.set_item("task_type", task)?;
    kw.set_item("additional_information", info)?;
    kw.set_item("tokenize_prompt", tokenize)?;
    for (key, table) in [
        ("codec_language_id", &tools.languages),
        ("spk_is_dialect", &tools.dialects),
    ] {
        kw.set_item(key, table.as_ref().map(|v| v.bind(py).copy()).transpose()?)?;
    }
    py.import("vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder")?
        .getattr("Qwen3TTSPromptEmbedsBuilder")?
        .call_method(
            "estimate_prompt_len_from_additional_information",
            (),
            Some(&kw),
        )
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
