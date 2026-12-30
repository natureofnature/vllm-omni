// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

fn size(
    prompt: &Bound<'_, PyAny>,
    info: &Bound<'_, PyAny>,
    target: &str,
    image: &str,
) -> PyResult<i64> {
    let fallback = get(info, image)?;
    let fallback = if fallback.is_truthy()? {
        dimension(&fallback.get_item(0)?, 1024)?
    } else {
        1024
    };
    dimension(&get(prompt, target)?, fallback)
}

pub(super) fn build<'py>(call: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = call.sources.py();
    let count = call.sources.len()?;
    if count != 1 {
        return Err(PyValueError::new_err(format!(
            "MammothModa2 request-mode diffusion expects exactly one AR output, got {count}"
        )));
    }
    let source = call.sources.get_item(0)?;
    let prompt = as_prompt(py, call.prompt)?;
    let info = get(&prompt, "additional_information")?;
    let opts = get(&prompt, "mm_processor_kwargs")?;
    let height = size(&opts, &info, "target_h", "image_height")?;
    let width = size(&opts, &info, "target_w", "image_width")?;
    let completion = source.getattr("outputs")?.get_item(0)?;
    let generated = ops::slice(&completion.getattr("cumulative_token_ids")?, 0, -1)?;
    let tokens = py
        .get_type::<PyList>()
        .call1((source.getattr("prompt_token_ids")?,))?;
    let start = tokens.len()?;
    tokens.call_method1("extend", (generated,))?;
    let mm = attr(&completion, "multimodal_output")?;
    if !mapping(&mm)? || !mm.contains("latent")? {
        return Err(PyValueError::new_err(format!(
            "MammothModa2 AR stage output is missing latent multimodal output for request {}",
            attr(&source, "request_id")?
        )));
    }
    let hidden = mm.get_item("latent")?;
    let rows = hidden.getattr("shape")?.get_item(0)?.extract::<usize>()?;
    if rows != tokens.len()? {
        return Err(PyValueError::new_err(format!(
            "Hidden states length mismatch: expected {}, got {rows} for request {}",
            tokens.len()?,
            attr(&source, "request_id")?
        )));
    }
    let data = PyDict::new(py);
    data.set_item("full_hidden_states", hidden.call_method0("contiguous")?)?;
    data.set_item("full_token_ids", tokens)?;
    data.set_item("answer_start_index", start)?;
    for key in ["text_guidance_scale", "num_inference_steps", "cfg_range"] {
        if info.is_truthy()? && info.contains(key)? {
            data.set_item(key, info.get_item(key)?)?;
        }
    }
    let result = PyDict::new(py);
    result.set_item("prompt", "")?;
    result.set_item("height", height)?;
    result.set_item("width", width)?;
    result.set_item("additional_information", data)?;
    Ok(Some(result))
}
