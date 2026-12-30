// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::exceptions::PyAssertionError;

/// Fixed HunyuanImage3 tokenizer ranges, also pinned in prompt_utils.py.
fn ratio_index(tokens: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    for i in (0..tokens.len()?).rev() {
        let token = tokens.get_item(i)?;
        let id = match token.extract::<i64>() {
            Ok(id) => id,
            Err(_) => tokens
                .py()
                .import("builtins")?
                .call_method1("int", (token,))?
                .extract()?,
        };
        let index = match id {
            128044..=128076 => id - 128044,
            130103..=130106 => id - 130103 + 33,
            _ => continue,
        };
        return Ok(Some(index as usize));
    }
    Ok(None)
}

/// The model's ResolutionGroup walks away from the square in both
/// directions. Extra buckets are appended after sorting the main group.
fn resolution(base: i64, index: usize) -> PyResult<Option<(i64, i64)>> {
    let step = base / 16;
    if step < 1 {
        return Err(PyAssertionError::new_err(
            "HunyuanImage3 resolution step must be positive",
        ));
    }
    let max = base
        .checked_mul(2)
        .ok_or_else(|| PyValueError::new_err("image_base_size is too large"))?;
    let mut sizes = vec![(base, base)];
    let (mut tall, mut short) = (base, base);
    while tall < max || short > base / 2 {
        tall = tall.saturating_add(step).min(max);
        short = (short - step).max(base / 2);
        sizes.push((tall, short));
        sizes.push((short, tall));
    }
    let ratio = |(h, w): (i64, i64)| h as f64 / w as f64;
    sizes.sort_by(|a, b| ratio(*a).total_cmp(&ratio(*b)));
    // HUNYUAN_IMAGE3_EXTRA_RESOLUTIONS also contains four square
    // sizes. All square variants already share the central bucket.
    for size in [(1024, 768), (1280, 720), (768, 1024), (720, 1280)] {
        if !sizes.iter().any(|&s| ratio(s) == ratio(size)) {
            sizes.push(size);
        }
    }
    Ok(sizes.get(index).copied())
}

fn reasoning<'py>(completion: &Bound<'py, PyAny>) -> PyResult<String> {
    let mut text = attr(completion, "cumulative_text")?;
    if !text.is_truthy()? {
        text = attr(completion, "text")?;
    }
    if !text.is_truthy()? {
        return Ok(String::new());
    }
    let mut text = text.extract::<String>()?;
    for marker in ["</recaption>", "</think>"] {
        if let Some(index) = text.find(marker) {
            text.truncate(index + marker.len());
            break;
        }
    }
    Ok(text)
}

pub(super) fn build<'py>(call: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    if !call.sources.is_truthy()? {
        return Ok(None);
    }
    let py = call.sources.py();
    let source = call.sources.get_item(0)?;
    let completion = source.getattr("outputs")?.get_item(0)?;
    let ids = completion.getattr("cumulative_token_ids")?;
    let prompt = as_prompt(py, call.prompt)?;
    let out = PyDict::new(py);
    out.set_item("prompt", caption(&prompt)?)?;
    for key in ["height", "width"] {
        out.set_item(key, prompt.call_method1("get", (key, 1024))?)?;
    }
    if let Some(index) = ratio_index(&ids)? {
        let base = prompt.call_method1("get", ("image_base_size", 1024))?;
        let base = py
            .import("builtins")?
            .call_method1("int", (base,))?
            .extract()?;
        if let Some((height, width)) = resolution(base, index)? {
            out.set_item("height", height)?;
            out.set_item("width", width)?;
        } else {
            warning(py,&format!("HunyuanImage3 ratio index {index} is out of range for base size {base}. Keeping prompt dimensions."))?;
        }
    }
    let extra = PyDict::new(py);
    out.set_item("extra", &extra)?;
    extra.set_item("ar_generated_text", reasoning(&completion)?)?;
    let prefix = attr(&source, "prompt_token_ids")?;
    if !prefix.is_none() {
        let list = py.get_type::<PyList>();
        extra.set_item("ar_prompt_token_ids", list.call1((prefix,))?)?;
        extra.set_item("ar_generated_token_ids", list.call1((ids,))?)?;
    }
    for key in ["use_system_prompt", "system_prompt"] {
        let value = get(&prompt, key)?;
        if !value.is_none() {
            out.set_item(key, value)?;
        }
    }
    let media = get(&prompt, "multi_modal_data")?;
    if media.is_truthy()? {
        let mut images = get(&media, "image")?;
        if images.is_none() {
            images = get(&media, "images")?;
        }
        if !images.is_none() {
            let mm = PyDict::new(py);
            mm.set_item("image", images)?;
            out.set_item("multi_modal_data", mm)?;
        }
    }
    let mm = attr(&source, "multimodal_output")?;
    if mm.is_truthy()? && mapping(&mm)? {
        extra.set_item("ar_multimodal_output", mm)?;
    }
    forward_options(&prompt, &out)?;
    Ok(Some(out))
}
