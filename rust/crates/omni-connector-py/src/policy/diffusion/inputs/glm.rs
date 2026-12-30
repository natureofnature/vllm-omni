// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::exceptions::PyZeroDivisionError;

fn size(
    call: Call<'_, '_>,
    prompt: &Bound<'_, PyDict>,
    field: &str,
    option: &str,
) -> PyResult<i64> {
    let default = match call.sampling {
        Some(config) => dimension(&attr(config, field)?, 1024)?,
        None => 1024,
    };
    let direct = dimension(&get(prompt, field)?, default)?;
    let settings = get(prompt, "mm_processor_kwargs")?;
    if mapping(&settings)? {
        dimension(&get(&settings, option)?, direct)
    } else {
        Ok(direct)
    }
}

fn source_image<'py>(media: &Bound<'py, PyAny>) -> PyResult<(bool, Bound<'py, PyAny>)> {
    let py = media.py();
    if mapping(media)? {
        for key in ["image", "img2img", "images"] {
            let value = get(media, key)?;
            if !value.is_none() {
                let present = key != "images" || value.is_truthy()?;
                let first = if let Ok(rows) = value.cast::<PyList>() {
                    if rows.is_empty() {
                        py.None().into_bound(py)
                    } else {
                        rows.get_item(0)?
                    }
                } else {
                    value
                };
                return Ok((present, first));
            }
        }
    }
    Ok((false, py.None().into_bound(py)))
}

fn ids<'py>(
    torch: &Bound<'py, PyModule>,
    values: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(torch.py());
    kw.set_item("dtype", torch.getattr("long")?)?;
    torch.call_method("tensor", (values,), Some(&kw))
}

/// AR emits a preview and a 32-pixel target grid. For editing it may
/// omit the preview. Match the shared model grid_token_layout formula.
fn prior<'py>(
    torch: &Bound<'py, PyModule>,
    tokens: &Bound<'py, PyAny>,
    height: i64,
    width: i64,
    editing: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let h = height / 32;
    let w = width / 32;
    if w > 0 && h == 0 {
        return Err(PyZeroDivisionError::new_err(
            "zero height in GLM image grid",
        ));
    }
    let ratio = if w > 0 { h as f64 / w as f64 } else { 1. };
    let small_h = ((ratio.sqrt() * 16.) as i64).max(1);
    let small_w = ((ratio.recip().sqrt() * 16.) as i64).max(1);
    let small = small_h * small_w;
    let values = ids(torch, tokens)?;
    let n = values.len()?;
    let end = if n > 0 && tokens.get_item(n - 1)?.eq(16385)? {
        n - 1
    } else {
        n
    };
    let Some(large) = h.checked_mul(w).filter(|n| *n <= end as i64) else {
        return Ok(None);
    };
    let complete = small <= end as i64 - large;
    if editing && complete {
        warning(torch.py(), &format!("GLM-Image detected a preview on an editing request. Skipping {small} preview tokens."))?;
    }
    if !editing && !complete {
        return Ok(None);
    }
    if !editing && (small_h, small_w) == (2 * h, 2 * w) {
        return Ok(Some(values.call_method1("narrow", (0, 0, small))?));
    }
    if h == 0 || w == 0 {
        return Err(bad("GLM image grid requires nonzero dimensions"));
    }
    let start = if complete { small } else { 0 };
    let target = values
        .call_method1("narrow", (0, start, large))?
        .call_method1("view", (h, w))?
        .call_method0("float")?;
    // Nearest-neighbor expansion from 32 pixels to DiT's 16-pixel grid.
    let upsampled = target
        .call_method1("repeat_interleave", (2, 0))?
        .call_method1("repeat_interleave", (2, 1))?
        .call_method0("long")?
        .call_method1("view", (-1,))?;
    Ok(Some(upsampled))
}

fn prior_images<'py>(
    torch: &Bound<'py, PyModule>,
    raw: &Bound<'py, PyAny>,
    fallback: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = torch.py();
    let tensor = torch.getattr("Tensor")?;
    if raw.is_instance(&tensor)? {
        return Ok(PyList::new(py, [raw])?.into_any());
    }
    if let Ok(rows) = raw.cast::<PyList>() {
        if fallback || (!rows.is_empty() && rows.get_item(0)?.is_instance(&tensor)?) {
            return Ok(raw.clone());
        }
        if !rows.is_empty() && rows.get_item(0)?.is_instance_of::<PyList>() {
            let tensors = PyList::empty(py);
            for item in rows.iter() {
                tensors.append(ids(torch, &item)?)?;
            }
            return Ok(tensors.into_any());
        }
    }
    Ok(py.None().into_bound(py))
}

pub(super) fn build<'py>(call: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    if !call.sources.is_truthy()? {
        return Ok(None);
    }
    let py = call.sources.py();
    let torch = py.import("torch")?;
    let source = call.sources.get_item(0)?;
    let output = source.getattr("outputs")?.get_item(0)?;
    let tokens = output.getattr("cumulative_token_ids")?;
    let prompt = as_prompt(py, call.prompt)?;
    let text = match at(call.prompt, 0)? {
        Some(v) if v.is_instance_of::<PyString>() => v,
        _ => caption(&prompt)?,
    };
    let height = size(call, &prompt, "height", "target_h")?;
    let width = size(call, &prompt, "width", "target_w")?;
    let media = get(&prompt, "multi_modal_data")?;
    let (present, image) = source_image(&media)?;
    let modes = get(&prompt, "modalities")?;
    let mut mm = attr(&source, "multimodal_output")?;
    let fallback = !mm.is_truthy()?;
    if fallback {
        mm = attr(&output, "multimodal_output")?;
    }
    let raw = if mm.is_truthy()? && mapping(&mm)? {
        get(&get(&mm, "ids")?, "prior_image")?
    } else {
        py.None().into_bound(py)
    };
    let editing = present
        || (!fallback && !raw.is_none())
        || (modes.is_instance_of::<PyList>() && modes.contains("img2img")?);
    let skip = || -> PyResult<Payload<'py>> {
        let mode = if editing { "i2i" } else { "t2i" };
        warning(py,&format!("GLM-Image token parse failed for target={height}x{width} mode={mode} raw_tokens={}",tokens.len()?))?;
        Ok(None)
    };
    let prior = match prior(&torch, &tokens, height, width, editing) {
        Ok(Some(v)) => v,
        Ok(None) => return skip(),
        Err(e) if e.is_instance_of::<PyValueError>(py) => return skip(),
        Err(e) => return Err(e),
    };
    let extra = PyDict::new(py);
    extra.set_item("prior_token_ids", prior)?;
    extra.set_item(
        "prior_token_image_ids",
        prior_images(&torch, &raw, fallback)?,
    )?;
    let out = PyDict::new(py);
    out.set_item("prompt", text)?;
    out.set_item("height", height)?;
    out.set_item("width", width)?;
    out.set_item("extra", extra)?;
    if call.multimodal && media.is_truthy()? {
        out.set_item("pil_image", image)?;
    }
    forward_options(&prompt, &out)?;
    Ok(Some(out))
}
