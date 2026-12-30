// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use pyo3::exceptions::PyAssertionError;
use pyo3::types::{PyBool, PyInt};

const PATCH: i64 = 157157;
const END: i64 = 157159;
const QUERY: usize = 256;

fn client(py: Python<'_>, reason: &str) -> PyErr {
    match py
        .import("vllm_omni.errors")
        .and_then(|m| m.call_method1("OmniClientError", (reason,)))
    {
        Ok(e) => PyErr::from_value(e),
        Err(e) => e,
    }
}

fn token_ids(row: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let ids = row.getattr("prompt_token_ids")?;
    if ids.hasattr("_x")? {
        return ids.getattr("_x")?.extract();
    }
    if ids.hasattr("tolist")? {
        return ids.call_method0("tolist")?.extract();
    }
    ids.try_iter()?.map(|v| v?.extract::<i64>()).collect()
}

fn suffix(ids: &[i64]) -> Option<usize> {
    let start = ids.len().checked_sub(QUERY + 1)?;
    (ids.last() == Some(&END) && ids[start..ids.len() - 1].iter().all(|&id| id == PATCH))
        .then_some(start)
}

fn sequence<'py>(mm: &Bound<'py, PyAny>, key: &str, len: usize) -> PyResult<Bound<'py, PyAny>> {
    let mut value = get(mm, key)?;
    if !value.is_instance(&mm.py().import("torch")?.getattr("Tensor")?)? {
        return Err(PyValueError::new_err(format!(
            "Ming-Image thinker output is missing {key}."
        )));
    }
    if value.getattr("ndim")?.extract::<usize>()? == 3 {
        if value.len()? != 1 {
            return Err(PyValueError::new_err(format!(
                "{key} must have batch size 1"
            )));
        }
        value = value.get_item(0)?;
    }
    if value.getattr("ndim")?.extract::<usize>()? != 2 || value.len()? != len {
        return Err(PyValueError::new_err(format!(
            "{key} shape {} does not match prompt length {len}.",
            value.getattr("shape")?
        )));
    }
    Ok(value)
}

fn reference<'py>(
    prompt: Option<&Bound<'py, PyDict>>,
    flash: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(prompt) = prompt else {
        return Ok(None);
    };
    let media = get(prompt, "multi_modal_data")?;
    if !media.is_truthy()? {
        return Ok(None);
    }
    if flash {
        for key in ["image", "img2img"] {
            let mut value = get(&media, key)?;
            if let Ok(images) = value.cast::<PyList>() {
                if !images.is_empty() {
                    value = images.get_item(0)?;
                }
            }
            if !value.is_none() {
                return Ok(Some(value));
            }
        }
        return Ok(None);
    }
    let image = get(&media, "image")?;
    let mut first = media.call_method1("get", ("img2img", image))?;
    if let Ok(images) = first.cast::<PyList>() {
        if images.is_empty() {
            return Ok(None);
        }
        first = images.get_item(0)?;
    }
    Ok((!first.is_none()).then_some(first))
}

fn sampling<'py>(input: Call<'_, 'py>) -> PyResult<Bound<'py, PyAny>> {
    match input.sampling {
        Some(s) => attr(s, "extra_args"),
        None => Ok(input.sources.py().None().into_bound(input.sources.py())),
    }
}

pub(super) fn image<'py>(input: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = input.sources.py();
    if input.sources.len()? != 1 {
        return Err(PyValueError::new_err(format!(
            "Ming-Image expects one thinker output, got {}.",
            input.sources.len()?
        )));
    }
    let prompt = input.prompt.and_then(|v| v.cast::<PyDict>().ok());
    let args = sampling(input)?;
    let mut negative = get(&args, "negative_prompt")?;
    if let Some(original) = prompt {
        if let Some(override_value) = original.get_item("negative_prompt")? {
            negative = override_value;
        }
    }
    if negative.is_instance_of::<PyString>() && negative.call_method0("strip")?.is_truthy()? {
        return Err(client(
            py,
            "Ming-Image uses zero negative conditioning and does not accept negative_prompt.",
        ));
    }
    let layers = if args.is_truthy()? {
        args.call_method1("get", ("num_layers", 1))?
    } else {
        1i64.into_pyobject(py)?.into_any()
    };
    if layers.is_instance_of::<PyBool>() || !layers.is_instance_of::<PyInt>() || layers.lt(1)? {
        return Err(client(
            py,
            &format!(
                "num_layers must be a positive integer, got {}.",
                layers.repr()?
            ),
        ));
    }
    let parent = input.sources.get_item(0)?;
    let outputs = attr(&parent, "outputs")?;
    if !outputs.is_truthy()? {
        return Err(PyValueError::new_err(
            "Ming-Image thinker produced no outputs.",
        ));
    }
    let ids = token_ids(&parent)?;
    if ids.len() < QUERY + 2 {
        return Err(client(
            py,
            "Ming-Image prompt is shorter than its image-query suffix.",
        ));
    }
    let start = suffix(&ids).ok_or_else(|| {
        client(
            py,
            "Ming-Image query suffix must end with 256 image-patch tokens and an image-end token.",
        )
    })?;
    let mm = attr(&outputs.get_item(0)?, "multimodal_output")?;
    let hidden = sequence(&mm, "final_hidden_states", ids.len())?;
    let query = hidden
        .call_method1("narrow", (0, start, QUERY))?
        .call_method0("detach")?
        .call_method0("contiguous")?;
    // The original prefix excludes both delimiters and all patch tokens.
    let selected = PyList::empty(py);
    for index in [5, 12, 20] {
        let layer = sequence(&mm, &format!("hidden_states_{index}"), ids.len())?;
        selected.append(layer.call_method1("narrow", (0, 0, start - 1))?)?;
    }
    let direct = py
        .import("torch")?
        .call_method1("cat", (selected, -1))?
        .call_method0("detach")?
        .call_method0("contiguous")?;
    let extra = PyDict::new(py);
    extra.set_item("query_hidden_states", query)?;
    extra.set_item("direct_hidden_states", direct)?;
    if let Some(reference) = reference(prompt, false)? {
        extra.set_item("reference_image", reference)?;
    }
    extra.set_item("num_layers", layers)?;
    request(extra)
}

fn request(extra: Bound<'_, PyDict>) -> PyResult<Payload<'_>> {
    let result = PyDict::new(extra.py());
    result.set_item("prompt", "")?;
    result.set_item("extra", extra)?;
    Ok(Some(result))
}

fn patches<'py>(row: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = row.py();
    let mm = attr(&row.getattr("outputs")?.get_item(0)?, "multimodal_output")?;
    let mut hidden = get(&mm, "final_hidden_states")?;
    if hidden.is_none() {
        warning(py, "Ming Flash image output is missing final_hidden_states")?;
        return Ok(None);
    }
    let ids = token_ids(row)?;
    let query = suffix(&ids);
    let positions: Vec<usize> = if let Some(start) = query {
        (start..start + QUERY).collect()
    } else {
        ids.iter()
            .enumerate()
            .filter_map(|(i, &id)| (id == PATCH).then_some(i))
            .collect()
    };
    if positions.is_empty() {
        warning(py, "Ming Flash image prompt contains no image patches")?;
        return Ok(None);
    }
    if hidden.call_method0("dim")?.extract::<usize>()? == 3 {
        if hidden.len()? != 1 {
            return Err(PyAssertionError::new_err(format!(
                "expected batch=1, got {}",
                hidden.getattr("shape")?
            )));
        }
        hidden = hidden.get_item(0)?;
    }
    if hidden.call_method0("dim")?.extract::<usize>()? != 2 || hidden.len()? != ids.len() {
        warning(
            py,
            "Ming Flash hidden states disagree with the image prompt length",
        )?;
        return Ok(None);
    }
    if query.is_none() {
        warning(py, "Ming Flash image query suffix is missing or malformed. Falling back to all patch positions.")?;
    }
    let torch = py.import("torch")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", torch.getattr("long")?)?;
    kw.set_item("device", hidden.getattr("device")?)?;
    let positions = torch.call_method("tensor", (positions,), Some(&kw))?;
    Ok(Some(
        hidden
            .call_method1("index_select", (0, positions))?
            .call_method0("detach")?
            .call_method0("contiguous")?,
    ))
}

pub(super) fn flash<'py>(input: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = input.sources.py();
    let (mut parent, mut negative) = (None, None);
    for row in input.sources.try_iter()? {
        let row = row?;
        let id = attr(&row, "request_id")?;
        if !id.is_none() && id.call_method1("endswith", ("__cfg_text",))?.is_truthy()? {
            negative = Some(row);
        } else if parent.is_none() {
            parent = Some(row);
        }
    }
    let Some(row) = parent else { return Ok(None) };
    let Some(hidden) = patches(&row)? else {
        return Ok(None);
    };
    let extra = PyDict::new(py);
    extra.set_item("thinker_hidden_states", hidden)?;
    if let Some(neg) = negative {
        if let Some(states) = patches(&neg)? {
            extra.set_item("negative_thinker_hidden_states", states)?;
        }
    }
    let prompt = input.prompt.and_then(|v| v.cast::<PyDict>().ok());
    if let Some(reference) = reference(prompt, true)? {
        extra.set_item("reference_image", reference)?;
    }
    let texts = super::glyph::texts(&sampling(input)?, prompt)?;
    if !texts.is_empty() {
        extra.set_item("byte5_text", texts)?;
    }
    request(extra)
}
