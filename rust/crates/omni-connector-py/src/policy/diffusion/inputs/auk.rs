// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;

/// Accept the request and completion spellings emitted by vLLM.
fn condition<'py>(holder: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let output = attr(holder, "multimodal_output")?;
    if !mapping(&output)? {
        return Ok(None);
    }
    let hidden = get(&output, "hidden_states")?;
    let fused = if mapping(&hidden)? {
        get(&hidden, "output")?
    } else {
        attr(&hidden, "output")?
    };
    if !fused.is_none() {
        return Ok(Some(fused));
    }
    for key in ["hidden_states.output", "text_cond"] {
        let candidate = get(&output, key)?;
        if !candidate.is_none() {
            return Ok(Some(candidate));
        }
    }
    Ok(None)
}

fn tensor<'py>(
    depth: usize,
    torch: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if depth > 64 {
        return Err(PyValueError::new_err(
            "AuK text condition list is nested too deeply",
        ));
    }
    if let Ok(items) = value.cast::<PyList>() {
        return match items.len() {
            0 => Err(PyValueError::new_err(
                "AuK encoder emitted an empty text condition list",
            )),
            1 => tensor(depth + 1, torch, &items.get_item(0)?),
            _ => {
                let parts = PyList::empty(value.py());
                for part in items.iter() {
                    parts.append(tensor(depth + 1, torch, &part)?)?;
                }
                torch.call_method1("cat", (parts, 0))
            }
        };
    }
    let value = if value.is_instance(&torch.getattr("Tensor")?)? {
        value.clone()
    } else {
        torch.call_method1("as_tensor", (value,))?
    };
    let cpu = cpu(&value)?;
    let shape = cpu.getattr("shape")?.extract::<Vec<usize>>()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "AuK text condition must be [tokens, hidden], got shape {shape:?}"
        )));
    }
    Ok(cpu)
}

pub(super) fn build<'py>(call: Call<'_, 'py>) -> PyResult<Payload<'py>> {
    let py = call.sources.py();
    if !call.sources.is_truthy()? {
        return Ok(None);
    }
    let first = call.sources.get_item(0)?;
    let mut value = condition(&first)?;
    if value.is_none() {
        let outputs = attr(&first, "outputs")?;
        if outputs.is_truthy()? {
            for completion in outputs.try_iter()? {
                value = condition(&completion?)?;
                if value.is_some() {
                    break;
                }
            }
        }
    }
    let value = value.ok_or_else(|| {
        PyValueError::new_err(
            "AuK encoder stage produced no hidden_states.output multimodal payload",
        )
    })?;
    let embeds = tensor(0, py.import("torch")?.as_any(), &value)?;
    let prompt = as_prompt(py, call.prompt)?;
    let media = get(&prompt, "multi_modal_data")?;
    let additional = get(&prompt, "additional_information")?;
    let knobs = get(&additional, "auk")?;
    let knobs = if mapping(&knobs)? {
        knobs
    } else {
        py.None().into_bound(py)
    };
    let config = PyDict::new(py);
    for field in ["gen_seconds", "sway", "t_grid", "vae_sample"] {
        config.set_item(field, get(&knobs, field)?)?;
    }
    let declared = get(&knobs, "has_audio")?;
    let audio = if declared.is_none() {
        mapping(&media)? && !get(&media, "audio")?.is_none()
    } else {
        declared.is_truthy()?
    };
    config.set_item("has_audio", audio)?;
    let info = PyDict::new(py);
    info.set_item("auk", config)?;
    let out = PyDict::new(py);
    out.set_item("prompt", "")?;
    out.set_item("prompt_embeds", embeds)?;
    out.set_item("multi_modal_data", media)?;
    out.set_item("additional_information", info)?;
    Ok(Some(out))
}
