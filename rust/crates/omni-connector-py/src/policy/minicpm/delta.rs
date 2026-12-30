// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Decode CPU codec rows, preserving the model's valid-frame mask.

use super::*;
use pyo3::types::PyByteArray;

pub(super) fn mapping(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyDict>() {
        return Ok(true);
    }
    if value.is_none() || value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return Ok(false);
    }
    value.is_instance(&value.py().import("collections.abc")?.getattr("Mapping")?)
}

fn sequence(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return Ok(true);
    }
    if value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance_of::<PyByteArray>()
    {
        return Ok(false);
    }
    value.is_instance(&value.py().import("collections.abc")?.getattr("Sequence")?)
}

pub(super) fn audio<'py>(output: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let codes = get(output, "codes")?;
    if mapping(&codes)? {
        get(&codes, "audio")
    } else {
        get(output, "codes.audio")
    }
}

pub(super) fn scalars<'py>(
    torch: Torch<'_, 'py>,
    input: &Bound<'py, PyAny>,
    items: &mut Vec<i64>,
) -> PyResult<()> {
    // A CPU codec delta can be a packed tensor or nested Python rows.
    // Track active containers so an aliased sublist is still counted twice.
    let mut stack = vec![(input.clone(), false)];
    let mut active = HashSet::new();
    while let Some((value, done)) = stack.pop() {
        if done {
            active.remove(&value.as_ptr());
            continue;
        }
        if value.is_none() {
            continue;
        }
        if value.is_instance_of::<PyInt>() {
            items.push(value.extract()?);
        } else if torch.is_tensor(&value)? {
            if numel(&value)? > 0 {
                let row = cpu(&value)?
                    .call_method0("long")?
                    .call_method1("reshape", (-1,))?
                    .call_method0("tolist")?;
                items.extend(row.extract::<Vec<i64>>()?);
            }
        } else if sequence(&value)? {
            if !active.insert(value.as_ptr()) {
                return Err(PyValueError::new_err("cyclic MiniCPM-o codec delta"));
            }
            stack.push((value.clone(), true));
            let start = stack.len();
            for item in value.try_iter()? {
                stack.push((item?, false))
            }
            stack[start..].reverse();
        } else {
            return Err(PyTypeError::new_err(format!(
                "Unsupported MiniCPM-o codec delta type: {}",
                value.get_type().name()?
            )));
        }
    }
    Ok(())
}

fn row<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
    wire: &str,
    items: &mut Vec<i64>,
) -> PyResult<()> {
    let meta = get(output, "meta")?;
    let mut id = get(&meta, "request_id")?;
    if !id.is_truthy()? {
        id = get(output, "request_id")?
    }
    if !id.is_none() && id.str()?.to_str()? != wire {
        return Ok(());
    }
    let mut audio = audio(output)?;
    let mut valid = get(&meta, "codec_frame_valid")?;
    if valid.is_none() {
        valid = get(output, "meta.codec_frame_valid")?
    }
    if torch.is_tensor(&valid)? && torch.is_tensor(&audio)? {
        let valid = cpu(&valid)?
            .call_method1("reshape", (-1,))?
            .call_method0("bool")?;
        let rows = numel(&valid)?;
        if rows == 0 && numel(&audio)? == 0 {
            return Ok(());
        }
        audio = cpu(&audio)?
            .call_method1("reshape", (rows, -1))?
            .get_item(&valid)?;
    }
    scalars(torch, &audio, items)
}

pub(super) fn read<'py>(
    torch: Torch<'_, 'py>,
    output: &Bound<'py, PyAny>,
    wire: &str,
) -> PyResult<Vec<i64>> {
    let mut items = Vec::new();
    if mapping(output)? {
        row(torch, output, wire, &mut items)?;
    } else if sequence(output)? {
        for item in output.try_iter()? {
            let item = item?;
            if mapping(&item)? {
                row(torch, &item, wire, &mut items)?
            } else {
                scalars(torch, &item, &mut items)?
            }
        }
    } else {
        scalars(torch, output, &mut items)?;
    }
    Ok(items)
}
