// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Sparse request declarations affect list indices only. Token spans always
//! use the scheduled batch row. No tensor is inspected to classify a marker.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use std::collections::HashMap;

pub(super) type Sparse = HashMap<String, usize>;

fn report(py: Python<'_>, msg: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.worker.output_snapshot",))?
        .call_method1("error", (msg,))?;
    Ok(())
}

fn strings(value: &Bound<'_, PyAny>) -> Option<Vec<String>> {
    let list = value.cast::<PyList>().ok()?;
    list.iter().map(|s| s.extract::<String>().ok()).collect()
}

fn marker(value: &Bound<'_, PyAny>) -> Option<bool> {
    let truth = |s: &str| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
    if let Ok(s) = value.cast::<PyString>() {
        return Some(truth(s.to_str().ok()?));
    }
    Some(strings(value)?.iter().any(|s| truth(s)))
}

pub(super) fn routing(payload: &Bound<'_, PyDict>, audio: bool) -> PyResult<Option<Sparse>> {
    if !audio {
        return Ok(None);
    }
    let invalid = || {
        report(
            payload.py(),
            "Invalid sparse audio metadata. Suppressing output for this step.",
        )?;
        Ok(Some(Sparse::new()))
    };
    let meta = payload.get_item("meta")?;
    let carriers = |field: &str| -> PyResult<_> {
        let nested = match meta.as_ref().and_then(|v| v.cast::<PyDict>().ok()) {
            Some(mapping) => mapping.get_item(field)?,
            None => None,
        };
        Ok([nested, payload.get_item(format!("meta.{field}"))?])
    };

    let mut active = None;
    for value in carriers("sparse_audio")?
        .into_iter()
        .flatten()
        .filter(|v| !v.is_none())
    {
        let Some(current) = marker(&value) else {
            return invalid();
        };
        if active.is_some_and(|previous| previous != current) {
            return invalid();
        }
        active = Some(current);
    }
    if active != Some(true) {
        return Ok(None);
    }

    let mut ids = None;
    for value in carriers("req_id")?
        .into_iter()
        .flatten()
        .filter(|v| !v.is_none())
    {
        let Some(current) = strings(&value) else {
            return invalid();
        };
        if ids.as_ref().is_some_and(|previous| previous != &current) {
            return invalid();
        }
        ids = Some(current);
    }
    let Some(ids) = ids else { return invalid() };
    let mut index = Sparse::new();
    for (position, id) in ids.into_iter().enumerate() {
        if index.insert(id, position).is_some() {
            return invalid();
        }
    }
    Ok(Some(index))
}

pub(super) fn aligned<'py>(
    fields: &Bound<'py, PyDict>,
    expected: usize,
    sparse: bool,
    shared: &Bound<'py, PyAny>,
    prefix: &str,
    depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if depth > 64 {
        return Err(PyValueError::new_err("snapshot nesting limit exceeded"));
    }
    let py = fields.py();
    let result = PyDict::new(py);
    for (k, v) in fields.iter() {
        let field = format!("{prefix}{k}");
        if matches!(field.as_str(), "meta.req_id" | "meta.sparse_audio") {
            continue;
        }
        if let Ok(inner) = v.cast::<PyDict>() {
            if !inner.is_empty() {
                let nested = aligned(
                    inner,
                    expected,
                    sparse,
                    shared,
                    &format!("{field}."),
                    depth + 1,
                )?;
                if !nested.is_empty() {
                    result.set_item(k, nested)?;
                }
                continue;
            }
        } else if let Ok(list) = v.cast::<PyList>() {
            if list.len() != expected {
                if !sparse && list.len() == 1 && shared.contains(&field)? {
                    result.set_item(k, list.call_method1("__mul__", (expected,))?)?;
                } else {
                    report(
                        py,
                        &format!(
                            "Omitting misaligned {field}, expected {expected} rows, got {}",
                            list.len()
                        ),
                    )?;
                }
                continue;
            }
        }
        result.set_item(k, v)?;
    }
    Ok(result)
}

pub(super) fn flatten<'py>(payload: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let flat = PyDict::new(payload.py());
    for (key, value) in payload.iter() {
        let root: &str = key.extract()?;
        if matches!(root, "hidden_states" | "embed" | "ids" | "codes" | "meta") {
            if let Ok(fields) = value.cast::<PyDict>() {
                for (name, field) in fields.iter() {
                    if root == "hidden_states" && name.eq("layers")? {
                        if let Ok(layers) = field.cast::<PyDict>() {
                            for (index, tensor) in layers.iter() {
                                flat.set_item(format!("hidden_states.layer_{index}"), tensor)?;
                            }
                            continue;
                        }
                    }
                    flat.set_item(format!("{root}.{name}"), field)?;
                }
                continue;
            }
        }
        flat.set_item(key, value)?;
    }
    Ok(flat)
}
