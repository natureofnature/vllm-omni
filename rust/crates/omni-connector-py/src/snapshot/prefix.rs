// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Overlay rows gathered by the model cache after host materialization and
//! before publication. Payload maps may be shared across all three channels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyInt, PyList, PyString, PyTuple};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("PREFIX_OVERLAY_API_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(overlay_cached_rows, module)?)?;
    module.add_function(wrap_pyfunction!(prefix_overlay_counts, module)?)?;
    Ok(())
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static REPLACED_ROWS: AtomicU64 = AtomicU64::new(0);
static REPLACED_FIELDS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

/// Process-local attempts after materialization, including replay and trim.
/// A field is one dictionary/key pair, even when multiple channels alias it.
#[pyfunction]
fn prefix_overlay_counts() -> HashMap<&'static str, u64> {
    HashMap::from([
        ("calls", CALLS.load(Relaxed)),
        ("rows", ROWS.load(Relaxed)),
        ("replaced_rows", REPLACED_ROWS.load(Relaxed)),
        ("replaced_fields", REPLACED_FIELDS.load(Relaxed)),
        ("errors", ERRORS.load(Relaxed)),
    ])
}

#[pyfunction]
fn overlay_cached_rows<'py>(
    output: &Bound<'py, PyAny>,
    rows: &Bound<'py, PyAny>,
    hidden: &Bound<'py, PyAny>,
    mm_outputs: &Bound<'py, PyAny>,
) -> PyResult<()> {
    CALLS.fetch_add(1, Relaxed);
    match overlay(output, rows, hidden, mm_outputs) {
        Ok((rows, fields)) => {
            REPLACED_ROWS.fetch_add(rows as u64, Relaxed);
            REPLACED_FIELDS.fetch_add(fields as u64, Relaxed);
            Ok(())
        }
        Err(error) => {
            ERRORS.fetch_add(1, Relaxed);
            Err(error)
        }
    }
}

fn requests(
    output: &Bound<'_, PyAny>,
    rows: &Bound<'_, PyAny>,
) -> PyResult<HashMap<usize, String>> {
    let mut requests = HashMap::new();
    let mut unique = HashSet::new();
    ROWS.fetch_add(rows.len()? as u64, Relaxed);
    let ids = output.getattr("req_ids")?;
    for entry in rows.try_iter()? {
        let entry = entry?;
        let pair = entry.cast::<PyTuple>()?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err("expected (row, request id)"));
        }
        let row = pair
            .get_item(0)?
            .cast_exact::<PyInt>()?
            .extract::<usize>()?;
        let req = pair.get_item(1)?.extract::<String>()?;
        if !ids.get_item(row)?.eq(&req)? {
            return Err(PyValueError::new_err(
                "prefix cache request does not match output row",
            ));
        }
        if !unique.insert(req.clone()) || requests.insert(row, req).is_some() {
            return Err(PyValueError::new_err(
                "duplicate prefix cache request or row",
            ));
        }
    }
    Ok(requests)
}

fn overlay<'py>(
    output: &Bound<'py, PyAny>,
    rows: &Bound<'py, PyAny>,
    hidden: &Bound<'py, PyAny>,
    mm_outputs: &Bound<'py, PyAny>,
) -> PyResult<(usize, usize)> {
    let requests = requests(output, rows)?;
    let mm = mm_outputs.cast::<PyDict>()?;
    let mut channels: Vec<Bound<'_, PyList>> = Vec::new();
    for name in ["inter_stage_outputs", "pooler_output", "multimodal_outputs"] {
        let channel = output.getattr(name)?;
        if !channel.is_none() && !channels.iter().any(|list| list.is(&channel)) {
            channels.push(channel.cast_into::<PyList>()?);
        }
    }

    let mut owners = HashMap::new();
    let mut writes = Vec::new();
    let mut changed: HashMap<&str, HashSet<String>> = HashMap::new();
    for (&index, req) in &requests {
        for channel in &channels {
            if index >= channel.len() {
                continue;
            }
            let item = channel.get_item(index)?;
            if item.is_none() || owners.contains_key(&item.as_ptr()) {
                continue;
            }
            let payload = item.cast_exact::<PyDict>()?;
            for (key, old) in payload.iter() {
                let name = key.cast_exact::<PyString>()?.to_str()?;
                let mut next = None;
                if name == "hidden" && !hidden.is_none() {
                    next = Some(hidden.cast::<PyDict>()?.as_any().get_item(req)?);
                }
                if let Some(per_request) = mm.get_item(&key)? {
                    next = Some(per_request.cast::<PyDict>()?.as_any().get_item(req)?);
                }
                if let Some(value) = next {
                    owners.insert(item.as_ptr(), index);
                    changed.entry(req).or_default().insert(name.to_owned());
                    writes.push((payload.clone(), key, value, old));
                }
            }
        }
    }
    if writes.is_empty() {
        return Ok((0, 0));
    }
    // A changed dictionary must belong to just one batch row. Sharing it
    // with an untouched row would silently rewrite a different request.
    for channel in &channels {
        for (index, item) in channel.iter().enumerate() {
            if owners.get(&item.as_ptr()).is_some_and(|&row| row != index) {
                return Err(PyValueError::new_err(
                    "prefix payload shared by different rows",
                ));
            }
        }
    }
    let attr = "full_payload_prefix_cache_keys";
    let previous = output.getattr_opt(attr)?.filter(|value| !value.is_none());
    let stamps = match &previous {
        Some(existing) => existing.cast::<PyDict>()?.copy()?,
        None => PyDict::new(output.py()),
    };
    for (req, keys) in &mut changed {
        if let Some(existing) = stamps.get_item(req)? {
            if existing.is_instance_of::<PyList>() || existing.is_instance_of::<PyTuple>() {
                keys.extend(existing.extract::<Vec<String>>()?);
            } else {
                keys.extend(existing.extract::<HashSet<String>>()?);
            }
        }
        stamps.set_item(req, PyFrozenSet::new(output.py(), keys.iter())?)?;
    }
    // Resolve every lookup and construct all stamps before touching the
    // output. Install the attribute first in case it is read-only. The rest
    // only replaces existing exact str keys in plain dicts under the GIL.
    // Hold old values through the entire commit to defer finalizers.
    output.setattr(attr, stamps)?;
    for (payload, key, value, _) in &writes {
        payload.set_item(key, value)?;
    }
    Ok((changed.len(), writes.len()))
}
