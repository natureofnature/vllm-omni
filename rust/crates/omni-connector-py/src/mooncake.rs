// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Joint KV/HS capture fields on materialized Thinker rows. The model
//! connector remains the only owner of attempt authorization and merging.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyList, PyTuple};
use std::collections::HashSet;

const NAMES: [&str; 2] = ["embedding", "hidden"];

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("MOONCAKE_CAPTURE_API_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(rewrite_mooncake_captures, module)?)
}

fn captures<'py>(
    payloads: &[Bound<'py, PyDict>],
    keys: [&str; 2],
    tensor_type: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    for payload in payloads {
        let (Some(embedding), Some(hidden)) =
            (payload.get_item(keys[0])?, payload.get_item(keys[1])?)
        else {
            continue;
        };
        let values = PyDict::new(payload.py());
        for (name, value) in NAMES.into_iter().zip([embedding, hidden]) {
            if !value.is_instance(tensor_type)?
                || !value.getattr("device")?.getattr("type")?.eq("cpu")?
            {
                return Err(PyValueError::new_err(
                    "Mooncake output rewrite requires CPU Thinker captures",
                ));
            }
            if value.getattr("ndim")?.extract::<usize>()? == 0 {
                return Err(PyValueError::new_err(
                    "Mooncake captures require a row dimension",
                ));
            }
            values.set_item(name, value)?;
        }
        return Ok(values);
    }
    Err(PyValueError::new_err(
        "Missing Thinker captures for Mooncake",
    ))
}

fn stamp(output: &Bound<'_, PyAny>, req: &str, mut changed: HashSet<String>) -> PyResult<()> {
    if changed.is_empty() {
        return Ok(());
    }
    // A restore can prepend rows and a preemption watermark can trim
    // them. The full accumulator locates only these fields at end - rows.
    let attr = "full_payload_prefix_cache_keys";
    let stamps = match output.getattr_opt(attr)? {
        Some(existing) if !existing.is_none() => existing.cast::<PyDict>()?.copy()?,
        _ => PyDict::new(output.py()),
    };
    if let Some(old) = stamps.get_item(req)? {
        changed.extend(old.extract::<HashSet<String>>()?);
    }
    stamps.set_item(req, PyFrozenSet::new(output.py(), changed.iter())?)?;
    output.setattr(attr, stamps)
}

fn replace<'py>(
    channels: &[Bound<'py, PyList>],
    row: usize,
    payloads: Vec<Bound<'py, PyDict>>,
    keys: [&str; 2],
    values: [Bound<'py, PyAny>; 2],
) -> PyResult<()> {
    for mut payload in payloads {
        // Aliases within one row must stay aliases. Detach a dictionary
        // shared across requests, without cloning any tensor storage.
        if channels.iter().any(|channel| {
            channel
                .iter()
                .enumerate()
                .any(|(i, other)| i != row && other.is(&payload))
        }) {
            let isolated = payload.copy()?;
            for channel in channels {
                if row < channel.len() && channel.get_item(row)?.is(&payload) {
                    channel.set_item(row, &isolated)?;
                }
            }
            payload = isolated;
        }
        for (key, value) in keys.into_iter().zip(&values) {
            if payload.contains(key)? {
                payload.set_item(key, value)?;
            }
        }
    }
    Ok(())
}

#[pyfunction]
fn rewrite_mooncake_captures<'py>(
    output: &Bound<'py, PyAny>,
    rows: &Bound<'py, PyTuple>,
    connector: &Bound<'py, PyAny>,
    tensor_type: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let py = output.py();
    let hidden = format!("hidden_states.layer_{}", connector.getattr("hidden_layer")?);
    let keys = ["hidden_states.layer_0", hidden.as_str()];
    let mut channels = Vec::new();
    let mut seen = HashSet::new();
    for name in ["inter_stage_outputs", "pooler_output", "multimodal_outputs"] {
        let Some(channel) = output.getattr_opt(name)? else {
            continue;
        };
        if !channel.is_none() && seen.insert(channel.as_ptr()) {
            channels.push(channel.cast_into::<PyList>()?);
        }
    }
    let ids = output.getattr("req_ids")?;
    for entry in rows.iter() {
        let row = entry.getattr("row")?.extract::<usize>()?;
        let req = entry.getattr("req_id")?.extract::<String>()?;
        let attempt = entry.getattr("attempt_id")?;
        if !ids.get_item(row)?.eq(&req)? {
            return Err(PyValueError::new_err(
                "Mooncake output row identity mismatch",
            ));
        }
        let errors = output.getattr("request_errors")?;
        if !errors.is_none() && errors.contains(&req)? {
            continue;
        }
        let mut payloads = Vec::new();
        seen.clear();
        for channel in &channels {
            if row < channel.len() {
                if let Ok(payload) = channel.get_item(row)?.cast_into::<PyDict>() {
                    if !payload.is_empty() && seen.insert(payload.as_ptr()) {
                        payloads.push(payload);
                    }
                }
            }
        }
        // Each successful call commits this attempt's delivered watermark.
        // Never preauthorize, batch these calls, or veto a committed suffix
        // because the same stream has since resumed under a new attempt.
        let result = captures(&payloads, keys, tensor_type).and_then(|fresh| {
            let merged = connector.call_method1(
                "capture_step",
                (
                    &req,
                    &attempt,
                    entry.getattr("start_token")?,
                    entry.getattr("prompt_len")?,
                    &fresh,
                ),
            )?;
            Ok((fresh, merged))
        });
        match result {
            Ok((fresh, merged)) if !merged.is_none() => {
                // Resolve both fields before mutating any channel. A broken
                // callback contract is fatal, including a missing field.
                let pair = [merged.get_item(NAMES[0])?, merged.get_item(NAMES[1])?];
                let mut changed = HashSet::new();
                for ((key, name), value) in keys.into_iter().zip(NAMES).zip(&pair) {
                    if value.len()? != fresh.as_any().get_item(name)?.len()? {
                        changed.insert(key.to_owned());
                    }
                }
                stamp(output, &req, changed)?;
                replace(&channels, row, payloads, keys, pair)?;
                continue;
            }
            Ok(_) => {}
            Err(error) if error.is_instance_of::<PyValueError>(py) => {
                // A malformed old D2H result must not fail a reused ID.
                if connector
                    .call_method1("current_attempt", (&req,))?
                    .eq(&attempt)?
                {
                    let errors = output.getattr("request_errors")?;
                    let errors = if errors.is_none() {
                        let errors = PyDict::new(py);
                        output.setattr("request_errors", &errors)?;
                        errors.into_any()
                    } else {
                        errors
                    };
                    errors.set_item(&req, error.value(py).str()?)?;
                }
            }
            Err(error) => return Err(error),
        }
        output
            .getattr("sampled_token_ids")?
            .set_item(row, PyList::empty(py))?;
        for channel in &channels {
            if row < channel.len() {
                channel.set_item(row, PyDict::new(py))?;
            }
        }
    }
    Ok(())
}
