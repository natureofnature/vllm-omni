// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Finalize the sender's transfer channels after host copies complete.
//! Client rows, sampling and model-owned finalizers belong to the runner.

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("TX_OUTPUT_API_VERSION", 1)?;
    module.add_function(wrap_pyfunction!(tx_counts, module)?)?;
    module.add_function(wrap_pyfunction!(tx_channels, module)?)?;
    module.add_function(wrap_pyfunction!(tx_mask, module)?)?;
    module.add_function(wrap_pyfunction!(tx_output_counts, module)?)?;
    Ok(())
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static RANGES: AtomicU64 = AtomicU64::new(0);
static MASKED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

/// Process-local materialization counters, independent of transport receipts.
#[pyfunction]
fn tx_output_counts() -> HashMap<&'static str, u64> {
    HashMap::from([
        ("calls", CALLS.load(Relaxed)),
        ("rows", ROWS.load(Relaxed)),
        ("ranges", RANGES.load(Relaxed)),
        ("masked", MASKED.load(Relaxed)),
        ("errors", ERRORS.load(Relaxed)),
    ])
}

fn observed<T>(work: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let result = work();
    if result.is_err() {
        ERRORS.fetch_add(1, Relaxed);
    }
    result
}

/// Keep the original schedule for ordinary rows. Speculative rejection
/// trims each row independently without changing the next query's offset.
#[pyfunction]
fn tx_counts<'py>(
    scheduled: Bound<'py, PyAny>,
    rejected: &Bound<'py, PyAny>,
    count: usize,
) -> PyResult<Bound<'py, PyAny>> {
    observed(|| {
        if scheduled.is_none() || rejected.is_none() {
            return Ok(scheduled);
        }
        if scheduled.len()? < count || rejected.len()? < count {
            return Err(PyValueError::new_err("incomplete speculative row counts"));
        }
        let widths = PyList::empty(scheduled.py());
        for index in 0..count {
            let n = scheduled.get_item(index)?.extract::<i64>()?;
            let removed = rejected.get_item(index)?.extract::<i64>()?;
            widths.append(
                n.checked_sub(removed)
                    .ok_or_else(|| PyOverflowError::new_err("speculative row width overflow"))?,
            )?;
        }
        Ok(widths.into_any())
    })
}

fn token_ranges<'py>(
    req_ids: &Bound<'py, PyAny>,
    computed: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
    count: usize,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if computed.is_none() || counts.is_none() {
        return Ok(None);
    }
    let ranges = PyDict::new(req_ids.py());
    let n = count
        .min(computed.len()?)
        .min(counts.len()?)
        .min(req_ids.len()?);
    for index in 0..n {
        let start = computed.get_item(index)?.extract::<i64>()?;
        let width = counts.get_item(index)?.extract::<i64>()?.max(0);
        let end = start
            .checked_add(width)
            .ok_or_else(|| PyOverflowError::new_err("full payload token range overflow"))?;
        ranges.set_item(req_ids.get_item(index)?, (start, end))?;
    }
    Ok(Some(ranges))
}

/// Return the normalized partition for the independent client conversion.
/// Full payloads and orchestrator bridges retain the very same list in both
/// transfer channels. Text stages only expose model-declared client fields.
#[pyfunction]
#[pyo3(signature=(output, rows, output_type, partition_async, req_ids, computed, counts, *, full, num_reqs))]
#[allow(clippy::too_many_arguments)]
fn tx_channels<'py>(
    output: &Bound<'py, PyAny>,
    rows: &Bound<'py, PyAny>,
    output_type: Option<&str>,
    partition_async: bool,
    req_ids: &Bound<'py, PyAny>,
    computed: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
    full: bool,
    num_reqs: usize,
) -> PyResult<Option<Bound<'py, PyList>>> {
    observed(|| {
        let partition = if rows.is_none() {
            None
        } else {
            let list = rows.cast::<PyList>()?;
            if !list.is_empty() && list.len() != num_reqs {
                return Err(PyValueError::new_err(
                    "transfer row count does not match batch",
                ));
            }
            (!list.is_empty()).then(|| list.clone())
        };
        let inter = partition.as_ref().filter(|_| output_type != Some("text"));
        let ranges = if full && output_type != Some("text") {
            token_ranges(req_ids, computed, counts, num_reqs)?
        } else {
            None
        };
        output.setattr("pooler_output", inter.filter(|_| full || !partition_async))?;
        output.setattr("inter_stage_outputs", inter)?;
        output.setattr("full_payload_token_ranges", &ranges)?;
        CALLS.fetch_add(1, Relaxed);
        ROWS.fetch_add(num_reqs as u64, Relaxed);
        if let Some(ranges) = ranges {
            RANGES.fetch_add(ranges.len() as u64, Relaxed);
        }
        Ok(partition)
    })
}

/// Validate both lists before clearing anything. An aliased row is masked
/// once, even when both channels refer to the same list.
#[pyfunction]
fn tx_mask(output: &Bound<'_, PyAny>, flags: &Bound<'_, PyList>) -> PyResult<()> {
    observed(|| {
        let count = output.getattr("req_ids")?.len()?;
        if flags.len() != count {
            return Err(PyValueError::new_err("failure flags do not match batch"));
        }
        let mut channels: Vec<Bound<'_, PyList>> = Vec::new();
        for name in ["pooler_output", "inter_stage_outputs"] {
            let value = output.getattr(name)?;
            if value.is_none() || channels.iter().any(|channel| channel.is(&value)) {
                continue;
            }
            let list = value.cast_into::<PyList>()?;
            if list.len() != count {
                return Err(PyValueError::new_err(
                    "failure mask does not match transfer rows",
                ));
            }
            channels.push(list);
        }
        let mut failed = Vec::new();
        for (index, flag) in flags.iter().enumerate() {
            if flag.is_truthy()? {
                failed.push(index);
            }
        }
        for index in &failed {
            for channel in &channels {
                channel.set_item(*index, output.py().None())?;
            }
        }
        MASKED.fetch_add(failed.len() as u64, Relaxed);
        Ok(())
    })
}
