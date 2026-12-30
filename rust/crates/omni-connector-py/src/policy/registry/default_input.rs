// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Token envelope for a full-payload worker edge with no custom input hook.
//! The actual codec data travels over the independently verified worker link.

use super::{InputCounts, StageRoute, QWEN3_CODEC_FULL};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

pub(super) static OUTCOMES: InputCounts = InputCounts::new();

/// Process-local successes by the upstream builder, separate from named input hooks.
#[pyfunction]
pub(in crate::policy) fn default_input_counts() -> HashMap<&'static str, u64> {
    HashMap::from([(QWEN3_CODEC_FULL, OUTCOMES.succeeded.load(Relaxed))])
}

fn admitted(source: Option<&StageRoute>, target: &StageRoute, media: bool) -> bool {
    let Some(pair) = target.inbound() else {
        return false;
    };
    if target.async_chunk {
        return false;
    }
    // A local target has its complete independently resolved peer graph.
    // A distributed target needs the actual source as well.
    if let Some(graph) = &target.projection {
        if graph.node.multimodal != media
            || !graph.incoming.is_some_and(|link| {
                link.edge
                    .worker()
                    .is_some_and(|worker| worker.path == QWEN3_CODEC_FULL && worker.input.is_none())
            })
        {
            return false;
        }
    } else if source.is_none() {
        return false;
    }
    source.is_none_or(|sender| {
        sender.processor() == Some(QWEN3_CODEC_FULL)
            && sender.outbound() == Some(pair)
            && sender.projection.is_some() == target.projection.is_some()
            && sender.matches_next(target, None)
    })
}

/// Preserve the reference zip and request-ID join. Reading every paired
/// prompt even when media is disabled intentionally preserves input errors.
#[pyfunction]
#[pyo3(signature=(target,outputs,prompt,requires_multimodal_data,source=None))]
pub(in crate::policy) fn default_engine_inputs<'py>(
    target: &StageRoute,
    outputs: &Bound<'py, PyList>,
    prompt: &Bound<'py, PyAny>,
    requires_multimodal_data: bool,
    source: Option<&StageRoute>,
) -> PyResult<Bound<'py, PyList>> {
    OUTCOMES.count();
    let result = forward(target, outputs, prompt, requires_multimodal_data, source);
    OUTCOMES.record(result.is_ok());
    result
}

fn forward<'py>(
    target: &StageRoute,
    outputs: &Bound<'py, PyList>,
    prompt: &Bound<'py, PyAny>,
    requires_multimodal_data: bool,
    source: Option<&StageRoute>,
) -> PyResult<Bound<'py, PyList>> {
    if !admitted(source, target, requires_multimodal_data) {
        return Err(PyValueError::new_err(
            "unregistered rust_full default input edge",
        ));
    }
    let py = outputs.py();
    let media = PyDict::new(py);
    let prompts = prompt.cast::<PyList>().ok();
    let n = prompts.map_or(1, |rows| rows.len());
    for (index, row) in outputs.iter().take(n).enumerate() {
        let item = match prompts {
            Some(rows) => rows.get_item(index)?,
            None => prompt.clone(),
        };
        media.set_item(
            row.getattr("request_id")?,
            item.call_method1("get", ("multi_modal_data",))?,
        )?;
    }
    let result = PyList::empty(py);
    for row in outputs.iter() {
        let input = PyDict::new(py);
        let ids = row.getattr("outputs")?.get_item(0)?.getattr("token_ids")?;
        input.set_item("prompt_token_ids", ids)?;
        let data = if requires_multimodal_data {
            media.as_any().get_item(row.getattr("request_id")?)?
        } else {
            py.None().into_bound(py)
        };
        input.set_item("multi_modal_data", data)?;
        result.append(input)?;
    }
    Ok(result)
}
