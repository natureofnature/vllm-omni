// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Optional Qwen3 compact Talker frames. Snapshot row ends while the batch
//! is live, then index the already-copied host tensors after the copy event.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyclass(frozen)]
pub(super) struct FrameFinalizer {
    last: Py<PyAny>,
    count: usize,
}

#[pyfunction]
pub(super) fn qwen3_frame_finalizer(batch: &Bound<'_, PyAny>) -> PyResult<Option<FrameFinalizer>> {
    let py = batch.py();
    let count: usize = batch.getattr("num_reqs")?.extract()?;
    let starts = batch.getattr("query_start_loc_np")?;
    let scheduled = batch.getattr("num_scheduled_tokens")?;
    if count >= starts.len()? || count > scheduled.len()? {
        return Err(PyValueError::new_err("invalid Talker batch boundaries"));
    }
    let mut last = Vec::with_capacity(count);
    for index in 0..count {
        if scheduled.get_item(index)?.extract::<i64>()? <= 0 {
            return Ok(None);
        }
        let end: usize = starts.get_item(index + 1)?.extract()?;
        last.push(
            end.checked_sub(1)
                .ok_or_else(|| PyValueError::new_err("empty Talker row"))?,
        );
    }
    let torch = py.import("torch")?;
    let kw = PyDict::new(py);
    kw.set_item("device", "cpu")?;
    kw.set_item("dtype", torch.getattr("long")?)?;
    let last = torch.call_method("tensor", (last,), Some(&kw))?.unbind();
    Ok(Some(FrameFinalizer { last, count }))
}

fn exact<'py>(
    value: &Bound<'py, PyDict>,
    field: &str,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(data) = value.get_item(field)? else {
        return Ok(None);
    };
    let Ok(data) = data.cast_into::<PyDict>() else {
        return Ok(None);
    };
    if data.len() != keys.len() {
        return Ok(None);
    }
    for key in keys {
        if !data.contains(*key)? {
            return Ok(None);
        }
    }
    Ok(Some(data))
}

#[pymethods]
impl FrameFinalizer {
    fn __call__<'py>(
        &self,
        snapshot: &Bound<'py, PyDict>,
        _sampled: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = snapshot.py();
        let (2, Some(codes), Some(meta)) = (
            snapshot.len(),
            exact(snapshot, "codes", &["audio"])?,
            exact(snapshot, "meta", &["codec_frame_valid", "first_audio"])?,
        ) else {
            return Ok(snapshot.clone().into_any());
        };
        let select = |map: &Bound<'py, PyDict>, key| {
            map.as_any()
                .get_item(key)?
                .call_method1("index_select", (0, self.last.bind(py)))
        };
        let valid = select(&meta, "codec_frame_valid")?.call_method0("tolist")?;
        let first = select(&meta, "first_audio")?.call_method0("tolist")?;
        let frames = select(&codes, "audio")?.call_method1("split", (1,))?;
        let rows = PyList::empty(py);
        for i in 0..self.count {
            if !valid.get_item(i)?.is_truthy()? {
                rows.append(py.None())?;
                continue;
            }
            let row = PyDict::new(py);
            row.set_item("codes.audio", frames.get_item(i)?)?;
            row.set_item("meta.owned_frame", true)?;
            row.set_item("meta.first_audio", first.get_item(i)?.is_truthy()?)?;
            rows.append(row)?;
        }
        py.import("vllm_omni.model_executor.output_snapshot")?
            .getattr("RequestOutputSnapshot")?
            .call1((rows,))
    }
}
