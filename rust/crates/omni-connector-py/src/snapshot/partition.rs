// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Materialize request-local tensor rows and split connector and client fields.

use super::{advance, routing, tree::Copier};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PySlice, PyTuple};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Default)]
struct Ownership {
    intervals: HashMap<String, BTreeMap<usize, usize>>,
    empty: HashSet<usize>,
}

impl Ownership {
    // Addresses are compared as metadata only. No pointer is dereferenced.
    fn claim(&mut self, value: &Bound<'_, PyAny>, strided: &Bound<'_, PyAny>) -> PyResult<bool> {
        let count: usize = value.call_method0("numel")?.extract()?;
        if count == 0 {
            return Ok(self.empty.insert(value.as_ptr() as usize));
        }
        if !value.getattr("layout")?.is(strided) {
            return Ok(false);
        }
        let overflow = || PyValueError::new_err("snapshot storage range overflow");
        let extent = if value.call_method0("is_contiguous")?.is_truthy()? {
            count
        } else {
            let dims: Vec<usize> = value.getattr("shape")?.extract()?;
            let strides: Vec<usize> = value.call_method0("stride")?.extract()?;
            let mut elements = 1usize;
            for (size, stride) in dims.into_iter().zip(strides) {
                let distance = size
                    .saturating_sub(1)
                    .checked_mul(stride)
                    .ok_or_else(overflow)?;
                elements = elements.checked_add(distance).ok_or_else(overflow)?;
            }
            elements
        };
        let width: usize = value.call_method0("element_size")?.extract()?;
        let start: usize = value.call_method0("data_ptr")?.extract()?;
        let end = start
            .checked_add(extent.checked_mul(width).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        let spans = self
            .intervals
            .entry(value.getattr("device")?.str()?.to_string())
            .or_default();
        if spans
            .range(..end)
            .next_back()
            .is_some_and(|(_, last)| *last > start)
        {
            return Ok(false);
        }
        spans.insert(start, end);
        Ok(true)
    }
}

struct Batch<'py> {
    tensor: Bound<'py, PyAny>,
    strided: Bound<'py, PyAny>,
    total: usize,
    padded: Option<usize>,
    owned: bool,
    ownership: Option<Ownership>,
}

impl<'py> Batch<'py> {
    fn claim(&mut self, value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(owner) = &mut self.ownership {
            if !owner.claim(&value, &self.strided)? {
                return value.call_method0("clone");
            }
        }
        Ok(value)
    }

    fn slice(
        &mut self,
        value: &Bound<'py, PyAny>,
        row: Option<usize>,
        span: &Bound<'py, PySlice>,
        depth: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if depth > 64 {
            return Err(PyValueError::new_err("snapshot nesting limit exceeded"));
        }
        let py = value.py();
        if let Ok(list) = value.cast::<PyList>() {
            if let Some(index) = row {
                // A list entry belongs to one request. Sizes inside it are
                // local even if they happen to equal the scheduled count.
                return self.slice(&list.get_item(index)?, None, span, depth + 1);
            }
            let items = PyList::empty(py);
            for item in list.iter() {
                items.append(self.slice(&item, None, span, depth + 1)?)?;
            }
            return Ok(items.into_any());
        }
        if value.is_instance(&self.tensor)? {
            if row.is_some() && value.getattr("ndim")?.is_truthy()? {
                let rows = value.getattr("shape")?.get_item(0)?.extract::<usize>()?;
                if rows == self.total || self.padded == Some(rows) {
                    return self.claim(value.get_item(span)?.call_method0("contiguous")?);
                }
            }
            if self.owned && row.is_none() {
                return self.claim(value.clone());
            }
            return value.call_method0("clone");
        }
        if let Ok(fields) = value.cast::<PyDict>() {
            let out = PyDict::new(py);
            for (k, v) in fields.iter() {
                out.set_item(k, self.slice(&v, row, span, depth + 1)?)?;
            }
            return Ok(out.into_any());
        }
        if let Ok(items) = value.cast::<PyTuple>() {
            let values = items
                .iter()
                .map(|v| self.slice(&v, row, span, depth + 1))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyTuple::new(py, values)?.into_any());
        }
        Ok(value.clone())
    }
}

type Rows<'py> = (Option<Bound<'py, PyList>>, Option<Bound<'py, PyList>>);

#[pyfunction]
#[pyo3(signature=(payload, starts, counts, count, total, padded, req_ids, output_type, *, async_chunk,
                  hidden=None, owned=false, finalize=None, client_keys=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn partition_output<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyDict>,
    starts: &Bound<'py, PyAny>,
    counts: &Bound<'py, PyAny>,
    count: usize,
    total: usize,
    padded: Option<usize>,
    req_ids: Option<Vec<String>>,
    output_type: &str,
    async_chunk: bool,
    hidden: Option<Bound<'py, PyAny>>,
    owned: bool,
    finalize: Option<Bound<'py, PyAny>>,
    client_keys: Option<Vec<String>>,
) -> PyResult<Rows<'py>> {
    super::rows::ordinary(payload)?;
    if async_chunk && payload.is_empty() {
        return Ok((None, None));
    }
    if starts.len()? < count || counts.len()? < count {
        return Err(PyValueError::new_err(
            "snapshot row count does not match the batch",
        ));
    }
    let torch = py.import("torch")?;
    let mut batch = Batch {
        tensor: torch.getattr("Tensor")?,
        strided: torch.getattr("strided")?,
        total,
        padded,
        owned,
        ownership: (owned && count > 1).then(Ownership::default),
    };
    let sparse = routing::routing(payload, output_type == "audio")?;
    let expected = sparse.as_ref().map_or(count, HashMap::len);
    let suppress = output_type == "audio"
        && (sparse.is_some() || payload.contains("model_outputs")? || payload.contains("audio")?);
    let shared = py
        .import("vllm_omni.data_entry_keys")?
        .getattr("SHARED_SINGLETON_PAYLOAD_KEYS")?;
    let fields = if expected == 0 {
        PyDict::new(py)
    } else {
        routing::aligned(payload, expected, sparse.is_some(), &shared, "", 0)?
    };
    // Reuse the declared allowlists as data. All routing decisions stay here.
    let rules = py.import("vllm_omni.utils.mm_outputs")?;
    let roots = rules.getattr("_CLIENT_MM_ROOT_KEYS")?;
    let metadata = rules.getattr("_CLIENT_MM_META_KEYS")?;
    let declared = client_keys.unwrap_or_default();
    let request_ids = req_ids.unwrap_or_default();
    let inter = PyList::empty(py);
    let client = PyList::empty(py);
    let mut any_inter = false;
    let mut any_client = false;
    for i in 0..count {
        let index = match &sparse {
            Some(lookup) => request_ids.get(i).and_then(|id| lookup.get(id).copied()),
            None => Some(i),
        };
        let Some(index) = index else {
            if async_chunk {
                inter.append(py.None())?;
            } else {
                inter.append(PyDict::new(py))?;
            }
            client.append(py.None())?;
            continue;
        };
        let start: usize = starts.get_item(i)?.extract()?;
        let end = advance(start, counts.get_item(i)?.extract()?)?;
        if end > total {
            return Err(PyValueError::new_err(
                "snapshot row exceeds scheduled tokens",
            ));
        }
        let span = PySlice::new(py, start as isize, end as isize, 1);
        let row = PyDict::new(py);
        if let Some(hidden) = &hidden {
            row.set_item("hidden", hidden.get_item(&span)?.call_method0("clone")?)?;
        }
        let mut has_audio = false;
        for (key, value) in fields.iter() {
            let sliced = batch.slice(&value, Some(index), &span, 0)?;
            if suppress && (key.eq("model_outputs")? || key.eq("audio")?) {
                if sliced.is_none() {
                    continue;
                }
                has_audio |= sliced.is_instance(&batch.tensor)?;
            }
            row.set_item(key, sliced)?;
        }
        if suppress && !has_audio && row.contains("hidden")? {
            row.del_item("hidden")?;
        }
        let mut flat = routing::flatten(&row)?;
        if !async_chunk {
            inter.append(flat)?;
            continue;
        }
        if let Some(hook) = &finalize {
            let kwargs = PyDict::new(py);
            kwargs.set_item("multimodal_outputs", payload)?;
            kwargs.set_item("idx", i)?;
            let finalized = hook.call((flat,), Some(&kwargs))?;
            flat = if finalized.is_none() {
                PyDict::new(py)
            } else {
                routing::flatten(finalized.cast()?)?
            };
        }
        let send = PyDict::new(py);
        let visible = PyDict::new(py);
        for (k, value) in flat.iter() {
            let name: &str = k.extract()?;
            let root = name.split('.').next().unwrap_or_default();
            let client_only = roots.contains(root)?;
            if !client_only {
                send.set_item(&k, &value)?;
            }
            let expose_meta = match name.strip_prefix("meta.") {
                Some(tail) => metadata.contains(tail)?,
                None => false,
            };
            if client_only || expose_meta || declared.iter().any(|field| field == name) {
                visible.set_item(k, value)?;
            }
        }
        if send.is_empty() {
            inter.append(py.None())?;
        } else {
            inter.append(send)?;
            any_inter = true;
        }
        if visible.is_empty() {
            client.append(py.None())?;
        } else {
            client.append(visible)?;
            any_client = true;
        }
    }
    Ok((
        (!async_chunk || any_inter).then_some(inter),
        any_client.then_some(client),
    ))
}

fn dropped(key: &Bound<'_, PyAny>) -> PyResult<()> {
    key.py()
        .import("logging")?
        .call_method1("getLogger", ("vllm_omni.worker.output_snapshot",))?
        .call_method1(
            "warning",
            ("Dropping non-tensor multimodal output key '%s'.", key),
        )?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(rows, copy_tensor=None))]
pub(super) fn client_output<'py>(
    rows: &Bound<'py, PyList>,
    copy_tensor: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let py = rows.py();
    let torch = py.import("torch")?;
    let tensor = torch.getattr("Tensor")?;
    let copier = copy_tensor
        .map(|cb| Copier::new(py, Some(cb)))
        .transpose()?;
    let out = PyList::empty(py);
    for row in rows.iter() {
        let result = PyDict::new(py);
        if !row.is_none() {
            let row = match &copier {
                Some(copy) => copy.apply(&row, 0)?,
                None => row,
            };
            for (k, v) in row.cast::<PyDict>()?.iter() {
                if v.is_instance(&tensor)? {
                    result.set_item(k, v)?;
                } else if v.is_instance_of::<PyInt>() || v.is_instance_of::<PyFloat>() {
                    result.set_item(k, torch.call_method1("tensor", (v,))?)?;
                } else if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
                    match torch.call_method1("tensor", (v,)) {
                        Ok(t) => result.set_item(k, t)?,
                        Err(e)
                            if e.is_instance_of::<PyValueError>(py)
                                || e.is_instance_of::<PyTypeError>(py)
                                || e.is_instance_of::<PyRuntimeError>(py) =>
                        {
                            dropped(&k)?
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    dropped(&k)?;
                }
            }
        }
        out.append(result)?;
    }
    Ok(out)
}
