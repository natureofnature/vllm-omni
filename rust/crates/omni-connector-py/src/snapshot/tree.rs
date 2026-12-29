// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Copy non-ring outputs and merge late producer frames without returning to
//! the Python recursive copy or merge helpers.

use super::advance;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

pub(super) struct Copier<'py> {
    torch: Bound<'py, PyModule>,
    tensor: Bound<'py, PyAny>,
    copy: Option<Bound<'py, PyAny>>,
}

impl<'py> Copier<'py> {
    pub fn new(py: Python<'py>, copy: Option<Bound<'py, PyAny>>) -> PyResult<Self> {
        let torch = py.import("torch")?;
        Ok(Self {
            tensor: torch.getattr("Tensor")?,
            torch,
            copy,
        })
    }

    fn tensor(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(copy) = &self.copy {
            return copy.call1((value,));
        }
        // Deferred outputs retain private bytes on their original device.
        // Both graph inputs and CPU staging buffers can be reused next step.
        value.call_method0("detach")?.call_method0("clone")
    }

    fn packed_list(&self, values: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyList>>> {
        if values.len() < 2 {
            return Ok(None);
        }
        let first = values.get_item(0)?;
        if !first.is_instance(&self.tensor)? {
            return Ok(None);
        }
        let py = first.py();
        if self.copy.is_some() {
            // One shared CPU scalar per step (typically sample rate).
            if first.getattr("device")?.getattr("type")?.eq("cpu")?
                && values.iter().all(|v| v.is(&first))
            {
                let shared = self.tensor(&first)?;
                return Ok(Some(PyList::new(
                    py,
                    std::iter::repeat_n(shared, values.len()),
                )?));
            }
            return Ok(None);
        }
        let shape = first.getattr("shape")?.extract::<Vec<usize>>()?;
        let layout = self.torch.getattr("strided")?;
        if shape.is_empty() || !first.getattr("layout")?.is(&layout) {
            return Ok(None);
        }
        let dtype = first.getattr("dtype")?;
        let device = first.getattr("device")?;
        let parts = PyList::empty(py);
        let mut spans = Vec::with_capacity(values.len());
        let mut offset = 0;
        for value in values.iter() {
            if !value.is_instance(&self.tensor)?
                || !value.getattr("layout")?.is(&layout)
                || !value.getattr("dtype")?.is(&dtype)
                || !value.getattr("device")?.eq(&device)?
            {
                return Ok(None);
            }
            let dims: Vec<usize> = value.getattr("shape")?.extract()?;
            if dims.len() != shape.len() || dims[1..] != shape[1..] {
                return Ok(None);
            }
            parts.append(value.call_method0("detach")?)?;
            spans.push((offset, dims[0]));
            offset = advance(offset, dims[0])?;
        }
        let slab = self.torch.call_method1("cat", (parts,))?;
        let out = PyList::empty(py);
        for (start, count) in spans {
            out.append(slab.call_method1("narrow", (0, start, count))?)?;
        }
        Ok(Some(out))
    }

    pub fn apply(&self, value: &Bound<'py, PyAny>, depth: usize) -> PyResult<Bound<'py, PyAny>> {
        if depth > 64 {
            return Err(PyValueError::new_err("snapshot nesting limit exceeded"));
        }
        let py = value.py();
        if value.is_instance(&self.tensor)? {
            self.tensor(value)
        } else if let Ok(mapping) = value.cast::<PyDict>() {
            super::rows::ordinary(mapping)?;
            let out = PyDict::new(py);
            for k in mapping.keys().iter() {
                out.set_item(&k, self.apply(&value.get_item(&k)?, depth + 1)?)?;
            }
            Ok(out.into_any())
        } else if let Ok(items) = value.cast::<PyList>() {
            if let Some(list) = self.packed_list(items)? {
                return Ok(list.into_any());
            }
            let list = PyList::empty(py);
            for item in items.iter() {
                list.append(self.apply(&item, depth + 1)?)?;
            }
            Ok(list.into_any())
        } else if let Ok(items) = value.cast::<PyTuple>() {
            let items = items
                .iter()
                .map(|v| self.apply(&v, depth + 1))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, items)?.into_any())
        } else {
            Ok(value.clone())
        }
    }
}

#[pyfunction]
#[pyo3(signature=(payload, copy_tensor=None))]
pub(super) fn copy_output_tree<'py>(
    payload: &Bound<'py, PyDict>,
    copy_tensor: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    Copier::new(payload.py(), copy_tensor)?.apply(payload.as_any(), 0)
}

fn merge<'py>(
    base: &Bound<'py, PyDict>,
    extra: &Bound<'py, PyDict>,
    depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if depth > 64 {
        return Err(PyValueError::new_err("snapshot nesting limit exceeded"));
    }
    super::rows::ordinary(base)?;
    super::rows::ordinary(extra)?;
    let merged = base.copy()?;
    for (k, value) in extra.iter() {
        if let (Some(current), Ok(additions)) = (base.get_item(&k)?, value.cast::<PyDict>()) {
            if let Ok(previous) = current.cast::<PyDict>() {
                merged.set_item(k, merge(previous, additions, depth + 1)?)?;
                continue;
            }
        }
        merged.set_item(k, value)?;
    }
    Ok(merged)
}

#[pyfunction]
pub(super) fn merge_output_trees<'py>(
    base: &Bound<'py, PyDict>,
    extra: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    merge(base, extra, 0)
}
