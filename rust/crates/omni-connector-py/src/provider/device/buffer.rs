// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Owned transport payloads and byte views for registered-memory adapters.
//! No public buffer may alias a registration.
use crate::codec;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyTuple};

#[pyclass(module = "_omni_shm")]
pub(crate) struct OwnedBuffer {
    pub(super) bytes: Option<Py<PyAny>>,
    #[pyo3(get)]
    pub(super) size: usize,
}

#[pymethods]
impl OwnedBuffer {
    #[getter]
    fn tensor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.bytes
            .as_ref()
            .map(|v| v.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("released transfer buffer"))
    }

    fn to_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        Ok(owned_bytes(&self.tensor(py)?.bind(py).call_method0("cpu")?)?.unbind())
    }

    fn as_tensor(
        &self,
        py: Python<'_>,
        dtype: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        if !dtype.is_instance(&py.import("torch")?.getattr("dtype")?)? {
            return Err(PyValueError::new_err("expected torch.dtype"));
        }
        let tensor = self.tensor(py)?;
        let view = tensor.bind(py).call_method1("view", (dtype,))?;
        let mut size = view.call_method0("element_size")?.extract::<usize>()?;
        for value in shape.iter() {
            size = value
                .extract::<usize>()
                .ok()
                .and_then(|n| size.checked_mul(n))
                .ok_or_else(|| PyValueError::new_err("invalid transfer buffer shape"))?;
        }
        if size != self.size {
            return Err(PyValueError::new_err(
                "shape and dtype must match buffer size",
            ));
        }
        Ok(view.call_method1("reshape", (shape,))?.unbind())
    }

    fn release(&mut self) {
        self.bytes = None;
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __exit__(
        &mut self,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) {
        self.release();
    }
}

pub(super) fn owned_bytes<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(value
        .call_method0("numpy")?
        .call_method0("tobytes")?
        .cast_into()?)
}

pub(super) fn source<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Option<(Bound<'py, PyAny>, usize, bool)>> {
    let torch = py.import("torch")?;
    let raw;
    let value = if let Ok(buffer) = data.cast::<OwnedBuffer>() {
        raw = true;
        buffer.try_borrow()?.tensor(py)?.into_bound(py)
    } else if data.is_instance(&torch.getattr("Tensor")?)? {
        raw = true;
        data.clone()
    } else {
        let object;
        let bytes = if let Ok(bytes) = data.cast::<PyBytes>() {
            raw = true;
            bytes.as_bytes()
        } else {
            raw = false;
            object = codec::encode(py, data)?;
            &object
        };
        if bytes.is_empty() {
            return Ok(None);
        }
        from_bytes(py, &torch, bytes)?
    };
    let size = value.getattr("nbytes")?.extract::<usize>()?;
    if size == 0 {
        return Ok(None);
    }
    Ok(Some((value, size, raw)))
}
pub(super) fn from_bytes<'py>(
    py: Python<'py>,
    torch: &Bound<'py, PyModule>,
    bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", torch.getattr("uint8")?)?;
    torch.call_method("frombuffer", (PyByteArray::new(py, bytes),), Some(&kwargs))
}
pub(super) fn view<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let torch = py.import("torch")?;
    let mut flat = value
        .call_method0("detach")?
        .call_method0("resolve_conj")?
        .call_method0("resolve_neg")?
        .call_method0("contiguous")?
        .call_method1("reshape", (-1,))?;
    if flat.call_method1("stride", (0,))?.extract::<usize>()? != 1 {
        let kw = PyDict::new(py);
        kw.set_item("memory_format", torch.getattr("contiguous_format")?)?;
        flat = flat.call_method("clone", (), Some(&kw))?;
    }
    let bytes = flat.call_method1("view", (torch.getattr("uint8")?,))?;
    if bytes.call_method0("numel")?.extract::<usize>()? != size {
        return Err(PyValueError::new_err("invalid raw transfer size"));
    }
    Ok(bytes)
}
