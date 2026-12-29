// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! NIXL payload split and reconstruction. Tensor operations run on the
//! invoking thread, before publication or after a proven terminal READ.

use crate::codec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyList, PyTuple};

const TENSOR: &str = "__nixl_tensor_index__";
const TUPLE: &str = "__nixl_tuple__";
pub(super) const MAX_TENSORS: usize = 65_536;
const MAX_NODES: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    Object,
    Tensors,
    Structured,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Self::Object => "object",
            Self::Tensors => "tensors",
            Self::Structured => "structured",
        }
    }

    pub fn parse(name: &str) -> PyResult<Self> {
        match name {
            "object" => Ok(Self::Object),
            "tensors" => Ok(Self::Tensors),
            "structured" => Ok(Self::Structured),
            _ => Err(invalid("unknown NIXL payload kind")),
        }
    }
}

fn invalid(reason: &'static str) -> PyErr {
    PyValueError::new_err(reason)
}

pub(super) type Leaves = Vec<Py<PyAny>>;

struct Extract<'py> {
    tensor: Bound<'py, PyAny>,
    structure: Bound<'py, PyAny>,
    leaves: Leaves,
    remaining: usize,
    collision: bool,
}

impl<'py> Extract<'py> {
    fn visit(&mut self, value: &Bound<'py, PyAny>, depth: usize) -> PyResult<Bound<'py, PyAny>> {
        if self.remaining == 0 || depth > 64 {
            return Err(invalid("NIXL payload exceeds traversal bounds"));
        }
        self.remaining -= 1;
        let py = value.py();
        if value.is_instance(&self.tensor)? {
            if self.leaves.len() >= MAX_TENSORS {
                return Err(invalid("too many NIXL tensor leaves"));
            }
            let marker = PyDict::new(py);
            marker.set_item(TENSOR, self.leaves.len())?;
            self.leaves.push(value.clone().unbind());
            return Ok(marker.into_any());
        }
        let fields;
        let data = if value.is_instance(&self.structure)? {
            fields = PyDict::new(py);
            for name in value.getattr("__struct_fields__")?.try_iter()? {
                let name = name?.extract::<String>()?;
                fields.set_item(&name, value.getattr(name.as_str())?)?;
            }
            fields.as_any()
        } else {
            value
        };
        if let Ok(mapping) = data.cast::<PyDict>() {
            self.collision |=
                mapping.len() == 1 && (mapping.contains(TENSOR)? || mapping.contains(TUPLE)?);
            let out = PyDict::new(py);
            for (k, v) in mapping.iter() {
                out.set_item(k, self.visit(&v, depth + 1)?)?;
            }
            return Ok(out.into_any());
        }
        let tuple = data.is_instance_of::<PyTuple>();
        if tuple || data.is_instance_of::<PyList>() {
            let out = PyList::empty(py);
            for item in data.try_iter()? {
                out.append(self.visit(&item?, depth + 1)?)?;
            }
            if tuple {
                let marker = PyDict::new(py);
                marker.set_item(TUPLE, out)?;
                return Ok(marker.into_any());
            }
            return Ok(out.into_any());
        }
        Ok(data.clone())
    }
}

pub(super) fn header(py: Python<'_>, bytes: &[u8]) -> PyResult<Py<PyAny>> {
    let torch = py.import("torch")?;
    let options = PyDict::new(py);
    options.set_item("dtype", torch.getattr("uint8")?)?;
    // frombuffer keeps this private writable allocation alive for the
    // lifetime of its tensor. It cannot alias an input or the wire frame.
    Ok(torch
        .getattr("frombuffer")?
        .call((PyByteArray::new(py, bytes),), Some(&options))?
        .unbind())
}

pub(super) fn split(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<(Format, Leaves)> {
    let tensor = py.import("torch")?.getattr("Tensor")?;
    if data.is_instance(&tensor)? {
        return Ok((Format::Tensors, vec![data.clone().unbind()]));
    }
    if (data.is_instance_of::<PyList>() || data.is_instance_of::<PyTuple>()) && !data.is_empty()? {
        let mut raw = Vec::new();
        for value in data.try_iter()? {
            let item = value?;
            if !item.is_instance(&tensor)? {
                raw.clear();
                break;
            }
            if raw.len() >= MAX_TENSORS {
                return Err(invalid("too many NIXL tensors"));
            }
            raw.push(item.unbind());
        }
        if !raw.is_empty() {
            return Ok((Format::Tensors, raw));
        }
    }
    let mut walk = Extract {
        tensor,
        structure: py.import("msgspec")?.getattr("Struct")?,
        leaves: Vec::new(),
        remaining: MAX_NODES,
        collision: false,
    };
    let skeleton = walk.visit(data, 0)?;
    if walk.leaves.is_empty() {
        let raw = codec::encode(py, data)?;
        return Ok((Format::Object, vec![header(py, &raw)?]));
    }
    if walk.collision || walk.leaves.len() >= MAX_TENSORS {
        return Err(invalid("ambiguous or excessive structured NIXL payload"));
    }
    let serialized = codec::encode(py, &skeleton)?;
    walk.leaves.insert(0, header(py, &serialized)?);
    Ok((Format::Structured, walk.leaves))
}

fn restore<'py>(
    node: &Bound<'py, PyAny>,
    leaves: &mut [Option<Py<PyAny>>],
    depth: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if depth > 64 {
        return Err(invalid("NIXL skeleton is too deep"));
    }
    let py = node.py();
    if let Ok(mapping) = node.cast::<PyDict>() {
        if mapping.len() == 1 {
            if let Some(value) = mapping.get_item(TENSOR)? {
                if value.is_instance_of::<PyBool>() {
                    return Err(invalid("invalid NIXL tensor marker"));
                }
                return leaves
                    .get_mut(value.extract::<usize>()?)
                    .and_then(Option::take)
                    .map(|t| t.into_bound(py))
                    .ok_or_else(|| invalid("invalid or duplicate NIXL tensor marker"));
            }
            if let Some(value) = mapping.get_item(TUPLE)? {
                let items = value
                    .cast::<PyList>()?
                    .iter()
                    .map(|item| restore(&item, leaves, depth + 1))
                    .collect::<PyResult<Vec<_>>>()?;
                return Ok(PyTuple::new(py, items)?.into_any());
            }
        }
        let result = PyDict::new(py);
        for (key, value) in mapping.iter() {
            result.set_item(key, restore(&value, leaves, depth + 1)?)?;
        }
        return Ok(result.into_any());
    }
    if let Ok(items) = node.cast::<PyList>() {
        let result = PyList::empty(py);
        for item in items.iter() {
            result.append(restore(&item, leaves, depth + 1)?)?;
        }
        return Ok(result.into_any());
    }
    Ok(node.clone())
}

pub(super) fn header_bytes<'py>(
    py: Python<'py>,
    tensor: Py<PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    Ok(tensor
        .into_bound(py)
        .call_method0("detach")?
        .call_method0("cpu")?
        .call_method0("contiguous")?
        .call_method0("numpy")?
        .call_method0("tobytes")?
        .cast_into::<PyBytes>()?)
}

pub(super) fn join(py: Python<'_>, kind: Format, mut tensors: Leaves) -> PyResult<Py<PyAny>> {
    if tensors.is_empty() {
        return Err(invalid("missing NIXL payload"));
    }
    if kind == Format::Tensors {
        return Ok(if tensors.len() == 1 {
            tensors.pop().unwrap()
        } else {
            PyList::new(py, tensors)?.into_any().unbind()
        });
    }
    let raw = header_bytes(py, tensors.remove(0))?;
    let header = codec::decode(py, raw.as_bytes())?;
    if kind == Format::Object {
        return Ok(header);
    }
    let mut leaves = tensors.into_iter().map(Some).collect::<Vec<_>>();
    let output = restore(header.bind(py), &mut leaves, 0)?;
    if leaves.iter().any(Option::is_some) {
        return Err(invalid("unreferenced NIXL tensor leaf"));
    }
    Ok(output.unbind())
}
