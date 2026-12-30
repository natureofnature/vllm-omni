// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Rust implementation of the Omni connector wire. Python is only attached
//! while inspecting objects, accessing their exported buffers, or constructing
//! receiver objects. The runtime can use encode/decode without a Python bytes hop.

mod arrays;
mod objects;
mod wire;

pub(crate) use arrays::tensor as decode_tensor;
#[cfg(feature = "control-zmq")]
pub(crate) use arrays::tensor_width;

pub(crate) const MAX_FRAME_BYTES: usize = wire::MAX_BYTES;
pub(crate) const MAX_FRAME_NODES: usize = wire::MAX_NODES;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMemoryView, PySet,
    PySlice, PyString, PyTuple,
};
use pyo3::IntoPyObjectExt;

use wire::{Input, Output, Value, MAX_BYTES, MAX_DEPTH, MAX_NODES};

// Tuple elements can contain enums too. Return a replacement only when
// encoding changes the key's equality semantics.
fn normalized_key<'py>(
    key: &Bound<'py, PyAny>,
    depth: usize,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if depth > MAX_DEPTH {
        return Err(PyValueError::new_err("payload key exceeds nesting limit"));
    }
    if key.is_instance_of::<PyString>()
        || key.is_instance_of::<PyInt>()
        || key.is_instance_of::<PyFloat>()
        || key.is_instance_of::<PyBytes>()
        || key.is_none()
    {
        return Ok(None);
    }
    if let Ok(tuple) = key.cast::<PyTuple>() {
        if tuple.len() > MAX_NODES {
            return Err(PyValueError::new_err("payload key exceeds node limit"));
        }
        let mut changed = None;
        for (index, part) in tuple.iter().enumerate() {
            if let Some(replacement) = normalized_key(&part, depth + 1)? {
                let parts = changed.get_or_insert_with(|| tuple.to_list());
                parts.set_item(index, replacement)?;
            }
        }
        return Ok(changed.map(|parts| parts.to_tuple().into_any()));
    }
    if objects::is_enum(key)? {
        let value = key.getattr("value")?;
        return Ok(Some(normalized_key(&value, depth + 1)?.unwrap_or(value)));
    }
    Ok(None)
}

#[derive(Default)]
struct Encoder {
    nodes: usize,
    capacity: usize,
    buffers: Vec<PyBuffer<u8>>,
}

impl Encoder {
    fn reserve(&mut self, size: usize) -> PyResult<()> {
        if size > MAX_BYTES - self.capacity {
            return Err(PyValueError::new_err("payload exceeds byte limit"));
        }
        self.capacity += size;
        Ok(())
    }

    fn map(&mut self, items: &Bound<'_, PyDict>, depth: usize, declared: usize) -> PyResult<Input> {
        if items.len() > (MAX_NODES - self.nodes) / 2 {
            return Err(PyValueError::new_err("payload exceeds node limit"));
        }
        let mut entries = Vec::with_capacity(items.len().min(256));
        // Tensor conversion may release the GIL. Do not retain a live Python
        // dict iterator across it.
        let keys = items.keys();
        let mut seen = None;
        for (index, k) in keys.iter().enumerate() {
            let v = items
                .get_item(&k)?
                .ok_or_else(|| PyValueError::new_err("payload changed during encode"))?;
            let normalized = normalized_key(&k, depth + 1)?;
            if normalized.is_some() && seen.is_none() {
                // The common primitive-key path needs no second hash table.
                seen = Some(PySet::new(items.py(), keys.get_slice(0, index).iter())?);
            }
            let key = normalized.as_ref().unwrap_or(&k);
            let captured = self.capture(key, depth + 1, true)?;
            if let Some(seen) = &seen {
                seen.add(key)?;
                if seen.len() != index + 1 {
                    return Err(PyValueError::new_err("duplicate normalized payload key"));
                }
            }
            entries.push((captured, self.capture(&v, depth + 1, false)?));
        }
        Ok(Value::Map(entries, declared))
    }

    fn capture(&mut self, obj: &Bound<'_, PyAny>, depth: usize, key: bool) -> PyResult<Input> {
        if depth > MAX_DEPTH || self.nodes == MAX_NODES {
            return Err(PyValueError::new_err("payload exceeds depth or node limit"));
        }
        self.nodes += 1;
        self.reserve(9)?; // largest scalar or container header
        if obj.is_none() {
            Ok(Value::Nil)
        } else if obj.is_instance_of::<PyBool>() {
            Ok(Value::Bool(obj.extract()?))
        } else if obj.is_instance_of::<PyInt>() {
            let i: i128 = obj.extract()?;
            if !(i64::MIN as i128..=u64::MAX as i128).contains(&i) {
                return Err(PyOverflowError::new_err(
                    "integer outside MessagePack range",
                ));
            }
            Ok(Value::Int(i))
        } else if obj.is_instance_of::<PyFloat>() {
            Ok(Value::Float(obj.extract()?))
        } else if let Ok(s) = obj.cast::<PyString>() {
            let text = s.to_str()?;
            self.reserve(text.len())?;
            Ok(Value::Text(text.to_owned()))
        } else if key && !obj.is_instance_of::<PyBytes>() && !obj.is_instance_of::<PyTuple>() {
            // A hashable object that serializes as a map (e.g. a tensor)
            // would become unhashable on receive. Sets can alias tuple keys.
            Err(PyTypeError::new_err(
                "expected a scalar or tuple payload key",
            ))
        } else if let Ok(items) = obj.cast::<PyDict>() {
            self.map(items, depth, items.len())
        } else if obj.is_instance_of::<PyList>()
            || obj.is_instance_of::<PyTuple>()
            || obj.is_instance_of::<PySet>()
            || obj.is_instance_of::<PyFrozenSet>()
        {
            if obj.len()? > MAX_NODES - self.nodes {
                return Err(PyValueError::new_err("payload exceeds node limit"));
            }
            let mut items = Vec::with_capacity(obj.len()?.min(256));
            for item in obj.try_iter()? {
                items.push(self.capture(&item?, depth + 1, key)?);
            }
            Ok(Value::List(items))
        } else if obj.is_instance_of::<PyBytes>()
            || obj.is_instance_of::<PyByteArray>()
            || obj.is_instance_of::<PyMemoryView>()
        {
            let buffer = byte_view(obj)?;
            let n = buffer.len_bytes();
            self.reserve(n)?;
            self.buffers.push(buffer);
            Ok(Value::Binary(n))
        } else if obj.is_instance_of::<PySlice>() {
            let items = ["start", "stop", "step"]
                .into_iter()
                .map(|field| self.capture(&obj.getattr(field)?, depth + 1, false))
                .collect::<PyResult<_>>()?;
            Ok(Value::List(items))
        } else if let Some(record) = arrays::capture(self, obj, depth)? {
            Ok(record)
        } else if let Some(record) = objects::capture(obj)? {
            if let Ok(fields) = record.cast::<PyDict>() {
                let declared = objects::declared_fields(obj, fields.len())?;
                self.map(fields, depth, declared)
            } else {
                self.capture(&record, depth + 1, false)
            }
        } else {
            Err(PyTypeError::new_err(format!(
                "unsupported payload type {}",
                obj.get_type().name()?
            )))
        }
    }
}

fn byte_view(obj: &Bound<'_, PyAny>) -> PyResult<PyBuffer<u8>> {
    if let Ok(view) = PyBuffer::get(obj) {
        return Ok(view);
    }
    let flat = PyMemoryView::from(obj)?.call_method1("cast", ("B",))?;
    PyBuffer::get(&flat)
}

pub(crate) fn encode(py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let mut encoder = Encoder::default();
    let root = encoder.capture(payload, 0, false)?;
    let capacity = encoder.capacity;
    let mut frame = py.detach(move || wire::Frame::pack(&root, capacity))?;
    // Buffer exports keep their owners alive. Only the offsets and lengths
    // entered the detached encoder. Copy directly into the final Rust frame.
    for (buffer, offset) in encoder.buffers.iter().zip(frame.offsets) {
        buffer.copy_to_slice(py, &mut frame.data[offset..offset + buffer.len_bytes()])?;
    }
    Ok(frame.data)
}

fn restore_key(py: Python<'_>, key: Output<'_>) -> PyResult<Py<PyAny>> {
    match key {
        Value::List(items) => {
            let keys = items
                .into_iter()
                .map(|item| restore_key(py, item))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, keys)?.into_any().unbind())
        }
        Value::Map(..) => Err(PyValueError::new_err("invalid MessagePack map key")),
        scalar => restore::<false>(py, scalar, None),
    }
}

fn restore<const PLAIN: bool>(
    py: Python<'_>,
    value: Output<'_>,
    frame: Option<&Bound<'_, PyBytes>>,
) -> PyResult<Py<PyAny>> {
    match value {
        Value::Nil => Ok(py.None()),
        Value::Bool(b) => b.into_py_any(py),
        Value::Int(i) => i.into_py_any(py),
        Value::Float(f) => f.into_py_any(py),
        Value::Text(s) => s.into_py_any(py),
        Value::Binary(data) => Ok(PyBytes::new(py, data).into_any().unbind()),
        Value::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(restore::<PLAIN>(py, item, frame)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Map(entries, _) => {
            if !PLAIN {
                if let Some(array) = arrays::restore(py, &entries, frame)? {
                    return Ok(array);
                }
            }
            let dict = PyDict::new(py);
            for (k, v) in entries {
                if PLAIN && !matches!(k, Value::Text(_)) {
                    return Err(PyValueError::new_err(
                        "metadata requires string field names",
                    ));
                }
                let key = restore_key(py, k)?;
                if dict.contains(&key)? {
                    return Err(PyValueError::new_err("duplicate MessagePack map key"));
                }
                dict.set_item(key, restore::<PLAIN>(py, v, frame)?)?;
            }
            if PLAIN {
                Ok(dict.into_any().unbind())
            } else {
                objects::restore(dict)
            }
        }
    }
}

pub(crate) fn decode(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| wire::unpack(data))
        .map_err(PyValueError::new_err)?;
    restore::<false>(py, value, None)
}

/// Keep the immutable caller buffer rooted while validating large worker
/// outputs on a background thread. Its raw bytes never escape as views.
pub(crate) fn decode_worker_frame(frame: &Bound<'_, PyBytes>) -> PyResult<Py<PyAny>> {
    if !frame.is_exact_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "external worker input requires immutable bytes",
        ));
    }
    let py = frame.py();
    let bytes = frame.as_bytes();
    let value = py
        .detach(|| wire::unpack(bytes))
        .map_err(PyValueError::new_err)?;
    restore::<false>(py, value, Some(frame))
}

/// Control metadata must never invoke model object or tensor constructors.
#[cfg(feature = "control-zmq")]
pub(crate) fn decode_metadata(py: Python<'_>, data: &[u8]) -> PyResult<Py<PyDict>> {
    let value = py
        .detach(|| wire::unpack(data))
        .map_err(PyValueError::new_err)?;
    Ok(restore::<true>(py, value, None)?
        .into_bound(py)
        .cast_into::<PyDict>()?
        .unbind())
}

/// A transport reaper can finish an unanswered claim without attaching
/// to Python or restoring payload objects.
#[cfg(feature = "control-zmq")]
pub(crate) fn claim_identity(data: &[u8]) -> Option<(&str, &str)> {
    let Value::Map(fields, _) = wire::unpack(data).ok()? else {
        return None;
    };
    let (mut generation, mut claim) = (None, None);
    for (key, value) in fields {
        let Value::Text(key) = key else {
            return None;
        };
        let target = match key {
            "generation" => &mut generation,
            "claim_id" => &mut claim,
            _ => continue,
        };
        let Value::Text(value) = value else {
            return None;
        };
        if target.replace(value).is_some() {
            return None;
        }
    }
    Some((generation?, claim?))
}

/// Serialize one object using the native Omni MessagePack codec.
#[pyfunction]
pub(super) fn encode_payload<'py>(
    py: Python<'py>,
    payload: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = encode(py, payload)?;
    PyBytes::new_with(py, bytes.len(), |dest| {
        dest.copy_from_slice(&bytes);
        Ok(())
    })
}

/// Deserialize one complete frame. Mutable inputs are snapshotted before parsing.
#[pyfunction]
pub(super) fn decode_payload(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if let Ok(bytes) = data.cast::<PyBytes>() {
        return decode(py, bytes.as_bytes());
    }
    let buffer = byte_view(data)?;
    if buffer.len_bytes() > MAX_BYTES {
        return Err(PyValueError::new_err("payload exceeds byte limit"));
    }
    decode(py, &buffer.to_vec(py)?)
}
