// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native KV wire format: u32be header length, compact JSON and dense bytes.
//! Each descriptor is checked before allocating tensors or borrowing storage.

use super::{packet::NAMES, *};
use pyo3::buffer::PyBuffer;
use pyo3::types::{PyBool, PyByteArray, PyFloat, PyInt, PyString};
use pyo3::IntoPyObjectExt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::io::{self, Write};

#[derive(Serialize, Deserialize)]
struct Header {
    rid: String,
    bids: Vec<i64>,
    meta: Map<String, Value>,
    td: Vec<Descriptor>,
    nl: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Descriptor {
    Missing {
        n: String,
        x: bool,
    },
    Tensor {
        n: String,
        i: Option<usize>,
        d: String,
        s: Vec<usize>,
        o: usize,
        b: usize,
    },
}

fn json_value(v: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    if depth > 64 {
        return Err(PyValueError::new_err("KV metadata too deeply nested"));
    }
    if v.is_none() {
        return Ok(Value::Null);
    }
    if v.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(v.extract()?));
    }
    if v.is_instance_of::<PyString>() {
        return Ok(Value::String(v.extract()?));
    }
    if v.is_instance_of::<PyInt>() {
        return Ok(if let Ok(n) = v.extract::<i64>() {
            Value::from(n)
        } else {
            Value::from(v.extract::<u64>()?)
        });
    }
    if v.is_instance_of::<PyFloat>() {
        let n = serde_json::Number::from_f64(v.extract()?)
            .ok_or_else(|| PyValueError::new_err("non-finite KV metadata"))?;
        return Ok(Value::Number(n));
    }
    if let Ok(dict) = v.cast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (key, item) in dict.iter() {
            let name = if key.is_instance_of::<PyInt>() && !key.is_instance_of::<PyBool>() {
                // Integer subclasses can customize str() independently
                // of their JSON key (notably enum.Enum mixed into int).
                json_value(&key, depth + 1)?.to_string()
            } else {
                key.extract::<String>()?
            };
            if map.insert(name, json_value(&item, depth + 1)?).is_some() {
                return Err(PyValueError::new_err(
                    "duplicate normalized KV metadata key",
                ));
            }
        }
        return Ok(Value::Object(map));
    }
    if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() {
        return v
            .try_iter()?
            .map(|item| json_value(&item?, depth + 1))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    Err(PyTypeError::new_err("KV metadata must contain JSON values"))
}

fn restore(py: Python<'_>, value: Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(v) => v.into_py_any(py),
        Value::String(v) => v.into_py_any(py),
        Value::Number(v) => {
            if let Some(n) = v.as_i64() {
                n.into_py_any(py)
            } else if let Some(n) = v.as_u64() {
                n.into_py_any(py)
            } else {
                v.as_f64()
                    .ok_or_else(|| PyValueError::new_err("invalid KV number"))?
                    .into_py_any(py)
            }
        }
        Value::Object(items) => {
            let out = PyDict::new(py);
            for (k, v) in items {
                out.set_item(k, restore(py, v)?)?;
            }
            Ok(out.into_any().unbind())
        }
        Value::Array(items) => {
            let out = PyList::empty(py);
            for v in items {
                out.append(restore(py, v)?)?;
            }
            Ok(out.into_any().unbind())
        }
    }
}

// Python's compact json.dumps uses ASCII escapes, including UTF-16 pairs.
struct Ascii;
impl serde_json::ser::Formatter for Ascii {
    fn write_string_fragment<W: Write + ?Sized>(
        &mut self,
        out: &mut W,
        text: &str,
    ) -> io::Result<()> {
        for unit in text.encode_utf16() {
            if unit >= 127 {
                write!(out, "\\u{unit:04x}")?;
            } else {
                out.write_all(&[unit as u8])?;
            }
        }
        Ok(())
    }
}

fn length(dtype: &str, shape: &[usize]) -> PyResult<usize> {
    // Never look up a wire-supplied torch attribute outside the KV dtype set.
    let width: usize = match dtype {
        "bool" | "int8" | "uint8" | "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e5m2"
        | "float8_e5m2fnuz" => 1,
        "int16" | "bfloat16" | "float16" => 2,
        "int32" | "float32" => 4,
        "int64" | "float64" | "complex64" => 8,
        "complex128" => 16,
        _ => return Err(PyValueError::new_err("unsupported dtype in KV payload")),
    };
    if shape.len() > 64 {
        return Err(PyValueError::new_err("invalid KV shape rank"));
    }
    let bytes = shape
        .iter()
        .try_fold(width, |n, &s| n.checked_mul(s.max(1)))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("invalid KV shape"))?;
    Ok(if shape.contains(&0) { 0 } else { bytes })
}

struct Packed<'py> {
    torch: Bound<'py, PyModule>,
    prefix: Vec<u8>,
    chunks: Vec<Bound<'py, PyAny>>,
    bytes: usize,
}

fn flat_bytes<'py>(
    torch: &Bound<'py, PyModule>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut flat = value
        .call_method0("detach")?
        .call_method0("resolve_conj")?
        .call_method0("resolve_neg")?
        .call_method0("contiguous")?
        .call_method1("reshape", (-1,))?;
    if flat.call_method1("stride", (0,))?.extract::<usize>()? != 1 {
        let kw = PyDict::new(torch.py());
        kw.set_item("memory_format", torch.getattr("contiguous_format")?)?;
        flat = flat.call_method("clone", (), Some(&kw))?;
    }
    flat.call_method1("view", (torch.getattr("uint8")?,))
}

fn prepare(data: Packet<'_>) -> PyResult<Packed<'_>> {
    let py = data.metadata.py();
    let torch = py.import("torch")?;
    let Value::Object(meta) = json_value(data.metadata.as_any(), 0)? else {
        unreachable!()
    };
    let mut header = Header {
        rid: data.request,
        bids: data.blocks,
        meta,
        td: Vec::new(),
        nl: data.layers[0].len(),
    };
    let mut chunks = Vec::new();
    let mut bytes = 0usize;
    for (cache, slots) in NAMES.into_iter().zip(data.layers) {
        for (index, item) in slots.into_iter().enumerate() {
            let name = format!("{cache}_{index}");
            let Some(tensor) = item else {
                header.td.push(Descriptor::Missing { n: name, x: true });
                continue;
            };
            let dtype = tensor
                .getattr("dtype")?
                .str()?
                .to_str()?
                .trim_start_matches("torch.")
                .to_owned();
            let dims = shape(&tensor)?;
            let len = length(&dtype, &dims)?;
            let flat = flat_bytes(&torch, &tensor)?;
            if flat.len()? != len {
                return Err(PyValueError::new_err("unexpected KV byte length"));
            }
            header.td.push(Descriptor::Tensor {
                n: name,
                i: Some(index),
                d: dtype,
                s: dims,
                o: bytes,
                b: len,
            });
            chunks.push(flat);
            bytes = bytes
                .checked_add(len)
                .ok_or_else(|| PyValueError::new_err("KV buffer overflow"))?;
        }
    }
    let mut prefix = py
        .detach(move || {
            let mut buffer = vec![0; 4];
            header.serialize(&mut serde_json::Serializer::with_formatter(
                &mut buffer,
                Ascii,
            ))?;
            Ok::<_, serde_json::Error>(buffer)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let size = u32::try_from(prefix.len() - 4)
        .map_err(|_| PyValueError::new_err("KV header too large"))?;
    prefix[..4].copy_from_slice(&size.to_be_bytes());
    bytes = bytes
        .checked_add(prefix.len())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("KV buffer overflow"))?;
    Ok(Packed {
        torch,
        prefix,
        chunks,
        bytes,
    })
}

pub(super) fn encode(data: Packet<'_>) -> PyResult<Bound<'_, PyBytes>> {
    let packed = prepare(data)?;
    let py = packed.torch.py();
    PyBytes::new_with(py, packed.bytes, |dest| {
        let mut at = packed.prefix.len();
        dest[..at].copy_from_slice(&packed.prefix);
        for flat in packed.chunks {
            let buf = PyBuffer::<u8>::get(&flat.call_method0("cpu")?.call_method0("numpy")?)?;
            let end = at
                .checked_add(buf.len_bytes())
                .filter(|&n| n <= dest.len())
                .ok_or_else(|| PyValueError::new_err("KV tensor storage changed while packing"))?;
            buf.copy_to_slice(py, &mut dest[at..end])?;
            at = end;
        }
        if at != dest.len() {
            return Err(PyValueError::new_err("short KV tensor storage"));
        }
        Ok(())
    })
}

// A torch clone only *enqueues* the copy. Complete every read of a borrowed
// device allocation before returning control to an unordered provider. Take
// the stream before enqueueing anything, including a contiguous conversion.
fn with_stream_fence<T>(
    torch: &Bound<'_, PyModule>,
    device: &Bound<'_, PyAny>,
    work: impl FnOnce() -> PyResult<T>,
) -> PyResult<T> {
    if device.getattr("type")?.eq("cpu")? {
        return work();
    }
    let stream = torch
        .getattr("accelerator")?
        .call_method1("current_stream", (device,))?;
    let result = work();
    stream.call_method0("synchronize")?;
    result
}

pub(super) fn encode_tensor(data: Packet<'_>) -> PyResult<Bound<'_, PyAny>> {
    encode_selected(data, false)
}

/// Keep host-only layers on the byte path. Mixed or accelerator layers
/// share one device frame, synchronized before the cache lease can end.
pub(super) fn encode_owned(data: Packet<'_>) -> PyResult<Bound<'_, PyAny>> {
    encode_selected(data, true)
}

fn encode_selected(data: Packet<'_>, host_bytes: bool) -> PyResult<Bound<'_, PyAny>> {
    let mut target: Option<Bound<'_, PyAny>> = None;
    for tensor in data.layers.iter().flatten().flatten() {
        let device = tensor.getattr("device")?;
        if !device.getattr("type")?.eq("cpu")? {
            if let Some(prev) = &target {
                if !device.eq(prev)? {
                    return Err(PyValueError::new_err("KV layers on different accelerators"));
                }
            }
            target = Some(device);
        }
    }
    let Some(device) = target else {
        if host_bytes {
            return Ok(encode(data)?.into_any());
        }
        return pack_tensor(data, None);
    };
    let torch = data.metadata.py().import("torch")?;
    with_stream_fence(&torch, &device, || pack_tensor(data, Some(&device)))
}

fn pack_tensor<'py>(
    data: Packet<'py>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Packed {
        torch,
        prefix,
        chunks,
        bytes,
    } = prepare(data)?;
    let py = torch.py();
    let kw = PyDict::new(py);
    kw.set_item("dtype", torch.getattr("uint8")?)?;
    let header = torch.call_method("frombuffer", (PyByteArray::new(py, &prefix),), Some(&kw))?;
    if let Some(device) = device {
        kw.set_item("device", device)?;
    } else {
        kw.set_item("device", "cpu")?;
    }
    let packed = torch.call_method("empty", (bytes,), Some(&kw))?;
    let mut at = 0usize;
    for chunk in std::iter::once(header).chain(chunks) {
        let len = chunk.len()?;
        packed
            .call_method1("narrow", (0, at, len))?
            .call_method1("copy_", (&chunk,))?;
        at += len;
    }
    Ok(packed)
}

enum Storage<'a, 'py> {
    Host(&'a [u8]),
    Device(Bound<'py, PyAny>),
}

impl Storage<'_, '_> {
    fn len(&self) -> PyResult<usize> {
        match self {
            Self::Host(data) => Ok(data.len()),
            Self::Device(tensor) => tensor.len(),
        }
    }

    fn read(&self, at: usize, count: usize) -> PyResult<std::borrow::Cow<'_, [u8]>> {
        match self {
            Self::Host(data) => Ok(std::borrow::Cow::Borrowed(&data[at..at + count])),
            Self::Device(tensor) => {
                let host = tensor
                    .call_method1("narrow", (0, at, count))?
                    .call_method0("cpu")?
                    .call_method0("numpy")?;
                Ok(std::borrow::Cow::Owned(
                    PyBuffer::<u8>::get(&host)?.to_vec(host.py())?,
                ))
            }
        }
    }

    fn tensor<'py>(
        &self,
        torch: &Bound<'py, PyModule>,
        at: usize,
        count: usize,
        dtype: &str,
        dims: Vec<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = torch.py();
        let kind = torch.getattr(dtype)?;
        match self {
            Self::Host(data) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", kind)?;
                kwargs.set_item("device", "cpu")?;
                let result = torch.call_method("empty", (dims,), Some(&kwargs))?;
                if count != 0 {
                    let storage = flat_bytes(torch, &result)?.call_method0("numpy")?;
                    PyBuffer::<u8>::get(&storage)?.copy_from_slice(py, &data[at..at + count])?;
                }
                Ok(result)
            }
            Self::Device(tensor) => {
                // Copy before reinterpreting: the JSON length can make
                // the packed slice unaligned and the provider owns the lease.
                let view = tensor
                    .call_method1("narrow", (0, at, count))?
                    .call_method0("clone")?
                    .call_method1("view", (kind,))?
                    .call_method1("reshape", (dims,))?;
                Ok(view.unbind().into_bound(py))
            }
        }
    }
}

struct Span {
    cache: usize,
    layer: usize,
    dtype: String,
    dims: Vec<usize>,
    offset: usize,
    bytes: usize,
}

fn validate(td: Vec<Descriptor>, nl: usize, bytes: usize) -> PyResult<Vec<Span>> {
    if nl == 0 || nl.checked_mul(2) != Some(td.len()) {
        return Err(PyValueError::new_err("invalid KV layer count"));
    }
    let mut seen = vec![false; td.len()];
    let mut next = 0usize;
    let mut spans = Vec::new();
    for item in td {
        let (name, index) = match &item {
            Descriptor::Missing { n, x: true } => (n, None),
            Descriptor::Missing { .. } => {
                return Err(PyValueError::new_err("invalid missing KV descriptor"))
            }
            Descriptor::Tensor { n, i, .. } => (n, *i),
        };
        let (cache, suffix) = if let Some(s) = name.strip_prefix("key_cache_") {
            (0, s)
        } else if let Some(s) = name.strip_prefix("value_cache_") {
            (1, s)
        } else {
            return Err(PyValueError::new_err("unknown KV cache descriptor"));
        };
        let layer = index
            .or_else(|| suffix.parse().ok())
            .filter(|&v| v < nl)
            .ok_or_else(|| PyValueError::new_err("invalid KV layer index"))?;
        if std::mem::replace(&mut seen[cache * nl + layer], true) {
            return Err(PyValueError::new_err("duplicate KV layer descriptor"));
        }
        if let Descriptor::Tensor { d, s, o, b, .. } = item {
            if o != next || b != length(&d, &s)? || b > bytes - next {
                return Err(PyValueError::new_err("invalid KV tensor span"));
            }
            next += b;
            spans.push(Span {
                cache,
                layer,
                dtype: d,
                dims: s,
                offset: o,
                bytes: b,
            });
        }
    }
    if next != bytes {
        return Err(PyValueError::new_err("unexpected trailing KV data"));
    }
    Ok(spans)
}

// serde_json::Value promotes out-of-range integer literals to rounded
// floats. Reject these tokens before parsing. Quoted strings and genuine
// floats remain ordinary JSON, including any keys resembling serde markers.
fn parse_header(raw: &[u8]) -> Result<Header, String> {
    let mut quoted = false;
    let mut at = 0;
    while at < raw.len() {
        match raw[at] {
            b'"' => quoted = !quoted,
            b'\\' if quoted => at += 1,
            b'-' | b'0'..=b'9' if !quoted => {
                let start = at;
                while at < raw.len()
                    && matches!(raw[at], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    at += 1;
                }
                let literal = &raw[start..at];
                if literal.len() >= 19 && !literal.iter().any(|c| matches!(c, b'.' | b'e' | b'E')) {
                    let value = std::str::from_utf8(literal).map_err(|e| e.to_string())?;
                    if value.parse::<i64>().is_err() && value.parse::<u64>().is_err() {
                        return Err("integer outside i64/u64 range".to_owned());
                    }
                }
                continue;
            }
            _ => {}
        }
        at += 1;
    }
    serde_json::from_slice(raw).map_err(|e| e.to_string())
}

fn unpack<'py>(torch: &Bound<'py, PyModule>, storage: Storage<'_, 'py>) -> PyResult<Packet<'py>> {
    let py = torch.py();
    let total = storage.len()?;
    if total < 4 {
        return Err(PyValueError::new_err("missing KV header length"));
    }
    let length =
        u32::from_be_bytes(storage.read(0, 4)?.as_ref().try_into().expect("four bytes")) as usize;
    if length > total - 4 {
        return Err(PyValueError::new_err("invalid KV header length"));
    }
    let body = 4 + length;
    let raw = storage.read(4, length)?;
    let Header {
        rid,
        bids,
        meta,
        td,
        nl,
    } = py
        .detach(|| parse_header(&raw))
        .map_err(|err| PyValueError::new_err(format!("invalid KV header: {err}")))?;
    let spans = validate(td, nl, total - body)?;
    let mut layers = [vec![None; nl], vec![None; nl]];
    for span in spans {
        layers[span.cache][span.layer] = Some(storage.tensor(
            torch,
            body + span.offset,
            span.bytes,
            &span.dtype,
            span.dims,
        )?);
    }
    let data = Packet {
        request: rid,
        blocks: bids,
        metadata: restore(py, Value::Object(meta))?
            .into_bound(py)
            .cast_into::<PyDict>()?,
        layers,
    };
    data.validate()?;
    Ok(data)
}

pub(super) fn decode_host<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Packet<'py>> {
    unpack(&py.import("torch")?, Storage::Host(bytes))
}

pub(super) fn decode<'py>(raw: &Bound<'py, PyAny>) -> PyResult<Packet<'py>> {
    let py = raw.py();
    let torch = py.import("torch")?;
    if let Ok(data) = raw.cast::<PyBytes>() {
        return unpack(&torch, Storage::Host(data.as_bytes()));
    }
    if raw.is_instance(&torch.getattr("Tensor")?)? {
        if shape(raw)?.len() != 1 || !raw.getattr("dtype")?.eq(torch.getattr("uint8")?)? {
            return Err(PyValueError::new_err(
                "packed KV must be a 1-D uint8 tensor",
            ));
        }
        return with_stream_fence(&torch, &raw.getattr("device")?, || {
            unpack(&torch, Storage::Device(raw.call_method0("contiguous")?))
        });
    }
    // Mutable buffers must be snapped before detached header parsing.
    let bytes = PyBuffer::<u8>::get(raw)?.to_vec(py)?;
    unpack(&torch, Storage::Host(&bytes))
}
