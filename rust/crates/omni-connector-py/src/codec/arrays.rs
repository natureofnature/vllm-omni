// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Typed binary records. All views are contiguous bytes. Never reinterpret a
//! possibly unaligned slice of the MessagePack frame as a tensor.

use super::wire::{Input, Output, Value, MAX_BYTES, MAX_DEPTH, MAX_NODES};
use super::Encoder;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

const TENSOR: &str = "__tensor__";
const NDARRAY: &str = "__ndarray__";
const IMAGE: &str = "__pil_image__";
const MAX_RANK: usize = 64;

pub(crate) fn tensor_width(dtype: &str) -> PyResult<usize> {
    Ok(match dtype {
        "bool" | "int8" | "uint8" | "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e5m2"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" => 1,
        "int16" | "uint16" | "float16" | "bfloat16" => 2,
        "int32" | "uint32" | "float32" | "complex32" => 4,
        "int64" | "uint64" | "float64" | "complex64" => 8,
        "complex128" => 16,
        _ => return Err(PyValueError::new_err("unsupported torch dtype")),
    })
}

fn size(shape: &[usize], width: usize) -> PyResult<usize> {
    if shape.len() > MAX_RANK || width == 0 || width > MAX_BYTES {
        return Err(PyValueError::new_err("invalid array rank or item size"));
    }
    // Bound strides even when an earlier dimension is zero.
    let mut bytes = width;
    for &dim in shape {
        bytes = bytes
            .checked_mul(dim.max(1))
            .filter(|n| *n <= MAX_BYTES)
            .ok_or_else(|| PyValueError::new_err("array shape exceeds byte limit"))?;
    }
    Ok(if shape.contains(&0) { 0 } else { bytes })
}

fn tensor_bytes<'py>(
    torch: &Bound<'py, PyModule>,
    tensor: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    tensor
        .call_method1("view", (torch.getattr("uint8")?,))?
        .call_method0("numpy")
}

fn check_image(mode: &str, shape: &[usize]) -> PyResult<()> {
    let valid = match mode {
        "L" | "P" => matches!(shape, [_, _]),
        "LA" | "La" | "PA" => matches!(shape, [_, _, 2]),
        "RGB" | "HSV" | "LAB" | "YCbCr" => matches!(shape, [_, _, 3]),
        "RGBA" | "RGBa" | "RGBX" | "CMYK" => matches!(shape, [_, _, 4]),
        _ => false,
    };
    if !valid || shape.contains(&0) {
        return Err(PyValueError::new_err(
            "invalid or unsupported image mode and shape",
        ));
    }
    Ok(())
}

// Build the marker in Rust. No intermediate Python dict, memoryview or
// per-dimension Python integers are needed for a tensor.
fn record(
    encoder: &mut Encoder,
    depth: usize,
    marker: &str,
    format: &str,
    shape: Vec<usize>,
    bytes: &Bound<'_, PyAny>,
) -> PyResult<Option<Input>> {
    let nodes = 8 + shape.len();
    if depth + 1 + usize::from(!shape.is_empty()) > MAX_DEPTH || nodes > MAX_NODES - encoder.nodes {
        return Err(PyValueError::new_err("payload exceeds depth or node limit"));
    }
    let buffer = PyBuffer::<u8>::get(bytes)?;
    let n = buffer.len_bytes();
    let format_key = if marker == IMAGE { "mode" } else { "dtype" };
    encoder.nodes += nodes;
    encoder.reserve(
        nodes * 9 + marker.len() + format_key.len() + format.len() + "shape".len() + "data".len(),
    )?;
    encoder.reserve(n)?;
    encoder.buffers.push(buffer);
    let dims = shape.into_iter().map(|v| Value::Int(v as i128)).collect();
    Ok(Some(Value::Map(
        vec![
            (Value::Text(marker.into()), Value::Bool(true)),
            (Value::Text(format_key.into()), Value::Text(format.into())),
            (Value::Text("shape".into()), Value::List(dims)),
            (Value::Text("data".into()), Value::Binary(n)),
        ],
        4,
    )))
}

pub(super) fn capture(
    encoder: &mut Encoder,
    obj: &Bound<'_, PyAny>,
    depth: usize,
) -> PyResult<Option<Input>> {
    let py = obj.py();
    let torch = py.import("torch")?;
    if obj.is_instance(&torch.getattr("Tensor")?)? {
        let dtype = obj.getattr("dtype")?.str()?;
        let name = dtype.to_str()?.trim_start_matches("torch.");
        let shape: Vec<usize> = obj.getattr("shape")?.extract()?;
        size(&shape, tensor_width(name)?)?;
        let mut cpu = obj
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("resolve_conj")?
            .call_method0("resolve_neg")?
            .call_method0("contiguous")?
            .call_method1("reshape", (-1,))?;
        // Torch can call empty and singleton views contiguous even when
        // their sole stride is zero or greater than one. view(uint8) cannot.
        if cpu.call_method1("stride", (0,))?.extract::<usize>()? != 1 {
            let kw = PyDict::new(py);
            kw.set_item("memory_format", torch.getattr("contiguous_format")?)?;
            cpu = cpu.call_method("clone", (), Some(&kw))?;
        }
        return record(
            encoder,
            depth,
            TENSOR,
            name,
            shape,
            &tensor_bytes(&torch, &cpu)?,
        );
    }

    let np = py.import("numpy")?;
    let (marker, format, array) = if obj.is_instance(&np.getattr("ndarray")?)? {
        let dtype = obj.getattr("dtype")?;
        if matches!(dtype.getattr("kind")?.extract::<&str>()?, "O" | "V") {
            return Err(PyTypeError::new_err(
                "object and void arrays are unsupported",
            ));
        }
        (
            NDARRAY,
            dtype.getattr("str")?.extract::<String>()?,
            obj.clone(),
        )
    } else if obj.is_instance(&py.import("PIL.Image")?.getattr("Image")?)? {
        let pixels = np.call_method1("asarray", (obj, np.getattr("uint8")?))?;
        (IMAGE, obj.getattr("mode")?.extract::<String>()?, pixels)
    } else {
        return Ok(None);
    };
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    size(&shape, array.getattr("itemsize")?.extract()?)?;
    if marker == IMAGE {
        check_image(&format, &shape)?;
    }
    let bytes = np
        .call_method1("ascontiguousarray", (array,))?
        .call_method1("reshape", (-1,))?
        .call_method1("view", (np.getattr("uint8")?,))?;
    record(encoder, depth, marker, &format, shape, &bytes)
}

fn check_size(shape: &[usize], width: usize, data: &[u8]) -> PyResult<()> {
    if size(shape, width)? != data.len() {
        return Err(PyValueError::new_err(
            "shape and dtype disagree with data length",
        ));
    }
    Ok(())
}

pub(crate) fn tensor(
    py: Python<'_>,
    format: &str,
    shape: Vec<usize>,
    data: &[u8],
) -> PyResult<Py<PyAny>> {
    restore_tensor(py, format, shape, data, None)
}

fn restore_tensor(
    py: Python<'_>,
    format: &str,
    shape: Vec<usize>,
    data: &[u8],
    frame: Option<&Bound<'_, PyBytes>>,
) -> PyResult<Py<PyAny>> {
    check_size(&shape, tensor_width(format)?, data)?;
    let torch = py.import("torch")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", torch.getattr(format)?)?;
    kwargs.set_item("device", "cpu")?;
    let out = torch.call_method("empty", (shape,), Some(&kwargs))?;
    if !data.is_empty() {
        // Copy into torch's own typed allocation. The result is writable,
        // aligned and independent of the frame and of the sending tensor.
        let storage = tensor_bytes(&torch, &out.call_method1("reshape", (-1,))?)?;
        if let Some(frame) = frame.filter(|_| data.len() >= 1024 * 1024) {
            // NumPy's numeric copy releases the GIL. Use a read-only
            // view of the original bytes, with no writable aliases.
            let raw = frame.as_bytes();
            let offset = (data.as_ptr() as usize)
                .checked_sub(raw.as_ptr() as usize)
                .filter(|&i| i <= raw.len() && data.len() <= raw.len() - i)
                .ok_or_else(|| PyValueError::new_err("tensor is outside its worker frame"))?;
            let np = py.import("numpy")?;
            let src = np.call_method1("frombuffer", (frame, "uint8", data.len(), offset))?;
            np.call_method1("copyto", (storage, src))?;
        } else {
            PyBuffer::<u8>::get(&storage)?.copy_from_slice(py, data)?;
        }
    }
    Ok(out.unbind())
}

fn ndarray(
    py: Python<'_>,
    kind: &str,
    format: &str,
    shape: Vec<usize>,
    data: &[u8],
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let dtype = if kind == IMAGE {
        check_image(format, &shape)?;
        np.getattr("uint8")?
    } else {
        // Only canonical scalar dtype.str values are legal here. An object
        // dtype would turn untrusted bytes into Python object references.
        let bytes = format.as_bytes();
        if bytes.len() > 64
            || !matches!(
                bytes,
                [
                    b'<' | b'>' | b'|',
                    b'b' | b'i' | b'u' | b'f' | b'c' | b'S' | b'U' | b'M' | b'm',
                    ..
                ]
            )
            || !bytes[2..]
                .iter()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'[' | b']'))
        {
            return Err(PyValueError::new_err("unsupported NumPy dtype"));
        }
        let dtype = np.call_method1("dtype", (format,))?;
        if !dtype.getattr("str")?.eq(format)? || dtype.getattr("hasobject")?.is_truthy()? {
            return Err(PyValueError::new_err("invalid NumPy dtype"));
        }
        dtype
    };
    let width = if kind == IMAGE {
        1
    } else {
        dtype.getattr("itemsize")?.extract()?
    };
    check_size(&shape, width, data)?;
    let array = np
        .call_method1("frombuffer", (PyBytes::new(py, data), dtype))?
        .call_method1("reshape", (shape,))?;
    if kind == IMAGE {
        return Ok(py
            .import("PIL.Image")?
            .call_method1("fromarray", (array, format))?
            .unbind());
    }
    Ok(array.unbind())
}

pub(super) fn restore(
    py: Python<'_>,
    fields: &[(Output<'_>, Output<'_>)],
    frame: Option<&Bound<'_, PyBytes>>,
) -> PyResult<Option<Py<PyAny>>> {
    // The marker predicate is evaluated on the raw MessagePack values.
    // False markers are ordinary metadata. A second marker can still select
    // a typed record, in tensor, ndarray, image order regardless of map order.
    let mut markers = [None; 3];
    for (key, value) in fields {
        let index = match key {
            Value::Text(TENSOR) => 0,
            Value::Text(NDARRAY) => 1,
            Value::Text(IMAGE) => 2,
            _ => continue,
        };
        let active = match value {
            Value::Nil => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.,
            Value::Text(text) => !text.is_empty(),
            Value::Binary(bytes) => !bytes.is_empty(),
            Value::List(items) => !items.is_empty(),
            Value::Map(items, _) => !items.is_empty(),
        };
        if markers[index].replace(active).is_some() {
            return Err(PyValueError::new_err("duplicate typed array marker"));
        }
    }
    let Some(i) = markers.iter().position(|m| *m == Some(true)) else {
        return Ok(None);
    };
    let kind = [TENSOR, NDARRAY, IMAGE][i];
    if fields.len() != 3 + markers.iter().flatten().count() {
        return Err(PyValueError::new_err("invalid typed array fields"));
    }
    let field = |key: &str| {
        fields
            .iter()
            .find(|(k, _)| matches!(k, Value::Text(s) if *s == key))
            .map(|(_, v)| v)
    };
    let format_key = if kind == IMAGE { "mode" } else { "dtype" };
    let (Some(Value::Text(format)), Some(Value::List(dims)), Some(Value::Binary(data))) =
        (field(format_key), field("shape"), field("data"))
    else {
        return Err(PyValueError::new_err("invalid typed array record"));
    };
    if dims.len() > MAX_RANK {
        return Err(PyValueError::new_err("invalid array rank"));
    }
    let shape =
        dims.iter()
            .map(|d| match d {
                Value::Int(n) => usize::try_from(*n)
                    .map_err(|_| PyValueError::new_err("invalid array dimension")),
                _ => Err(PyValueError::new_err("non-integer array dimension")),
            })
            .collect::<PyResult<Vec<_>>>()?;
    if kind == TENSOR {
        restore_tensor(py, format, shape, data, frame).map(Some)
    } else {
        ndarray(py, kind, format, shape, data).map(Some)
    }
}
