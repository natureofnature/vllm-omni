// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Shared tensor and codec scheduling primitives for native stage policies.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};

pub(crate) fn get<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        if let Some(v) = dict.get_item(name)? {
            return Ok(v);
        }
    } else if !obj.is_none() && obj.hasattr("get")? {
        return obj.call_method1("get", (name,));
    }
    Ok(obj.py().None().into_bound(obj.py()))
}

pub(crate) fn rows(tensor: &Bound<'_, PyAny>) -> PyResult<usize> {
    tensor.call_method1("size", (0,))?.extract()
}

pub(crate) fn numel(tensor: &Bound<'_, PyAny>) -> PyResult<usize> {
    tensor.call_method0("numel")?.extract()
}

pub(crate) fn cpu<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    tensor.call_method0("detach")?.call_method0("cpu")
}

pub(crate) fn slice<'py>(
    tensor: &Bound<'py, PyAny>,
    start: isize,
    stop: isize,
) -> PyResult<Bound<'py, PyAny>> {
    tensor.get_item(PySlice::new(tensor.py(), start, stop, 1))
}

#[derive(Clone, Copy)]
pub(crate) struct Torch<'a, 'py>(pub(crate) &'a Bound<'py, PyModule>);

impl<'py> Torch<'_, 'py> {
    pub(crate) fn is_tensor(&self, value: &Bound<'py, PyAny>) -> PyResult<bool> {
        Ok(!value.is_none() && value.is_instance(&self.0.getattr("Tensor")?)?)
    }

    pub(crate) fn flag(&self, value: bool) -> PyResult<Bound<'py, PyAny>> {
        self.0.call_method1("tensor", (value,))
    }

    pub(crate) fn cat(
        &self,
        a: &Bound<'py, PyAny>,
        b: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.0.call_method1("cat", ((a, b),))
    }

    pub(crate) fn mask(
        &self,
        flags: Vec<bool>,
        like: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(like.py());
        kw.set_item("dtype", self.0.getattr("bool")?)?;
        kw.set_item("device", like.getattr("device")?)?;
        self.0.call_method("tensor", (flags,), Some(&kw))
    }
}

pub(crate) fn integer(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if let Ok(v) = value.extract::<usize>() {
        return Ok(v);
    }
    value
        .py()
        .import("builtins")?
        .getattr("int")?
        .call1((value,))?
        .extract()
}

pub(crate) fn setting(extra: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    let Some(v) = extra.get_item(key)? else {
        return Ok(default);
    };
    if default == 0 && !v.is_truthy()? {
        return Ok(0);
    }
    integer(&v).map_err(|_| PyValueError::new_err(format!("invalid nonnegative {key}")))
}

pub(crate) fn parse_ramp(value: &Bound<'_, PyAny>) -> Option<Vec<usize>> {
    // Match parse_chunk_ramp: malformed optional schedules use the fixed
    // schedule. Its last width need not equal the steady width.
    let ramp = if let Ok(text) = value.extract::<String>() {
        text.split(',')
            .map(|s| s.trim().parse().ok())
            .collect::<Option<Vec<_>>>()?
    } else {
        value
            .try_iter()
            .ok()?
            .map(|item| integer(&item.ok()?).ok())
            .collect::<Option<Vec<_>>>()?
    };
    (ramp.len() >= 2 && !ramp.contains(&0)).then_some(ramp)
}

pub(crate) fn group<'py>(parent: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    if let Some(value) = parent.get_item(name)? {
        return Ok(value.cast_into::<PyDict>()?);
    }
    let sub = PyDict::new(parent.py());
    parent.set_item(name, &sub)?;
    Ok(sub)
}

/// Fold dotted fields in insertion order, as in data_entry_keys.unflatten_payload.
/// Later parent assignments replace earlier descendants. Own each mutable
/// dictionary before a subsequent dotted assignment can modify it.
pub(crate) fn unflatten<'py>(flat: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(flat.py());
    for (key, value) in flat.iter() {
        let name = key.extract::<String>()?;
        let Some((kind, field)) = name.split_once('.') else {
            if let Ok(section) = value.cast::<PyDict>() {
                let owned = section.copy()?;
                if name == "hidden_states" {
                    if let Some(layers) = owned.get_item("layers")? {
                        if let Ok(mapping) = layers.cast::<PyDict>() {
                            owned.set_item("layers", mapping.copy()?)?;
                        }
                    }
                }
                result.set_item(key, owned)?;
            } else {
                result.set_item(key, value)?;
            }
            continue;
        };
        let sub = group(&result, kind)?;
        if kind == "hidden_states" {
            if field == "layers" {
                // A subsequent layer_N assignment writes into this mapping.
                // The dotted representation can carry a borrowed dict too.
                if let Ok(mapping) = value.cast::<PyDict>() {
                    sub.set_item(field, mapping.copy()?)?;
                    continue;
                }
            }
            if let Some(layer) = field.strip_prefix("layer_") {
                let layer = layer
                    .parse::<i64>()
                    .map_err(|_| PyValueError::new_err("bad hidden layer index"))?;
                group(&sub, "layers")?.set_item(layer, value)?;
                continue;
            }
        }
        sub.set_item(field, value)?;
    }
    Ok(result)
}

pub(crate) fn field<'py>(
    data: &Bound<'py, PyAny>,
    section: &str,
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let flat = get(data, &format!("{section}.{key}"))?;
    if !flat.is_none() {
        return Ok(flat);
    }
    get(&get(data, section)?, key)
}

pub(crate) fn packet<'py>(
    audio: Bound<'py, PyAny>,
    meta: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let codes = PyDict::new(audio.py());
    let payload = PyDict::new(audio.py());
    codes.set_item("audio", audio)?;
    payload.set_item("codes", codes)?;
    payload.set_item("meta", meta)?;
    Ok(payload)
}

pub(crate) fn long_tensor<'py>(
    torch: Torch<'_, 'py>,
    op: &str,
    length: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let options = PyDict::new(torch.0.py());
    options.set_item("device", "cpu")?;
    options.set_item("dtype", torch.0.getattr("long")?)?;
    torch.0.call_method(op, (length,), Some(&options))
}

/// Read just the requested metadata field. EngineCore flattens nested groups
/// into dotted keys before IPC. Keep list/scalar owners and materialize only
/// the tensor being consumed, through the same checked CPU decoder as SHM.
pub(crate) fn additional<'py>(info: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    if info.is_none() {
        return Ok(info.clone());
    }
    if info.is_instance_of::<PyDict>() {
        return match key.split_once('.') {
            Some((group, name)) => field(info, group, name),
            None => get(info, key),
        };
    }
    let entry = get(&info.getattr("entries")?, key)?;
    if entry.is_none() {
        return Ok(entry);
    }
    let bytes = super::attr(&entry, "tensor_data")?;
    if !bytes.is_none() {
        let shape = super::attr(&entry, "tensor_shape")?
            .extract::<Option<Vec<usize>>>()?
            .ok_or_else(|| PyValueError::new_err("metadata tensor shape is required"))?;
        let dtype = super::attr(&entry, "tensor_dtype")?;
        let format = dtype
            .extract::<Option<&str>>()?
            .filter(|value| !value.is_empty())
            .unwrap_or("float32");
        return Ok(
            crate::codec::decode_tensor(info.py(), format, shape, bytes.extract()?)?
                .into_bound(info.py()),
        );
    }
    let list = super::attr(&entry, "list_data")?;
    if !list.is_none() {
        return Ok(list);
    }
    super::attr(&entry, "scalar_data")
}
