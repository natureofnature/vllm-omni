// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Records use the same field names and bottom-up reconstruction order as
//! OmniSerde. Constructors are selected locally, never by a wire class name.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple, PyType};

const MM: &str = "multimodal_output";

fn fields<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.py()
        .import("dataclasses")?
        .call_method1("fields", (obj,))
}

fn dataclass<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(obj.py());
    let unset = obj.py().import("msgspec")?.getattr("UNSET")?;
    for field in fields(obj)?.try_iter()? {
        let key = field?.getattr("name")?;
        let value = obj.getattr(key.cast::<PyString>()?)?;
        if !value.is(&unset) {
            result.set_item(&key, value)?;
        }
    }
    Ok(result)
}

fn struct_fields<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    let names = obj.getattr("__struct_fields__")?.cast_into::<PyTuple>()?;
    let keys = obj
        .getattr("__struct_encode_fields__")?
        .cast_into::<PyTuple>()?;
    let config = obj.getattr("__struct_config__")?;
    let tag = config.getattr("tag")?;
    if config.getattr("array_like")?.is_truthy()? {
        let list = PyList::empty(py);
        if !tag.is_none() {
            list.append(tag)?;
        }
        for name in names.iter() {
            list.append(obj.getattr(name.cast::<PyString>()?)?)?;
        }
        return Ok(list.into_any());
    }

    let result = PyDict::new(py);
    if !tag.is_none() {
        result.set_item(config.getattr("tag_field")?, tag)?;
    }
    let defaults = obj.getattr("__struct_defaults__")?.cast_into::<PyTuple>()?;
    let required = names.len().saturating_sub(defaults.len());
    let omit = config.getattr("omit_defaults")?.is_truthy()?;
    let unset = py.import("msgspec")?.getattr("UNSET")?;
    for (index, name) in names.iter().enumerate() {
        let value = obj.getattr(name.cast::<PyString>()?)?;
        if value.is(&unset) {
            continue;
        }
        if omit && index >= required {
            let default = defaults.get_item(index - required)?;
            // Use identity for static defaults. Only built-in container
            // factories omit an empty value. Never call a factory or invoke
            // tensor equality while serializing.
            if value.is(&default)
                || ((value.is_exact_instance_of::<PyList>()
                    || value.is_exact_instance_of::<PyDict>()
                    || value.is_exact_instance_of::<PySet>())
                    && value.len()? == 0
                    && default.hasattr("factory")?
                    && default.getattr("factory")?.is(value.get_type()))
            {
                continue;
            }
        }
        result.set_item(keys.get_item(index)?, value)?;
    }
    Ok(result.into_any())
}

fn add_multimodal(obj: &Bound<'_, PyAny>, dict: &Bound<'_, PyDict>) -> PyResult<()> {
    let py = obj.py();
    if obj.hasattr(MM)? {
        let value = obj.getattr(MM)?;
        if value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
            dict.set_item(MM, py.get_type::<PyDict>().call1((value,))?)?;
        } else if !value.is_none() {
            dict.set_item(MM, value)?;
        }
    }
    Ok(())
}

fn request<'py>(
    obj: &Bound<'py, PyAny>,
    module: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyAny>> {
    let result = PyDict::new(obj.py());
    let outputs = PyList::empty(obj.py());
    let completion = module.getattr("CompletionOutput")?;
    for item in obj.getattr("outputs")?.try_iter()? {
        let item = item?;
        if item.is_instance(&completion)? {
            let row = dataclass(&item)?;
            add_multimodal(&item, &row)?;
            outputs.append(row)?;
        } else {
            outputs.append(item)?;
        }
    }
    for field in [
        "request_id",
        "prompt",
        "prompt_token_ids",
        "prompt_logprobs",
    ] {
        result.set_item(field, obj.getattr(field)?)?;
    }
    result.set_item("outputs", outputs)?;
    for field in [
        "finished",
        "metrics",
        "lora_request",
        "encoder_prompt",
        "encoder_prompt_token_ids",
        "num_cached_tokens",
        "kv_transfer_params",
    ] {
        result.set_item(field, obj.getattr(field)?)?;
    }
    add_multimodal(obj, &result)?;
    Ok(result.into_any())
}

pub(super) fn declared_fields(obj: &Bound<'_, PyAny>, count: usize) -> PyResult<usize> {
    if obj.hasattr("__struct_fields__")? {
        let tag = obj.getattr("__struct_config__")?.getattr("tag")?;
        Ok(obj.getattr("__struct_fields__")?.len()? + usize::from(!tag.is_none()))
    } else if obj.hasattr("__dataclass_fields__")? && count < 16 {
        fields(obj)?.len()
    } else {
        Ok(count)
    }
}

pub(super) fn is_enum(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    obj.is_instance(&obj.py().import("enum")?.getattr("Enum")?)
}

pub(super) fn capture<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if obj.is_instance_of::<PyType>() {
        return Err(PyTypeError::new_err(
            "cannot serialize a class as a payload",
        ));
    }
    if is_enum(obj)? {
        return obj.getattr("value").map(Some);
    }
    if obj.hasattr("__struct_fields__")? {
        return struct_fields(obj).map(Some);
    }
    if obj.hasattr("__dataclass_fields__")? {
        return Ok(Some(dataclass(obj)?.into_any()));
    }
    let outputs = obj.py().import("vllm.outputs")?;
    if obj.is_instance(&outputs.getattr("RequestOutput")?)? {
        return request(obj, &outputs).map(Some);
    }
    Ok(None)
}

fn init_fields<'py>(
    class: &Bound<'py, PyAny>,
    data: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(class.py());
    for field in fields(class)?.try_iter()? {
        let field = field?;
        let key = field.getattr("name")?;
        if field.getattr("init")?.is_truthy()? {
            if let Some(value) = data.get_item(&key)? {
                kwargs.set_item(&key, value)?;
            }
        }
    }
    Ok(kwargs)
}

fn logprobs<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let py = obj.py();
    let class = py.import("vllm.logprobs")?.getattr("Logprob")?;
    let out = PyList::empty(py);
    for row in obj.cast::<PyList>()?.iter() {
        let values = PyDict::new(py);
        for (token, record) in row.cast::<PyDict>()?.iter() {
            if !token.is_exact_instance_of::<PyInt>() {
                return Err(PyValueError::new_err("expected integer logprob key"));
            }
            let kwargs = init_fields(&class, record.cast()?)?;
            let score = kwargs
                .get_item("logprob")?
                .filter(|v| {
                    v.is_exact_instance_of::<PyInt>() || v.is_exact_instance_of::<PyFloat>()
                })
                .ok_or_else(|| PyValueError::new_err("expected numeric logprob"))?;
            kwargs.set_item("logprob", score.extract::<f64>()?)?;
            if kwargs
                .get_item("rank")?
                .is_some_and(|v| !v.is_none() && !v.is_exact_instance_of::<PyInt>())
                || kwargs
                    .get_item("decoded_token")?
                    .is_some_and(|v| !v.is_none() && !v.is_instance_of::<PyString>())
            {
                return Err(PyValueError::new_err("invalid logprob metadata"));
            }
            values.set_item(token, class.call((), Some(&kwargs))?)?;
        }
        out.append(values)?;
    }
    Ok(out)
}

pub(super) fn restore(data: Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    let py = data.py();
    let finished = data.contains("finished")?;
    if finished && (data.contains("images")? || data.contains("final_output_type")?) {
        let class = py
            .import("vllm_omni.outputs")?
            .getattr("OmniRequestOutput")?;
        let kwargs = init_fields(&class, &data)?;
        let output = match class.call((), Some(&kwargs)) {
            Ok(output) => output,
            Err(e)
                if e.is_instance_of::<PyTypeError>(py) || e.is_instance_of::<PyValueError>(py) =>
            {
                return Ok(data.into_any().unbind());
            }
            Err(e) => return Err(e),
        };
        if let Some(inner) = data.get_item("request_output")? {
            if !inner.is_none() && !inner.is_instance_of::<PyDict>() {
                output.call_method1("_copy_content_from", (inner,))?;
            }
        }
        return Ok(output.unbind());
    }

    let request = finished
        && data.contains("request_id")?
        && data.contains("prompt")?
        && data.contains("prompt_token_ids")?
        && data.contains("outputs")?;
    let completion = data.contains("index")?
        && data.contains("text")?
        && data.contains("token_ids")?
        && data.contains("finish_reason")?;
    if !request && !completion {
        return Ok(data.into_any().unbind());
    }
    let module = py.import("vllm.outputs")?;
    let multimodal = data.get_item(MM)?;
    let output = if request {
        if multimodal.is_some() {
            data.del_item(MM)?;
        }
        module.getattr("RequestOutput")?.call((), Some(&data))?
    } else {
        let class = module.getattr("CompletionOutput")?;
        let kwargs = init_fields(&class, &data)?;
        match data.get_item("logprobs")? {
            Some(raw) if !raw.is_none() => kwargs.set_item("logprobs", logprobs(&raw)?)?,
            _ => kwargs.set_item("logprobs", py.None())?,
        }
        class.call((), Some(&kwargs))?
    };
    if let Some(mm) = multimodal.filter(|m| !m.is_none()) {
        output.setattr(MM, mm)?;
    }
    Ok(output.unbind())
}
