// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ming's VAE owns decoder history. Send only new patches, with a one-ID
//! scheduler placeholder and the exact number of bytes in the latent tensor.

use super::*;
use pyo3::types::{PyInt, PyString, PyTuple};

const REASON: &str = "ming_stop_reason";
const REQUEST: &str = "ming_request_id";

struct Selection<'py> {
    patch: Option<Bound<'py, PyAny>>,
    reason: Option<Bound<'py, PyAny>>,
}

fn stop_reason<'py>(
    torch: Torch<'_, 'py>,
    mut value: Bound<'py, PyAny>,
    index: Option<usize>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = value.py();
    let select = |n: usize| index.unwrap_or(n - 1).min(n - 1);
    if torch.is_tensor(&value)? {
        let count = numel(&value)?;
        if count == 0 {
            return Ok(None);
        }
        value = value
            .call_method1("reshape", (-1,))?
            .get_item(select(count))?
            .call_method0("item")?;
    } else if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let count = value.len()?;
        if count == 0 {
            return Ok(None);
        }
        value = value.get_item(select(count))?;
    }
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Some(value));
    }
    let code = py.get_type::<PyInt>().call1((value,))?.extract::<i64>()?;
    let name = match code {
        0 => "continue",
        1 => "stop_head",
        2 => "max_decode_steps",
        _ => return Ok(None),
    };
    Ok(Some(PyString::new(py, name).into_any()))
}

fn select<'py>(
    torch: Torch<'_, 'py>,
    data: &Bound<'py, PyAny>,
    full: bool,
) -> PyResult<Selection<'py>> {
    let mask = get(data, "ming_has_patch")?;
    let patches = get(data, "ming_latent_patch")?;
    let has_patches = torch.is_tensor(&patches)? && numel(&patches)? > 0;
    if full && has_patches && !matches!(patches.getattr("ndim")?.extract::<usize>()?, 2 | 3) {
        return Err(PyValueError::new_err(
            "Invalid Ming latent patch tensor shape",
        ));
    }
    let active = if torch.is_tensor(&mask)? && numel(&mask)? > 0 {
        let indices = cpu(&mask)?
            .call_method1("reshape", (-1,))?
            .call_method1("gt", (0,))?
            .call_method0("nonzero")?
            .call_method1("reshape", (-1,))?;
        if numel(&indices)? == 0 {
            return Ok(Selection {
                patch: None,
                reason: None,
            });
        }
        Some(indices)
    } else {
        None
    };
    let last = match active.as_ref() {
        Some(ids) => Some(ids.get_item(-1)?.call_method0("item")?.extract::<usize>()?),
        None => None,
    };
    let reason = stop_reason(torch, get(data, REASON)?, last)?;
    let patch = if has_patches {
        let mut value = cpu(&patches)?;
        let ndim = value.getattr("ndim")?.extract::<usize>()?;
        if full {
            if ndim == 2 {
                value = value.call_method1("unsqueeze", (0,))?;
            }
            if let Some(indices) = active {
                value = value.call_method1("index_select", (0, indices))?;
            }
        } else {
            if let Some(index) = last {
                value = value.get_item(index)?;
            } else if ndim == 3 {
                value = value.get_item(-1)?;
            }
            if value.getattr("ndim")?.extract::<usize>()? != 2 {
                return Err(PyValueError::new_err("Invalid Ming latent patch shape"));
            }
        }
        Some(value.call_method0("float")?)
    } else {
        None
    };
    Ok(Selection { patch, reason })
}

struct Prompt;

pub(in crate::policy) fn ming_input() -> Box<dyn InputTransform> {
    Box::new(Prompt)
}

impl InputTransform for Prompt {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        _: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        if !sources.is_truthy()? {
            return Err(PyValueError::new_err("source_outputs cannot be empty"));
        }
        let py = sources.py();
        let module = py.import("torch")?;
        let torch = Torch(&module);
        let result = PyList::empty(py);
        for item in sources.try_iter()? {
            let source = item?;
            if source.hasattr("finished")? && !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let data = source
                .getattr("outputs")?
                .get_item(0)?
                .getattr("multimodal_output")?;
            let Selection { patch, reason } = select(torch, &data, true)?;
            let info = PyDict::new(py);
            info.set_item(REQUEST, attr(&source, "request_id")?)?;
            info.set_item("finished", torch.flag(true)?)?;
            if let Some(value) = patch {
                info.set_item("ming_latent_patches", value)?;
            }
            if let Some(reason) = reason {
                info.set_item(REASON, reason)?;
            }
            let prompt = placeholder(py, 1)?;
            prompt.set_item("additional_information", info)?;
            result.append(prompt)?;
        }
        Ok(result)
    }
}

#[derive(Default)]
struct Window {
    pending: Vec<Py<PyAny>>,
    emitted: bool,
    closed: bool,
}

struct Stream {
    torch: Py<PyModule>,
    first: usize,
    steady: usize,
    streams: HashMap<String, Window>,
}

pub(in crate::policy) fn ming_stream(
    _: &str,
    config: Config<'_, '_>,
) -> PyResult<Box<dyn StagePolicy>> {
    let py = config.model.py();
    let steady = setting(config.extra, "latent_chunk_size", 25)?;
    let first = setting(config.extra, "initial_latent_chunk_size", 4)?;
    let left = setting(config.extra, "latent_left_context", 0)?;
    if steady == 0 {
        return Err(PyValueError::new_err("invalid Ming latent_chunk_size"));
    }
    if left != 0 {
        return Err(PyValueError::new_err(
            "Ming VAE caches request state and rejects latent_left_context replay",
        ));
    }
    for (name, default) in [("latent_chunk_size", 25), ("latent_left_context", 0)] {
        if !config.extra.contains(name)? {
            let _ = log(
                py,
                "warning",
                &format!("Ming async chunk config missing {name}, using fallback value {default}"),
            );
        }
    }
    if first > steady {
        let _ = log(
            py,
            "warning",
            &format!("Ming initial_latent_chunk_size={first} exceeds latent_chunk_size={steady}, clamping"),
        );
    }
    let first = if first == 0 {
        steady
    } else {
        first.min(steady)
    };
    Ok(Box::new(Stream {
        torch: py.import("torch")?.unbind(),
        first,
        steady,
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Stream {
    fn allows_segments(&self) -> bool {
        false
    }
    fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let stream = step
            .request
            .getattr("external_req_id")?
            .extract::<String>()?;
        let last = finished(&step)?;
        let state = self.streams.entry(stream.clone()).or_default();
        if state.closed {
            return Ok(None);
        }
        let Selection { patch, reason } = select(torch, step.output, false)?;
        let width = if state.emitted {
            self.steady
        } else {
            self.first
        };
        let count = state.pending.len() + usize::from(patch.is_some());
        if !last && count < width {
            // A float32 CPU view may point into a runner batch reused next step.
            if let Some(value) = patch {
                state.pending.push(value.call_method0("clone")?.unbind());
            }
            return Ok(None);
        }
        let meta = meta(torch, last)?;
        meta.set_item("stream_finished", torch.flag(last)?)?;
        let codes = if count == 0 { Vec::new() } else { vec![0] };
        let packet = packet(audio(torch, codes)?, &meta)?;
        let kv = PyDict::new(py);
        kv.set_item("ming_chunk_id", step.chunk_index)?;
        kv.set_item(REQUEST, stream)?;
        kv.set_item("ming_emit_patch_count", count)?;
        kv.set_item("ming_final_flush", last)?;
        if count == 0 {
            kv.set_item("ming_latent_shape", py.None())?;
            kv.set_item("ming_estimated_bytes", 0)?;
        } else {
            let rows = PyList::new(py, &state.pending)?;
            if let Some(value) = patch {
                rows.append(value)?;
            }
            let latent = torch.0.call_method1("stack", (rows,))?;
            let shape = latent.getattr("shape")?.extract::<Vec<usize>>()?;
            kv.set_item("ming_latent_shape", PyTuple::new(py, shape)?)?;
            kv.set_item(
                "ming_estimated_bytes",
                numel(&latent)? * latent.call_method0("element_size")?.extract::<usize>()?,
            )?;
            packet.set_item("latent", latent)?;
        }
        if let Some(reason) = reason {
            kv.set_item(REASON, reason)?;
        }
        packet.set_item("kv_metadata", kv)?;
        state.pending.clear();
        state.emitted = true;
        state.closed = last;
        Ok(Some(packet))
    }
}
