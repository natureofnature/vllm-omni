// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Engine handoffs for request-level diffusion stages. These transforms
//! accept completed model data only and never construct a worker endpoint.

mod auk;
pub(in crate::policy) mod glm;
mod glyph;
mod hunyuan;
mod mammoth;
mod ming;

use super::*;
use crate::policy::bridge::context::Call;
use crate::policy::ops::{cpu, get};

pub(in crate::policy) enum Adapter {
    Alpamayo,
    Auk,
    Glm,
    Hunyuan,
    Mammoth,
    MingImage,
    MingFlash,
}

impl Adapter {
    fn build<'py>(&self, input: Call<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = input.sources.py();
        match self {
            Self::Alpamayo => {
                // The expert consumes the KV prefix. No camera images or
                // other original prompt fields are needed on this edge.
                let out = PyDict::new(py);
                out.set_item("prompt", "")?;
                Ok(Some(out))
            }
            Self::Auk => auk::build(input),
            Self::Glm => glm::build(input),
            Self::Hunyuan => hunyuan::build(input),
            Self::Mammoth => mammoth::build(input),
            Self::MingImage => ming::image(input),
            Self::MingFlash => ming::flash(input),
        }
    }
}

impl InputTransform for Adapter {
    fn wants_sampling_params(&self) -> bool {
        matches!(self, Self::Glm | Self::MingImage | Self::MingFlash)
    }

    fn single_result(&self) -> bool {
        !matches!(self, Self::MingImage | Self::MingFlash)
    }

    fn invoke<'py>(&mut self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(input.sources.py(), self.build(input)?)
    }

    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        snapshot: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        self.invoke(Call {
            sources,
            prompt,
            streaming,
            snapshot,
            multimodal: false,
            target: None,
            sampling: None,
            context: None,
        })
    }
}

fn as_prompt<'py>(
    py: Python<'py>,
    prompt: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let Some(prompt) = at(prompt, 0)? else {
        return Ok(PyDict::new(py));
    };
    if let Ok(dict) = prompt.cast::<PyDict>() {
        return Ok(dict.clone());
    }
    if prompt.hasattr("_asdict")? {
        return Ok(prompt.call_method0("_asdict")?.cast_into::<PyDict>()?);
    }
    if prompt.hasattr("__dict__")? {
        return Ok(prompt.getattr("__dict__")?.cast_into::<PyDict>()?);
    }
    Ok(PyDict::new(py))
}

fn mapping(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_instance_of::<PyDict>() {
        return Ok(true);
    }
    value.is_instance(&value.py().import("collections.abc")?.getattr("Mapping")?)
}

fn dimension(value: &Bound<'_, PyAny>, default: i64) -> PyResult<i64> {
    let py = value.py();
    match py.import("builtins")?.call_method1("int", (value,)) {
        Ok(number) if number.gt(0)? => number.extract(),
        Ok(_) => Ok(default),
        Err(e) if e.is_instance_of::<PyTypeError>(py) || e.is_instance_of::<PyValueError>(py) => {
            Ok(default)
        }
        Err(e) => Err(e),
    }
}

const FORWARDED_OPTIONS: [&str; 4] = [
    "seed",
    "num_inference_steps",
    "guidance_scale",
    "negative_prompt",
];

fn forward_options(prompt: &Bound<'_, PyDict>, out: &Bound<'_, PyDict>) -> PyResult<()> {
    for key in FORWARDED_OPTIONS {
        if let Some(value) = prompt.get_item(key)? {
            out.set_item(key, value)?;
        }
    }
    Ok(())
}

fn caption<'py>(prompt: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    Ok(prompt
        .get_item("prompt")?
        .unwrap_or_else(|| PyString::new(prompt.py(), "").into_any()))
}

fn warning(py: Python<'_>, message: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.rust_full.request",))?
        .call_method1("warning", (message,))?;
    Ok(())
}
