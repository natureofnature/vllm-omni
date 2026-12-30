// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Reference audio and opaque per-turn tensors share the native wire
//! codec. A prewarm may prepare a voice, never a receive or codec step.

use super::*;
use crate::codec;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) fn float<'py>(
    torch: Torch<'_, 'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kw = PyDict::new(value.py());
    kw.set_item("dtype", torch.0.getattr("float32")?)?;
    torch.0.call_method("as_tensor", (value,), Some(&kw))
}

#[pyfunction]
pub(in crate::policy::minicpm) fn pack_minicpm_handoff<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let py = value.py();
    let torch = py.import("torch")?;
    let mut tensor = cpu(value)?
        .call_method0("float")?
        .call_method0("contiguous")?;
    if numel(&tensor)? == 0 {
        // An empty transposed tensor can have nonunit final stride.
        let kw = PyDict::new(py);
        kw.set_item("dtype", torch.getattr("float32")?)?;
        kw.set_item("device", "cpu")?;
        tensor = torch.call_method("empty", (tensor.getattr("shape")?,), Some(&kw))?;
    }
    codec::encode_payload(py, &tensor)
}

pub(super) fn unpack<'py>(
    torch: Torch<'_, 'py>,
    value: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let Ok(bytes) = value.cast::<PyBytes>() else {
        return Ok(value);
    };
    let tensor = codec::decode(value.py(), bytes.as_bytes())?.into_bound(value.py());
    if !torch.is_tensor(&tensor)?
        || !tensor.getattr("dtype")?.is(torch.0.getattr("float32")?)
        || !tensor.getattr("device")?.getattr("type")?.eq("cpu")?
    {
        return Err(PyValueError::new_err(
            "MiniCPM-o packed handoff must contain a CPU float32 tensor",
        ));
    }
    Ok(tensor)
}

#[pyfunction]
pub(super) fn unpack_minicpm_handoff<'py>(value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if !value.is_instance_of::<PyBytes>() {
        return Ok(value);
    }
    unpack(Torch(&value.py().import("torch")?), value)
}

type Reference<'py> = Option<(Bound<'py, PyAny>, i64)>;

fn first<'py>(torch: Torch<'_, 'py>, mut audio: Bound<'py, PyAny>) -> PyResult<Reference<'py>> {
    if let Ok(list) = audio.cast::<PyList>() {
        if list.is_empty() {
            return Ok(None);
        }
        audio = list.get_item(0)?;
    }
    let (samples, rate) = if audio.is_instance_of::<PyTuple>() && audio.len()? >= 2 {
        (audio.get_item(0)?, audio.get_item(1)?)
    } else if let Ok(dict) = audio.cast::<PyDict>() {
        let mut rate = get(&audio, "sample_rate")?;
        for name in ["sampling_rate", "sr"] {
            if !rate.is_truthy()? {
                rate = get(&audio, name)?
            }
        }
        let mut samples = audio.py().None().into_bound(audio.py());
        for name in ["audio", "wav", "samples", "array", "waveform"] {
            if let Some(item) = dict.get_item(name)? {
                samples = item;
                break;
            }
        }
        (samples, rate)
    } else {
        return Ok(None);
    };
    if samples.is_none() || rate.is_none() {
        return Ok(None);
    }
    let mut wave = float(torch, &samples)?;
    let shape = wave.getattr("shape")?;
    if shape.len()? > 1 {
        let channels = shape.get_item(0)?.extract::<usize>()?;
        let channels_first = channels <= 2 && shape.get_item(-1)?.extract::<usize>()? > channels;
        wave = wave.call_method1("mean", (if channels_first { 0 } else { -1 },))?;
    }
    let wave = wave.call_method1("reshape", (-1,))?.call_method0("cpu")?;
    let rate = audio
        .py()
        .import("builtins")?
        .call_method1("int", (rate,))?
        .extract()?;
    Ok(Some((wave, rate)))
}

pub(super) fn prompt_reference<'py>(
    torch: Torch<'_, 'py>,
    prompt: &Bound<'py, PyAny>,
) -> PyResult<Reference<'py>> {
    let map = delta::mapping(prompt)?;
    let field = |name| {
        if map {
            get(prompt, name)
        } else {
            attr(prompt, name)
        }
    };
    let mm = field("multi_modal_data")?;
    let serving = field("_minicpmo45_reference_audio")?;
    if mm.is_instance_of::<PyDict>() {
        if let Some(reference) = first(torch, get(&mm, "audio")?)? {
            return Ok(Some(reference));
        }
    }
    first(torch, serving)
}

fn prepare<'py>(prompt: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
    let py = prompt.py();
    let Some((wave, rate)) = prompt_reference(Torch(&py.import("torch")?), prompt)? else {
        return Ok(None);
    };
    let len = numel(&wave)?;
    if rate <= 0 || len == 0 || len > (rate as usize).saturating_mul(60) {
        return Ok(None);
    }
    let payload = PyDict::new(py);
    payload.set_item("ref_audio", wave.call_method0("contiguous")?)?;
    payload.set_item("ref_audio_sr", rate)?;
    Ok(Some(payload))
}

static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static EMITTED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

#[pyfunction]
pub(super) fn prewarm_counts() -> HashMap<&'static str, u64> {
    HashMap::from([
        ("attempts", ATTEMPTS.load(Relaxed)),
        ("emitted", EMITTED.load(Relaxed)),
        ("skipped", SKIPPED.load(Relaxed)),
        ("errors", ERRORS.load(Relaxed)),
    ])
}

#[pyclass(frozen, module = "_omni_shm")]
pub(super) struct PrewarmPolicy;

#[pymethods]
impl PrewarmPolicy {
    #[new]
    fn new(processor: &str) -> PyResult<Self> {
        if processor != PREWARM {
            return Err(PyValueError::new_err(format!(
                "Unsupported rust_full prewarm payload processor {processor:?}"
            )));
        }
        Ok(Self)
    }

    #[getter]
    fn processor(&self) -> &'static str {
        PREWARM
    }

    #[getter]
    fn __name__(&self) -> &'static str {
        "code2wav_prewarm_payload"
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, pyo3::types::PyType>, (&'static str,)) {
        (py.get_type::<Self>(), (PREWARM,))
    }

    fn __call__<'py>(&self, prompt: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        ATTEMPTS.fetch_add(1, Relaxed);
        match prepare(prompt) {
            Ok(Some(payload)) => {
                EMITTED.fetch_add(1, Relaxed);
                Ok(Some(payload))
            }
            Ok(None) => {
                SKIPPED.fetch_add(1, Relaxed);
                Ok(None)
            }
            Err(err) if err.is_instance_of::<PyException>(prompt.py()) => {
                if ERRORS.fetch_add(1, Relaxed) == 0 {
                    let py = prompt.py();
                    // The reference is optional and may carry private audio.
                    // Log the error class only. Logging must never prevent
                    // dispatch of the ordinary placeholder.
                    let _ = py
                        .import("logging")
                        .and_then(|module| {
                            module.call_method1("getLogger", ("vllm_omni.rust_full.prewarm",))
                        })
                        .and_then(|logger| {
                            logger.call_method1(
                                "debug",
                                (
                                    "MiniCPM-o Code2Wav prewarm skipped (%s)",
                                    err.get_type(py).name()?,
                                ),
                            )
                        });
                }
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    fn attach<'py>(
        &self,
        prompt: &Bound<'py, PyAny>,
        base: &Bound<'py, PyDict>,
        namespace: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(payload) = self.__call__(prompt)? else {
            return Ok(None);
        };
        let prior = get(base, "additional_information")?;
        let next = match prior.cast::<PyDict>() {
            Ok(dict) => dict.copy()?,
            Err(_) => PyDict::new(base.py()),
        };
        for (key, value) in payload.iter() {
            next.set_item(format!("{namespace}.{key}"), value)?;
        }
        base.set_item("additional_information", next)?;
        Ok(Some(payload))
    }
}
