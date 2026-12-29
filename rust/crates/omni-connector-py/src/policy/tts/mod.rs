// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Qwen3-TTS exposes a codebook-major CPU wire format. The streaming decoder
//! retains its own convolution/attention history, so only the first packet
//! carries reference codes and every later packet contains new frames only.

mod control;
mod full;
mod metadata;
mod stream;

use super::{attr, ops::*, Config, Counts, InputTransform, Payload, StagePolicy, Step};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

const QUANTIZERS: usize = 16;

fn warning(py: Python<'_>, message: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.rust_full.qwen3_tts",))?
        .call_method1("warning", (message,))?;
    Ok(())
}

pub(super) fn stream(_path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(stream::Streaming::new(config)?))
}

pub(super) fn full(_path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    Ok(Box::new(full::Utterance(
        config.extra.py().import("torch")?.unbind(),
    )))
}

pub(super) fn input() -> Box<dyn InputTransform> {
    Box::new(full::Placeholder)
}

fn field<'py>(data: &Bound<'py, PyAny>, section: &str, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let flat = get(data, &format!("{section}.{key}"))?;
    if !flat.is_none() {
        return Ok(flat);
    }
    get(&get(data, section)?, key)
}

fn packet<'py>(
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

fn long_tensor<'py>(torch: Torch<'_, 'py>, op: &str, length: usize) -> PyResult<Bound<'py, PyAny>> {
    let options = PyDict::new(torch.0.py());
    options.set_item("device", "cpu")?;
    options.set_item("dtype", torch.0.getattr("long")?)?;
    torch.0.call_method(op, (length,), Some(&options))
}

/// Reference codes can be flattened or a time-major [frames, quantizers]
/// tensor. A malformed flat reference must not change the decoder trim.
fn reference<'py>(
    torch: Torch<'_, 'py>,
    codes: &Bound<'py, PyAny>,
    width: usize,
    counts: Option<&mut Counts>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !torch.is_tensor(codes)? || numel(codes)? == 0 {
        return Ok(None);
    }
    let cpu = cpu(codes)?
        .call_method0("long")?
        .call_method0("contiguous")?;
    Ok(match cpu.getattr("ndim")?.extract::<usize>()? {
        1 if width > 0 && numel(&cpu)? % width == 0 => {
            Some(cpu.call_method1("reshape", (-1, width))?)
        }
        2 => Some(cpu),
        _ => {
            if let Some(counts) = counts {
                counts.skipped_references += 1;
                warning(codes.py(), &format!("Ignoring malformed ref_code with {} elements and shape {} for {width} quantizers", numel(codes)?, codes.getattr("shape")?))?;
            }
            None
        }
    })
}
