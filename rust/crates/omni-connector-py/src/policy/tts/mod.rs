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
