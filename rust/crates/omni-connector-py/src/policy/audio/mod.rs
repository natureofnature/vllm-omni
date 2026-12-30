// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native codec policies for temporal and autoregressive audio models.
//! Input selection, window advancement and output layout are independent:
//! e.g. Audio8 and Fish Speech share validity gates but use different overlap.

mod audex;
mod conditioning;
mod frames;
mod full;
mod higgs;
mod mimo;
mod miso;
mod moss;
pub(in crate::policy) mod music3;
mod persona;
pub(in crate::policy) mod samples;
mod schedule;
mod stream;
mod window;

use super::{attr, ops::*, Config, InputTransform, Payload, StagePolicy, Step};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use window::Window;

pub(super) use audex::{audex_full, audex_input, audex_stream, xcodec};
pub(super) use conditioning::{confucius, confucius_input, index, index_input};
pub(super) use full::{covo_full, covo_input, liquid_full, liquid_input};
pub(super) use higgs::{higgs_full, higgs_input, higgs_v2, higgs_v2_input, higgs_v3};
pub(super) use mimo::{mimo_full, mimo_input, mimo_stream};
pub(super) use miso::{miso_full, miso_input, miso_stream};
pub(super) use moss::{moss_delay, moss_input, moss_raw};
pub(super) use music3::{music3_input, music3_stream};
pub(super) use persona::{persona_full, persona_input, persona_stream};
pub(super) use stream::{audio8, breeze, fish_omni, fish_speech, liquid, voxtral};

fn meta<'py>(torch: Torch<'_, 'py>, finished: bool) -> PyResult<Bound<'py, PyDict>> {
    let meta = PyDict::new(torch.0.py());
    meta.set_item("finished", torch.flag(finished)?)?;
    Ok(meta)
}

fn empty_matrix<'py>(torch: Torch<'_, 'py>, width: usize) -> PyResult<Bound<'py, PyAny>> {
    long_tensor(torch, "empty", 0)?.call_method1("reshape", (width, 0))
}

fn tokens(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    if value.hasattr("reshape")? {
        return value
            .call_method1("reshape", (-1,))?
            .call_method0("tolist")?
            .extract();
    }
    value.try_iter()?.map(|v| v?.extract()).collect()
}

fn token_prefix<'a>(step: &Step<'a, '_>) -> PyResult<std::borrow::Cow<'a, [i64]>> {
    use std::borrow::Cow;
    match step.history {
        Some(prefix) => Ok(Cow::Borrowed(prefix)),
        None => Ok(Cow::Owned(tokens(&attr(
            step.request,
            "output_token_ids",
        )?)?)),
    }
}

pub(super) fn placeholder(py: Python<'_>, length: usize) -> PyResult<Bound<'_, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "prompt_token_ids",
        PyList::new(py, [0])?.call_method1("__mul__", (length,))?,
    )?;
    for key in [
        "additional_information",
        "multi_modal_data",
        "mm_processor_kwargs",
    ] {
        item.set_item(key, py.None())?;
    }
    Ok(item)
}

fn log(py: Python<'_>, level: &str, message: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.rust_full.audio",))?
        .call_method1(level, (message,))?;
    Ok(())
}
