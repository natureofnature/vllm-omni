// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Native codec policies for temporal and autoregressive audio models.
//! Input selection, window advancement and output layout are independent:
//! e.g. Audio8 and Fish Speech share validity gates but use different overlap.

mod frames;
mod full;
mod schedule;
mod stream;
mod window;

use super::{attr, ops::*, Config, InputTransform, Payload, StagePolicy, Step};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use window::Window;

pub(super) use full::{covo_full, covo_input, liquid_full, liquid_input};
pub(super) use stream::{audio8, breeze, fish_omni, fish_speech, liquid, voxtral};

fn meta<'py>(torch: Torch<'_, 'py>, finished: bool) -> PyResult<Bound<'py, PyDict>> {
    let meta = PyDict::new(torch.0.py());
    meta.set_item("finished", torch.flag(finished)?)?;
    Ok(meta)
}

fn empty_matrix<'py>(torch: Torch<'_, 'py>, width: usize) -> PyResult<Bound<'py, PyAny>> {
    long_tensor(torch, "empty", 0)?.call_method1("reshape", (width, 0))
}
