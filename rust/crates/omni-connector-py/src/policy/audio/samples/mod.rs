// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Decode sampled-token and latent-patch routes. Live token IDs come from the producer,
//! while a direct policy replay reads the equivalent request attributes.
//! Each decoder keeps only the history required by its wire format.

use super::*;
use pyo3::exceptions::PyRuntimeError;
use std::collections::VecDeque;

mod ace;
mod chatter;
mod cosy;
mod glm;
mod ming;
mod step_audio;

pub(in crate::policy) use ace::{ace_input, ace_stream};
pub(in crate::policy) use chatter::{chatter_input, chatter_stream};
pub(in crate::policy) use cosy::{cosy_full, cosy_input, cosy_stream};
pub(in crate::policy) use glm::{glm_input, glm_stream};
pub(in crate::policy) use ming::{ming_input, ming_stream};
pub(in crate::policy) use step_audio::{step_input, step_stream};

fn finished(step: &Step<'_, '_>) -> PyResult<bool> {
    if step.finished || step.history.is_some() {
        return Ok(step.finished);
    }
    let method = attr(step.request, "is_finished")?;
    Ok(!method.is_none() && method.call0()?.is_truthy()?)
}

fn audio<'py>(torch: Torch<'_, 'py>, codes: Vec<i64>) -> PyResult<Bound<'py, PyAny>> {
    if codes.is_empty() {
        long_tensor(torch, "empty", 0)
    } else {
        torch.0.call_method1("tensor", (codes,))
    }
}

#[derive(Default)]
struct Prefix {
    seen: usize,
    pending: VecDeque<i64>,
}

impl Prefix {
    fn append(&mut self, prefix: &[i64], filter: impl FnMut(&i64) -> Option<i64>) -> PyResult<()> {
        let delta = prefix.get(self.seen..).ok_or_else(|| {
            PyRuntimeError::new_err("sampled prefix shrank before request cleanup")
        })?;
        self.pending.extend(delta.iter().filter_map(filter));
        self.seen = prefix.len();
        Ok(())
    }
}
