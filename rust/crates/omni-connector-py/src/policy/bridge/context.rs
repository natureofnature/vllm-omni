// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The orchestrator owns duplex epochs, session IDs and turns. The
//! invocation borrows request fields and capabilities only for this call.

use crate::policy::{attr, ops::get, InputTransform};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyList;

#[derive(Clone, Copy)]
pub(in crate::policy) struct Call<'a, 'py> {
    pub sources: &'a Bound<'py, PyAny>,
    pub prompt: Option<&'a Bound<'py, PyAny>>,
    pub streaming: bool,
    pub snapshot: Option<usize>,
    pub multimodal: bool,
    pub target: Option<&'a Bound<'py, PyAny>>,
    pub sampling: Option<&'a Bound<'py, PyAny>>,
    pub context: Option<&'a Bound<'py, PyAny>>,
}

pub(in crate::policy) trait EngineProcessor:
    Clone + Send + Sync + 'static
{
    fn call<'py>(&self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>>;
}

impl<T: EngineProcessor> InputTransform for T {
    fn invocation(&self) -> Option<Box<dyn InputTransform>> {
        Some(Box::new(self.clone()))
    }

    fn invoke<'py>(&mut self, input: Call<'_, 'py>) -> PyResult<Bound<'py, PyList>> {
        self.call(input)
    }
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        snapshot: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        self.call(Call {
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

pub(super) fn request_id(output: &Bound<'_, PyAny>, index: usize) -> PyResult<String> {
    match output.getattr("request_id") {
        Ok(id) => Ok(id.str()?.to_str()?.to_owned()),
        Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(output.py()) => {
            Ok(index.to_string())
        }
        Err(err) => Err(err),
    }
}

const KEYS: [&str; 5] = ["fence", "session_id", "epoch", "turn_id", "model_turn_id"];

pub(super) struct Guard<'py> {
    context: Bound<'py, PyAny>,
    states: Bound<'py, PyAny>,
    duplex: Bound<'py, PyAny>,
    stamps: Vec<Bound<'py, PyAny>>,
    sources: Bound<'py, PyList>,
    pub rows: Vec<(Bound<'py, PyAny>, String)>,
}

impl<'py> Guard<'py> {
    pub fn capture(input: Call<'_, 'py>) -> PyResult<Self> {
        let py = input.sources.py();
        let context = input
            .context
            .cloned()
            .unwrap_or_else(|| py.None().into_bound(py));
        let states = attr(&context, "bridge_states")?;
        let duplex = get(&states, "duplex")?;
        let stamps = KEYS
            .iter()
            .map(|key| get(&duplex, key))
            .collect::<PyResult<_>>()?;
        let sources = input.sources.cast::<PyList>()?.clone();
        let rows = sources
            .iter()
            .enumerate()
            .map(|(i, out)| {
                let id = request_id(&out, i)?;
                Ok((out, id))
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            context,
            states,
            duplex,
            stamps,
            sources,
            rows,
        })
    }

    pub fn owner(&self, key: &str) -> PyResult<Bound<'py, PyAny>> {
        get(&self.duplex, key)
    }

    pub fn check(&self) -> PyResult<()> {
        let stale =
            || PyRuntimeError::new_err("stale rust_full handoff after a request or turn change");
        if self.sources.len() != self.rows.len() {
            return Err(stale());
        }
        for (i, (out, id)) in self.rows.iter().enumerate() {
            if !self.sources.get_item(i)?.is(out) || request_id(out, i)? != *id {
                return Err(stale());
            }
        }
        if !attr(&self.context, "bridge_states")?.is(&self.states)
            || !get(&self.states, "duplex")?.is(&self.duplex)
        {
            return Err(stale());
        }
        for (key, stamp) in KEYS.iter().zip(&self.stamps) {
            if !get(&self.duplex, key)?.is(stamp) {
                return Err(stale());
            }
        }
        Ok(())
    }
}
