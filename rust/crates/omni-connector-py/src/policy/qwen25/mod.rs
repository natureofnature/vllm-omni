// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Qwen2.5-Omni full payloads. The scheduler and worker share one codec
//! filter and preserve separate voice formats on the two sides of IPC.

mod prompt;
mod thinker;

use super::{
    attr,
    ops::{cpu, get, group, slice, Torch},
    Config, InputTransform, Payload, StagePolicy, Step,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList};
use std::borrow::Cow;

pub(super) const THINKER: &str =
    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.thinker2talker_full_payload";
pub(super) const TALKER: &str =
    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.talker2code2wav_full_payload";
const PAD: i64 = 8292;
const START: i64 = 8293;
const END: i64 = 8294;

#[derive(Clone, Copy)]
enum Source {
    Thinker,
    Talker,
}

pub(super) fn thinker_input() -> Box<dyn InputTransform> {
    Box::new(Source::Thinker)
}
pub(super) fn talker_input() -> Box<dyn InputTransform> {
    Box::new(Source::Talker)
}

pub(super) fn construct(path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let source = match path {
        THINKER => Source::Thinker,
        TALKER => Source::Talker,
        _ => {
            return Err(PyValueError::new_err(
                "invalid Qwen2.5-Omni worker processor",
            ))
        }
    };
    Ok(Box::new(Worker {
        source,
        torch: config.model.py().import("torch")?.unbind(),
    }))
}

fn ids(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    let wrapped = attr(value, "_x")?;
    let list = if wrapped.is_none() { value } else { &wrapped };
    list.try_iter()?.map(|v| v?.extract()).collect()
}

fn codec(tokens: &[i64]) -> Vec<i64> {
    // A sampled PAD/START/END is not speech. Preserve trailing speculative
    // placeholders only when a prior real codec id exists to fill them.
    let mut out: Vec<_> = tokens
        .iter()
        .copied()
        .filter(|id| (0..PAD).contains(id))
        .collect();
    if let Some(&last) = out.last() {
        let trailing = tokens.iter().rev().take_while(|&&id| id == -1).count();
        out.resize(out.len() + trailing, last);
    }
    out
}

fn log(py: Python<'_>, level: &str, message: &str) -> PyResult<()> {
    py.import("logging")?
        .call_method1("getLogger", ("vllm_omni.rust_full.qwen2_5_omni",))?
        .call_method1(level, (message,))?;
    Ok(())
}

fn speaker(packet: &Bound<'_, PyDict>, req: &Bound<'_, PyAny>) -> PyResult<()> {
    let info = attr(req, "additional_information")?;
    let entries = attr(&info, "entries")?;
    if let Ok(fields) = entries.cast::<PyDict>() {
        if let Some(entry) = fields.get_item("speaker")? {
            if let Ok(values) = attr(&entry, "list_data")?.cast::<PyList>() {
                if !values.is_empty() {
                    let name = values
                        .get_item(0)?
                        .str()?
                        .call_method0("lower")?
                        .call_method0("strip")?;
                    packet.set_item("speaker", name)?;
                }
            }
        }
    }
    Ok(())
}

struct Worker {
    source: Source,
    torch: Py<PyModule>,
}
impl StagePolicy for Worker {
    fn allows_segments(&self) -> bool {
        false
    }
    fn build<'py>(&mut self, mut step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let py = step.request.py();
        let torch = Torch(self.torch.bind(py));
        let packet = match self.source {
            Source::Thinker => {
                let Some(packet) = thinker::build(torch, &mut step)? else {
                    // A full Thinker handoff creates a Talker placeholder.
                    // A marker alone cannot satisfy its prefill contract.
                    if step.history.is_some() && step.finished {
                        return Err(PyValueError::new_err(
                            "Qwen2.5-Omni speech handoff needs a complete Thinker prefill",
                        ));
                    }
                    return Ok(None);
                };
                packet
            }
            Source::Talker => {
                let codes = codec(&generated(&step)?);
                if codes.is_empty() {
                    log(
                        py,
                        "warning",
                        "Qwen2.5-Omni has no codec IDs after removing control tokens",
                    )?;
                    return Ok(None);
                }
                let packet = PyDict::new(py);
                group(&packet, "codes")?.set_item("audio", codes)?;
                group(&packet, "meta")?.set_item("finished", torch.flag(true)?)?;
                packet
            }
        };
        speaker(&packet, step.request)?;
        Ok(Some(packet))
    }
}

fn generated<'a>(step: &Step<'a, '_>) -> PyResult<Cow<'a, [i64]>> {
    match step.history {
        Some(values) => Ok(Cow::Borrowed(values)),
        None => Ok(Cow::Owned(ids(&attr(step.request, "output_token_ids")?)?)),
    }
}
