// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MiniCPM-o 4.5 and 5.5. A codec stream belongs to one admitted request.
//! Speech and turn fences are independent from the transport cursor.

mod audio;
mod delta;
pub(super) mod language;
mod metadata;
mod packet;
mod stream;
mod window;

use super::{attr, ops::*, Config, InputTransform, Payload, StagePolicy, Step};
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use std::collections::{HashMap, HashSet};

pub(super) const STREAM: &str =
    "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_async_chunk";
pub(super) const FULL: &str =
    "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_full_payload";
pub(super) const UNIT: &str =
    "vllm_omni.model_executor.stage_input_processors.minicpmo_5_5.tts2code2wav";
pub(super) const PREWARM: &str =
    "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.code2wav_prewarm_payload";

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(audio::pack_minicpm_handoff, module)?)?;
    module.add_function(wrap_pyfunction!(audio::unpack_minicpm_handoff, module)?)?;
    module.add_class::<audio::PrewarmPolicy>()?;
    module.add_class::<window::PromptPlanner>()?;
    module.add_function(wrap_pyfunction!(audio::prewarm_counts, module)?)?;
    Ok(())
}

struct Mode {
    chunk: usize,
    first: usize,
    left: usize,
    aligned: bool,
    full: bool,
}

struct Codec {
    torch: Py<PyModule>,
    mode: Mode,
    streams: HashMap<String, stream::Stream>,
}

pub(super) fn construct(path: &str, config: Config<'_, '_>) -> PyResult<Box<dyn StagePolicy>> {
    let options = config.extra;
    let invalid = || PyValueError::new_err("Invalid MiniCPM-o codec chunk config");
    let chunk = setting(options, "codec_chunk_frames", 25).map_err(|_| invalid())?;
    let left = setting(options, "codec_left_context_frames", 3).map_err(|_| invalid())?;
    let aligned = path == UNIT;
    let first = if aligned {
        setting(options, "codec_first_chunk_frames", chunk).map_err(|_| invalid())?
    } else {
        chunk
    };
    if chunk == 0 || first == 0 || left > crate::codec::MAX_FRAME_BYTES / std::mem::size_of::<i64>()
    {
        return Err(invalid());
    }
    Ok(Box::new(Codec {
        torch: options.py().import("torch")?.unbind(),
        mode: Mode {
            chunk,
            first,
            left,
            aligned,
            full: path == FULL,
        },
        streams: HashMap::new(),
    }))
}

impl StagePolicy for Codec {
    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>> {
        let torch = Torch(self.torch.bind(step.output.py()));
        let external = attr(step.request, "external_req_id")?;
        let internal = attr(step.request, "request_id")?;
        let id = if external.is_none() {
            internal.clone()
        } else {
            external
        };
        let wire = id.str()?.to_str()?.to_owned();
        if self.mode.full {
            return packet::full(torch, &step, &wire, self.mode.left).map(Some);
        }
        let owner = if internal.is_none() {
            wire.clone()
        } else {
            internal.str()?.to_str()?.to_owned()
        };
        // Stage replay may rotate logical owners on the same external
        // identifier. Live admissions already have unique wire IDs.
        let mut next = self
            .streams
            .get(&wire)
            .cloned()
            .unwrap_or_else(|| stream::Stream::new(&owner));
        let result = next.build(torch, &self.mode, &step, &wire, &owner)?;
        self.streams.insert(wire, next);
        Ok(result)
    }

    fn clear(&mut self, stream: &str) {
        self.streams.remove(stream);
    }
}

struct Placeholder;
pub(super) fn input() -> Box<dyn InputTransform> {
    Box::new(Placeholder)
}

impl InputTransform for Placeholder {
    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        _: Option<&Bound<'py, PyAny>>,
        _: bool,
        _: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let py = sources.py();
        let tensor = py.import("torch")?;
        let result = PyList::empty(py);
        for source in sources.try_iter()? {
            let source = source?;
            if !source.getattr("finished")?.is_truthy()? {
                continue;
            }
            let output = source.getattr("outputs")?.get_item(0)?;
            let audio = delta::audio(&attr(&output, "multimodal_output")?)?;
            let mut values = Vec::new();
            delta::scalars(Torch(&tensor), &audio, &mut values)?;
            if !values.is_empty() {
                // Sync Code2Wav reserves three silence positions regardless
                // of the sender's configured overlap.
                result.append(super::audio::placeholder(py, values.len() + 3)?)?;
            }
        }
        Ok(result)
    }
}
