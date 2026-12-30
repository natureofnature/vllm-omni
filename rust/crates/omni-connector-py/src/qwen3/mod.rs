// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Qwen3-Omni model-side handoffs, independent of the connector and delivery
//! lifecycle. A policy belongs to a single producer. Its caller serializes
//! access, assigns transport indices and retires each stream on cleanup.
//!
//! Tensor storage remains owned by PyTorch. Rust chooses the rows, operations,
//! and packet boundaries, and keeps only the references needed by later steps.

use crate::policy::{attr, ops::*};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PySlice, PyTuple};
use std::collections::HashMap;

macro_rules! fields {
    ($py:expr, $($name:literal => $value:expr),+ $(,)?) => {{
        let dict = PyDict::new($py);
        $(dict.set_item($name, $value)?;)+
        dict
    }};
}

mod codec;
pub(crate) mod prompt;
mod thinker;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(prompt::prewarm_prompt_length, module)?)?;
    module.add_function(wrap_pyfunction!(prompt::prewarm_prompt_counts, module)?)?;
    module.add_class::<Qwen3Policy>()
}

type Payload<'py> = Option<Bound<'py, PyDict>>;

enum Processor {
    Thinker(thinker::Thinker),
    ThinkerFull(thinker::Config),
    Talker(codec::Codec),
    TalkerFull,
    TokenOnly(prompt::TokenOnly),
}

#[pyclass(module = "_omni_shm")]
pub(crate) struct Qwen3Policy {
    processor: Processor,
    torch: Py<PyModule>,
}

impl Qwen3Policy {
    pub(crate) fn replace_keys(&self) -> &'static [&'static str] {
        &["embed.tts_bos", "embed.tts_eos", "embed.tts_pad"]
    }

    /// A preemption may replay only the unpublished streaming prefill.
    /// Previously emitted rows and the sampled/tool-cut decision survive.
    pub(crate) fn discard_prefill(&mut self, stream: &str) {
        if let Processor::Thinker(builder) = &mut self.processor {
            builder.discard_prefill(stream);
        }
    }
}

#[pymethods]
impl Qwen3Policy {
    /// The model config is read once. A projection key is safe only when
    /// neither LoRA nor a weight-transfer configuration is active.
    #[new]
    #[pyo3(signature = (processor, model_config, extra, uses_dflash=false, static_weights=false))]
    pub(crate) fn new(
        processor: &str,
        model_config: &Bound<'_, PyAny>,
        extra: &Bound<'_, PyDict>,
        uses_dflash: bool,
        static_weights: bool,
    ) -> PyResult<Self> {
        let processor = match processor {
            "thinker2talker_async_chunk" => {
                let projection_cache =
                    static_weights && is_true(&get(extra, "talker_text_projection_cache")?);
                Processor::Thinker(thinker::Thinker::new(
                    thinker::Config::read(model_config)?,
                    uses_dflash,
                    projection_cache,
                ))
            }
            "thinker2talker_full_payload" => {
                Processor::ThinkerFull(thinker::Config::read(model_config)?)
            }
            "talker2code2wav_async_chunk" => Processor::Talker(codec::Codec::new(extra)?),
            "talker2code2wav_full_payload" => Processor::TalkerFull,
            "thinker2talker_token_only" => Processor::TokenOnly(prompt::TokenOnly::default()),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown Qwen3-Omni processor {processor}"
                )))
            }
        };
        Ok(Self {
            processor,
            torch: extra.py().import("torch")?.unbind(),
        })
    }

    /// The caller passes unflattened async output or a materialized flat
    /// full payload. A None result leaves marker publication to transport.
    /// Only scheduler commits provide new_token_ids. Other snapshots can
    /// carry sampled_token_ids independently to trim verifier replays.
    #[pyo3(signature = (output, request, is_finished, chunk_index, new_token_ids=None))]
    pub(crate) fn build<'py>(
        &mut self,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        is_finished: bool,
        chunk_index: usize,
        new_token_ids: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Payload<'py>> {
        let torch = Torch(self.torch.bind(output.py()));
        match &mut self.processor {
            Processor::Thinker(builder) => builder.build(
                torch,
                output,
                request,
                is_finished,
                chunk_index,
                new_token_ids,
            ),
            Processor::ThinkerFull(config) => config.full(torch, output, request),
            Processor::Talker(builder) => {
                builder.build(torch, output, request, is_finished, chunk_index)
            }
            Processor::TalkerFull => codec::full(torch, output, request),
            Processor::TokenOnly(_) => Err(PyValueError::new_err(
                "use token_only for orchestrator prompts",
            )),
        }
    }

    /// Only call this for eligible non-terminal, non-resumable MRv2 frames
    /// while the output path has exclusive ownership of the stream.
    pub(crate) fn defer(&mut self, stream: &str, payload: &Bound<'_, PyDict>) -> PyResult<bool> {
        match &mut self.processor {
            Processor::Talker(builder) => builder.defer(stream, payload),
            _ => Ok(false),
        }
    }

    /// A segment restarts codec history without rewinding the transport
    /// index. Thinker prefill/cut transitions follow the incoming rows.
    pub(crate) fn reset_segment(&mut self, stream: &str) {
        if let Processor::Talker(builder) = &mut self.processor {
            builder.clear(stream);
        }
    }

    pub(crate) fn clear(&mut self, stream: &str) {
        match &mut self.processor {
            Processor::Thinker(builder) => builder.clear(stream),
            Processor::Talker(builder) => builder.clear(stream),
            Processor::TokenOnly(builder) => builder.clear(stream),
            _ => {}
        }
    }

    #[pyo3(signature = (source_outputs, prompt=None, streaming=false, new_prompt_len_snapshot=None))]
    pub(crate) fn token_only<'py>(
        &mut self,
        source_outputs: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        new_prompt_len_snapshot: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let Processor::TokenOnly(builder) = &mut self.processor else {
            return Err(PyValueError::new_err(
                "token_only requires thinker2talker_token_only",
            ));
        };
        builder.build(
            source_outputs,
            prompt,
            streaming,
            new_prompt_len_snapshot.unwrap_or_default(),
        )
    }
}

fn is_true(value: &Bound<'_, PyAny>) -> bool {
    value.cast::<PyBool>().is_ok_and(|v| v.is_true())
}

fn token_ids(value: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return value.extract();
    }
    // vLLM ConstantList, used by scheduler snapshots.
    let inner = attr(value, "_x")?;
    if inner.is_none() {
        value.extract()
    } else {
        inner.extract()
    }
}
