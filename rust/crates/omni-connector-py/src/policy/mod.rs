// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Model-specific transformations. A single producer owns each stage policy.
//! Policies receive snapshots, never transport handles or scheduler locks.

mod audio;
mod bridge;
mod diffusion;
pub(crate) use diffusion::validate_worker_frame;
mod minicpm;
mod nemotron;
mod omni;
pub(crate) mod ops;
mod qwen25;
mod registry;
pub(crate) use registry::{Readiness, RequestEdge, StageRoute};
mod rows;
pub(crate) use rows::Rows;
mod tts;

use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("POLICY_API_VERSION", 1)?;
    bridge::aura::judge::register(module)?;
    minicpm::register(module)?;
    module.add_class::<registry::StageRoute>()?;
    module.add_class::<registry::replica::ReplicaOwner>()?;
    module.add_class::<RequestEdge>()?;
    module.add_class::<diffusion::inputs::glm::images::GlmImagePriors>()?;
    module.add_class::<Compiled>()?;
    module.add_class::<InputPolicy>()?;
    module.add_function(wrap_pyfunction!(registry::check_topology, module)?)?;
    module.add_function(wrap_pyfunction!(registry::policy_hooks, module)?)?;
    module.add_function(wrap_pyfunction!(connector_hook_inventory, module)?)?;
    module.add("CONTROLLER_COUNTER_ABI", 2)?;
    module.add_function(wrap_pyfunction!(registry::input_policy_counts, module)?)?;
    module.add_function(wrap_pyfunction!(registry::worker_input_counts, module)?)?;
    module.add_function(wrap_pyfunction!(
        registry::default_input::default_input_counts,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        registry::default_input::default_engine_inputs,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(registry::engine_edge_counts, module)?)?;
    Ok(())
}

/// Diagnostic snapshot of implemented hooks, independent of route selection.
/// The KV collector is selected by KV admission, never by the input registry.
#[pyfunction]
fn connector_hook_inventory() -> HashMap<&'static str, &'static str> {
    let mut hooks = registry::policy_hooks();
    hooks.insert(crate::kv::BAGEL_COLLECTOR, "cfg_kv_collect_func");
    hooks
}

type Payload<'py> = Option<Bound<'py, PyDict>>;

struct Config<'a, 'py> {
    vllm: &'a Bound<'py, PyAny>,
    model: &'a Bound<'py, PyAny>,
    extra: &'a Bound<'py, PyDict>,
}

/// The production pump can lend its token prefix directly. Replays read
/// the supplied request and optionally inject a deterministic timestamp.
pub(crate) enum Origin<'a> {
    Live {
        history: &'a [i64],
        accepted: &'a [i64],
    },
    Replay(Option<f64>),
}

struct Step<'a, 'py> {
    output: &'a Bound<'py, PyAny>,
    request: &'a Bound<'py, PyAny>,
    finished: bool,
    chunk_index: usize,
    new_token_ids: Option<&'a Bound<'py, PyAny>>,
    observed_at: Option<f64>,
    history: Option<&'a [i64]>,
    accepted: Option<&'a [i64]>,
    counts: &'a mut Counts,
}

type Cohort<'a, 'py> = dyn Iterator<Item = (&'a str, &'a Bound<'py, PyAny>)> + 'a;

trait StagePolicy: Send + Sync {
    // Most policies consume independent rows. A load-aware policy can
    // inspect the whole batch before committing any request's first width.
    fn begin_cohort(&mut self, _inputs: &mut Cohort<'_, '_>) {}
    fn end_cohort(&mut self) {}

    fn build<'py>(&mut self, step: Step<'_, 'py>) -> PyResult<Payload<'py>>;

    fn consumes_tokens(&self) -> bool {
        false
    }
    fn suppress_client(&self) -> bool {
        false
    }
    fn allows_segments(&self) -> bool {
        true
    }
    fn drips(&self) -> bool {
        false
    }
    fn terminal_backlog(&self, _stream: &str) -> usize {
        0
    }
    fn terminal_sent(&self, _stream: &str) -> bool {
        false
    }
    fn row_width(&self) -> Option<usize> {
        None
    }
    fn emitted_frames(&self, _stream: &str) -> Option<usize> {
        None
    }
    fn defer(&mut self, _stream: &str, _output: &Bound<'_, PyDict>) -> PyResult<bool> {
        Ok(false)
    }
    fn reset_segment(&mut self, _stream: &str) {}
    fn discard_prefill(&mut self, _stream: &str) {}
    fn clear(&mut self, _stream: &str) {}
    fn replace_keys(&self) -> &'static [&'static str] {
        &[]
    }
}

trait InputTransform: Send + Sync {
    fn wants_sampling_params(&self) -> bool {
        false
    }

    // Single-prompt adapters use None until their only source finishes.
    fn single_result(&self) -> bool {
        false
    }

    /// An engine call runs on an independent invocation. Implementations
    /// may lend an immutable tool cache, never request-local cursors.
    fn invocation(&self) -> Option<Box<dyn InputTransform>> {
        None
    }

    fn invoke<'py>(
        &mut self,
        input: bridge::context::Call<'_, 'py>,
    ) -> PyResult<Bound<'py, PyList>> {
        self.transform(input.sources, input.prompt, input.streaming, input.snapshot)
    }

    fn transform<'py>(
        &mut self,
        sources: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        new_prompt_len: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>>;
}

pub(crate) fn attr<'py>(object: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    match object.getattr(key) {
        Err(error) if error.is_instance_of::<PyAttributeError>(object.py()) => {
            Ok(object.py().None().into_bound(object.py()))
        }
        result => result,
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Counts {
    emitted: usize,
    buffered: usize,
    calls: usize,
    deferred: usize,
    defer_errors: usize,
    placeholder_frames: usize,
    skipped_references: usize,
    rejected_audio: usize,
    ming: bridge::ming::Metrics,
    qwen25_empty_decode: usize,
}

impl Counts {
    pub(crate) fn pairs(self) -> impl Iterator<Item = (&'static str, usize)> {
        [
            ("built", self.calls),
            ("emitted", self.emitted),
            ("buffered", self.buffered),
            ("build_errors", self.calls - self.emitted - self.buffered),
            ("defer_errors", self.defer_errors),
            ("deferred_frames", self.deferred),
            ("placeholder_frames", self.placeholder_frames),
            ("skipped_references", self.skipped_references),
            ("rejected_audio", self.rejected_audio),
        ]
        .into_iter()
        .chain(self.ming.pairs())
        .chain(
            (self.qwen25_empty_decode > 0)
                .then_some(("qwen25_empty_decode", self.qwen25_empty_decode)),
        )
    }
}

/// Shared entry point for the producer and differential tests.
#[pyclass(name = "StagePolicy", module = "_omni_shm")]
pub(crate) struct Compiled {
    #[pyo3(get)]
    pub(crate) processor: &'static str,
    policy: Box<dyn StagePolicy>,
    pub(crate) counts: Counts,
}

impl Compiled {
    pub(crate) fn consumes_tokens(&self) -> bool {
        self.policy.consumes_tokens()
    }

    pub(crate) fn suppress_client(&self) -> bool {
        self.policy.suppress_client()
    }
    pub(crate) fn drips(&self) -> bool {
        self.policy.drips()
    }
    pub(crate) fn terminal_backlog(&self, stream: &str) -> usize {
        self.policy.terminal_backlog(stream)
    }
    pub(crate) fn terminal_sent(&self, stream: &str) -> bool {
        self.policy.terminal_sent(stream)
    }

    pub(crate) fn allows_segments(&self) -> bool {
        self.policy.allows_segments()
    }

    pub(crate) fn process<'py>(
        &mut self,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        is_finished: bool,
        chunk_index: usize,
        new_token_ids: Option<&Bound<'py, PyAny>>,
        origin: Origin<'_>,
    ) -> PyResult<Payload<'py>> {
        let (history, accepted, observed_at) = match origin {
            Origin::Live { history, accepted } => (Some(history), Some(accepted), None),
            Origin::Replay(stamp) => (None, None, stamp),
        };
        if observed_at.is_some_and(|now| !now.is_finite() || now < 0.0) {
            return Err(PyValueError::new_err("invalid policy replay timestamp"));
        }
        // Count attempts before dispatch so an unwind is visible in the
        // producer fault report even if no payload result was returned.
        self.counts.calls += 1;
        let result = self.policy.build(Step {
            output,
            request,
            finished: is_finished,
            chunk_index,
            new_token_ids,
            observed_at,
            history,
            accepted,
            counts: &mut self.counts,
        });
        match &result {
            Ok(Some(_)) => self.counts.emitted += 1,
            Ok(None) => self.counts.buffered += 1,
            Err(_) => {}
        }
        result
    }

    pub(crate) fn begin_cohort(&mut self, inputs: &mut Cohort<'_, '_>) {
        self.policy.begin_cohort(inputs);
    }

    pub(crate) fn end_cohort(&mut self) {
        self.policy.end_cohort();
    }

    pub(crate) fn replace_keys(&self) -> &'static [&'static str] {
        self.policy.replace_keys()
    }

    pub(crate) fn select(
        processor: Option<&str>,
        vllm: &Bound<'_, PyAny>,
        model: &Bound<'_, PyAny>,
        extra: &Bound<'_, PyDict>,
    ) -> PyResult<Option<Self>> {
        let stage = model.getattr("stage_id")?.extract::<u32>()?;
        let streaming = attr(model, "async_chunk")?.is_truthy()?;
        let name = attr(model, "model_stage")?.extract::<Option<String>>()?;
        let worker = attr(model, "worker_type")?.extract::<Option<String>>()?;
        let edge = registry::resolve(
            stage,
            name.as_deref(),
            worker.as_deref(),
            streaming,
            processor,
        )?;
        edge.map(|edge| {
            let config = Config { vllm, model, extra };
            Ok(Self {
                processor: edge.path,
                policy: (edge.construct)(edge.path, config)?,
                counts: Counts::default(),
            })
        })
        .transpose()
    }
}

#[pymethods]
impl Compiled {
    #[new]
    fn new(
        processor: &str,
        vllm_config: &Bound<'_, PyAny>,
        model_config: &Bound<'_, PyAny>,
        extra: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        Self::select(Some(processor), vllm_config, model_config, extra)?
            .ok_or_else(|| PyValueError::new_err("expected an outbound processor"))
    }

    /// For deterministic replay, observed_at supplies the capture's monotonic
    /// timestamp in seconds. Live producers always use the native clock.
    #[pyo3(signature = (output, request, is_finished, chunk_index, new_token_ids=None, *, observed_at=None))]
    pub(crate) fn build<'py>(
        &mut self,
        output: &Bound<'py, PyAny>,
        request: &Bound<'py, PyAny>,
        is_finished: bool,
        chunk_index: usize,
        new_token_ids: Option<&Bound<'py, PyAny>>,
        observed_at: Option<f64>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        if self.grouped() {
            return self.replay_rows(output, request, is_finished, chunk_index, observed_at);
        }
        self.process(
            output,
            request,
            is_finished,
            chunk_index,
            new_token_ids,
            Origin::Replay(observed_at),
        )
        .map(|p| p.map(Bound::into_any))
    }

    fn emitted_frames(&self, stream: &str) -> Option<usize> {
        self.policy.emitted_frames(stream)
    }

    pub(crate) fn defer(&mut self, stream: &str, payload: &Bound<'_, PyDict>) -> PyResult<bool> {
        self.counts.defer_errors += 1;
        let deferred = self.policy.defer(stream, payload)?;
        self.counts.defer_errors -= 1;
        self.counts.deferred += usize::from(deferred);
        Ok(deferred)
    }

    pub(crate) fn clear(&mut self, stream: &str) {
        self.policy.clear(stream);
    }

    pub(crate) fn reset_segment(&mut self, stream: &str) {
        self.policy.reset_segment(stream);
    }

    pub(crate) fn discard_prefill(&mut self, stream: &str) {
        self.policy.discard_prefill(stream);
    }

    fn stats(&self) -> HashMap<&'static str, usize> {
        self.counts.pairs().collect()
    }
}

#[pyclass(module = "_omni_shm")]
struct InputPolicy {
    #[pyo3(get)]
    processor: &'static str,
    policy: Box<dyn InputTransform>,
    hook: &'static registry::Input,
    context: Option<registry::Context>,
}

#[pymethods]
impl InputPolicy {
    #[new]
    fn new(processor: &str) -> PyResult<Self> {
        let (input, context) = registry::input(processor)?;
        Ok(Self {
            processor: input.path,
            policy: (input.construct)(),
            hook: input,
            context,
        })
    }

    fn begin_submission(&self, context: Py<PyAny>) -> Option<minicpm::language::Receipt> {
        (self.context == Some(registry::Context::Segment))
            .then(|| minicpm::language::Receipt::new(context))
    }

    #[getter]
    fn wants_target_model_config(&self) -> bool {
        self.context == Some(registry::Context::Model)
    }

    #[getter]
    fn wants_next_stage_hf_config(&self) -> bool {
        self.context == Some(registry::Context::Hf)
    }

    #[getter]
    fn wants_sampling_params(&self) -> bool {
        self.policy.wants_sampling_params()
    }

    #[pyo3(signature = (source_outputs, prompt=None, streaming=false, new_prompt_len_snapshot=None, *,requires_multimodal_data=false,streaming_context=None,target_model_config=None,sampling_params=None,next_stage_hf_config=None))]
    #[allow(clippy::too_many_arguments)]
    fn transform<'py>(
        slf: &Bound<'py, Self>,
        source_outputs: &Bound<'py, PyAny>,
        prompt: Option<&Bound<'py, PyAny>>,
        streaming: bool,
        new_prompt_len_snapshot: Option<usize>,
        requires_multimodal_data: bool,
        streaming_context: Option<&Bound<'py, PyAny>>,
        target_model_config: Option<&Bound<'py, PyAny>>,
        sampling_params: Option<&Bound<'py, PyAny>>,
        next_stage_hf_config: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // Drop the Python borrow before entering tokenizers or model code.
        // A synchronous callback may invoke the same processor recursively.
        let (hook, context, invocation, single) = {
            let inner = slf.try_borrow()?;
            (
                inner.hook,
                inner.context,
                inner.policy.invocation(),
                inner.policy.single_result(),
            )
        };
        hook.outcomes.count();
        let result = match context {
            Some(registry::Context::Stateless)
                if streaming || requires_multimodal_data || new_prompt_len_snapshot.is_some() =>
            {
                Err(PyValueError::new_err(
                    "undeclared streaming or multimodal context for stateless engine input",
                ))
            }
            Some(registry::Context::Utterance) if requires_multimodal_data => Err(
                PyValueError::new_err("undeclared multimodal context for an utterance"),
            ),
            // Stateful worker adapters retain their own offsets. Stateless
            // workers can also consume the complete call, including media.
            None if invocation.is_none() => {
                slf.try_borrow_mut()
                    .map_err(PyErr::from)
                    .and_then(|mut inner| {
                        inner.policy.transform(
                            source_outputs,
                            prompt,
                            streaming,
                            new_prompt_len_snapshot,
                        )
                    })
            }
            _ => invocation
                .unwrap_or_else(|| (hook.construct)())
                .invoke(bridge::context::Call {
                    sources: source_outputs,
                    prompt,
                    streaming,
                    snapshot: new_prompt_len_snapshot,
                    multimodal: requires_multimodal_data,
                    target: if context == Some(registry::Context::Hf) {
                        next_stage_hf_config
                    } else {
                        target_model_config
                    },
                    sampling: sampling_params,
                    context: streaming_context,
                }),
        };
        let result = result.and_then(|rows| {
            if !single {
                return Ok(rows.into_any());
            }
            match rows.len() {
                0 => Ok(rows.py().None().into_bound(rows.py())),
                1 => rows.get_item(0),
                _ => Err(PyValueError::new_err(
                    "single-input adapter returned multiple prompts",
                )),
            }
        });
        hook.outcomes.record(result.is_ok());
        result
    }
}
