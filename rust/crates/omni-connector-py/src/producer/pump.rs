// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Pump-local request history and packet assembly. Host copies are queued
//! independently, so even when a model step is busy there is only one owner
//! of withheld prefill, codec context, sequence indices and commit queues.

mod grouped;
mod terminal;

use super::*;
use crate::codec;
use crate::endpoint::{Decision, Delivery};
use full::Accumulator;
use omni_connector_runtime::producer::History;
use output::Frame;
use pyo3::types::PyList;
use std::collections::VecDeque;

#[derive(Default)]
struct State {
    request: Request,
    history: History,
    index: usize,
    pending: Option<VecDeque<(u64, Frame)>>,
    terminal: Option<u64>,
    terminal_emitted: bool,
    failed: bool,
    full: Accumulator,
}

/// A minimal vLLM-compatible snapshot. The policy reads only these fields;
/// the mutable ledger is never exposed to the Python runner.
#[pyclass(frozen)]
struct Snapshot {
    #[pyo3(get)]
    external_req_id: String,
    #[pyo3(get)]
    prompt_token_count: usize,
    #[pyo3(get)]
    prompt_token_ids: Vec<i64>,
    #[pyo3(get)]
    output_token_ids: Vec<i64>,
    #[pyo3(get)]
    output_token_count: usize,
    #[pyo3(get)]
    last_output_token_id: Option<i64>,
    #[pyo3(get)]
    output_stopped: bool,
    #[pyo3(get)]
    resumable: bool,
    #[pyo3(get)]
    sampled_token_ids: Py<PyList>,
    additional_information: Option<Py<PyAny>>,
    model_intermediate_buffer: Option<Py<PyAny>>,
    #[pyo3(get)]
    _joyai_finish_on_next_stop: bool,
    sampling_params: Option<Py<PyAny>>,
}

#[pymethods]
impl Snapshot {
    #[getter]
    fn all_token_ids(&self) -> Vec<i64> {
        self.prompt_token_ids
            .iter()
            .chain(&self.output_token_ids)
            .copied()
            .collect()
    }

    #[getter]
    fn additional_information(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.additional_information
            .as_ref()
            .map(|value| value.clone_ref(py))
    }

    #[getter]
    fn model_intermediate_buffer(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.model_intermediate_buffer
            .as_ref()
            .map(|value| value.clone_ref(py))
    }

    #[getter]
    fn sampling_params(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.sampling_params
            .as_ref()
            .map(|value| value.clone_ref(py))
    }
}

impl State {
    fn packet(&mut self, epoch: &Epoch, data: Bound<'_, PyDict>) -> PyResult<Packet> {
        let index = self.index;
        if !self.request.return_data {
            self.index = index
                .checked_add(1)
                .ok_or_else(|| PyRuntimeError::new_err("producer chunk index exhausted"))?;
        }
        Ok(Packet {
            epoch: epoch.clone(),
            index,
            client: self.request.client,
            data: data.unbind(),
            return_data: self.request.return_data,
        })
    }

    fn snapshot(
        &self,
        py: Python<'_>,
        epoch: &Epoch,
        history: bool,
        finished: bool,
        sampled: &Bound<'_, PyList>,
    ) -> Snapshot {
        Snapshot {
            external_req_id: epoch.stream.to_string(),
            prompt_token_count: self.request.prompt.len(),
            prompt_token_ids: if history {
                self.request.prompt.clone()
            } else {
                Vec::new()
            },
            output_token_ids: if history {
                self.history.ids.clone()
            } else {
                Vec::new()
            },
            output_token_count: self.history.ids.len(),
            last_output_token_id: self.history.ids.last().copied(),
            output_stopped: self.history.stopped,
            resumable: self.request.resumable && !finished,
            sampled_token_ids: sampled.clone().unbind(),
            additional_information: self.request.info.as_ref().map(|v| v.clone_ref(py)),
            model_intermediate_buffer: self.request.buffer.as_ref().map(|v| v.clone_ref(py)),
            _joyai_finish_on_next_stop: self.request.finish_on_next_stop,
            sampling_params: self.request.params.as_ref().map(|v| v.clone_ref(py)),
        }
    }
}

struct Packet {
    epoch: Epoch,
    index: usize,
    client: usize,
    data: Py<PyDict>,
    return_data: bool,
}

#[derive(Default)]
struct Cohort {
    packets: Vec<Packet>,
    done: Vec<Epoch>,
}

struct Step {
    frame: Frame,
    finished: bool,
    segment: Option<bool>,
    allow_defer: bool,
}

pub(super) struct Worker {
    policy: Option<Compiled>,
    torch: Py<PyModule>,
    states: HashMap<u64, State>,
    pub pending: usize,
    pub withheld: usize,
    pub encoded: usize,
}

impl Worker {
    pub fn new(py: Python<'_>, policy: Option<Compiled>) -> PyResult<Self> {
        Ok(Self {
            policy,
            torch: py.import("torch")?.unbind(),
            states: HashMap::new(),
            pending: 0,
            withheld: 0,
            encoded: 0,
        })
    }

    pub fn counts(&self) -> Counts {
        self.policy.as_ref().map(|p| p.counts).unwrap_or_default()
    }

    fn register(&mut self, role: Role, epoch: &Epoch, request: Request) {
        // A new segment preserves transport indices, pending reservations
        // and scheduler ownership of the final non-resumable segment.
        let state = self.states.entry(epoch.id).or_default();
        state.history = History::default();
        state.terminal = None;
        if role.resumable && role.sender && request.resumable {
            state.pending.get_or_insert_with(VecDeque::new);
        }
        state.request = request;
    }

    fn reset(&mut self, epoch: &Epoch, target: usize, materialized: u64) {
        if let Some(state) = self.states.get_mut(&epoch.id) {
            if let Some(pending) = &mut state.pending {
                // A checkpoint invalidates only drafts available to the
                // scheduler then. A reserved host copy may arrive later even
                // though its place in the producer FIFO precedes this reset.
                let before = pending.len();
                pending.retain(|(stamp, _)| *stamp > materialized);
                self.pending -= before - pending.len();
            }
            state.request.computed = target;
            state.history = History::default();
            state.terminal = None;
        }
    }

    fn retire(&mut self, py: Python<'_>, owner: &Producer, epoch: &Epoch) -> PyResult<()> {
        if let Some(state) = self.states.remove(&epoch.id) {
            if let Some(pending) = state.pending {
                self.pending -= pending.len();
            }
        }
        if let Some(policy) = &mut self.policy {
            policy.clear(&epoch.stream);
        }
        py.detach(|| {
            let mut shared = owner.lock();
            owner.endpoint.get().retire(&epoch.request, epoch.id)?;
            shared.order.settled(epoch);
            Ok(())
        })
    }

    fn marker<'py>(&self, py: Python<'py>, skip: bool) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        let meta = PyDict::new(py);
        meta.set_item(
            "finished",
            self.torch.bind(py).call_method1("tensor", (true,))?,
        )?;
        if skip {
            meta.set_item("skip_generation", true)?;
        }
        result.set_item("meta", meta)?;
        Ok(result)
    }

    fn build(
        &mut self,
        py: Python<'_>,
        role: Role,
        epoch: &Epoch,
        step: Step,
    ) -> PyResult<Option<Packet>> {
        let Some(policy) = &mut self.policy else {
            return Ok(None);
        };
        let Some(state) = self.states.get_mut(&epoch.id) else {
            return Ok(None);
        };
        if state.failed || state.request.omit {
            return Ok(None);
        }
        let Step {
            mut frame,
            finished,
            segment,
            allow_defer,
        } = step;
        if !state.history.accept(
            &mut frame.sampled,
            &state.request.stop,
            state.request.resumable,
        ) {
            frame.output = None;
        }
        let torch = self.torch.bind(py);
        let raw = frame.output.as_ref().map(|v| v.bind(py));
        let output = if !role.streaming {
            if let Some(dict) = raw.and_then(|v| v.cast::<PyDict>().ok()) {
                state.full.append(
                    torch,
                    dict,
                    frame.range,
                    &frame.cached,
                    policy.replace_keys(),
                )?;
            }
            if !finished {
                return Ok(None);
            }
            std::mem::take(&mut state.full)
                .materialize(torch)?
                .into_any()
        } else if let Some(data) = raw {
            if let Ok(flat) = data.cast::<PyDict>() {
                if allow_defer
                    && !finished
                    && !state.request.resumable
                    && policy.defer(&epoch.stream, flat)?
                {
                    return Ok(None);
                }
                full::unflatten(flat)?.into_any()
            } else {
                data.clone()
            }
        } else if finished || segment.is_some() || policy.consumes_tokens() {
            py.None().into_bound(py)
        } else {
            return Ok(None);
        };
        // Token-derived policies borrow the pump's prefix directly.
        let history = !policy.consumes_tokens()
            && (!role.streaming
                || state.request.resumable
                || state.index == 0
                || segment.is_some());
        let sampled = PyList::new(py, frame.sampled.iter().copied())?;
        let snapshot = Bound::new(py, state.snapshot(py, epoch, history, finished, &sampled))?;
        let segment_end = segment.unwrap_or(false);
        // A scheduler commit, including the final non-resumable segment,
        // provides the delta separately from the ordinary verifier snapshot.
        let payload = policy.process(
            &output,
            snapshot.as_any(),
            finished || segment_end,
            state.index,
            segment.map(|_| sampled.as_any()),
            crate::policy::Origin::Live {
                history: &state.history.ids,
                accepted: &frame.sampled,
            },
        )?;
        let packet = match payload {
            Some(packet) => {
                // Only a policy emitting its own terminal span can opt out
                // of the later synthetic marker. Keep the latch on this
                // epoch, even if policy state or token history is reset.
                if segment.is_none() && policy.terminal_sent(&epoch.stream) {
                    state.terminal_emitted = true;
                }
                packet
            }
            None if finished && segment.is_none() && state.terminal_emitted => return Ok(None),
            None if finished || segment_end => {
                if !role.streaming {
                    self.withheld += 1;
                    py.import("logging")?.call_method1("getLogger", ("vllm_omni.rust_full.producer",))?
                        .call_method1("warning", (format!(
                            "Stage {} withheld unusable full-payload conditioning; emitting only the terminal marker",
                            role.stage
                        ),))?;
                }
                PyDict::new(py)
            }
            None => return Ok(None),
        };
        let meta = full::group(&packet, "meta")?;
        if let Some(segment_end) = segment {
            meta.set_item("finished", finished)?;
            meta.set_item("is_segment_finished", segment_end)?;
        } else if finished && !meta.contains("finished")? {
            meta.set_item("finished", torch.call_method1("tensor", (true,))?)?;
        }
        if !state.request.return_data {
            if let Some((a, b)) = frame.perf {
                meta.set_item("duplex_perf_chunk", vec![a, b])?;
            }
        }
        state.packet(epoch, packet).map(Some)
    }

    fn fail_request(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        epoch: &Epoch,
        client: usize,
        reason: String,
    ) -> PyResult<()> {
        if let Some(state) = self.states.get_mut(&epoch.id) {
            if state.failed {
                return Ok(());
            }
            state.failed = true;
            state.full = Accumulator::default();
        }
        if let Some(policy) = &mut self.policy {
            policy.clear(&epoch.stream);
        }
        let notify = py.detach(|| {
            let mut shared = owner.lock();
            let Some(event) = shared.signal(owner.endpoint.get(), epoch, true) else {
                return false;
            };
            event.failure = Some((client, reason));
            // This is the single admission point for reportable request
            // failures, including transforms before build and before I/O.
            shared.request_errors += 1;
            shared.record_progress(self);
            true
        });
        if notify {
            owner.endpoint.get().wake(py)?;
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        epoch: &Epoch,
        step: Step,
        group: &mut Cohort,
    ) -> PyResult<()> {
        if !owner.is_live(py, epoch) {
            return Ok(());
        }
        match self.build(py, owner.role, epoch, step) {
            Ok(Some(packet)) => group.packets.push(packet),
            Ok(None) => {}
            Err(error)
                if !error.is_instance_of::<pyo3::exceptions::PyException>(py)
                    || error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py) =>
            {
                return Err(error)
            }
            Err(error) => {
                // No I/O was admitted. Fence this stream, preserving siblings.
                let client = self.states.get(&epoch.id).map_or(0, |s| s.request.client);
                self.fail_request(py, owner, epoch, client, error.to_string())?;
            }
        }
        Ok(())
    }

    fn deliver(&mut self, py: Python<'_>, owner: &Producer, group: Cohort) -> PyResult<()> {
        // Ordinary cohorts start just before encoding. Grouped cohorts
        // instead carry a deadline from the materializer's publication.
        self.deliver_at(py, owner, group, owner.endpoint.get().deadline()?)
    }

    fn deliver_at(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        group: Cohort,
        deadline: Duration,
    ) -> PyResult<()> {
        let endpoint = owner.endpoint.get();
        let mut items = Vec::with_capacity(group.packets.len());
        let mut origins = Vec::with_capacity(group.packets.len());
        for packet in group.packets {
            let epoch = packet.epoch;
            if !owner.is_live(py, &epoch) {
                continue;
            }
            let data = match codec::encode(py, packet.data.bind(py)) {
                Ok(bytes) => bytes,
                Err(error)
                    if !error.is_instance_of::<pyo3::exceptions::PyException>(py)
                        || error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py) =>
                {
                    return Err(error)
                }
                Err(error) => {
                    self.fail_request(py, owner, &epoch, packet.client, error.to_string())?;
                    continue;
                }
            };
            if packet.return_data {
                let notify = py.detach(|| {
                    let mut shared = owner.lock();
                    let Some(event) = shared.signal(endpoint, &epoch, false) else {
                        return false;
                    };
                    event.returned = Some(data);
                    true
                });
                if notify {
                    endpoint.wake(py)?;
                }
                continue;
            }
            // Endpoint checks the live epoch again atomically with admission.
            self.encoded += 1;
            items.push(Delivery {
                req: epoch.request.to_string(),
                epoch: epoch.id,
                key: format!("{}_{}_{}", epoch.stream, owner.role.stage, packet.index),
                data,
                deadline,
            });
            origins.push((epoch, packet.client));
        }
        if !items.is_empty() {
            let decisions = endpoint.deliver(py, items)?;
            if decisions.len() != origins.len() {
                return Err(PyRuntimeError::new_err("missing delivery decisions"));
            }
            for ((epoch, client), decision) in origins.into_iter().zip(decisions) {
                match decision {
                    Decision::Failed(message) => {
                        self.fail_request(py, owner, &epoch, client, message)?
                    }
                    Decision::Skipped if owner.role.grouped || owner.role.drips => {
                        if let Some(state) = self.states.get_mut(&epoch.id) {
                            state.failed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        for epoch in group.done {
            self.retire(py, owner, &epoch)?;
        }
        Ok(())
    }

    fn terminal(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        terminal: Terminal,
        group: &mut Cohort,
    ) -> PyResult<()> {
        let Terminal {
            epoch,
            revision,
            prewarmed,
        } = terminal;
        let pending = self
            .states
            .get(&epoch.id)
            .and_then(|state| state.pending.as_ref())
            .is_some_and(|q| !q.is_empty());
        if !py.detach(|| {
            let mut shared = owner.lock();
            if owner.stopping.load(Ordering::Acquire) || shared.closed || shared.fault.is_some() {
                return false;
            }
            if pending {
                shared.order.terminal_matches(&epoch, revision)
            } else {
                shared.order.claim_terminal(&epoch, Some(revision))
            }
        }) {
            return Ok(());
        }
        if let Some((client, skip)) = prewarmed {
            // A skip-generation marker can arrive before the Talker has a
            // model slot. Relay it exactly once, including in full mode.
            if owner.role.sender && (skip || owner.role.resumable) {
                group.packets.push(Packet {
                    epoch: epoch.clone(),
                    index: 0,
                    client,
                    data: self.marker(py, skip)?.unbind(),
                    return_data: false,
                });
            }
        } else if let Some(state) = self.states.get_mut(&epoch.id) {
            if pending {
                state.terminal = Some(revision);
                return Ok(());
            }
            let step = Step {
                frame: Frame::default(),
                finished: true,
                segment: state.pending.as_ref().map(|_| false),
                allow_defer: false,
            };
            self.prepare(py, owner, &epoch, step, group)?;
        }
        group.done.push(epoch);
        Ok(())
    }

    fn commit(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        epoch: Epoch,
        commit: Commit,
    ) -> PyResult<()> {
        let Some(state) = self.states.get_mut(&epoch.id) else {
            return Ok(());
        };
        let Some(pending) = &mut state.pending else {
            return Ok(());
        };
        let (_, mut frame) = pending.pop_front().ok_or_else(|| {
            PyRuntimeError::new_err(format!("missing resumable output for {}", epoch.request))
        })?;
        self.pending -= 1;
        let finish_after = state
            .terminal
            .filter(|_| pending.is_empty() && (commit.discard || !commit.finished));
        let mut group = Cohort::default();
        if !commit.discard {
            frame.sampled = commit.tokens;
            let step = Step {
                frame,
                finished: commit.finished,
                segment: Some(commit.segment_finished),
                allow_defer: false,
            };
            self.prepare(py, owner, &epoch, step, &mut group)?;
            if commit.segment_finished {
                if let Some(policy) = &mut self.policy {
                    policy.reset_segment(&epoch.stream);
                }
                if let Some(state) = self.states.get_mut(&epoch.id) {
                    state.history = History::default();
                }
            }
            if commit.finished {
                group.done.push(epoch.clone());
            }
            self.deliver(py, owner, group)?;
        }
        if let Some(revision) = finish_after {
            py.detach(|| owner.lock().last_progress = Instant::now());
            let mut terminal = Cohort::default();
            self.terminal(
                py,
                owner,
                Terminal {
                    epoch,
                    revision,
                    prewarmed: None,
                },
                &mut terminal,
            )?;
            self.deliver(py, owner, terminal)?;
        }
        Ok(())
    }

    pub fn process(
        &mut self,
        py: Python<'_>,
        owner: &Producer,
        work: Work<Batch, Command>,
    ) -> PyResult<()> {
        if owner.role.drips
            && matches!(work, Work::Batch(..) | Work::Control(Command::Terminal(..)))
        {
            return self.drive_timeline(py, owner, work);
        }
        let mut group = Cohort::default();
        match work {
            Work::Retire(epoch) => return self.retire(py, owner, &epoch),
            Work::Control(Command::Register(epoch, request)) => {
                if owner.is_live(py, &epoch) {
                    self.register(owner.role, &epoch, request);
                }
                return Ok(());
            }
            Work::Control(Command::Replay(epoch)) => {
                if owner.is_live(py, &epoch) {
                    if let Some(policy) = &mut self.policy {
                        policy.discard_prefill(&epoch.stream);
                    }
                }
                return Ok(());
            }
            Work::Control(Command::Reset(epoch, target, materialized)) => {
                self.reset(&epoch, target, materialized);
                return Ok(());
            }
            Work::Control(Command::Commit(epoch, commit)) => {
                if owner.is_live(py, &epoch) {
                    return self.commit(py, owner, epoch, commit);
                }
                return Ok(());
            }
            Work::Control(Command::Terminal(terminals, _)) => {
                for terminal in terminals {
                    self.terminal(py, owner, terminal, &mut group)?;
                }
            }
            Work::Batch(epochs, batch) => {
                if epochs.len() != batch.frames.len() {
                    return Err(PyRuntimeError::new_err(
                        "inconsistent producer batch length",
                    ));
                }
                if let Some(deadline) = batch.deadline {
                    return self.grouped(py, owner, epochs, batch, deadline);
                }
                // This pump is the exclusive sender at build time. A prior
                // blocked delivery during materialization cannot affect the
                // packet decisions of a later cohort.
                let allow_defer = !batch.tagged;
                if let Some(policy) = &mut self.policy {
                    // The iterator is lazy. Fixed schedules do not pay for a
                    // second pass over the cohort or its liveness checks.
                    policy.begin_cohort(&mut epochs.iter().zip(&batch.frames).filter_map(
                        |(entry, frame)| {
                            let epoch = entry.as_ref()?;
                            let state = self.states.get(&epoch.id)?;
                            let data = frame.output.as_ref()?;
                            if state.failed
                                || state.request.omit
                                || state.pending.is_some()
                                || (state.history.stopped && !state.request.resumable)
                                || !owner.is_live(py, epoch)
                            {
                                return None;
                            }
                            Some((epoch.stream.as_ref(), data.bind(py)))
                        },
                    ));
                }
                for (epoch, frame) in epochs.into_iter().zip(batch.frames) {
                    let Some(epoch) = epoch else {
                        continue;
                    };
                    let Some(state) = self.states.get_mut(&epoch.id) else {
                        continue;
                    };
                    if let Some(pending) = &mut state.pending {
                        pending.push_back((batch.materialized, frame));
                        self.pending += 1;
                        continue;
                    }
                    let step = Step {
                        frame,
                        finished: false,
                        segment: None,
                        allow_defer,
                    };
                    self.prepare(py, owner, &epoch, step, &mut group)?;
                }
                if let Some(policy) = &mut self.policy {
                    policy.end_cohort();
                }
            }
        }
        self.deliver(py, owner, group)
    }
}
