// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! MRv2 producer. The runner reserves positions synchronously, the host
//! materializer fills them and one pump owns all model state and tensor work.
//! Abort can fence an epoch while torch has released the GIL. No thread
//! other than the pump mutates a model policy or destroys its saved rows.

mod full;
mod output;
mod pump;

use crate::endpoint::Endpoint;
use crate::policy::{Compiled, Counts, StageRoute};
use omni_connector_runtime::producer::{Epoch, Order, Registration, Work};
use omni_connector_shm::transfer::monotonic;
use output::{Batch, Commit, Request};
use pump::Worker;
use pyo3::exceptions::{PyAttributeError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

fn attr<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    match obj.getattr(name) {
        Err(e) if e.is_instance_of::<PyAttributeError>(obj.py()) => {
            Ok(obj.py().None().into_bound(obj.py()))
        }
        value => value,
    }
}

fn strings(items: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    items.try_iter()?.map(|id| id?.extract()).collect()
}

#[derive(Clone, Copy)]
struct Role {
    stage: u32,
    synchronous_terminal: bool,
    streaming: bool,
    resumable: bool,
    sender: bool,
    allows_segments: bool,
    suppress_client: bool,
    grouped: bool,
    drips: bool,
}

struct Terminal {
    epoch: Epoch,
    revision: u64,
    prewarmed: Option<(usize, bool)>,
}

enum Command {
    Register(Epoch, Request),
    Replay(Epoch),
    Reset(Epoch, usize, u64),
    Commit(Epoch, Commit),
    Terminal(Vec<Terminal>, Option<Duration>),
}

impl Command {
    /// A stale row is excluded both from a terminal's dependencies and
    /// from the actual send, under the same generation/revision checks.
    fn live_owners(&self, order: &Order<Batch, Self>, ids: &mut Vec<u64>) -> bool {
        match self {
            Self::Register(e, _) | Self::Replay(e) | Self::Reset(e, ..) | Self::Commit(e, _) => {
                if order.matches(e) {
                    ids.push(e.id);
                }
                false
            }
            Self::Terminal(ts, _) => {
                ids.extend(
                    ts.iter()
                        .filter(|t| order.terminal_matches(&t.epoch, t.revision))
                        .map(|t| t.epoch.id),
                );
                true
            }
        }
    }
}

struct Signals {
    epoch: u64,
    failure: Option<(usize, String)>,
    returned: Option<Vec<u8>>,
}

struct Shared {
    order: Order<Batch, Command>,
    running: bool,
    processing: bool,
    held_batches: usize,
    closed: bool,
    fault: Option<String>,
    signals: HashMap<String, Signals>,
    pending_commits: usize,
    materialized: u64,
    last_progress: Instant,
    counts: Counts,
    request_errors: usize,
    withheld: usize,
    encoded: usize,
    waiters: usize,
}

impl Shared {
    fn handoff(&mut self, mut work: Work<Batch, Command>, role: Role) -> Work<Batch, Command> {
        if let Work::Control(Command::Terminal(entries, Some(_))) = &mut work {
            entries.retain(|entry| {
                self.order
                    .claim_terminal(&entry.epoch, Some(entry.revision))
            });
        }
        if (role.drips || role.grouped) && matches!(work, Work::Batch(..)) {
            self.held_batches += 1;
        }
        work
    }

    fn reserved(&self) -> usize {
        // Popping transfers each charged batch to the worker until the last
        // grouped row or the last independent frame has settled.
        self.order.reserved() + self.held_batches
    }

    fn new(capacity: usize) -> Self {
        Self {
            order: Order::new(capacity),
            running: false,
            processing: false,
            held_batches: 0,
            closed: false,
            fault: None,
            signals: HashMap::new(),
            pending_commits: 0,
            materialized: 0,
            last_progress: Instant::now(),
            counts: Counts::default(),
            request_errors: 0,
            withheld: 0,
            encoded: 0,
            waiters: 0,
        }
    }

    fn record_progress(&mut self, worker: &Worker) {
        self.pending_commits = worker.pending;
        self.counts = worker.counts();
        self.withheld = worker.withheld;
        self.encoded = worker.encoded;
    }

    fn check(&self) -> PyResult<()> {
        if let Some(error) = &self.fault {
            return Err(PyRuntimeError::new_err(format!(
                "rust_full producer failed: {error}"
            )));
        }
        if self.closed {
            return Err(PyRuntimeError::new_err("rust_full producer is closed"));
        }
        Ok(())
    }

    fn activate(
        &mut self,
        endpoint: &Endpoint,
        request: String,
        stream: String,
    ) -> PyResult<Epoch> {
        if let Some(previous) = self.order.current(&request).cloned() {
            if previous.stream.as_ref() == stream {
                return Ok(previous);
            }
            endpoint.cancel(&request, previous.id)?;
            self.order.invalidate(&previous);
        }
        let id = endpoint.activate(&request, &stream)?;
        let epoch = Epoch {
            request: request.into(),
            stream: stream.into(),
            id,
        };
        self.open(&epoch)?;
        Ok(epoch)
    }

    fn open(&mut self, epoch: &Epoch) -> PyResult<()> {
        if !self.order.open(epoch.clone()) {
            return Err(PyRuntimeError::new_err("duplicate producer epoch"));
        }
        self.signals.remove(epoch.request.as_ref());
        Ok(())
    }

    fn signal(
        &mut self,
        endpoint: &Endpoint,
        epoch: &Epoch,
        failure: bool,
    ) -> Option<&mut Signals> {
        if self.closed
            || !self.order.matches(epoch)
            || !endpoint.admit_signal(&epoch.request, epoch.id, failure)
        {
            return None;
        }
        Some(
            self.signals
                .entry(epoch.request.to_string())
                .or_insert(Signals {
                    epoch: epoch.id,
                    failure: None,
                    returned: None,
                }),
        )
    }

    fn drain<T>(
        &mut self,
        endpoint: &Endpoint,
        take: impl Fn(&mut Signals) -> Option<T>,
    ) -> HashMap<String, T> {
        let mut ready = HashMap::new();
        self.signals.retain(|req, event| {
            let value = take(event);
            let retain = event.failure.is_some() || event.returned.is_some();
            if !endpoint.consume_signal(req, event.epoch, retain) {
                return false;
            }
            if let Some(value) = value {
                ready.insert(req.clone(), value);
            }
            retain
        });
        ready
    }
}

#[pyclass(frozen, module = "_omni_shm")]
pub(crate) struct Producer {
    endpoint: Py<Endpoint>,
    role: Role,
    #[pyo3(get)]
    processor: Option<&'static str>,
    capacity: usize,
    delivery: Duration,
    initial: Mutex<Option<Worker>>,
    shared: Mutex<Shared>,
    changed: Condvar,
    stopping: AtomicBool,
    pump_thread: OnceLock<thread::Thread>,
}

impl Producer {
    // Lock order is producer -> endpoint -> runtime. Always detach before
    // acquiring this guard and release it before returning to the interpreter.
    fn lock(&self) -> MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn check_open(&self) -> PyResult<()> {
        if self.stopping.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("rust_full producer is closed"));
        }
        Ok(())
    }

    fn notify(&self) {
        self.changed.notify_all();
        if let Some(thread) = self.pump_thread.get() {
            thread.unpark();
        }
    }

    // This takes the runtime condition mutex. Call after unlocking Order.
    fn notify_input(&self) {
        if self.role.drips {
            self.endpoint.get().notify_producer_input();
        }
    }

    fn edit<T: Send>(
        &self,
        py: Python<'_>,
        update: impl FnOnce(&mut Shared) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        self.edit_until(py, None, update)
    }

    fn edit_until<T: Send>(
        &self,
        py: Python<'_>,
        start: Option<Instant>,
        update: impl FnOnce(&mut Shared) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut shared = match start {
                Some(start) => self.bounded_wait(start, self.delivery, |_| true)?,
                None => self.lock(),
            };
            self.check_open()?;
            shared.check()?;
            self.endpoint.get().check()?;
            let result = update(&mut shared);
            self.notify();
            drop(shared);
            self.notify_input();
            result
        })
    }

    fn bounded_wait(
        &self,
        start: Instant,
        budget: Duration,
        done: impl Fn(&Shared) -> bool,
    ) -> PyResult<MutexGuard<'_, Shared>> {
        // Include acquiring the queue guard in the budget. The caller
        // fences the endpoint on timeout without waiting for a stuck pump.
        loop {
            self.check_open()?;
            if let Ok(shared) = self.shared.try_lock() {
                shared.check()?;
                if done(&shared) {
                    self.endpoint.get().check()?;
                    return Ok(shared);
                }
            }
            let remaining = budget.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(pyo3::exceptions::PyTimeoutError::new_err(
                    "rust_full output queue timed out",
                ));
            }
            thread::sleep(remaining.min(Duration::from_millis(1)));
        }
    }

    fn is_live(&self, py: Python<'_>, epoch: &Epoch) -> bool {
        py.detach(|| {
            let shared = self.lock();
            !self.stopping.load(Ordering::Acquire)
                && !shared.closed
                && shared.fault.is_none()
                && shared.order.matches(epoch)
        })
    }

    fn idle_until<'a>(
        &self,
        mut state: MutexGuard<'a, Shared>,
        start: Instant,
        budget: Duration,
    ) -> PyResult<MutexGuard<'a, Shared>> {
        let remaining = budget.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return Err(PyRuntimeError::new_err("rust_full output queue timed out"));
        }
        state.waiters += 1;
        let (mut state, _) = self
            .changed
            .wait_timeout(state, remaining.min(Duration::from_millis(100)))
            .unwrap_or_else(|p| p.into_inner());
        state.waiters -= 1;
        self.check_open()?;
        state.check()?;
        self.endpoint.get().check()?;
        Ok(state)
    }

    fn take(&self) -> PyResult<Option<Work<Batch, Command>>> {
        loop {
            let mut shared = self.lock();
            if self.stopping.load(Ordering::Acquire) || shared.closed || shared.fault.is_some() {
                return Ok(None);
            }
            let work = if self.role.synchronous_terminal {
                shared.order.pop_terminal(Command::live_owners)
            } else {
                shared.order.pop()
            };
            self.changed.notify_all();
            if let Some(work) = work {
                self.endpoint.get().check()?;
                shared.processing = true;
                return Ok(Some(shared.handoff(work, self.role)));
            }
            // A stop request cannot wait for a lifecycle mutation blocked
            // on the receiver. Unpark retains its permit even when close()
            // races this exact transition from checking to sleeping.
            drop(shared);
            thread::park();
        }
    }

    fn poison(&self, py: Python<'_>, reason: String, token: Option<u64>) {
        let first = py.detach(|| {
            let mut shared = self.lock();
            if self.stopping.load(Ordering::Acquire)
                || shared.closed
                || shared.fault.is_some()
                || token.is_some_and(|t| !shared.order.unresolved(t))
            {
                return false;
            }
            shared.fault = Some(reason.clone());
            self.notify();
            true
        });
        if first {
            self.notify_input();
            self.endpoint.get().quarantine(py, &reason);
        }
    }

    /// Retire only after the pump has stopped encoding and admitting data.
    /// Move queued Python objects out of the mutex before destroying them.
    fn release(&self, py: Python<'_>) -> PyResult<()> {
        let old = py.detach(|| {
            let mut shared = self.lock();
            shared.closed = true;
            shared.running = false;
            shared.processing = false;
            shared.held_batches = 0;
            shared.pending_commits = 0;
            let old = std::mem::replace(&mut shared.order, Order::new(self.capacity));
            self.changed.notify_all();
            old
        });
        let result = py.detach(|| {
            let mut status = Ok(());
            for epoch in old.outstanding() {
                let endpoint = self.endpoint.get();
                status = status.and(endpoint.cancel(&epoch.request, epoch.id).map(|_| ()));
                status = status.and(endpoint.retire(&epoch.request, epoch.id).map(|_| ()));
            }
            status
        });
        drop(old);
        result.and(self.endpoint.get().flush_releases(py))
    }

    fn pump(&self, py: Python<'_>, worker: &mut Worker) -> PyResult<()> {
        while let Some(work) = py.detach(|| self.take())? {
            worker.process(py, self, work)?;
            self.endpoint.get().flush_releases(py)?;
            py.detach(|| {
                let mut shared = self.lock();
                shared.processing = false;
                shared.held_batches = 0;
                shared.last_progress = Instant::now();
                shared.record_progress(worker);
                self.changed.notify_all();
            });
        }
        Ok(())
    }
}

#[pymethods]
impl Producer {
    #[new]
    #[pyo3(signature=(endpoint, vllm_config, model_config, extra, processor, capacity=8, *, sender=None))]
    fn new(
        endpoint: Py<Endpoint>,
        vllm_config: &Bound<'_, PyAny>,
        model_config: &Bound<'_, PyAny>,
        extra: &Bound<'_, PyDict>,
        processor: Option<&str>,
        capacity: usize,
        sender: Option<(Py<StageRoute>, usize)>,
    ) -> PyResult<Self> {
        if capacity == 0 {
            return Err(PyValueError::new_err("producer capacity must be positive"));
        }
        let py = extra.py();
        let stage = model_config.getattr("stage_id")?.extract::<u32>()?;
        let parallel = attr(vllm_config, "parallel_config")?;
        let streaming = attr(model_config, "async_chunk")?.is_truthy()?;
        let direct_shm = !extra.contains("runtime_links")?;
        let mut synchronous_terminal = false;
        for axis in ["tensor_parallel_size", "pipeline_parallel_size"] {
            let width = attr(&parallel, axis)?;
            if !width.is_none() && !width.eq(1)? {
                let width = width.extract::<usize>()?;
                if axis == "tensor_parallel_size"
                    && width > 1
                    && sender.as_ref().is_some_and(|(route, rank)| {
                        *rank == 0
                            && route
                                .get()
                                .permits_sender(stage, processor, width, streaming, direct_shm)
                    })
                {
                    synchronous_terminal = true;
                    continue;
                }
                return Err(PyValueError::new_err(
                    "rust_full requires one materializing rank (TP=PP=1)",
                ));
            }
        }
        let session = attr(model_config, "session_mode")?;
        let resumable = streaming
            && (session.is_none() || session.eq("turn")?)
            && attr(model_config, "supports_resumable_speech")?.is_truthy()?;
        let policy = Compiled::select(processor, vllm_config, model_config, extra)?;
        let role = Role {
            stage,
            synchronous_terminal,
            streaming,
            resumable,
            sender: policy.is_some(),
            allows_segments: policy.as_ref().is_none_or(Compiled::allows_segments),
            suppress_client: !streaming && policy.as_ref().is_some_and(Compiled::suppress_client),
            grouped: policy.as_ref().is_some_and(Compiled::grouped),
            drips: policy.as_ref().is_some_and(Compiled::drips),
        };
        if role.drips && role.resumable {
            return Err(PyValueError::new_err(
                "frame-locked duplex cannot defer segment commits",
            ));
        }
        let delivery = endpoint.get().deadline()?.saturating_sub(monotonic()?);
        let processor = policy.as_ref().map(|p| p.processor);
        let worker = Worker::new(py, policy)?;
        Ok(Self {
            endpoint,
            role,
            processor,
            delivery,
            capacity,
            initial: Mutex::new(Some(worker)),
            shared: Mutex::new(Shared::new(capacity)),
            changed: Condvar::new(),
            stopping: AtomicBool::new(false),
            pump_thread: OnceLock::new(),
        })
    }

    fn run(&self, py: Python<'_>) -> PyResult<()> {
        let mut worker = py.detach(|| {
            let mut shared = self.lock();
            // close() may take the worker before the pump publishes its thread.
            // Check stopping while holding the same lock as that handoff so
            // exactly one side acquires the worker and runs release().
            let mut initial = self.initial.lock().unwrap_or_else(|p| p.into_inner());
            if shared.closed || self.stopping.load(Ordering::Acquire) {
                return Ok(None);
            }
            self.pump_thread
                .set(thread::current())
                .map_err(|_| PyRuntimeError::new_err("producer pump already started"))?;
            let worker = initial
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("producer pump already started"))?;
            shared.running = true;
            Ok::<_, PyErr>(Some(worker))
        })?;
        let Some(mut worker) = worker.take() else {
            return Ok(());
        };
        let result = catch_unwind(AssertUnwindSafe(|| self.pump(py, &mut worker)))
            .unwrap_or_else(|_| Err(PyRuntimeError::new_err("rust_full producer panicked")));
        if let Err(error) = &result {
            py.detach(|| self.lock().record_progress(&worker));
            self.poison(py, error.to_string(), None);
        }
        drop(worker);
        result.and(self.release(py))
    }

    fn register_request(&self, py: Python<'_>, request_data: &Bound<'_, PyAny>) -> PyResult<()> {
        let req = request_data.getattr("req_id")?.str()?.to_string();
        let external = attr(request_data, "external_req_id")?;
        let stream = if external.is_truthy()? {
            external.str()?.to_string()
        } else {
            req.clone()
        };
        let request = Request::read(request_data, self.role.stage)?;
        // The inline reply holds exactly one packet for the entire request.
        // Even single-row callbacks can produce audio followed by a marker.
        if (self.role.grouped || self.role.drips) && request.return_data {
            return Err(PyValueError::new_err(
                "grouped streams cannot use the single inline payload slot",
            ));
        }
        if request.resumable && !self.role.allows_segments {
            return Err(PyValueError::new_err(format!(
                "resumable requests are unsupported by {}",
                self.processor.unwrap_or("this policy")
            )));
        }
        self.edit(py, move |shared| {
            let epoch = shared.activate(self.endpoint.get(), req, stream)?;
            match shared.order.register_segment(
                &epoch,
                request.resumable,
                request.generation,
                request.computed == 0,
            ) {
                Registration::Replace => shared.order.command(Command::Register(epoch, request)),
                Registration::ReplayPrefill => shared.order.command(Command::Replay(epoch)),
                Registration::Unchanged => {}
                Registration::TerminalClaimed => {
                    return Err(PyRuntimeError::new_err(
                        "stream terminal already claimed; a new segment requires a fresh stream",
                    ))
                }
            }
            Ok(())
        })
    }

    fn reset_request_checkpoint(
        &self,
        py: Python<'_>,
        req_id: &str,
        target_tokens: usize,
    ) -> PyResult<()> {
        self.edit(py, |shared| {
            if let Some(epoch) = shared.order.current(req_id).cloned() {
                if !shared.order.reopen(&epoch) {
                    return Err(PyRuntimeError::new_err(
                        "cannot reset a claimed stream terminal",
                    ));
                }
                shared
                    .order
                    .command(Command::Reset(epoch, target_tokens, shared.materialized));
            }
            Ok(())
        })
    }

    fn reserve_outputs(&self, py: Python<'_>, req_ids: Vec<String>) -> PyResult<u64> {
        let start = Instant::now();
        let result = py.detach(|| {
            let mut shared = self.lock();
            self.check_open()?;
            shared.check()?;
            self.endpoint.get().check()?;
            if !self.role.sender || req_ids.is_empty() {
                return Ok(0);
            }
            let full = |s: &Shared| s.reserved() >= self.capacity;
            let token = if full(&shared) {
                let owners = shared.order.snapshot(&req_ids);
                while full(&shared) && owners.iter().flatten().any(|e| shared.order.matches(e)) {
                    // Each intervening commit may have its own delivery
                    // deadline. Bound time without progress, not total time
                    // spent waiting for a succession of healthy commands.
                    let idle_since = shared.last_progress.max(start);
                    shared = self.idle_until(
                        shared,
                        idle_since,
                        self.delivery.saturating_add(Duration::from_secs(5)),
                    )?;
                }
                shared.order.reserve_snapshot(req_ids, owners)
            } else {
                shared.order.reserve(req_ids)
            };
            self.notify();
            drop(shared);
            if matches!(token, Ok(id) if id != 0) {
                self.notify_input();
            }
            token.map_err(PyRuntimeError::new_err)
        });
        if let Err(error) = &result {
            self.poison(py, error.to_string(), None);
        }
        result
    }

    fn publish_output(
        &self,
        py: Python<'_>,
        output: &Bound<'_, PyAny>,
        token: u64,
    ) -> PyResult<()> {
        let result = (|| {
            if token != 0 {
                let deadline = self
                    .role
                    .grouped
                    .then(|| self.endpoint.get().deadline())
                    .transpose()?;
                let req_ids = strings(&output.getattr("req_ids")?)?;
                let mut data = Batch::extract(output, &req_ids, self.role.streaming)?;
                data.deadline = deadline;
                let mut batch = Some(data);
                self.edit(py, |shared| {
                    if let Some(data) = batch.as_mut() {
                        shared.materialized =
                            shared.materialized.checked_add(1).ok_or_else(|| {
                                PyRuntimeError::new_err(
                                    "producer materialization counter exhausted",
                                )
                            })?;
                        data.materialized = shared.materialized;
                    }
                    shared
                        .order
                        .publish(token, &req_ids, &mut batch)
                        .map_err(PyRuntimeError::new_err)?;
                    Ok(())
                })?;
            }
            output::clear_aliases(output, self.role.sender, self.role.suppress_client)
        })();
        if let Err(error) = &result {
            self.poison(py, error.to_string(), Some(token));
        }
        result
    }

    /// Called even if host materialization raised before publish_output.
    /// The token check makes a duplicate completion callback harmless.
    fn fail(&self, py: Python<'_>, token: u64, reason: String) {
        self.poison(py, reason, Some(token));
    }

    fn commit_resumable_outputs(&self, py: Python<'_>, commits: &Bound<'_, PyAny>) -> PyResult<()> {
        let commits = commits
            .try_iter()?
            .map(|value| {
                let commit = value?;
                let req = commit.getattr("request_id")?.extract::<String>()?;
                Ok((req, Commit::read(&commit)?))
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.edit(py, |shared| {
            for (req, commit) in commits {
                if let Some(epoch) = shared.order.current(&req).cloned() {
                    if commit.finished
                        && !commit.discard
                        && self.role.sender
                        && self.role.resumable
                        && !shared.order.claim_terminal(&epoch, None)
                    {
                        continue;
                    }
                    shared.order.command(Command::Commit(epoch, commit));
                }
            }
            Ok(())
        })
    }

    fn request_terminal(&self, py: Python<'_>, req_ids: &Bound<'_, PyAny>) -> PyResult<usize> {
        let mut ids = strings(req_ids)?;
        ids.sort_unstable();
        let start = self.role.synchronous_terminal.then(Instant::now);
        let deadline = self
            .role
            .drips
            .then(|| self.endpoint.get().deadline())
            .transpose()?;
        let (count, wait) = self.edit_until(py, start, |shared| {
            let mut terminals = Vec::new();
            let mut wait = Vec::new();
            for req in ids {
                let mut prewarmed = None;
                // A receiver can start a successor stream before an old
                // producer's last host copy has returned. Check the endpoint
                // first; a claimed receiver-only terminal supersedes that copy.
                let receiver = if self.role.synchronous_terminal {
                    None // A validated TP sender has no inbound edge.
                } else {
                    self.endpoint.get().prewarmed(&req)?
                };
                if let Some((id, stream, client, skip)) = receiver {
                    if let Some(previous) = shared.order.current(&req).cloned() {
                        shared.order.invalidate(&previous);
                    }
                    let epoch = Epoch {
                        request: req.as_str().into(),
                        stream: stream.into(),
                        id,
                    };
                    shared.open(&epoch)?;
                    prewarmed = Some((client, skip));
                }
                if let Some((epoch, revision)) = shared.order.terminal(&req) {
                    terminals.push(Terminal {
                        epoch,
                        revision,
                        prewarmed,
                    });
                }
                if self.role.synchronous_terminal {
                    if let Some((epoch, revision)) = shared.order.closing(&req) {
                        wait.push((epoch.clone(), revision));
                    }
                }
            }
            let n = terminals.len();
            if n != 0 {
                shared.order.command(Command::Terminal(terminals, deadline));
            }
            Ok((n, wait))
        })?;
        if let Some(start) = start.filter(|_| !wait.is_empty()) {
            // MP drains signals on this scheduler step. Wait only for these
            // exact terminals, including one claimed by a prior invocation.
            py.detach(|| {
                self.bounded_wait(start, self.delivery, |s| {
                    wait.iter().all(|(epoch, revision)| {
                        s.order.closing(&epoch.request) != Some((epoch, *revision))
                    })
                })
                .map(drop)
            })?;
        }
        Ok(count)
    }

    fn abort_requests(&self, py: Python<'_>, req_ids: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.stopping.load(Ordering::Acquire) || self.endpoint.get().check().is_err() {
            return Ok(());
        }
        let ids = strings(req_ids)?;
        py.detach(|| {
            let mut shared = self.lock();
            for req in ids {
                if let Some(epoch) = shared.order.current(&req).cloned() {
                    self.endpoint.get().cancel(&req, epoch.id)?;
                    shared.order.invalidate(&epoch);
                    if let Some(event) = shared.signals.get_mut(&req) {
                        event.returned = None;
                        if event.failure.is_none() {
                            self.endpoint.get().consume_signal(&req, event.epoch, false);
                            shared.signals.remove(&req);
                        }
                    }
                }
                // A same-id prewarmed receiver can already belong to a
                // different epoch. This is a no-op for producer-owned slots.
                self.endpoint.get().cancel_receiver(&req)?;
            }
            self.notify();
            drop(shared);
            self.notify_input();
            Ok::<_, PyErr>(())
        })?;
        self.endpoint.get().flush_releases(py)
    }

    fn drain_failures(&self, py: Python<'_>) -> HashMap<String, (usize, String)> {
        py.detach(|| {
            self.lock()
                .drain(self.endpoint.get(), |event| event.failure.take())
        })
    }

    fn drain_stage_payloads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let returned = py.detach(|| {
            self.lock()
                .drain(self.endpoint.get(), |event| event.returned.take())
        });
        let result = PyDict::new(py);
        for (req, data) in returned {
            result.set_item(req, PyBytes::new(py, &data))?;
        }
        Ok(result)
    }

    #[pyo3(signature=(timeout=None))]
    fn drain_outputs(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<()> {
        let start = Instant::now();
        self.check_open()?;
        if let Some(timeout) = timeout {
            let budget = Duration::try_from_secs_f64(timeout)
                .map_err(|_| PyValueError::new_err("invalid producer drain timeout"))?;
            return py.detach(|| {
                self.bounded_wait(start, budget, |s| s.order.pending() == 0 && !s.processing)
                    .map(drop)
            });
        }
        let result = py.detach(|| {
            let mut shared = self.lock();
            shared.check()?;
            let count = u32::try_from(shared.order.pending())
                .unwrap_or(u32::MAX)
                .saturating_add(1);
            let budget = self
                .delivery
                .saturating_mul(count)
                .saturating_add(Duration::from_secs(5));
            while shared.order.pending() > 0 || shared.processing {
                shared = self.idle_until(shared, start, budget)?;
            }
            self.endpoint.get().check()
        });
        if let Err(error) = &result {
            self.poison(py, error.to_string(), None);
        }
        result
    }

    fn check(&self, py: Python<'_>) -> PyResult<()> {
        self.check_open()?;
        py.detach(|| {
            self.lock().check()?;
            self.endpoint.get().check()
        })
    }

    fn fault(&self, py: Python<'_>) -> Option<String> {
        py.detach(|| self.lock().fault.clone())
    }

    fn stats(&self, py: Python<'_>) -> HashMap<&'static str, usize> {
        py.detach(|| {
            let s = self.lock();
            let mut stats = HashMap::from([
                ("active", s.order.active().count()),
                ("queued", s.order.pending()),
                ("reserved", s.reserved()),
                ("processing", usize::from(s.processing)),
                ("pending_commits", s.pending_commits),
                ("withheld_full_payloads", s.withheld),
                ("encoded", s.encoded),
                ("request_errors", s.request_errors),
                ("waiters", s.waiters),
                ("running", usize::from(s.running)),
                (
                    "closed",
                    usize::from(s.closed || self.stopping.load(Ordering::Acquire)),
                ),
                ("fault", usize::from(s.fault.is_some())),
            ]);
            stats.extend(s.counts.pairs());
            stats
        })
    }

    /// Nonblocking even on sink reentry. The Python thread owner joins the
    /// two pumps after signalling close. Drain explicitly for a graceful stop.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.stopping.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        py.detach(|| self.endpoint.get().stop_senders());
        self.notify_input();
        self.notify();
        if self.pump_thread.get().is_none() {
            let initial = py.detach(|| {
                self.initial
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
            });
            if let Some(worker) = initial {
                drop(worker);
                self.release(py)?;
            }
        }
        Ok(())
    }
}
