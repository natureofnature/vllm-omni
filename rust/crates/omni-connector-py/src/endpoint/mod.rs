// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One bidirectional rust_full stage. Native callers use the same endpoint as
//! the model-facing PyO3 methods. Only the receive pump consumes runtime events.

mod config;
mod install;
mod lifecycle;
mod receive;
mod send;

pub(crate) use send::{Decision, Delivery, Progress, Window};

use crate::provider::ordered::{Bindings, DirectShm};
use crate::receiver::{Receiver, Signals};
use crate::{parse_deadline, Backend};
use config::Config;
use lifecycle::Registry;
use omni_connector_runtime::Runtime;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

#[derive(Default)]
struct Stats {
    submitted: AtomicU64,
    authorized: AtomicU64,
    decoded: AtomicU64,
    sent: AtomicU64,
    received: AtomicU64,
    stale: AtomicU64,
    send_errors: AtomicU64,
    recv_errors: AtomicU64,
    cleanup_errors: AtomicU64,
    stalls: AtomicU64,
    stall_ns: AtomicU64,
}

#[derive(Default)]
struct Wake {
    callback: Option<Py<PyAny>>,
    pending: bool,
}

// Rust drops fields in declaration order. A finalizer may synchronously
// call peek(), counters() or another Python API, so unlock before decref.
struct ReceiveGuard<'a> {
    data: MutexGuard<'a, Receiver>,
    held: Vec<Py<PyAny>>,
}

impl std::ops::Deref for ReceiveGuard<'_> {
    type Target = Receiver;
    fn deref(&self) -> &Receiver {
        &self.data
    }
}

impl std::ops::DerefMut for ReceiveGuard<'_> {
    fn deref_mut(&mut self) -> &mut Receiver {
        &mut self.data
    }
}

#[pyclass(frozen)]
pub(crate) struct Endpoint {
    config: Config,
    engine: Runtime,
    providers: Option<Bindings>,
    direct_shm: DirectShm,
    registry: Mutex<Registry>,
    receiver: Mutex<Receiver>,
    sender: send::Writer,
    wakeup: Mutex<Wake>,
    started: AtomicBool,
    stats: Stats,
    installs: install::Installs,
}

impl Endpoint {
    // A tensor operation in finish() can release the GIL while holding this
    // lock. Neither wait for it attached nor reacquire the GIL with it held.
    fn rx(&self, py: Python<'_>) -> ReceiveGuard<'_> {
        let data = loop {
            match self.receiver.try_lock() {
                Ok(guard) => break guard,
                Err(TryLockError::Poisoned(error)) => break error.into_inner(),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(lock(&self.receiver))),
            }
        };
        let mut guard = ReceiveGuard {
            data,
            held: Vec::new(),
        };
        let state = lock(&self.registry);
        if state.closed {
            drop(state);
            guard.data.protect_all(py, &mut guard.held);
            guard.discard_all();
        } else if state.stopping_senders {
            let cancelled: Vec<_> = state
                .current
                .iter()
                .filter(|(_, a)| a.producer && a.cancelled)
                .map(|(req, _)| req.clone())
                .collect();
            drop(state);
            for req in cancelled {
                guard.data.protect(py, &req, &mut guard.held);
                guard.withdraw(&req);
            }
        }
        guard
    }

    pub(crate) fn wake(&self, py: Python<'_>) -> PyResult<()> {
        let callback = {
            let mut wake = lock(&self.wakeup);
            if lock(&self.registry).closed {
                return Ok(());
            }
            let Some(callback) = &wake.callback else {
                wake.pending = true;
                return Ok(());
            };
            callback.clone_ref(py)
        };
        // A scheduler sink can synchronously drain, pop or close the endpoint.
        if let Err(error) = callback.call0(py) {
            self.fence(py, &format!("scheduler wake failed: {error}"));
            return Err(error);
        }
        Ok(())
    }

    fn check_hosts(&self) -> PyResult<()> {
        if let Some(providers) = &self.providers {
            providers.check()?;
        }
        Ok(())
    }

    fn check_admission(&self) -> PyResult<()> {
        self.check_hosts()?;
        #[cfg(feature = "control-zmq")]
        if let Some(providers) = &self.providers {
            providers.require_peers()?;
        }
        Ok(())
    }

    fn fence(&self, py: Python<'_>, reason: &str) -> bool {
        {
            let mut rx = self.rx(py);
            let mut registry = lock(&self.registry);
            if registry.fault.is_some() || registry.closed {
                return false;
            }
            registry.fault = Some(reason.to_owned());
            drop(registry);
            rx.data.protect_staged(py, &mut rx.held);
            rx.quarantine(reason);
        }
        let budget = if let Some(providers) = &self.providers {
            // A timed-out SDK call still owns its ticket and can be stalled
            // indefinitely. Fence now and leave joining to explicit close.
            providers.seal();
            Duration::ZERO
        } else {
            Duration::from_secs(5)
        };
        py.detach(|| self.engine.close(budget));
        true
    }

    pub(crate) fn quarantine(&self, py: Python<'_>, reason: &str) {
        if self.fence(py, reason) {
            // Preserve the originating pump exception even if notification
            // itself fails. The original fault remains available via check().
            let _ = self.wake(py);
        }
    }

    /// Both direct pop and the runner's bulk handoff consume exactly one
    /// visible row. The optional owner check follows any wait for the lock.
    fn take_payload(
        &self,
        py: Python<'_>,
        req: &str,
        validate: impl FnOnce() -> PyResult<bool>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let mut rx = self.rx(py);
        if !validate()? {
            return Ok(None);
        }
        let payload = rx.pop(py, req)?;
        let rearm = self.arm(&mut rx, req);
        drop(rx);
        // Reporting a failed next operation must not undo the handoff.
        match rearm {
            Ok(false) => {}
            Ok(true) => {
                // wake() already fences a broken sink and retains its fault.
                let _ = self.wake(py);
            }
            Err(error) => self.quarantine(py, &error.to_string()),
        }
        Ok(payload)
    }

    fn transition(
        &self,
        py: Python<'_>,
        req: &str,
        update: impl FnOnce(&mut Receiver),
    ) -> PyResult<()> {
        let mut rx = self.rx(py);
        rx.data.protect(py, req, &mut rx.held);
        update(&mut rx);
        let failed = self.arm(&mut rx, req)?;
        drop(rx);
        if failed {
            self.wake(py)?;
        }
        Ok(())
    }
}

type Encoded = (String, u64, String, Vec<u8>, Option<f64>);
type Outcome = (&'static str, Option<String>);

#[pymethods]
impl Endpoint {
    #[new]
    #[pyo3(signature=(stage,model_mode,async_chunk,extra,max_active,*,resumable=false,pending_generation=false,input_wait_timeout_s=0.0,route=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        stage: u32,
        model_mode: &str,
        async_chunk: bool,
        extra: &Bound<'_, PyDict>,
        max_active: usize,
        resumable: bool,
        pending_generation: bool,
        input_wait_timeout_s: f64,
        route: Option<Py<crate::policy::StageRoute>>,
    ) -> PyResult<Self> {
        let config = Config::parse(stage, async_chunk, extra, max_active, input_wait_timeout_s)?;
        let links = extra.get_item("runtime_links")?;
        let direct_shm = match (&links, &route) {
            (None, Some(route)) => DirectShm::new(route.get(), &config.scope, config.atomic),
            _ => DirectShm::default(),
        };
        let mut receiver = Receiver::new(
            py,
            stage,
            async_chunk,
            model_mode,
            resumable,
            pending_generation,
            route,
        )?;
        let (engine, providers) = match links {
            Some(links) => {
                let (engine, bindings) = Bindings::open(
                    py,
                    stage,
                    &config.scope,
                    (config.send_slots, config.recv_slots),
                    links.cast::<PyDict>()?,
                    (async_chunk, model_mode),
                )?;
                receiver.host_fault = Some(bindings.fault_signal());
                (engine, Some(bindings))
            }
            None => (
                py.detach(|| {
                    let backend = Backend::new(&config.scope, stage, config.atomic, true)?;
                    Runtime::new(backend, config.send_slots, config.recv_slots)
                })?,
                None,
            ),
        };
        Ok(Self {
            config,
            engine,
            providers,
            direct_shm,
            registry: Mutex::default(),
            receiver: Mutex::new(receiver),
            sender: send::Writer::default(),
            wakeup: Mutex::default(),
            started: AtomicBool::new(false),
            stats: Stats::default(),
            installs: install::Installs::default(),
        })
    }

    fn report(&self) -> (u32, &'static str, &str, bool) {
        (
            self.config.stage,
            "rust_full",
            &self.config.scope,
            self.config.atomic,
        )
    }

    fn counters(&self) -> HashMap<&'static str, u64> {
        let state = lock(&self.registry);
        HashMap::from([
            ("submitted", self.stats.submitted.load(Relaxed)),
            ("authorized", self.stats.authorized.load(Relaxed)),
            ("decoded", self.stats.decoded.load(Relaxed)),
            ("sent", self.stats.sent.load(Relaxed)),
            ("received", self.stats.received.load(Relaxed)),
            ("send_errors", self.stats.send_errors.load(Relaxed)),
            ("recv_errors", self.stats.recv_errors.load(Relaxed)),
            ("cleanup_errors", self.stats.cleanup_errors.load(Relaxed)),
            ("stalls", self.stats.stalls.load(Relaxed)),
            ("stall_ns", self.stats.stall_ns.load(Relaxed)),
            ("discarded_claims", self.engine.discarded_claims()),
            ("stale", self.stats.stale.load(Relaxed)),
            ("sequence", state.sequence),
            ("active", state.current.len() as u64),
            ("retiring", state.retiring.len() as u64),
            ("deferred_releases", state.releases.len() as u64),
            ("closed", u64::from(state.closed)),
            ("quarantined", u64::from(state.fault.is_some())),
        ])
    }

    pub(crate) fn check(&self) -> PyResult<()> {
        self.check_hosts()?;
        lock(&self.registry).check()
    }

    fn providers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match &self.providers {
            Some(providers) => providers.report(py),
            None => self.direct_shm.report(py),
        }
    }

    /// Startup-only evidence for an ordered worker → diffusion handoff.
    /// Read the physical route and mode from the running sender.
    fn worker_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.check()?;
        let edge = self
            .providers(py)?
            .get_item("outbound")?
            .ok_or_else(|| PyRuntimeError::new_err("missing outbound provider"))?
            .cast_into::<PyDict>()?;
        edge.set_item("scope", &self.config.scope)?;
        edge.set_item("async_chunk", self.config.streaming)?;
        Ok(edge)
    }

    #[cfg(feature = "control-zmq")]
    fn authorize_peer(&self, py: Python<'_>, receipt: &Bound<'_, PyDict>) -> PyResult<()> {
        self.check()?;
        self.providers
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("missing ordered provider"))?
            .authorize(py, receipt)?;
        self.check()
    }

    fn set_sink(&self, py: Python<'_>, callback: Option<Py<PyAny>>) -> PyResult<()> {
        if let Some(callback) = &callback {
            if !callback.bind(py).is_callable() {
                return Err(PyTypeError::new_err("expected a callable wake sink"));
            }
        }
        let (old, pending) = {
            let mut wake = lock(&self.wakeup);
            if callback.is_some() && lock(&self.registry).closed {
                return Err(PyRuntimeError::new_err("rust_full endpoint is closed"));
            }
            let old = std::mem::replace(&mut wake.callback, callback);
            let pending = wake.callback.is_some() && std::mem::take(&mut wake.pending);
            (old, pending)
        };
        drop(old);
        if pending {
            self.wake(py)?;
        }
        Ok(())
    }

    /// Called once by the worker's non-daemon event thread.
    fn run(&self, py: Python<'_>) -> PyResult<()> {
        if self.started.swap(true, Relaxed) {
            return Err(PyRuntimeError::new_err(
                "rust_full receive pump already started",
            ));
        }
        let result = catch_unwind(AssertUnwindSafe(|| self.pump(py)))
            .unwrap_or_else(|_| Err(PyRuntimeError::new_err("native receive pump panicked")));
        if let Err(error) = &result {
            self.quarantine(py, &error.to_string());
        }
        result
    }

    #[pyo3(signature=(req,stream,client=0,inline=None))]
    fn register(
        &self,
        py: Python<'_>,
        req: &str,
        stream: &str,
        client: i64,
        inline: Option<&[u8]>,
    ) -> PyResult<u64> {
        self.register_input(py, req, stream, client, inline)
    }

    fn epoch(&self, req: &str) -> Option<u64> {
        lock(&self.registry).current.get(req).map(|a| a.epoch)
    }

    fn stream(&self, py: Python<'_>, req: &str) -> Option<(String, i64)> {
        self.rx(py).stream(req)
    }

    fn resume(&self, py: Python<'_>, req: &str) -> PyResult<()> {
        self.transition(py, req, |rx| rx.resume(req))
    }

    fn hold(&self, py: Python<'_>, req: &str, pending: bool) -> PyResult<()> {
        self.transition(py, req, |rx| rx.hold(req, pending))
    }

    fn peek(&self, py: Python<'_>, req: &str) -> Option<Py<PyDict>> {
        self.rx(py).peek(py, req)
    }

    fn pop(&self, py: Python<'_>, req: &str) -> PyResult<Option<Py<PyDict>>> {
        self.take_payload(py, req, || Ok(true))
    }

    fn install_payloads<'py>(
        &self,
        rows: Vec<(String, usize)>,
        indices: &Bound<'py, PyDict>,
        buffers: &Bound<'py, PyList>,
        gpu_keys: &Bound<'py, PyAny>,
    ) -> PyResult<()> {
        self.installs.batch(self, rows, indices, buffers, gpu_keys)
    }

    fn install_counts(&self) -> HashMap<&'static str, u64> {
        self.installs.counts()
    }

    fn full_inputs(&self, py: Python<'_>) -> PyResult<Option<Py<PyDict>>> {
        let mut rx = self.rx(py);
        let before = rx.failure_count();
        rx.data.protect_staged(py, &mut rx.held);
        let results = rx.full_inputs(py)?;
        if lock(&self.registry).closed {
            drop(rx);
            return Ok(None);
        }
        let failures = rx.failure_count() - before;
        drop(rx);
        if failures != 0 {
            self.stats.recv_errors.fetch_add(failures as u64, Relaxed);
            // A broken sink is already fenced. Preserve every valid sibling.
            let _ = self.wake(py);
        }
        Ok(results)
    }

    fn drain(&self, py: Python<'_>) -> PyResult<Signals> {
        let mut rx = self.rx(py);
        let mut output = rx.drain();
        let mut fault = None;
        for id in output.0.iter().chain(output.2.keys()) {
            if let Err(error) = self.arm(&mut rx, id) {
                fault = Some(error);
                break;
            }
        }
        if rx.failure_count() != 0 {
            output.4.extend(rx.drain().4);
        }
        drop(rx);
        if let Some(error) = fault {
            self.quarantine(py, &error.to_string());
        }
        Ok(output)
    }

    fn release(&self, py: Python<'_>, stream: &str) -> PyResult<usize> {
        self.release_stream(py, stream)
    }

    #[pyo3(name = "activate")]
    fn activate_py(&self, py: Python<'_>, req: &str, stream: &str) -> PyResult<u64> {
        py.detach(|| self.activate(req, stream))
    }

    #[pyo3(name = "cancel")]
    fn cancel_py(&self, py: Python<'_>, req: &str, epoch: u64) -> PyResult<bool> {
        py.detach(|| self.cancel(req, epoch))
    }

    #[pyo3(name = "retire")]
    fn retire_py(&self, py: Python<'_>, req: &str, epoch: u64) -> PyResult<bool> {
        let result = py.detach(|| self.retire(req, epoch))?;
        self.flush_releases(py)?;
        Ok(result)
    }

    #[pyo3(name = "cancel_receiver")]
    fn cancel_receiver_py(&self, py: Python<'_>, req: &str) -> PyResult<bool> {
        let result = py.detach(|| self.cancel_receiver(req))?;
        self.flush_releases(py)?;
        Ok(result)
    }

    #[pyo3(name = "prewarmed")]
    fn prewarmed_py(
        &self,
        py: Python<'_>,
        req: &str,
    ) -> PyResult<Option<(u64, String, usize, bool)>> {
        py.detach(|| self.prewarmed(req))
    }

    /// The standalone binding accepts encoded frames. The native producer
    /// uses deliver() directly with the encoder's owned Vec and no PyBytes.
    #[pyo3(name = "deliver")]
    fn deliver_py(&self, py: Python<'_>, items: Vec<Encoded>) -> PyResult<Vec<Outcome>> {
        let deadline = self.deadline()?;
        let batch = items
            .into_iter()
            .map(|(req, epoch, key, data, when)| {
                Ok(Delivery {
                    req,
                    epoch,
                    key,
                    data,
                    deadline: parse_deadline(when)?.unwrap_or(deadline),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(self
            .deliver(py, batch)?
            .into_iter()
            .map(|decision| match decision {
                Decision::Delivered => ("delivered", None),
                Decision::Skipped => ("skipped", None),
                Decision::Failed(error) => ("failed", Some(error)),
            })
            .collect())
    }

    #[pyo3(name = "quarantine")]
    fn quarantine_py(&self, py: Python<'_>, reason: &str) {
        self.quarantine(py, reason);
    }

    /// Fence a producer without taking a receiver lock held by a model.
    pub(crate) fn stop_senders(&self) {
        let mut state = lock(&self.registry);
        if state.closed || state.stopping_senders {
            return;
        }
        state.stopping_senders = true;
        for active in state
            .current
            .values_mut()
            .filter(|a| a.producer && !a.cancelled)
        {
            active.cancelled = true;
            self.engine
                .cancel(&active.stream, lifecycle::tag(&active.stream));
        }
    }

    #[pyo3(signature=(timeout=5.0))]
    fn close(&self, py: Python<'_>, timeout: f64) -> PyResult<&'static str> {
        let start = Instant::now();
        let timeout = parse_deadline(Some(timeout))?.unwrap();
        if let Some(providers) = &self.providers {
            // Reject an SDK callback before it can wait on its own ticket.
            providers.ensure_not_current(py)?;
        }
        // Fence admission and unhook the sink before waiting for a receiver
        // that may be inside torch. The same budget covers all shutdown work.
        lock(&self.registry).closed = true;
        self.set_sink(py, None)?;
        if let Some(providers) = &self.providers {
            providers.seal();
        }
        let stopped = py.detach(|| {
            // Backend teardown cleans every tracked inode, including active
            // streams with deferred release and commits racing this close.
            let status = self.engine.close(timeout.saturating_sub(start.elapsed()));
            loop {
                match self.receiver.try_lock() {
                    Ok(mut rx) => rx.discard_all(),
                    Err(TryLockError::Poisoned(error)) => error.into_inner().discard_all(),
                    Err(TryLockError::WouldBlock) => {
                        let remaining = timeout.saturating_sub(start.elapsed());
                        if remaining.is_zero() {
                            return false;
                        }
                        std::thread::sleep(remaining.min(Duration::from_millis(1)));
                        continue;
                    }
                }
                return status == "clean";
            }
        });
        let drained = match &self.providers {
            Some(providers) => providers.join(py, timeout.saturating_sub(start.elapsed()))?,
            None => true,
        };
        let mut state = lock(&self.registry);
        state.current.clear();
        state.retiring.clear();
        state.releases.clear();
        if !stopped || !drained {
            state
                .fault
                .get_or_insert_with(|| "rust_full shutdown timed out".to_owned());
        }
        Ok(if state.fault.is_some() {
            "quarantined"
        } else if self.providers.as_ref().is_some_and(Bindings::retained) {
            "retained_until_exit"
        } else {
            "clean"
        })
    }
}
