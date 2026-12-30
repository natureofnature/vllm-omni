// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Bounded, interpreter-registered owner. The listener has no Python
//! state. No queue lock extends across a control or SDK operation.
use super::{
    config::Config,
    memory::Memory,
    release::Releases,
    request::{Failure, Output, Read, ReadResult},
    sdk::Engine,
};
use omni_connector_runtime::control::{
    identifier,
    read::{Credential, Peer, Sources},
    transfer::{Arena, Lease},
    Channel, Listener,
};
use pyo3::{
    exceptions::{PyBlockingIOError, PyRuntimeError},
    prelude::*,
    types::PyDict,
};
use std::{
    collections::{HashMap, VecDeque},
    io,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Relaxed, Release},
        },
        mpsc, Arc, Condvar, Mutex, OnceLock, Weak,
    },
    time::{Duration, Instant},
};

struct Pending {
    read: Arc<Read>,
    caller_done: bool,
    worker_done: bool,
}

#[derive(Default)]
struct Queue {
    entries: HashMap<String, Pending>,
    ready: VecDeque<Arc<Read>>,
}

pub(super) struct Service {
    pub cfg: Config,
    pub epoch: String,
    pub pool: Arc<Arena>,
    pub sources: OnceLock<Arc<Sources>>,
    pub peer: OnceLock<Peer>,
    pub ordered: bool,
    pub memory: OnceLock<Weak<Memory>>,
    queue: Mutex<Queue>,
    wake: Condvar,
    pub stopping: AtomicBool,
    pub failed: AtomicBool,
    pub joined: AtomicBool,
    pub reads: AtomicU64,
    pub verified: AtomicU64,
    pub pending_releases: AtomicU64,
    pub lost_release: AtomicU64,
    retained: Mutex<Option<Arc<Lease>>>,
}

pub(super) struct Caller<'a> {
    pub op: Arc<Read>,
    service: &'a Service,
}
impl Drop for Caller<'_> {
    fn drop(&mut self) {
        self.service.retire(&self.op, false)
    }
}

fn fail(error: impl ToString) -> Failure {
    Failure::Terminal(error.to_string())
}

impl Service {
    fn queue(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn pending(&self) -> usize {
        self.queue().entries.len()
    }

    pub fn enqueue(&self, op: Arc<Read>) -> PyResult<Caller<'_>> {
        let mut queue = self.queue();
        if !op.observe() {
            return Err(PyRuntimeError::new_err(
                "native KV READ cancelled before admission",
            ));
        }
        if self.stopping.load(Acquire) || self.cfg.sender {
            return Err(PyRuntimeError::new_err("READ receiver not available"));
        }
        if queue.entries.len() >= self.cfg.slots || queue.entries.contains_key(&op.key) {
            return Err(PyBlockingIOError::new_err(
                "READ key pending or work queue full",
            ));
        }
        queue.ready.push_back(op.clone());
        queue.entries.insert(
            op.key.clone(),
            Pending {
                read: op.clone(),
                caller_done: false,
                worker_done: false,
            },
        );
        self.wake.notify_one();
        Ok(Caller { op, service: self })
    }

    fn retire(&self, op: &Arc<Read>, worker: bool) {
        let mut queue = self.queue();
        // The caller can expire while the owner is blocked in a previous
        // SDK call. Withdraw a still-queued read under the dispatch lock.
        if !worker {
            if let Some(at) = queue.ready.iter().position(|item| Arc::ptr_eq(item, op)) {
                queue.ready.remove(at);
                queue.entries.remove(&op.key);
                return;
            }
        }
        let Some(job) = queue
            .entries
            .get_mut(&op.key)
            .filter(|p| Arc::ptr_eq(&p.read, op))
        else {
            return;
        };
        if worker {
            job.worker_done = true
        } else {
            job.caller_done = true
        }
        if job.worker_done && job.caller_done {
            queue.entries.remove(&op.key);
        }
    }

    pub fn abandon(&self, key: &str) {
        if let Some(job) = self.queue().entries.get(key) {
            job.read.cancel()
        }
    }

    fn next(&self) -> Option<Arc<Read>> {
        let queue = self.queue();
        let (mut queue, _) = self
            .wake
            .wait_timeout_while(queue, Duration::from_millis(10), |q| {
                q.ready.is_empty() && !self.stopping.load(Acquire)
            })
            .unwrap_or_else(|e| e.into_inner());
        queue.ready.pop_front()
    }

    pub fn stop(&self) {
        self.stopping.store(true, Release);
        if let Some(table) = self.sources.get() {
            table.close();
        }
        let pending = {
            let mut queue = self.queue();
            for entry in queue.entries.values() {
                entry.read.cancel()
            }
            std::mem::take(&mut queue.ready)
        };
        self.wake.notify_all();
        for op in pending {
            self.retire(&op, true)
        }
    }

    pub fn poison(&self) {
        self.failed.store(true, Release);
        self.stop()
    }

    fn hold(&self, lease: Arc<Lease>, error: impl ToString) -> Failure {
        self.failed.store(true, Release);
        *self.retained.lock().unwrap_or_else(|e| e.into_inner()) = Some(lease);
        fail(error)
    }

    fn run_read(
        &self,
        py: Python<'_>,
        peer: &Peer,
        engine: &mut Engine,
        op: &Read,
        releases: &mut Releases,
    ) -> ReadResult {
        if !op.active() {
            return Ok(None);
        }
        let control = || op.end.min(Instant::now() + self.cfg.control);
        // Only the read-only discovery probe may outlive a *local*
        // attempt. Its single owner holds the entry through completion.
        // Never extend the runtime credit or the deadline for CLAIM.
        let (discovery_end, full_budget) = match &op.access {
            super::request::Access::Ordered { deadline, .. } => {
                let now = Instant::now();
                let remaining = deadline
                    .saturating_sub(omni_connector_runtime::transport::monotonic().map_err(fail)?);
                (
                    now + remaining.min(self.cfg.control),
                    remaining >= self.cfg.control,
                )
            }
            _ => (control(), false),
        };
        let offer = match py.detach(|| peer.discover(&op.wire, discovery_end)) {
            Ok(Some(offer)) => offer,
            Ok(None) => return Ok(None),
            Err(e) if !full_budget && e.kind() == io::ErrorKind::TimedOut => return Ok(None),
            Err(e) if self.ordered => {
                // A truncated request budget cannot establish peer loss.
                // A full control timeout or invalid proof ends the lane.
                self.stopping.store(true, Release);
                return Err(fail(e));
            }
            Err(e) => return Err(fail(e)),
        };
        if !op.active() {
            return Ok(None);
        }
        if let super::request::Access::Ordered { expected, .. } = &op.access {
            if offer.raw
                || offer.size > crate::codec::MAX_FRAME_BYTES
                || expected.is_some_and(|n| n != offer.size)
            {
                return Err(fail("invalid ordered READ frame envelope"));
            }
        }
        if op.receipt.as_ref().is_some_and(|v| *v != offer) {
            return Err(fail("READ receipt does not match the live generation"));
        }
        let storage = self.pool.allocate(offer.size).map_err(|e| {
            if e.kind() == io::ErrorKind::WouldBlock {
                Failure::Busy
            } else {
                fail(e)
            }
        })?;
        if let Err(error) = engine.memory().guard(py, &storage) {
            return Err(self.hold(storage, error));
        }
        let claim = peer.prepare(offer).map_err(fail)?;
        let live = || self.cfg.xgmi_hip.is_none() || crate::xgmi::live();
        if !live() || !op.begin_claim() {
            return Ok(None);
        }
        let mut sent = false;
        let remote = match py.detach(|| peer.acquire(&claim, control(), &mut sent)) {
            Ok(region) => region,
            Err(error) => {
                if sent {
                    releases.schedule(self, claim)
                } else {
                    // No send or an authenticated refusal. Preserve the
                    // error, but do not account for a nonexistent claim.
                    op.declined();
                }
                return Err(fail(error));
            }
        };
        if !op.active() {
            releases.schedule(self, claim);
            return Err(fail("READ cancelled after remote claim"));
        }
        if let Err(error) = engine.prepare(py, &self.cfg.origin, &claim.offer.producer, &remote) {
            releases.schedule(self, claim);
            return Err(self.hold(storage, error));
        }

        let mut submitted = false;
        let result = engine.read(py, &self.cfg, &storage, &remote, op.end, || {
            submitted = !self.stopping.load(Acquire) && live() && op.submit();
            if submitted {
                self.reads.fetch_add(1, Relaxed);
            }
            submitted
        });
        if !submitted {
            releases.schedule(self, claim);
            return match result {
                Ok(_) => Err(fail("device READ revoked before submission")),
                Err(error) => Err(self.hold(storage, error)),
            };
        }
        if let Err(error) = result {
            return Err(self.hold(storage, error));
        }
        let offer = &claim.offer;
        let value =
            match engine
                .memory()
                .verified(py, &storage, &offer.digest, offer.raw, op.managed)
            {
                Ok(value) => value,
                Err(error) => return Err(self.hold(storage, error)),
            };
        self.verified.fetch_add(1, Relaxed);
        drop(storage);
        let output = Output {
            value,
            raw: offer.raw,
            size: offer.size,
        };
        releases.schedule(self, claim);
        Ok(Some(output))
    }

    fn run(
        &self,
        py: Python<'_>,
        main: &Bound<'_, PyAny>,
        engine: &mut Engine,
        listener: Option<&Listener>,
        peer: Option<&Peer>,
    ) -> PyResult<()> {
        let mut reap = Instant::now();
        let mut releases = Releases::default();
        while !self.stopping.load(Acquire) && !self.failed.load(Acquire) {
            if !main.call_method0("is_alive")?.is_truthy()? {
                break;
            }
            if listener.is_some_and(|l| !l.is_running()) {
                return Err(PyRuntimeError::new_err(
                    "device READ control listener stopped",
                ));
            }
            if let Some(source) = self.sources.get().filter(|_| Instant::now() >= reap) {
                source.reap(Instant::now());
                reap = Instant::now() + Duration::from_millis(50);
            }
            if let Some(remote) = peer {
                py.detach(|| releases.progress(self, remote));
                if self.ordered && self.lost_release.load(Acquire) != 0 {
                    self.stop();
                    break;
                }
                if releases.full(self) {
                    py.detach(|| std::thread::sleep(Duration::from_millis(5)));
                    continue;
                }
            }
            if let Some(op) = py.detach(|| self.next()) {
                let result = self.run_read(
                    py,
                    peer.ok_or_else(|| PyRuntimeError::new_err("missing READ peer"))?,
                    engine,
                    &op,
                    &mut releases,
                );
                // Retire the SDK slot before waking the caller. Its own
                // entry remains authoritative through decode and return.
                self.retire(&op, true);
                op.finish(result);
            }
        }
        if let Some(remote) = peer {
            self.stop();
            py.detach(|| releases.drain(self, remote));
        }
        Ok(())
    }
}
#[pyclass(frozen)]
struct Worker {
    service: Arc<Service>,
    auth: Credential,
    main: Py<PyAny>,
    ready: mpsc::SyncSender<PyResult<()>>,
}

impl Worker {
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        let srv = &self.service;
        let cfg = &srv.cfg;
        let credential = self.auth.clone();
        let (mut engine, registration) = Engine::open(py, cfg, &srv.epoch)?;
        let mut listener = if cfg.sender {
            let source = Sources::with_binding(
                credential,
                srv.epoch.clone(),
                registration,
                srv.pool.clone(),
                srv.ordered,
            )?;
            let channel = Channel::default();
            let control = source.clone();
            let xgmi = cfg.xgmi_hip.is_some();
            let opened = py.detach(|| {
                channel.listen(&cfg.host, cfg.port, move |frame| {
                    control.respond_if(frame, || !xgmi || crate::xgmi::expose())
                })
            });
            let port = match opened {
                Ok(port) => port,
                Err(err) => {
                    engine.close(py)?;
                    return Err(err.into());
                }
            };
            let _ = srv.sources.set(source);
            Some(port)
        } else {
            let remote =
                Peer::with_receiver(credential, cfg.origin.clone(), cfg.port, srv.epoch.clone())?;
            let _ = srv.peer.set(remote);
            None
        };
        let _ = srv.memory.set(Arc::downgrade(engine.memory()));
        if self.ready.try_send(Ok(())).is_err() {
            srv.stop()
        }
        let result = srv.run(
            py,
            self.main.bind(py),
            &mut engine,
            listener.as_ref(),
            srv.peer.get(),
        );
        srv.stop();
        // Allow already-authorized readers to acknowledge quiescence.
        // An absent peer never authorizes deregistration.
        let end = Instant::now() + cfg.shutdown_grace;
        while !srv.failed.load(Acquire) && srv.pool.usage().buffers != 0 && Instant::now() < end {
            py.detach(|| std::thread::sleep(Duration::from_millis(2)));
        }
        if let Some(port) = listener.as_mut() {
            py.detach(|| port.close())?
        }
        if srv.failed.load(Acquire) || srv.pool.usage().buffers != 0 {
            return Err(PyRuntimeError::new_err(
                "device READ registration remains in quarantine",
            ));
        }
        engine.close(py)?;
        result
    }
}

#[pymethods]
impl Worker {
    fn __call__(&self, py: Python<'_>) {
        let result = catch_unwind(AssertUnwindSafe(|| self.start(py))).unwrap_or_else(|_| {
            Err(PyRuntimeError::new_err(
                "device READ owner stopped unexpectedly",
            ))
        });
        if let Err(error) = result {
            self.service.poison();
            let _ = self.ready.try_send(Err(error));
        }
        self.service.joined.store(true, Release);
    }
}

pub(super) struct Host {
    pub service: Arc<Service>,
    thread: Py<PyAny>,
    pid: u32,
}

impl Host {
    pub fn start(py: Python<'_>, cfg: Config, credential: Option<Credential>) -> PyResult<Self> {
        let ordered = credential.is_some();
        let auth = match credential {
            Some(value) => value,
            None => cfg.auth()?,
        };
        let service = Arc::new(Service {
            epoch: identifier()?,
            pool: Arena::new(cfg.size, cfg.slots)?,
            cfg,
            sources: OnceLock::new(),
            peer: OnceLock::new(),
            ordered,
            memory: OnceLock::new(),
            queue: Mutex::default(),
            wake: Condvar::new(),
            stopping: AtomicBool::default(),
            failed: AtomicBool::default(),
            joined: AtomicBool::default(),
            reads: AtomicU64::default(),
            verified: AtomicU64::default(),
            pending_releases: AtomicU64::default(),
            lost_release: AtomicU64::default(),
            retained: Mutex::default(),
        });
        let (tx, rx) = mpsc::sync_channel(1);
        let threading = py.import("threading")?;
        let target = Py::new(
            py,
            Worker {
                service: service.clone(),
                auth,
                main: threading.call_method0("main_thread")?.unbind(),
                ready: tx,
            },
        )?;
        let kw = PyDict::new(py);
        kw.set_item("daemon", false)?;
        kw.set_item("target", target)?;
        kw.set_item("name", "omni-device-read")?;
        let thread = threading.getattr("Thread")?.call((), Some(&kw))?.unbind();
        let host = Self {
            service,
            thread,
            pid: std::process::id(),
        };
        host.thread.bind(py).call_method0("start")?;
        py.detach(move || rx.recv_timeout(Duration::from_secs(30)))
            .map_err(|_| PyRuntimeError::new_err("device READ startup timeout"))??;
        host.check()?;
        Ok(host)
    }
    pub fn current(&self) -> bool {
        self.pid == std::process::id()
    }

    pub fn check(&self) -> PyResult<()> {
        if !self.current()
            || self.service.stopping.load(Acquire)
            || self.service.failed.load(Acquire)
        {
            return Err(PyRuntimeError::new_err("device READ owner unavailable"));
        }
        Ok(())
    }
    pub fn stop(&self) {
        if self.current() {
            self.service.stop()
        }
    }
    pub fn drain(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        if !self.current() {
            return Ok(false);
        }
        let thread = self.thread.bind(py);
        if thread.is(py.import("threading")?.call_method0("current_thread")?) {
            return Ok(false);
        }
        if !budget.is_zero() {
            thread.call_method1("join", (budget.as_secs_f64(),))?;
        }
        Ok(self.service.joined.load(Acquire)
            && !self.service.failed.load(Acquire)
            && self.service.lost_release.load(Relaxed) == 0
            && !thread.call_method0("is_alive")?.is_truthy()?
            && self.service.pool.usage().buffers == 0)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.stop()
    }
}
