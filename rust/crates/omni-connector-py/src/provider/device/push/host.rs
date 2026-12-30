// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One interpreter-registered owner per engine. Socket callbacks only
//! update the transfer book. No book lock spans an SDK or Python call.

use super::{config::Config, engine::Engine, payload::Memory};
use omni_connector_runtime::control::{
    transfer::{Arena, Completion, Job, Operation, Region, Request, Transfers},
    Channel, Listener,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc, Arc, Mutex,
};
use std::time::{Duration, Instant};

pub(super) struct Service {
    pub cfg: Config,
    pub channel: Channel,
    pub transfers: Arc<Transfers>,
    pub rights: Option<Arc<omni_connector_runtime::control::transfer::Rights>>,
    pub failed: AtomicBool,
    pub stopped: AtomicBool,
    pub guarded: AtomicU64,
    pub polls: AtomicU64,
    pub sdk_errors: AtomicU64,
    pub sdk_write_ns: AtomicU64,
    pub source_verify_ns: AtomicU64,
    pub receive_verify_ns: AtomicU64,
}

impl Service {
    pub fn request(
        &self,
        sending: bool,
        data: &[u8],
        deadline: Instant,
        posted: &mut bool,
    ) -> std::io::Result<Vec<u8>> {
        use std::io::ErrorKind;
        if let Some(rights) = &self.rights {
            let role = rights
                .direction(sending)
                .ok_or(ErrorKind::PermissionDenied)?;
            let reply = role.request(
                &self.channel,
                self.transfers.incarnation(),
                data,
                deadline,
                posted,
            );
            if reply
                .as_ref()
                .is_err_and(|e| e.kind() == ErrorKind::PermissionDenied)
            {
                self.failed.store(true, Ordering::Release);
                self.transfers.stop();
            }
            return reply;
        }
        let peer = if sending {
            &self.cfg.receiver
        } else {
            &self.cfg.sender
        };
        let peer = peer.as_ref().ok_or_else(|| {
            std::io::Error::new(
                ErrorKind::InvalidInput,
                "no trusted transfer peer configured",
            )
        })?;
        self.channel
            .request_tracked(&peer.host, peer.port, data, deadline, posted)
    }

    fn write(&self, py: Python<'_>, engine: &Engine, op: &Operation) {
        let Some(peer) = &self.cfg.receiver else {
            self.transfers.decline(op);
            return;
        };
        // The pull supplies no host, port, or address. Ask the configured
        // counterpart for the one live region for this exact operation.
        let start = Instant::now();
        let target = py.detach(|| {
            let request = op.request(Request::Region).ok()?;
            let data = self
                .request(true, &request, start + self.cfg.query, &mut false)
                .ok()?;
            Region::decode(op, &data)
        });
        // Subtract a full round trip from the peer's reported time
        // remaining. The two monotonic clocks need not have a common epoch.
        let Some(target) = target.filter(|v| start.elapsed() < v.budget) else {
            self.transfers.decline(op);
            return;
        };
        if super::engine::tcp_v2().is_err() {
            self.transfers.decline(op);
            return;
        }
        if let Some(permit) = self
            .transfers
            .begin(op, start + target.budget.min(self.cfg.query))
        {
            match engine.write(py, peer, target, permit) {
                Ok((sdk, checked)) => {
                    self.sdk_write_ns
                        .fetch_add(sdk.as_nanos() as u64, Ordering::Relaxed);
                    self.source_verify_ns
                        .fetch_add(checked.as_nanos() as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    self.sdk_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn verified<'py>(
        &self,
        py: Python<'py>,
        memory: &Memory,
        op: &Operation,
        completed: Completion,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let start = Instant::now();
        let result = memory
            .snapshot(py, op, &completed.lease)
            .and_then(|(data, digest)| {
                if completed.digest != digest {
                    return Err(PyRuntimeError::new_err("transfer payload digest mismatch"));
                }
                Ok(data)
            });
        if result.is_err() {
            self.failed.store(true, Ordering::Release);
            self.transfers.retain_failed(completed.lease);
        } else {
            self.guarded.fetch_add(1, Ordering::Relaxed);
            self.receive_verify_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        result
    }

    fn reconcile(&self, op: &Operation) -> Option<Completion> {
        let Ok(request) = op.request(Request::Fence) else {
            return None;
        };
        let end = Instant::now() + self.cfg.query.min(Duration::from_millis(40));
        let status = self
            .request(false, &request, end, &mut false)
            .ok()
            .and_then(|v| op.status(&v));
        self.transfers.settle(op, status)
    }

    fn run(
        &self,
        py: Python<'_>,
        engine: &Engine,
        main: &Bound<'_, PyAny>,
        listener: &Listener,
    ) -> PyResult<()> {
        let mut stopping = None;
        let mut reap = Instant::now();
        loop {
            if !main.call_method0("is_alive")?.is_truthy()? {
                self.transfers.stop();
                break;
            }
            if !listener.is_running() {
                return Err(PyRuntimeError::new_err("transfer control listener failed"));
            }
            if reap <= Instant::now() {
                self.transfers.reap();
                reap = Instant::now() + Duration::from_millis(50);
            }
            if self.transfers.stopping() {
                let end = *stopping.get_or_insert_with(|| Instant::now() + Duration::from_secs(1));
                let stats = self.transfers.stats();
                if (self.transfers.usage().buffers <= stats.quarantined
                    && stats.awaiting_status == 0)
                    || end <= Instant::now()
                {
                    break;
                }
            }
            let job = py.detach(|| self.transfers.next(Duration::from_millis(10)));
            match job {
                Some(Job::Write(op)) => self.write(py, engine, &op),
                Some(Job::Reconcile(op)) => {
                    if let Some(completed) = py.detach(|| self.reconcile(&op)) {
                        self.verified(py, engine.memory(), &op, completed)?;
                    }
                }
                None if stopping.is_some() => {
                    py.detach(|| std::thread::sleep(Duration::from_millis(1)))
                }
                None => {}
            }
        }
        Ok(())
    }
}

type Ready = mpsc::SyncSender<PyResult<Arc<Memory>>>;

#[pyclass(frozen)]
struct Worker {
    service: Arc<Service>,
    main: Py<PyAny>,
    start: Mutex<Option<(Listener, Ready)>>,
}

#[pymethods]
impl Worker {
    fn __call__(&self, py: Python<'_>) {
        let Some((mut listener, ready)) =
            self.start.lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        let srv = &self.service;
        let result = catch_unwind(AssertUnwindSafe(|| {
            let engine = match Engine::open(py, &srv.cfg) {
                Ok(engine) => engine,
                Err(err) => {
                    let _ = ready.try_send(Err(err));
                    return Ok(());
                }
            };
            if ready.try_send(Ok(engine.memory().clone())).is_err() {
                srv.transfers.stop();
            }
            let result = srv.run(py, &engine, self.main.bind(py), &listener);
            srv.transfers.stop();
            if srv.transfers.usage().buffers != 0 {
                return Err(PyRuntimeError::new_err(
                    "retained registration with unresolved transfers",
                ));
            }
            engine.close(py)?;
            result
        }));
        srv.transfers.stop();
        if py.detach(move || listener.close()).is_err() || !matches!(result, Ok(Ok(()))) {
            srv.failed.store(true, Ordering::Release);
        }
        srv.stopped.store(true, Ordering::Release);
    }
}

pub(super) struct Host {
    pub service: Arc<Service>,
    memory: std::sync::Weak<Memory>,
    thread: Py<PyAny>,
    pid: u32,
}

impl Host {
    pub fn open(py: Python<'_>, cfg: Config) -> PyResult<Self> {
        let guarded = cfg
            .cache
            .as_ref()
            .map(|pair| pair.rights(&cfg))
            .transpose()?;
        Self::start(py, cfg, guarded)
    }

    pub fn start(
        py: Python<'_>,
        cfg: Config,
        ordered: Option<super::ordered::Ordered>,
    ) -> PyResult<Self> {
        let transfers = match ordered.as_ref().and_then(|o| o.incoming_quota) {
            Some((bytes, slots)) => Transfers::partitioned(
                (bytes, slots),
                (cfg.size - bytes, cfg.slots - slots),
                cfg.protocol,
            )?,
            None => Transfers::new(Arena::new(cfg.size, cfg.slots)?, cfg.protocol)?,
        };
        let rights = ordered.map(|o| Arc::new(o.rights));
        let guard = rights.clone();
        let channel = Channel::default();
        let control = transfers.clone();
        let listener = py.detach(|| {
            channel.listen(&cfg.bind.host, cfg.bind.port, move |data| match &guard {
                Some(active) => active.respond(&control, data),
                None => control.handle(data),
            })
        })?;
        let service = Arc::new(Service {
            cfg,
            channel,
            transfers,
            rights,
            failed: AtomicBool::default(),
            stopped: AtomicBool::default(),
            guarded: AtomicU64::default(),
            polls: AtomicU64::default(),
            sdk_errors: AtomicU64::default(),
            sdk_write_ns: AtomicU64::default(),
            source_verify_ns: AtomicU64::default(),
            receive_verify_ns: AtomicU64::default(),
        });
        let (tx, rx) = mpsc::sync_channel(1);
        let threading = py.import("threading")?;
        let target = Py::new(
            py,
            Worker {
                service: service.clone(),
                main: threading.call_method0("main_thread")?.unbind(),
                start: Mutex::new(Some((listener, tx))),
            },
        )?;
        let kw = PyDict::new(py);
        kw.set_item("daemon", false)?;
        kw.set_item("name", "omni-transfer-sdk")?;
        kw.set_item("target", target)?;
        let thread = threading.getattr("Thread")?.call((), Some(&kw))?.unbind();
        if let Err(err) = thread.bind(py).call_method0("start") {
            service.transfers.stop();
            return Err(err);
        }
        let memory = py
            .detach(move || rx.recv_timeout(Duration::from_secs(30)))
            .map_err(|_| {
                service.transfers.stop();
                PyRuntimeError::new_err("transfer engine failed to start")
            })??;
        let host = Self {
            service,
            memory: Arc::downgrade(&memory),
            thread,
            pid: std::process::id(),
        };
        host.check()?;
        Ok(host)
    }

    pub fn current(&self) -> bool {
        self.pid == std::process::id()
    }

    pub fn memory(&self) -> PyResult<Arc<Memory>> {
        self.memory
            .upgrade()
            .ok_or_else(|| PyRuntimeError::new_err("native transfer registration retired"))
    }

    pub fn check(&self) -> PyResult<()> {
        if !self.current() || self.service.transfers.stopping() {
            return Err(PyRuntimeError::new_err(
                "native transfer service stopped or inherited across fork",
            ));
        }
        Ok(())
    }

    pub fn stop(&self) {
        if self.current() {
            self.service.transfers.stop();
        }
    }

    pub fn join(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        if !self.current() {
            return Ok(false);
        }
        let target = self.thread.bind(py);
        if target.is(&py.import("threading")?.call_method0("current_thread")?) {
            return Ok(false);
        }
        if !budget.is_zero() {
            target.call_method1("join", (budget.as_secs_f64(),))?;
        }
        Ok(self.service.stopped.load(Ordering::Acquire)
            && !target.call_method0("is_alive")?.is_truthy()?
            && !self.service.failed.load(Ordering::Acquire)
            && self.service.transfers.usage().buffers == 0)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.stop();
    }
}
