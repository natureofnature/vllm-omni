// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! A CPython-registered, non-daemon thread owns the NIXL client. The queue,
//! control, deadlines, shutdown and SDK resource lifecycle belong to Rust.

use super::super::{Buffers, Pool};
use super::agent::Agent;
use super::claims::{Claim, Claims};
use super::config::Config;
use super::driver::Driver;
use super::regions::{Incoming, Outgoing};
use omni_connector_runtime::control::{Book, Channel, Listener};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub(super) type Answer<T> = SyncSender<PyResult<T>>;
pub(super) type ReadAnswer = Answer<(Buffers, Claim)>;

pub(super) struct Receive {
    pub input: Incoming,
    pub claim: Claim,
    pub end: Instant,
    pub answer: ReadAnswer,
}

pub(super) enum Command {
    Publish(Outgoing, Instant, Answer<Py<PyDict>>),
    Ordered(Box<super::ordered::Job>),
    Read(Receive),
}

pub(super) struct Lane {
    pub cfg: Config,
    pub book: Arc<Book>,
    pub pool: Arc<Pool>,
    pub claims: Arc<Claims>,
    pub unprotected: AtomicUsize,
    pub deferred: AtomicUsize,
    pub quarantined: AtomicUsize,
    pub failed_reads: AtomicUsize,
    pub read_agents: AtomicUsize,
    pub failed: AtomicBool,
    pub sender_fault: AtomicBool,
    queue: Mutex<VecDeque<Command>>,
    cv: Condvar,
    closing: AtomicBool,
    stopped: AtomicBool,
}

impl Lane {
    pub fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    pub fn stop(&self) {
        {
            let _lock = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            self.closing.store(true, Ordering::Release);
        }
        self.book.close();
        self.claims.stop();
        self.cv.notify_all();
    }

    pub fn wake(&self) {
        self.cv.notify_all();
    }

    pub fn submit(&self, cmd: Command) -> PyResult<()> {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if self.closing() {
            return Err(PyRuntimeError::new_err("NIXL SDK host is closing"));
        }
        // Every queued command owns a pool reservation.
        queue.push_back(cmd);
        self.cv.notify_one();
        Ok(())
    }

    pub fn next(&self, wait: Duration) -> Option<Command> {
        let mut guard = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() {
            guard = self
                .cv
                .wait_timeout(guard, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        guard.pop_front()
    }

    pub fn publish(&self, py: Python<'_>, output: Outgoing) -> PyResult<Py<PyDict>> {
        let (tx, rx) = mpsc::sync_channel(1);
        let end = Instant::now() + self.cfg.transfer;
        self.submit(Command::Publish(output, end, tx))?;
        wait(py, rx, end, "NIXL publication has an unresolved outcome")
    }

    pub fn read(
        &self,
        py: Python<'_>,
        input: Incoming,
        claim: Claim,
        end: Instant,
    ) -> PyResult<(Buffers, Claim)> {
        let (answer, rx) = mpsc::sync_channel(1);
        self.submit(Command::Read(Receive {
            input,
            claim,
            end,
            answer,
        }))?;
        wait(py, rx, end, "NIXL READ timed out or its host stopped")
    }
}

fn wait<T: Send>(
    py: Python<'_>,
    rx: mpsc::Receiver<PyResult<T>>,
    end: Instant,
    error: &'static str,
) -> PyResult<T> {
    py.detach(move || rx.recv_timeout(end.saturating_duration_since(Instant::now())))
        .map_err(|_| PyRuntimeError::new_err(error))?
}

#[pyclass(frozen)]
struct Worker {
    lane: Arc<Lane>,
    main: Py<PyAny>,
    start: Mutex<Option<(Option<Listener>, Answer<()>)>>,
}

#[pymethods]
impl Worker {
    fn __call__(&self, py: Python<'_>) {
        let Some((listener, ready)) = self.start.lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        let run = catch_unwind(AssertUnwindSafe(|| {
            let agent = match Agent::open(py, &self.lane.cfg, true) {
                Ok(value) => value,
                Err(error) => {
                    let _ = ready.try_send(Err(error));
                    return Ok(());
                }
            };
            let reaper = match self.lane.claims.start() {
                Ok(value) => value,
                Err(error) => {
                    let _ = ready.try_send(Err(error.into()));
                    return Ok(());
                }
            };
            let mut driver = Driver::new(self.lane.clone(), agent, listener);
            if ready.try_send(Ok(())).is_err() {
                self.lane.stop();
            }
            let result = driver.run(py, self.main.bind(py), &reaper);
            if !py.detach(move || reaper.close()) {
                return Err(PyRuntimeError::new_err(
                    "NIXL control reaper stopped unexpectedly",
                ));
            }
            result
        }));
        if !matches!(run, Ok(Ok(()))) {
            self.lane.failed.store(true, Ordering::Release);
        }
        self.lane.stop();
        let pending =
            std::mem::take(&mut *self.lane.queue.lock().unwrap_or_else(|e| e.into_inner()));
        drop(pending);
        self.lane.stopped.store(true, Ordering::Release);
    }
}

pub(super) struct Host {
    pub lane: Arc<Lane>,
    thread: Py<PyAny>,
    pid: u32,
}

impl Host {
    pub fn start(
        py: Python<'_>,
        config: Config,
        channel: Channel,
        book: Arc<Book>,
        listener: Option<Listener>,
        handshake: Option<Arc<super::ordered::Handshake>>,
    ) -> PyResult<Self> {
        let lane = Arc::new(Lane {
            pool: Pool::new(config.pool_bytes, config.max_entries),
            claims: Claims::new(channel, config.clone(), handshake),
            cfg: config,
            book,
            queue: Mutex::default(),
            cv: Condvar::new(),
            unprotected: AtomicUsize::default(),
            deferred: AtomicUsize::default(),
            quarantined: AtomicUsize::default(),
            failed_reads: AtomicUsize::default(),
            read_agents: AtomicUsize::from(usize::from(listener.is_none())),
            failed: AtomicBool::default(),
            sender_fault: AtomicBool::default(),
            closing: AtomicBool::default(),
            stopped: AtomicBool::default(),
        });
        let (tx, rx) = mpsc::sync_channel(1);
        let threading = py.import("threading")?;
        let target = Py::new(
            py,
            Worker {
                main: threading.call_method0("main_thread")?.unbind(),
                lane: lane.clone(),
                start: Mutex::new(Some((listener, tx))),
            },
        )?;
        let kw = PyDict::new(py);
        kw.set_item("daemon", false)?;
        kw.set_item("name", "omni-nixl-sdk")?;
        kw.set_item("target", target)?;
        let thread = threading.getattr("Thread")?.call((), Some(&kw))?.unbind();
        let host = Host {
            lane,
            thread,
            pid: std::process::id(),
        };
        let end = Instant::now() + Duration::from_secs(30);
        host.thread.bind(py).call_method0("start")?;
        wait(py, rx, end, "NIXL agent failed to start")?;
        if host.lane.closing() {
            return Err(PyRuntimeError::new_err(
                "NIXL SDK host stopped during initialization",
            ));
        }
        Ok(host)
    }

    pub fn current(&self) -> bool {
        self.pid == std::process::id()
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
        Ok(self.lane.stopped.load(Ordering::Acquire)
            && !target.call_method0("is_alive")?.is_truthy()?
            && !self.lane.failed.load(Ordering::Acquire)
            && self.lane.pool.usage().entries == 0
            && self.lane.claims.count() == 0)
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        if self.current() {
            self.lane.stop();
        }
    }
}
