// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Interpreter-registered hosts for ordinary synchronous vendor SDK calls.
//! A host exclusively creates, uses and releases one client on this thread.

use super::lane::{Lane, Next, RequestData, ResultBytes, Ticket};
use super::{lock, Group};
use crate::codec::MAX_FRAME_BYTES;
#[cfg(feature = "control-zmq")]
use crate::provider::device::{
    nixl,
    ordered::{Device, Dispatch},
    push, read,
};
use crate::provider::store::sdk::{Client, Config as StoreConfig};
use omni_connector_runtime::transport::Error;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(super) enum Config {
    Store(StoreConfig),
    #[cfg(feature = "control-zmq")]
    Nixl(nixl::Config, String),
    #[cfg(feature = "control-zmq")]
    Paired(Arc<push::Plan>, bool),
    #[cfg(feature = "control-zmq")]
    Read(
        Box<read::Config>,
        omni_connector_runtime::control::read::Credential,
    ),
}

enum Session {
    Store(Client),
    #[cfg(feature = "control-zmq")]
    Device(Device),
}

impl Session {
    #[cfg(feature = "control-zmq")]
    fn install(device: Device, lane: &Lane) -> PyResult<Self> {
        lane.device
            .set(device.clone())
            .map_err(|_| PyRuntimeError::new_err("duplicate device host"))?;
        if lane.sealed() || device.unavailable() {
            device.stop();
            return Err(PyRuntimeError::new_err(
                "device host stopped during startup",
            ));
        }
        Ok(Self::Device(device))
    }

    fn open(py: Python<'_>, config: Config, lane: &Lane) -> PyResult<Self> {
        let _ = lane;
        match config {
            Config::Store(spec) => Client::open(py, spec).map(Self::Store),
            #[cfg(feature = "control-zmq")]
            Config::Nixl(spec, identity) => {
                let device = nixl::Nixl::start(py, spec, Some(&identity))?;
                Self::install(Device::Nixl(device), lane)
            }
            #[cfg(feature = "control-zmq")]
            Config::Paired(plan, sending) => {
                let owner = plan.open(py)?;
                Self::install(Device::Paired { owner, sending }, lane)
            }
            #[cfg(feature = "control-zmq")]
            Config::Read(cfg, auth) => {
                let owner = read::ReadEndpoint::open_ordered(py, *cfg, auth)?;
                Self::install(Device::Read(owner), lane)
            }
        }
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        match self {
            Self::Store(client) => client.close(py),
            #[cfg(feature = "control-zmq")]
            Self::Device(client) => {
                client.stop();
                Ok(())
            }
        }
    }

    fn invoke(
        &self,
        py: Python<'_>,
        worker: &Worker,
        ticket: &Arc<Ticket>,
    ) -> PyResult<ResultBytes> {
        let lane = &worker.lane;
        // Device writes take their one-shot grant in the SDK driver,
        // immediately before registration and never while waiting for it.
        #[cfg(feature = "control-zmq")]
        if let (Self::Device(client), RequestData::Put(bytes, permit)) = (self, &ticket.data) {
            let owner = Arc::downgrade(lane);
            let first = Arc::clone(ticket);
            let completed = Arc::clone(ticket);
            let dispatch = Dispatch {
                permit: Arc::clone(permit),
                begin: Box::new(move || owner.upgrade().ok_or(Error::Expired)?.begin(&first)),
                committed: Box::new(move || completed.complete(Ok(Vec::new()))),
            };
            let frame = lock(&ticket.frame)
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("missing frame reservation"))?;
            return Ok(client.send_frame(
                py,
                &ticket.key,
                bytes.as_ref(),
                frame,
                ticket.deadline,
                dispatch,
            ));
        }
        if let Err(error) = lane.begin(ticket) {
            return Ok(Err(error));
        }
        match self {
            Self::Store(client) => invoke(py, client, ticket),
            #[cfg(feature = "control-zmq")]
            Self::Device(client) => {
                let RequestData::Get(size) = ticket.data else {
                    unreachable!()
                };
                Ok(client.receive_frame(
                    py,
                    &ticket.key,
                    size,
                    ticket.deadline,
                    worker.group.shutdown.receive_permit(ticket.op),
                ))
            }
        }
    }
}

fn validate_size(actual: usize, expected: Option<usize>) -> PyResult<()> {
    if actual == 0 || actual > MAX_FRAME_BYTES || expected.is_some_and(|n| n != actual) {
        return Err(PyValueError::new_err("invalid store frame size"));
    }
    Ok(())
}

fn snapshot(py: Python<'_>, raw: &Bound<'_, PyAny>, size: Option<usize>) -> PyResult<Vec<u8>> {
    if let Ok(bytes) = raw.cast::<PyBytes>() {
        let source = bytes.as_bytes();
        validate_size(source.len(), size)?;
        return Ok(py.detach(|| source.to_vec()));
    }
    // Mutable SDK exports must be snapshotted while attached. Convert a
    // typed contiguous view to bytes before measuring or copying it.
    let view = PyMemoryView::from(raw)?.call_method1("cast", ("B",))?;
    let buf = PyBuffer::<u8>::get(&view)?;
    validate_size(buf.len_bytes(), size)?;
    buf.to_vec(py)
}

fn invoke(py: Python<'_>, client: &Client, ticket: &Ticket) -> PyResult<ResultBytes> {
    match &ticket.data {
        RequestData::Put(bytes, _) => {
            client.put(py, &ticket.key, bytes.as_ref())?;
            Ok(Ok(Vec::new()))
        }
        RequestData::Get(size) => {
            // One probe. Runtime policy owns retries, including for the
            // legacy Yuanrong ABI whose last argument is a key wait.
            let Some(raw) = client.get(py, &ticket.key, Some(Duration::ZERO))? else {
                return Ok(Err(Error::Miss));
            };
            Ok(snapshot(py, &raw, *size)
                .map_err(|e| Error::Permanent(io::Error::other(e.to_string()))))
        }
    }
}

#[pyclass(frozen)]
struct Worker {
    lane: Arc<Lane>,
    group: Arc<Group>,
    config: Mutex<Option<Config>>,
    main: Py<PyAny>,
}

impl Worker {
    fn fail(&self, py: Python<'_>, message: &str) {
        py.detach(|| {
            self.group.stop(message);
            self.lane
                .finish(Err(Error::Unknown(io::Error::other(message.to_owned()))));
        });
    }

    fn run(&self, py: Python<'_>, config: Config) -> PyResult<()> {
        if self.lane.sealed() {
            return Ok(());
        }
        let mut client = Session::open(py, config, &self.lane)?;
        self.lane.ready();
        let mut batch = 0;
        loop {
            // Drain a bounded batch when the SDK is immediately ready.
            // Never wait on a condition variable while holding the GIL.
            let next = if batch == 0 {
                py.detach(|| self.lane.next(true))
            } else {
                self.lane.next(false)
            };
            if matches!(next, Next::Stop) {
                break;
            }
            #[cfg(feature = "control-zmq")]
            if self.lane.device.get().is_some_and(|d| d.unavailable()) && !self.lane.sealed() {
                self.fail(py, "registered transfer SDK host stopped");
                break;
            }
            // CPython stops its main thread before joining non-daemon
            // workers. An ordinary atexit callback would run too late.
            if !self.main.bind(py).call_method0("is_alive")?.is_truthy()? {
                self.fail(py, "store host lost the Python main thread");
                break;
            }
            let Next::Invoke(ticket) = next else {
                batch = 0;
                continue;
            };
            batch = (batch + 1) % 8;
            match catch_unwind(AssertUnwindSafe(|| client.invoke(py, self, &ticket))) {
                Ok(Ok(result)) => self.lane.finish(result),
                Ok(Err(error)) => {
                    self.fail(py, &format!("store SDK call failed: {error}"));
                    break;
                }
                Err(_) => {
                    self.fail(py, "store SDK dispatch panicked");
                    break;
                }
            }
        }
        // Explicitly retain the client until the final SDK call returns.
        client.close(py)
    }
}

#[pymethods]
impl Worker {
    fn __call__(&self, py: Python<'_>) {
        let Some(config) = lock(&self.config).take() else {
            return;
        };
        match catch_unwind(AssertUnwindSafe(|| self.run(py, config))) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => self.fail(py, &format!("store SDK lane failed: {error}")),
            Err(_) => self.fail(py, "store SDK lane panicked"),
        }
        self.lane.stopped();
    }
}

pub(super) struct Host {
    thread: Py<PyAny>,
    lane: Arc<Lane>,
}

impl Host {
    pub fn new(
        py: Python<'_>,
        lane: Arc<Lane>,
        group: Arc<Group>,
        config: Config,
        name: String,
    ) -> PyResult<Self> {
        let threading = py.import("threading")?;
        let target = Py::new(
            py,
            Worker {
                lane: Arc::clone(&lane),
                group,
                config: Mutex::new(Some(config)),
                main: threading.call_method0("main_thread")?.unbind(),
            },
        )?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("target", target)?;
        kwargs.set_item("name", name)?;
        kwargs.set_item("daemon", false)?;
        let thread = threading
            .getattr("Thread")?
            .call((), Some(&kwargs))?
            .unbind();
        Ok(Self { thread, lane })
    }

    pub fn start(&self, py: Python<'_>, budget: Duration) -> PyResult<()> {
        let start = Instant::now();
        self.thread.bind(py).call_method0("start")?;
        loop {
            let remaining = budget.saturating_sub(start.elapsed());
            let ready = py
                .detach(|| {
                    self.lane
                        .wait_started(remaining.min(Duration::from_millis(100)))
                })
                .map_err(PyRuntimeError::new_err)?;
            py.check_signals()?;
            if ready {
                return Ok(());
            }
            if start.elapsed() >= budget {
                return Err(PyRuntimeError::new_err("store lane startup timed out"));
            }
        }
    }

    pub fn ensure_not_current(&self, py: Python<'_>) -> PyResult<()> {
        if py
            .import("threading")?
            .call_method0("current_thread")?
            .is(self.thread.bind(py))
        {
            return Err(PyRuntimeError::new_err("store lane cannot join itself"));
        }
        Ok(())
    }

    pub fn join(&self, py: Python<'_>, budget: Duration) -> PyResult<bool> {
        let thread = self.thread.bind(py);
        if thread.getattr("ident")?.is_none() {
            return Ok(true);
        }
        let start = Instant::now();
        loop {
            let remaining = budget
                .saturating_sub(start.elapsed())
                .min(Duration::from_secs(1));
            thread.call_method1("join", (remaining.as_secs_f64(),))?;
            if !thread.call_method0("is_alive")?.is_truthy()? {
                #[cfg(feature = "control-zmq")]
                if let Some(device) = self.lane.device.get() {
                    if !device.drain(py, budget.saturating_sub(start.elapsed()))? {
                        return Ok(false);
                    }
                }
                let stopped = self.lane.is_stopped();
                if stopped {
                    self.lane.joined();
                }
                return Ok(stopped);
            }
            if start.elapsed() >= budget {
                return Ok(false);
            }
        }
    }
}
