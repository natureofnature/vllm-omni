// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Interpreter-registered hosts for ordinary synchronous vendor SDK calls.
//! A host exclusively creates, uses and releases one client on this thread.

use super::lane::{Lane, Next, RequestData, ResultBytes, Ticket};
use super::{lock, Group};
use crate::codec::MAX_FRAME_BYTES;
use crate::provider::store::sdk::{Client, Config};
use omni_connector_runtime::transport::Error;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
        let mut client = Client::open(py, config)?;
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
            if let Err(error) = self.lane.begin(&ticket) {
                self.lane.finish(Err(error));
                continue;
            }
            match catch_unwind(AssertUnwindSafe(|| invoke(py, &client, &ticket))) {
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
