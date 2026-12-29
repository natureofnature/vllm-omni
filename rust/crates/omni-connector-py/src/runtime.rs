// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::{parse_deadline, Backend};
use omni_connector_runtime::{Id, Outcome, Report, Request, Runtime as Engine};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

type Event<'py> = (
    Id,
    String,
    String,
    Outcome,
    Outcome,
    Option<Bound<'py, PyBytes>>,
    Option<String>,
);

fn instant(seconds: f64) -> PyResult<Duration> {
    Ok(parse_deadline(Some(seconds))?.unwrap())
}

fn admission(outcome: Outcome) -> PyResult<Outcome> {
    if outcome == "invalid" {
        Err(PyValueError::new_err(
            "expected the next endpoint-wide sequence",
        ))
    } else {
        Ok(outcome)
    }
}

#[pyclass(frozen)]
pub struct Runtime {
    engine: Engine,
    #[pyo3(get)]
    scope: String,
    #[pyo3(get)]
    stage: u32,
    #[pyo3(get)]
    atomic: bool,
    #[pyo3(get)]
    send_slots: usize,
    #[pyo3(get)]
    recv_slots: usize,
    #[pyo3(get)]
    wakeups: bool,
}

#[pymethods]
impl Runtime {
    #[new]
    #[pyo3(signature=(scope, stage, atomic, send_slots, recv_slots, wakeups=true))]
    fn new(
        py: Python<'_>,
        scope: String,
        stage: u32,
        atomic: bool,
        send_slots: usize,
        recv_slots: usize,
        wakeups: bool,
    ) -> PyResult<Self> {
        let engine = py.detach(|| {
            let backend = Backend::new(&scope, stage, atomic, wakeups)?;
            Engine::new(backend, send_slots, recv_slots)
        })?;
        Ok(Self {
            engine,
            scope,
            stage,
            atomic,
            send_slots,
            recv_slots,
            wakeups,
        })
    }

    #[getter]
    fn discarded_claims(&self) -> u64 {
        self.engine.discarded_claims()
    }

    #[getter]
    fn backend(&self) -> &'static str {
        "rust"
    }

    #[getter]
    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[allow(clippy::too_many_arguments)]
    fn try_send(
        &self,
        py: Python<'_>,
        op: Id,
        stream: String,
        to_stage: u32,
        key: String,
        payload: &[u8],
        deadline: f64,
        max_attempts: u32,
    ) -> PyResult<Outcome> {
        let attempts = NonZeroU32::new(max_attempts)
            .ok_or_else(|| PyValueError::new_err("attempt limit must be positive"))?;
        let req = Request {
            op,
            stream,
            key,
            deadline: instant(deadline)?,
        };
        admission(py.detach(|| {
            self.engine
                .try_send(req, to_stage, Arc::from(payload), attempts)
        }))
    }

    #[pyo3(signature=(op, stream, key, size, deadline))]
    fn authorize_recv(
        &self,
        op: Id,
        stream: String,
        key: String,
        size: Option<usize>,
        deadline: Option<f64>,
    ) -> PyResult<Outcome> {
        admission(self.engine.authorize_recv(
            Request {
                op,
                stream,
                key,
                deadline: parse_deadline(deadline)?.unwrap_or(Duration::MAX),
            },
            size,
        ))
    }

    fn lookup(&self, op: Id) -> Outcome {
        self.engine.lookup(op)
    }

    fn ack(&self, op: Id) -> bool {
        self.engine.ack(op)
    }

    #[pyo3(signature=(deadline, stream=None, generation=None, key=None))]
    fn wait_send_space(
        &self,
        py: Python<'_>,
        deadline: f64,
        stream: Option<&str>,
        generation: Option<u64>,
        key: Option<&str>,
    ) -> PyResult<bool> {
        let end = instant(deadline)?;
        let target = match (stream, generation, key) {
            (None, None, None) => None,
            (Some(s), Some(g), Some(k)) => Some((s, g, k)),
            _ => {
                return Err(PyValueError::new_err(
                    "supply stream, generation and key together",
                ))
            }
        };
        Ok(py.detach(|| self.engine.wait_send_space(end, target)))
    }

    fn wait_send(&self, py: Python<'_>, op: Id) -> PyResult<Report> {
        py.detach(|| self.engine.wait_send(op))
            .ok_or_else(|| PyValueError::new_err("unknown send"))
    }

    #[pyo3(signature=(limit=64))]
    fn wait_events<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<Vec<Event<'py>>> {
        if limit == 0 {
            return Err(PyValueError::new_err("limit must be positive"));
        }
        let events = py.detach(|| self.engine.wait_events(limit));
        Ok(events
            .into_iter()
            .map(|mut event| {
                let data = event.bytes.and_then(|bytes| {
                    let (outcome, data, detail) = super::response(py, Ok(Some(bytes)));
                    event.outcome = outcome;
                    event.detail = detail;
                    data
                });
                (
                    event.op,
                    event.stream,
                    event.key,
                    event.kind,
                    event.outcome,
                    data,
                    event.detail,
                )
            })
            .collect())
    }

    fn cancel(&self, stream: &str, generation: u64) {
        self.engine.cancel(stream, generation);
    }

    fn retire(&self, stream: &str, generation: u64) {
        self.engine.retire(stream, generation);
    }

    fn cleanup(&self, py: Python<'_>, stream: &str, generation: u64) -> PyResult<usize> {
        Ok(py.detach(|| self.engine.cleanup(stream, generation))?)
    }

    #[pyo3(signature=(timeout=5.0))]
    fn close(&self, py: Python<'_>, timeout: f64) -> PyResult<Outcome> {
        let timeout = instant(timeout)?;
        Ok(py.detach(|| self.engine.close(timeout)))
    }
}
