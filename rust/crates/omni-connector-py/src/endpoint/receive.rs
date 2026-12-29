// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One owner of runtime events. Decode never holds the registration lock.
//! Always ack after the second generation check and before authorizing more.

use super::{lock, Endpoint};
use crate::{codec, parse_deadline, receiver::Receiver};
use omni_connector_runtime::{Event, Id, Request, Runtime};
use omni_connector_shm::transfer::monotonic;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

struct Claim<'a> {
    engine: &'a Runtime,
    op: Option<Id>,
}

impl Claim<'_> {
    fn ack(&mut self) -> PyResult<()> {
        if self.engine.ack(self.op.take().unwrap()) {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err("lost native receive completion"))
        }
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if let Some(op) = self.op.take() {
            self.engine.ack(op);
        }
    }
}

// A sink error or a panic must also release any events already observed
// by wait_events() but not yet handed to receive().
struct Observed<'a> {
    engine: &'a Runtime,
    events: std::vec::IntoIter<Event>,
}

impl Drop for Observed<'_> {
    fn drop(&mut self) {
        for event in &mut self.events {
            if event.kind == "recv" {
                self.engine.ack(event.op);
            }
        }
    }
}

impl Endpoint {
    pub(super) fn arm(&self, rx: &mut Receiver, req: &str) -> PyResult<bool> {
        self.authorize(rx, req, false)
    }

    fn authorize(&self, rx: &mut Receiver, req: &str, initial: bool) -> PyResult<bool> {
        let Some((stream, key, deadline)) = rx.credit(req) else {
            return Ok(false);
        };
        let deadline = parse_deadline(deadline)?.unwrap_or(Duration::MAX);
        let mut registry = lock(&self.registry);
        if registry.closed || registry.fault.is_some() {
            return Ok(false);
        }
        let op = registry.op(&stream)?;
        let status = self.engine.authorize_recv(
            Request {
                op,
                stream,
                key,
                deadline,
            },
            None,
        );
        match status {
            "accepted" => {
                registry.sequence = op.1;
                self.stats.authorized.fetch_add(1, Relaxed);
            }
            "invalid" | "closed" => {
                return Err(PyRuntimeError::new_err(format!(
                    "Rust receive admission: {status}"
                )));
            }
            _ => {}
        }
        drop(registry);
        // The pump must acquire this same receiver guard before inspecting
        // the completion, including a claim that completed before bind().
        // A revoked operation can occupy a physical slot until its final
        // event is acknowledged. Only that case guarantees a future space
        // notification. Genuine oversubscription must fail immediately.
        let status = if status == "full" && rx.credit_count() < self.config.recv_slots {
            "busy"
        } else {
            status
        };
        if status == "full" && !initial {
            // Re-arming may follow pop() or drain(). Never discard a
            // committed handoff or fail other streams in the event pump.
            rx.fail(req, crate::receiver::CREDIT_LIMIT);
            self.stats.recv_errors.fetch_add(1, Relaxed);
            return Ok(true);
        }
        rx.bind(req, op, status)
    }

    pub(super) fn register_input(
        &self,
        py: Python<'_>,
        req: &str,
        stream: &str,
        client: i64,
        inline: Option<&[u8]>,
    ) -> PyResult<u64> {
        self.check_admission()?;
        if self.config.stage == 0 {
            return Ok(0);
        }
        let (epoch, registered) = py.detach(|| -> PyResult<_> {
            let mut rx = lock(&self.receiver);
            let mut state = lock(&self.registry);
            self.check_hosts()?;
            let epoch = state.activate(&self.engine, &mut rx, req, stream, false)?;
            Ok((
                epoch,
                state.current[req].cancelled || rx.stream(req).is_some(),
            ))
        })?;
        if registered {
            return Ok(epoch);
        }
        let deadline = self
            .config
            .input_wait
            .map(|timeout| monotonic().map(|time| time.saturating_add(timeout).as_secs_f64()))
            .transpose()?;
        // Drop partial decoder errors and any attached traceback before
        // taking the receiver lock, even on malformed inline input.
        let decoded = inline
            .map(|data| codec::decode(py, data))
            .transpose()
            .map_err(|error| error.to_string());
        if matches!(decoded, Ok(Some(_))) {
            self.stats.decoded.fetch_add(1, Relaxed);
        }
        let mut rx = self.rx(py);
        self.check_hosts()?;
        let current = lock(&self.registry)
            .current
            .get(req)
            .is_some_and(|a| a.epoch == epoch && !a.cancelled);
        if !current || rx.stream(req).is_some() {
            return Ok(epoch);
        }
        let registered = decoded.and_then(|value| {
            if let Some(data) = &value {
                rx.held.push(data.clone_ref(py));
            }
            rx.register(py, req, stream, client, deadline, value)
                .map_err(|error| error.to_string())
        });
        self.check_hosts()?;
        let failed = if let Err(error) = registered {
            rx.register(py, req, stream, client, deadline, None)?;
            rx.fail(req, &format!("invalid inline input: {error}"));
            self.stats.recv_errors.fetch_add(1, Relaxed);
            true
        } else {
            rx.failed(req) || self.authorize(&mut rx, req, true)?
        };
        drop(rx);
        if failed {
            self.wake(py)?;
        }
        self.flush_releases(py)?;
        Ok(epoch)
    }

    fn receive(&self, py: Python<'_>, event: Event) -> PyResult<bool> {
        let mut claim = Claim {
            engine: &self.engine,
            op: Some(event.op),
        };
        if !self.rx(py).accepts(event.op, &event.stream, &event.key)? {
            claim.ack()?;
            self.stats.stale.fetch_add(1, Relaxed);
            return Ok(false);
        }
        let (payload, error) = match (event.outcome, event.bytes) {
            ("claimed", Some(data)) => match codec::decode(py, &data) {
                Ok(payload) => {
                    self.stats.decoded.fetch_add(1, Relaxed);
                    (Some(payload), None)
                }
                Err(error) => (None, Some(format!("decode after claim: {error}"))),
            },
            (status, _) => (
                None,
                Some(event.detail.unwrap_or_else(|| status.to_owned())),
            ),
        };
        let mut rx = self.rx(py);
        self.check_hosts()?;
        rx.data.protect_claim(py, event.op, &mut rx.held);
        // Empty generation frames, bad metadata and revoked operations
        // may discard the incoming payload immediately. A tensor finalizer
        // can re-enter this endpoint, so release it only after unlocking.
        if let Some(data) = &payload {
            rx.held.push(data.clone_ref(py));
        }
        let applied = rx.finish(py, event.op, &event.stream, &event.key, payload, error)?;
        claim.ack()?;
        self.check_hosts()?;
        let Some(req) = applied else {
            self.stats.stale.fetch_add(1, Relaxed);
            return Ok(false);
        };
        if rx.failed(&req) {
            self.stats.recv_errors.fetch_add(1, Relaxed);
        } else {
            self.stats.received.fetch_add(1, Relaxed);
        }
        self.arm(&mut rx, &req)?;
        Ok(rx.has_output())
    }

    pub(super) fn pump(&self, py: Python<'_>) -> PyResult<()> {
        loop {
            let events = py.detach(|| self.engine.wait_events(64));
            if events.is_empty() {
                self.check_hosts()?;
                return Ok(());
            }
            let mut batch = Observed {
                engine: &self.engine,
                events: events.into_iter(),
            };
            self.check_hosts()?;
            for event in &mut batch.events {
                let wake = match (event.kind, event.outcome) {
                    ("recv", _) => self.receive(py, event)?,
                    ("control", "space") => {
                        let mut rx = self.rx(py);
                        let mut wake = false;
                        for req in rx.waiting() {
                            wake |= self.arm(&mut rx, &req)?;
                        }
                        wake
                    }
                    _ => {
                        return Err(PyRuntimeError::new_err(format!(
                            "Rust connector event: {}",
                            event.outcome
                        )))
                    }
                };
                if wake {
                    self.wake(py)?;
                }
            }
        }
    }
}
