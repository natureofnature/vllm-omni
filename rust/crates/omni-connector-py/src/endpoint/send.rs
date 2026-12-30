// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered native delivery. Capacity is freed by acknowledging decisions;
//! never wait for a slot held by our own unobserved cohort.

mod window;
pub(super) use window::Writer;
pub(crate) use window::{Progress, Window};

use super::{lock, Endpoint};
use omni_connector_runtime::{Id, Outcome, Request, SendProgress};
use omni_connector_shm::transfer::monotonic;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct Delivery {
    pub req: String,
    pub epoch: u64,
    pub key: String,
    pub data: Vec<u8>,
    pub deadline: Duration,
}

pub(crate) enum Decision {
    Delivered,
    Skipped,
    Failed(String),
}

struct Cohort {
    pending: VecDeque<(usize, Id)>,
    decisions: Vec<Decision>,
}

impl Endpoint {
    pub(crate) fn deadline(&self) -> PyResult<Duration> {
        Ok(monotonic()? + self.config.delivery)
    }

    pub(crate) fn deliver(&self, py: Python<'_>, items: Vec<Delivery>) -> PyResult<Vec<Decision>> {
        let result = py.detach(|| {
            catch_unwind(AssertUnwindSafe(|| self.ordered(items)))
                .unwrap_or_else(|_| Err(PyRuntimeError::new_err("native delivery panicked")))
        });
        if let Err(error) = &result {
            self.quarantine(py, &error.to_string());
        }
        result
    }

    fn ordered(&self, items: Vec<Delivery>) -> PyResult<Vec<Decision>> {
        let _writer = self.sender.acquire()?;
        let mut cohort = Cohort {
            pending: VecDeque::new(),
            decisions: (0..items.len()).map(|_| Decision::Skipped).collect(),
        };
        let mut result = catch_unwind(AssertUnwindSafe(|| {
            for (index, mut item) in items.into_iter().enumerate() {
                let data = Arc::new(std::mem::take(&mut item.data));
                self.submit(&mut cohort, index, &item, data)?;
            }
            Ok(())
        }))
        .unwrap_or_else(|_| Err(PyRuntimeError::new_err("native admission panicked")));
        // Even a fatal admission error cannot abandon already accepted I/O.
        while let Some((index, op)) = cohort.pending.pop_front() {
            let settled = self.settle(op).map(|d| cohort.decisions[index] = d);
            result = result.and(settled);
        }
        result.map(|()| cohort.decisions)
    }

    fn admit(&self, item: &Delivery, data: Arc<Vec<u8>>) -> PyResult<(Outcome, Id, String)> {
        let mut registry = lock(&self.registry);
        if registry.closed || registry.stopping_senders {
            return Ok(("closed", (0, 0), String::new()));
        }
        registry.check()?;
        let Some(active) = registry
            .current
            .get(&item.req)
            .filter(|a| a.epoch == item.epoch && a.producer && !a.cancelled)
        else {
            return Ok(("fenced", (0, 0), String::new()));
        };
        // Epoch validation and runtime admission share the same lock as
        // cancellation. A late encode can never be retargeted to a successor.
        let stream = active.stream.clone();
        let op = registry.op(&stream)?;
        let request = Request {
            op,
            stream: stream.clone(),
            key: item.key.clone(),
            deadline: item.deadline,
        };
        let status =
            self.engine
                .try_send_owned(request, self.config.stage + 1, data, self.config.attempts);
        if status == "accepted" {
            registry.sequence = op.1;
            self.stats.submitted.fetch_add(1, Relaxed);
        } else if status == "closed" || status == "invalid" {
            return Err(PyRuntimeError::new_err(format!(
                "Rust send admission: {status}"
            )));
        }
        Ok((status, op, stream))
    }

    fn submit(
        &self,
        cohort: &mut Cohort,
        index: usize,
        item: &Delivery,
        data: Arc<Vec<u8>>,
    ) -> PyResult<()> {
        loop {
            let (status, op, stream) = self.admit(item, data.clone())?;
            match status {
                "accepted" => {
                    cohort.pending.push_back((index, op));
                    return Ok(());
                }
                "fenced" | "closed" => return Ok(()),
                "busy" | "full" => {}
                _ => {
                    return Err(PyRuntimeError::new_err(format!(
                        "unexpected send status: {status}"
                    )))
                }
            }
            let begin = Instant::now();
            self.stats.stalls.fetch_add(1, Relaxed);
            // A stalled FIFO head cannot hold a slot already settled for
            // another stream. Keep admissions and result slots in input order.
            let retry = match self.engine.wait_send_progress(
                cohort.pending.iter().map(|entry| entry.1),
                Some(item.deadline),
                &[(&stream, op.0, &item.key)],
            ) {
                SendProgress::Completed(id) => {
                    let i = cohort
                        .pending
                        .iter()
                        .position(|entry| entry.1 == id)
                        .ok_or_else(|| PyRuntimeError::new_err("foreign send completion"))?;
                    let decision = self.settle(id);
                    let (slot, _) = cohort.pending.remove(i).unwrap();
                    cohort.decisions[slot] = decision?;
                    true
                }
                SendProgress::Space => true,
                SendProgress::Closed | SendProgress::Expired => false,
                SendProgress::Unknown(_) => {
                    return Err(PyRuntimeError::new_err("missing native send decision"))
                }
            };
            self.stats
                .stall_ns
                .fetch_add(begin.elapsed().as_nanos() as u64, Relaxed);
            if !retry {
                if monotonic()? >= item.deadline && self.cancel(&item.req, item.epoch)? {
                    cohort.decisions[index] =
                        Decision::Failed(format!("admission expired for {}", item.key));
                }
                return Ok(());
            }
        }
    }

    fn settle(&self, op: Id) -> PyResult<Decision> {
        let (status, withdrawn, detail) = self
            .engine
            .wait_send(op)
            .ok_or_else(|| PyRuntimeError::new_err("missing native send decision"))?;
        if !self.engine.ack(op) {
            return Err(PyRuntimeError::new_err("lost native send completion"));
        }
        if status == "quarantined" {
            return Err(PyRuntimeError::new_err(format!(
                "native delivery quarantined: {detail:?}"
            )));
        }
        if status == "cancelled" || withdrawn {
            return Ok(Decision::Skipped);
        }
        if status == "published" {
            self.stats.sent.fetch_add(1, Relaxed);
            return Ok(Decision::Delivered);
        }
        self.stats.send_errors.fetch_add(1, Relaxed);
        let provider = self
            .providers
            .as_ref()
            .map_or("SharedMemoryConnector", |p| p.outbound_name());
        Ok(Decision::Failed(format!(
            "Rust {provider} {status} {}",
            detail.unwrap_or_default()
        )))
    }
}
