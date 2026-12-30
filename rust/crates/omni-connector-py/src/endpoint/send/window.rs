// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One writer per endpoint. Only the change of ownership takes the mutex.
//! No Python call, settlement, or transport operation holds it.
use super::*;
use omni_connector_runtime::SendProgress;
use std::sync::{Condvar, Mutex};
use std::thread::{self, ThreadId};

#[derive(Default)]
pub(in crate::endpoint) struct Writer {
    active: Mutex<Option<ThreadId>>,
    available: Condvar,
}

pub(super) struct Permit<'a>(&'a Writer);

impl Writer {
    pub(super) fn acquire(&self) -> PyResult<Permit<'_>> {
        let current = thread::current().id();
        let mut active = lock(&self.active);
        while let Some(id) = *active {
            if id == current {
                return Err(PyRuntimeError::new_err("recursive native delivery"));
            }
            active = self
                .available
                .wait(active)
                .unwrap_or_else(|p| p.into_inner());
        }
        *active = Some(current);
        Ok(Permit(self))
    }
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        *lock(&self.0.active) = None;
        self.0.available.notify_one();
    }
}

struct Parked {
    lane: u64,
    item: Delivery,
    bytes: Arc<Vec<u8>>,
    stream: String,
    generation: u64,
}

pub(crate) enum Progress {
    Input,
    Build,
    Settled(u64, Decision),
    Expired(u64),
    Done,
}

pub(crate) struct Window<'a> {
    endpoint: &'a Endpoint,
    pending: Vec<(u64, Id)>,
    parked: VecDeque<Parked>,
}

impl Window<'_> {
    /// Only called for a build permit. Admission races retain these exact
    /// bytes until accepted or fenced. No model step is executed twice.
    pub(crate) fn push(&mut self, lane: u64, mut item: Delivery) {
        self.pending.reserve(self.parked.len() + 1);
        let bytes = Arc::new(std::mem::take(&mut item.data));
        self.parked.push_back(Parked {
            lane,
            item,
            bytes,
            stream: String::new(),
            generation: 0,
        });
    }

    pub(crate) fn revision(&self) -> u64 {
        self.endpoint.engine.producer_revision()
    }

    /// A cancelled lane with an accepted operation stays until its ACK.
    pub(crate) fn discard(&mut self, lane: u64) -> bool {
        if self.pending.iter().any(|(id, _)| *id == lane) {
            return false;
        }
        self.parked.retain(|frame| frame.lane != lane);
        true
    }

    pub(crate) fn next(
        &mut self,
        py: Python<'_>,
        earliest: Option<(u64, Duration)>,
        revision: u64,
    ) -> PyResult<Progress> {
        py.detach(|| self.advance(earliest, revision))
    }

    fn advance(&mut self, earliest: Option<(u64, Duration)>, revision: u64) -> PyResult<Progress> {
        let ep = self.endpoint;
        loop {
            let now = monotonic()?;
            if let Some(i) = self.parked.iter().position(|p| p.item.deadline <= now) {
                let frame = self.parked.remove(i).unwrap();
                let decision = if ep.cancel(&frame.item.req, frame.item.epoch)? {
                    Decision::Failed("admission expired".into())
                } else {
                    Decision::Skipped
                };
                return Ok(Progress::Settled(frame.lane, decision));
            }
            if let Some((id, _)) = earliest.filter(|(_, end)| *end <= now) {
                return Ok(Progress::Expired(id));
            }
            for _ in 0..self.parked.len() {
                let mut frame = self.parked.pop_front().unwrap();
                let (status, id, stream) = ep.admit(&frame.item, frame.bytes.clone())?;
                match status {
                    "accepted" => self.pending.push((frame.lane, id)),
                    "fenced" | "closed" => {
                        return Ok(Progress::Settled(frame.lane, Decision::Skipped))
                    }
                    "busy" | "full" => {
                        frame.stream = stream;
                        frame.generation = id.0;
                        // A later parked target may now be fenced. Inspect
                        // every target once, even at capacity.
                        self.parked.push_back(frame);
                    }
                    _ => {
                        return Err(PyRuntimeError::new_err(format!(
                            "unexpected send status: {status}"
                        )))
                    }
                }
            }
            if earliest.is_none() && self.pending.is_empty() && self.parked.is_empty() {
                return Ok(Progress::Done);
            }
            let build =
                earliest.is_some() && self.pending.len() + self.parked.len() < ep.config.send_slots;
            let end = self
                .parked
                .iter()
                .map(|p| p.item.deadline)
                .chain(earliest.map(|(_, end)| end))
                .min();
            let blocked = if build {
                Vec::new()
            } else {
                self.parked
                    .iter()
                    .map(|p| (p.stream.as_str(), p.generation, p.item.key.as_str()))
                    .collect()
            };
            let Some(event) = ep.engine.wait_send_activity(
                self.pending.iter().map(|p| p.1),
                end,
                &blocked,
                Some(revision),
            ) else {
                return Ok(Progress::Input);
            };
            match event {
                SendProgress::Completed(op) => {
                    let i = self.pending.iter().position(|p| p.1 == op).unwrap();
                    let decision = ep.settle(op);
                    let (lane, _) = self.pending.remove(i);
                    return Ok(Progress::Settled(lane, decision?));
                }
                SendProgress::Space if build => return Ok(Progress::Build),
                SendProgress::Space | SendProgress::Expired => continue,
                SendProgress::Closed => {
                    return Err(PyRuntimeError::new_err("native terminal sender closed"))
                }
                SendProgress::Unknown(_) => {
                    return Err(PyRuntimeError::new_err("missing native send decision"))
                }
            }
        }
    }
}

impl Endpoint {
    pub(crate) fn notify_producer_input(&self) {
        self.engine.notify_producer_input();
    }

    pub(crate) fn with_window(
        &self,
        py: Python<'_>,
        process: impl FnOnce(&mut Window<'_>) -> PyResult<()>,
    ) -> PyResult<()> {
        let _permit = py.detach(|| self.sender.acquire())?;
        // Retain all accepted IDs outside the catch boundary. Return the
        // first error only after every open operation has been acknowledged.
        let mut window = Window {
            endpoint: self,
            pending: Vec::new(),
            parked: VecDeque::new(),
        };
        let mut result = catch_unwind(AssertUnwindSafe(|| process(&mut window)))
            .unwrap_or_else(|_| Err(PyRuntimeError::new_err("native terminal delivery panicked")));
        if !window.pending.is_empty() {
            result = py.detach(|| {
                for (_, op) in window.pending {
                    result = result.and(self.settle(op).map(drop));
                }
                result
            });
        }
        result
    }
}
