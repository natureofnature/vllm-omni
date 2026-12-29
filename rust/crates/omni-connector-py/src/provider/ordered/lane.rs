// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Bounded, single-client SDK lane. Runtime callers manipulate only Rust
//! tickets here. No vendor or interpreter work runs under the lane lock.

use super::lock;
use omni_connector_runtime::transport::{
    monotonic, Claim, Error, PendingClaim, SendPermit, Transport,
};
use omni_connector_runtime::{Request, SendBytes};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::task::Poll;
use std::time::{Duration, Instant};

pub(super) type ResultBytes = Result<Vec<u8>, Error>;

pub(super) enum RequestData {
    Put(SendBytes, Arc<SendPermit>),
    Get(Option<usize>),
}

pub(super) struct Ticket {
    pub key: String,
    pub deadline: Duration,
    pub data: RequestData,
    withdrawn: AtomicBool,
    result: Mutex<Option<ResultBytes>>,
}

impl Ticket {
    fn complete(&self, result: ResultBytes) {
        *lock(&self.result) = Some(result);
        if let RequestData::Put(_, permit) = &self.data {
            permit.returned();
        }
    }
}

#[derive(Default)]
struct State {
    started: bool,
    sealed: bool,
    stopped: bool,
    joined: bool,
    failure: Option<String>,
    queue: VecDeque<Arc<Ticket>>,
    running: Option<Arc<Ticket>>,
    submitted: u64,
    calls: u64,
    successes: u64,
    misses: u64,
    abandoned: u64,
}

pub(super) struct Lane {
    capacity: usize,
    state: Mutex<State>,
    changed: Condvar,
}

pub(super) enum Next {
    Invoke(Arc<Ticket>),
    Idle,
    Stop,
}

impl Lane {
    pub fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            state: Mutex::default(),
            changed: Condvar::new(),
        })
    }

    pub fn ready(&self) {
        lock(&self.state).started = true;
        self.changed.notify_all();
    }

    pub fn sealed(&self) -> bool {
        let state = lock(&self.state);
        state.sealed || state.stopped
    }

    pub fn is_stopped(&self) -> bool {
        lock(&self.state).stopped
    }

    pub fn wait_started(&self, timeout: Duration) -> Result<bool, String> {
        let start = Instant::now();
        let mut state = lock(&self.state);
        while !state.started && !state.sealed {
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Ok(false);
            }
            state = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if state.sealed {
            Err(state
                .failure
                .clone()
                .unwrap_or_else(|| "store lane closed at startup".to_owned()))
        } else {
            Ok(true)
        }
    }

    pub fn failure(&self) -> Option<String> {
        lock(&self.state).failure.clone()
    }

    pub fn joined(&self) {
        lock(&self.state).joined = true;
    }

    pub fn counters(&self) -> [(&'static str, u64); 11] {
        let state = lock(&self.state);
        [
            ("capacity", self.capacity as u64),
            ("queued", state.queue.len() as u64),
            ("in_flight", u64::from(state.running.is_some())),
            ("submitted", state.submitted),
            ("sdk_calls", state.calls),
            ("successes", state.successes),
            ("misses", state.misses),
            ("abandoned", state.abandoned),
            ("stopped", u64::from(state.stopped)),
            ("joined", u64::from(state.joined)),
            ("failed", u64::from(state.failure.is_some())),
        ]
    }

    fn enqueue(&self, ticket: &Arc<Ticket>) -> Result<(), Error> {
        let mut state = lock(&self.state);
        if state.sealed || !state.started {
            return Err(Error::Permanent(io::Error::other("store lane is closed")));
        }
        if state.queue.len() + usize::from(state.running.is_some()) >= self.capacity {
            return Err(Error::Retryable(io::ErrorKind::WouldBlock.into()));
        }
        if monotonic()? >= ticket.deadline {
            return Err(Error::Expired);
        }
        state.queue.push_back(Arc::clone(ticket));
        state.submitted += 1;
        self.changed.notify_one();
        Ok(())
    }

    pub fn next(&self, wait: bool) -> Next {
        let mut state = lock(&self.state);
        if wait && state.queue.is_empty() && !state.sealed {
            state = self
                .changed
                .wait_timeout(state, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if state.sealed {
            return Next::Stop;
        }
        let Some(ticket) = state.queue.pop_front() else {
            return Next::Idle;
        };
        state.running = Some(Arc::clone(&ticket));
        Next::Invoke(ticket)
    }

    /// Final admission after the host has reacquired the interpreter.
    pub fn begin(&self, ticket: &Ticket) -> Result<(), Error> {
        let mut state = lock(&self.state);
        if ticket.withdrawn.load(Relaxed) {
            return Err(match ticket.data {
                RequestData::Get(_) => Error::Miss,
                RequestData::Put(..) => Error::Expired,
            });
        }
        if state.sealed {
            return Err(Error::Permanent(io::Error::other(
                "store lane sealed before dispatch",
            )));
        }
        if let RequestData::Put(_, permit) = &ticket.data {
            // Popping a ticket reserves its lane slot. The grant is the
            // only point where it becomes physically in flight.
            permit.begin()?;
        } else if monotonic()? >= ticket.deadline {
            return Err(Error::Expired);
        }
        state.calls += 1;
        Ok(())
    }

    pub fn finish(&self, mut result: ResultBytes) {
        let ticket = {
            let mut state = lock(&self.state);
            // A peer lane may have failed while this SDK call was in
            // progress. Its physical return only retires that operation.
            if let Some(failure) = &state.failure {
                result = Err(Error::Unknown(io::Error::other(failure.clone())));
            }
            match &result {
                Ok(_) => state.successes += 1,
                Err(Error::Miss) => state.misses += 1,
                _ => {}
            }
            state.running.take()
        };
        if let Some(ticket) = ticket {
            ticket.complete(result);
        }
    }

    fn abandon(&self, ticket: &Arc<Ticket>) {
        let removed = {
            let mut state = lock(&self.state);
            ticket.withdrawn.store(true, Relaxed);
            state.abandoned += 1;
            let index = state.queue.iter().position(|t| Arc::ptr_eq(t, ticket));
            index.and_then(|i| state.queue.remove(i))
        };
        // An active SDK probe cannot be cancelled by its logical waiter.
        // The runtime continues polling its token to physical retirement.
        if let Some(t) = removed {
            t.complete(Err(match t.data {
                RequestData::Put(..) => Error::Expired,
                RequestData::Get(_) => Error::Miss,
            }));
        }
    }

    pub fn seal(&self, failure: Option<&str>) {
        let queued = {
            let mut state = lock(&self.state);
            state.sealed = true;
            if let Some(reason) = failure {
                state.failure.get_or_insert_with(|| reason.to_owned());
            }
            std::mem::take(&mut state.queue)
        };
        self.changed.notify_all();
        for ticket in queued {
            ticket.complete(Err(Error::Permanent(io::Error::other(
                failure
                    .unwrap_or("store lane stopped before dispatch")
                    .to_owned(),
            ))));
        }
    }

    pub fn stopped(&self) {
        lock(&self.state).stopped = true;
        self.changed.notify_all();
    }
}

pub(super) struct Adapter {
    pub lane: Arc<Lane>,
    pub source: u32,
    pub target: u32,
    pub sending: bool,
    pub separator: char,
    pub scope: String,
}

impl Adapter {
    fn ticket(&self, req: &Request, data: RequestData) -> Result<Arc<Ticket>, Error> {
        // Store reads are non-destructive. Namespace by deployment and
        // physical edge, and keep vendor keys bounded and ASCII-only.
        let mut hash = Sha256::new();
        hash.update((self.scope.len() as u64).to_le_bytes());
        hash.update(self.scope.as_bytes());
        hash.update(req.key.as_bytes());
        let key = format!(
            "omni_{:x}{}{}_{}",
            hash.finalize(),
            self.separator,
            self.source,
            self.target
        );
        let ticket = Arc::new(Ticket {
            key,
            data,
            withdrawn: AtomicBool::default(),
            deadline: req.deadline,
            result: Mutex::default(),
        });
        self.lane.enqueue(&ticket)?;
        Ok(ticket)
    }
}

struct Probe {
    lane: Arc<Lane>,
    ticket: Arc<Ticket>,
}

impl PendingClaim for Probe {
    fn poll(&mut self) -> Poll<ResultBytes> {
        lock(&self.ticket.result)
            .take()
            .map_or(Poll::Pending, Poll::Ready)
    }

    fn abandon(&mut self) {
        self.lane.abandon(&self.ticket);
    }
}

impl Transport for Adapter {
    fn deferred_start(&self) -> bool {
        true
    }

    fn publish(
        &self,
        request: &Request,
        to_stage: u32,
        payload: &SendBytes,
        permit: Option<Arc<SendPermit>>,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        if !self.sending || self.target != to_stage {
            return Err(Error::Permanent(io::Error::other("wrong store send route")));
        }
        let permit =
            permit.ok_or_else(|| Error::Permanent(io::Error::other("missing store admission")))?;
        let ticket = self.ticket(
            request,
            RequestData::Put(payload.clone(), Arc::clone(&permit)),
        )?;
        // Wait without either the ticket result or lane mutex. The
        // runtime revokes a pending grant before reporting expiration.
        if let Err(error) = permit.wait() {
            if matches!(error, Error::Expired) {
                self.lane.abandon(&ticket);
            }
            return Err(error);
        }
        lock(&ticket.result).take().expect("store result missing")?;
        committed();
        Ok(())
    }

    fn start_claim(&self, req: &Request, size: Option<usize>) -> Result<Claim, Error> {
        if self.sending {
            return Err(Error::Permanent(io::Error::other(
                "wrong store receive route",
            )));
        }
        let ticket = self.ticket(req, RequestData::Get(size))?;
        Ok(Claim::Pending(Box::new(Probe {
            lane: Arc::clone(&self.lane),
            ticket,
        })))
    }

    fn cleanup_generation(&self, _: &str, _: u64) -> io::Result<usize> {
        // Both services manage retention. A runtime generation never
        // deletes a visible item out from under its downstream reader.
        Ok(0)
    }
}
