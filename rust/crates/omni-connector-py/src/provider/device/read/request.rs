// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Keep one read authoritative across caller expiry, late SDK completion
//! and the final decode. A cancelled queue entry never starts a claim.
use omni_connector_runtime::control::read::Offer;
use omni_connector_runtime::kv::lease::{Grant, ReadLease, Waiter};
use omni_connector_runtime::transport::ReceivePermit;
use pyo3::prelude::*;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};
pub(super) struct Output {
    pub value: Py<PyAny>,
    pub raw: bool,
    pub size: usize,
}

pub(super) enum Failure {
    Busy,
    Terminal(String),
}

pub(super) type ReadResult = Result<Option<Output>, Failure>;

#[derive(Default)]
struct State {
    grant: Option<Grant>,
    cancelled: bool,
    claimed: bool,
    submitted: bool,
    published: bool,
    result: Option<ReadResult>,
}

pub(super) enum Access {
    Direct(Option<Arc<ReadLease>>),
    Ordered {
        permit: ReceivePermit,
        expected: Option<usize>,
        deadline: Duration,
    },
}

pub(super) struct Read {
    pub key: String,
    pub wire: String,
    pub end: Instant,
    pub receipt: Option<Offer>,
    pub managed: bool,
    pub access: Access,
    state: Mutex<State>,
    wake: Condvar,
}

fn late(claimed: bool) -> ReadResult {
    if claimed {
        Err(Failure::Terminal(
            "native device READ cancelled or expired after claim".into(),
        ))
    } else {
        Ok(None)
    }
}

impl Waiter for Read {
    fn wake(&self) {
        self.cancel()
    }
}

impl Read {
    pub fn new(
        key: &str,
        wire: &str,
        end: Instant,
        receipt: Option<Offer>,
        managed: bool,
        access: Access,
    ) -> Arc<Self> {
        Arc::new(Self {
            key: key.to_owned(),
            wire: wire.to_owned(),
            end,
            receipt,
            managed,
            access,
            state: Mutex::default(),
            wake: Condvar::new(),
        })
    }
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|err| {
            let mut state = err.into_inner();
            state.cancelled = true;
            state
        })
    }

    pub fn cancel(&self) {
        self.lock().cancelled = true;
        self.wake.notify_all();
    }
    pub fn observe(self: &Arc<Self>) -> bool {
        match &self.access {
            Access::Direct(Some(lease)) => lease.observe(self),
            _ => true,
        }
    }
    pub fn revoked(&self) -> bool {
        match &self.access {
            Access::Direct(lease) => lease.as_ref().is_some_and(|l| l.revoked()),
            Access::Ordered { permit, .. } => permit.withdrawn(),
        }
    }
    fn live(&self, state: &State) -> bool {
        !state.cancelled && Instant::now() < self.end && !self.revoked()
    }
    pub fn active(&self) -> bool {
        self.live(&self.lock())
    }

    pub fn claimed(&self) -> bool {
        self.lock().claimed
    }

    fn advance(&self, state: &mut State, submit: bool) -> bool {
        if !self.live(state) || state.claimed != submit || state.submitted {
            return false;
        }
        let phase = if submit {
            &mut state.submitted
        } else {
            &mut state.claimed
        };
        if let Access::Ordered { permit, .. } = &self.access {
            return permit.begin_phase(phase);
        }
        if let Access::Direct(Some(lease)) = &self.access {
            let Some(grant) = lease.grant() else {
                return false;
            };
            state.grant = Some(grant);
        }
        *phase = true;
        true
    }

    pub fn begin_claim(&self) -> bool {
        self.advance(&mut self.lock(), false)
    }

    pub fn declined(&self) {
        let grant = {
            let mut state = self.lock();
            debug_assert!(!state.submitted);
            state.claimed = false;
            state.grant.take()
        };
        if let Some(grant) = grant {
            grant.miss();
        }
    }

    pub fn submit(&self) -> bool {
        self.advance(&mut self.lock(), true)
    }

    pub fn finish(&self, result: ReadResult) {
        let mut s = self.lock();
        if !s.published && self.live(&s) {
            s.published = true;
            s.result = Some(result);
        }
        drop(s);
        self.wake.notify_all();
    }

    pub fn wait(&self) -> ReadResult {
        let mut s = self.lock();
        loop {
            // Preserve a terminal SDK failure even when owner retirement
            // has concurrently cancelled outstanding callers.
            if let Some(Err(_)) = &s.result {
                return s.result.take().expect("a terminal result is present");
            }
            if self.revoked() {
                return Err(Failure::Terminal("native device READ cancelled".into()));
            }
            if !self.live(&s) {
                s.cancelled = true;
                return late(s.claimed);
            }
            if let Some(result) = s.result.take() {
                return result;
            }
            let remaining = self.end.saturating_duration_since(Instant::now());
            s = self
                .wake
                .wait_timeout(s, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}
