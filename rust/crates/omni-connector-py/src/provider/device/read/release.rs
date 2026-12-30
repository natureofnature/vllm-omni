// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One bounded queue on the SDK owner. Only a quiescent claim may enter
//! it. Retrying RELEASE never issues a second CLAIM or device operation.

use super::host::Service;
use omni_connector_runtime::control::read::{Claim, Peer};
use std::{
    collections::VecDeque,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

struct Pending {
    claim: Claim,
    due: Instant,
    end: Instant,
    backoff: Duration,
}

#[derive(Default)]
pub(super) struct Releases(VecDeque<Pending>);

impl Releases {
    pub fn full(&self, service: &Service) -> bool {
        // Leave room for one unrelated claim even with a single SDK slot.
        self.0.len() >= service.cfg.slots.clamp(2, 256)
    }

    pub fn schedule(&mut self, service: &Service, claim: Claim) {
        let now = Instant::now();
        self.0.push_back(Pending {
            claim,
            due: now,
            end: now + service.cfg.shutdown_grace,
            backoff: Duration::from_millis(25),
        });
        service.pending_releases.fetch_add(1, Relaxed);
    }

    /// At most one short control operation between reads. An unreachable
    /// producer cannot block another stream for the entire retry window.
    pub fn progress(&mut self, service: &Service, peer: &Peer) -> bool {
        let now = Instant::now();
        let Some(pos) = self.0.iter().position(|p| p.due <= now) else {
            return false;
        };
        let mut pending = self.0.remove(pos).expect("indexed release");
        let limit = now + service.cfg.control.min(Duration::from_millis(100));
        // An unrelated blocking SDK call can consume the entire retry
        // window. Give a deferred release one final bounded attempt when
        // the owner becomes available. Its original end never moves.
        let deadline = if now >= pending.end {
            limit
        } else {
            pending.end.min(limit)
        };
        if peer.release(&pending.claim, deadline).is_err() {
            let retry = Instant::now() + pending.backoff;
            if retry < pending.end {
                pending.due = retry;
                pending.backoff = (pending.backoff * 2).min(Duration::from_millis(250));
                self.0.push_back(pending);
                return true;
            }
            // The SDK is locally quiescent. The producer may still hold
            // this exact generation. Report an unclean drain.
            service.lost_release.fetch_add(1, Relaxed);
        }
        service.pending_releases.fetch_sub(1, Relaxed);
        true
    }

    pub fn drain(&mut self, service: &Service, peer: &Peer) {
        while !self.0.is_empty() {
            if !self.progress(service, peer) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}
