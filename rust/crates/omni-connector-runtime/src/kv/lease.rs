// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One receive lease spans the entire KV transaction, including companions
//! and all polling attempts. Its lock never covers provider or session work.

use std::sync::{Arc, Mutex, Weak};

pub trait Waiter: Send + Sync {
    fn wake(&self);
}

#[derive(Default)]
struct State {
    revoked: bool,
    grants: usize,
    // Success, an unknown outcome or an error may have consumed data.
    // Only an explicit negative reply rules that out.
    may_have_claimed: bool,
    displacement_pending: bool,
    // Poll is synchronous. Only the current attempt can have a waiter,
    // even if an SDK operation outlives its caller.
    waiter: Option<Weak<dyn Waiter>>,
}

impl State {
    fn issued(&self) -> bool {
        self.grants != 0 || self.may_have_claimed
    }

    fn revoke(&mut self) -> Wake {
        self.revoked = true;
        Wake(self.waiter.take())
    }
}

#[derive(Default)]
pub struct ReadLease {
    state: Mutex<State>,
}

pub struct Wake(Option<Weak<dyn Waiter>>);

impl Wake {
    /// Wake the exact parked attempt after releasing the session lock.
    pub fn notify(self) {
        if let Some(waiter) = self.0.and_then(|w| w.upgrade()) {
            waiter.wake();
        }
    }
}

impl ReadLease {
    pub fn revoked(&self) -> bool {
        self.state.lock().unwrap().revoked
    }

    pub fn revoke(&self) -> Wake {
        self.state.lock().unwrap().revoke()
    }

    /// A scheduling hint can displace a clean miss. A pending grant must
    /// settle first, so a consumer can still adopt the running prefetch.
    /// Orphaned claims are fenced by the session when the task completes.
    pub fn displace(&self) -> Option<Wake> {
        let mut state = self.state.lock().unwrap();
        if state.issued() {
            state.displacement_pending = true;
            return None;
        }
        Some(state.revoke())
    }

    pub fn adopt(&self) {
        self.state.lock().unwrap().displacement_pending = false;
    }

    pub fn issued(&self) -> bool {
        self.state.lock().unwrap().issued()
    }

    pub fn outstanding(&self) -> bool {
        self.state.lock().unwrap().grants != 0
    }

    pub fn observe(&self, caller: &Arc<impl Waiter + 'static>) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.revoked {
            return false;
        }
        state.waiter = Some(Arc::downgrade(caller) as Weak<dyn Waiter>);
        true
    }

    /// This increment and revocation have one linearization order. The
    /// caller retains the grant until it has resolved the actual operation.
    pub fn grant(self: &Arc<Self>) -> Option<Grant> {
        let mut state = self.state.lock().unwrap();
        if state.revoked {
            return None;
        }
        state.grants += 1;
        Some(Grant(Some(Arc::clone(self))))
    }
}

#[derive(Default)]
pub struct Grant(Option<Arc<ReadLease>>);

impl Grant {
    pub fn revoked(&self) -> bool {
        self.0.as_ref().is_none_or(|lease| lease.revoked())
    }

    /// A retried request with the same claim ID represents one unknown
    /// outcome. Its new grant already holds the lease. Retire the prior
    /// attempt without recording a second, independent outcome.
    pub fn handoff(&mut self, next: Grant) {
        if let (Some(old), Some(new)) = (&self.0, &next.0) {
            if Arc::ptr_eq(old, new) {
                self.settle(false);
            }
        }
        *self = next;
    }

    /// Only for a provider-confirmed absence. Timeout, error, a failed
    /// decode and unknown I/O status all retain the conservative default.
    pub fn miss(mut self) {
        self.settle(false);
    }

    fn settle(&mut self, may_have_claimed: bool) {
        let Some(lease) = self.0.take() else { return };
        let mut state = lease.state.lock().unwrap();
        state.grants -= 1;
        state.may_have_claimed |= may_have_claimed;
        if state.displacement_pending && !state.issued() {
            let wake = state.revoke();
            drop(state);
            wake.notify();
        }
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        self.settle(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Default)]
    struct Caller(AtomicBool);
    impl Waiter for Caller {
        fn wake(&self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    fn abort_before_enqueue_or_after_prepare_disallows_claim() {
        let lease = Arc::new(ReadLease::default());
        let admission = Arc::new(Caller::default());
        lease.revoke().notify();
        assert!(!lease.observe(&admission));
        assert!(lease.grant().is_none());
        let lease = Arc::new(ReadLease::default());
        let prepared = Arc::new(Caller::default());
        assert!(lease.observe(&admission));
        assert!(lease.observe(&prepared));
        let wake = lease.revoke();
        // A prepared peer descriptor cannot authorize a CLAIM even
        // before the abort caller gets around to waking the operation.
        assert!(lease.grant().is_none());
        assert!(!prepared.0.load(Ordering::Acquire));
        wake.notify();
        assert!(prepared.0.load(Ordering::Acquire));
        assert!(!admission.0.load(Ordering::Acquire));
    }

    #[test]
    fn displacement_waits_for_a_probe_and_only_retires_a_confirmed_miss() {
        let lease = Arc::new(ReadLease::default());
        lease.displace().unwrap().notify();
        assert!(lease.grant().is_none());
        let lease = Arc::new(ReadLease::default());
        let caller = Arc::new(Caller::default());
        assert!(lease.observe(&caller));
        let probe = lease.grant().unwrap();
        assert!(lease.displace().is_none());
        probe.miss();
        assert!(caller.0.load(Ordering::Acquire));
        assert!(lease.revoked() && !lease.issued());

        let lease = Arc::new(ReadLease::default());
        let probe = lease.grant().unwrap();
        assert!(lease.displace().is_none());
        lease.adopt();
        probe.miss();
        assert!(!lease.revoked() && !lease.issued());
        assert!(lease.grant().is_some());

        let lease = Arc::new(ReadLease::default());
        let grant = lease.grant().unwrap();
        assert!(lease.displace().is_none());
        drop(grant);
        assert!(lease.displace().is_none());
        assert!(!lease.revoked());
        assert!(lease.grant().is_some());
    }

    #[test]
    fn retry_keeps_one_grant_until_exact_settlement() {
        let lease = Arc::new(ReadLease::default());
        let mut grant = lease.grant().unwrap();
        assert!(lease.displace().is_none());
        grant.handoff(lease.grant().unwrap());
        assert_eq!(lease.state.lock().unwrap().grants, 1);
        assert!(!lease.revoked());
        grant.miss();
        assert!(lease.revoked() && !lease.issued());

        let lease = Arc::new(ReadLease::default());
        let mut grant = lease.grant().unwrap();
        grant.handoff(lease.grant().unwrap());
        drop(grant);
        assert!(lease.issued() && !lease.outstanding());
    }

    #[test]
    fn revoke_with_live_grants_denies_submission_and_sibling_claim() {
        let lease = Arc::new(ReadLease::default());
        let a = lease.grant().unwrap();
        let b = lease.grant().unwrap();
        lease.revoke().notify();
        assert_eq!(lease.state.lock().unwrap().grants, 2);
        assert!(lease.grant().is_none());
        drop(a);
        assert_eq!(lease.state.lock().unwrap().grants, 1);
        drop(b);
        assert_eq!(lease.state.lock().unwrap().grants, 0);
        assert!(lease.grant().is_none());
        assert!(Arc::new(ReadLease::default()).grant().is_some());
    }
}
