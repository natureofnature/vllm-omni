// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Byte transport for the ordered runtime. Payload policy and decoding
//! stay above this interface. Providers own the lifetime of all SDK leases.

use super::{now, Id, Request, SendBytes, Shared};
use omni_connector_core::Attempt;
pub use omni_connector_shm::transfer::{monotonic, Error};
use omni_connector_shm::ShmBackend;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::task::Poll;
use std::time::Duration;

/// A missing key is `Err(Error::Miss)`: there is no outstanding I/O and a
/// later scan may try the key again. A pending operation owns its credit.
pub enum Claim {
    Ready(Vec<u8>),
    Pending(Box<dyn PendingClaim>),
}

/// The one receive worker owns this operation. It never starts another
/// claim for the key while this token is outstanding. Neither method may
/// block. After abandon, keep polling until physical retirement is known.
/// A terminal error, including Unknown, requires successful release or
/// provider-owned quarantine. Drop must preserve that rule even on panic.
pub trait PendingClaim: Send + 'static {
    fn poll(&mut self) -> Poll<Result<Vec<u8>, Error>>;
    fn abandon(&mut self);
}

/// A driver may have spent time preparing descriptors since its request
/// was dequeued. Consult the runtime directly at final READ submission,
/// even if the receive worker has not yet called PendingClaim::abandon.
#[cfg(feature = "control-zmq")]
pub struct ReceivePermit(Authority);

#[cfg(feature = "control-zmq")]
enum Authority {
    Runtime { owner: Weak<Shared>, op: Id },
    Cache(crate::kv::lease::Grant),
}

#[cfg(feature = "control-zmq")]
impl super::Shutdown {
    pub fn receive_permit(&self, op: Id) -> ReceivePermit {
        ReceivePermit(Authority::Runtime {
            owner: self.0.clone(),
            op,
        })
    }
}

#[cfg(feature = "control-zmq")]
impl ReceivePermit {
    /// A paired push retains this grant alongside its destination lease
    /// through every poll and any asynchronous settlement.
    pub fn cache(grant: crate::kv::lease::Grant) -> Self {
        Self(Authority::Cache(grant))
    }

    /// Only after the transport proves no PULL was sent and retires
    /// the unexposed destination. A remaining owner retains uncertainty.
    pub fn unposted(self: Arc<Self>) {
        if let Ok(Self(Authority::Cache(grant))) = Arc::try_unwrap(self) {
            grant.miss();
        }
    }

    pub fn withdrawn(&self) -> bool {
        !self.active(None)
    }

    /// Mark claim or submission under the same lock as withdrawal.
    /// No provider logic runs under this lock.
    pub fn begin_phase(&self, begun: &mut bool) -> bool {
        !*begun && self.active(Some(begun))
    }

    fn active(&self, begun: Option<&mut bool>) -> bool {
        let (owner, op) = match &self.0 {
            Authority::Cache(grant) => return begun.is_none() && !grant.revoked(),
            Authority::Runtime { owner, op } => (owner, *op),
        };
        let Some(owner) = owner.upgrade() else {
            return false;
        };
        let state = owner.lock();
        if state.stopped
            || state.closing
            || !state.receives.iter().any(|r| {
                r.req.op == op && r.running && r.outcome.is_none() && now() < r.req.deadline
            })
        {
            return false;
        }
        if let Some(slot) = begun {
            *slot = true;
        }
        true
    }
}

/// A single dispatch of a deferred SDK write. Only the synchronous sender
/// selects FIFO heads, so the operation can remain Ready while its permit
/// is reserved. The control mutex orders grant, revocation and timeout.
pub struct SendPermit {
    owner: Weak<Shared>,
    op: Id,
    deadline: Duration,
    grant: OnceLock<Option<Attempt>>,
    returned: AtomicBool,
}

impl SendPermit {
    pub(super) fn new(owner: &Arc<Shared>, request: &Request) -> Self {
        Self {
            owner: Arc::downgrade(owner),
            op: request.op,
            deadline: request.deadline,
            grant: OnceLock::new(),
            returned: AtomicBool::new(false),
        }
    }

    /// Call once, immediately before entering the SDK with the host's
    /// admission lock held. No SDK work is allowed on an error.
    pub fn begin(&self) -> Result<(), Error> {
        let owner = self.owner.upgrade().ok_or(Error::Expired)?;
        let mut state = owner.lock();
        let time = now();
        if state.settle(time) {
            owner.signal();
        }
        if self.grant.get().is_some() || state.stopped || state.closing {
            return Err(Error::Expired);
        }
        let attempt = state
            .sends
            .iter_mut()
            .find(|send| send.req.op == self.op && send.outcome.is_none())
            .and_then(|send| send.decision.start(time));
        self.grant.set(attempt).expect("permit already resolved");
        attempt.map(|_| ()).ok_or(Error::Expired)
    }

    /// A multi-step producer rechecks the original grant at the point
    /// it makes a registered buffer visible. No second attempt is granted.
    #[cfg(feature = "control-zmq")]
    pub fn publishable(&self) -> bool {
        let Some(owner) = self.owner.upgrade() else {
            return false;
        };
        let state = owner.lock();
        self.grant.get().is_some_and(Option::is_some)
            && !self.returned.load(Ordering::Acquire)
            && !state.closing
            && !state.stopped
            && now() < self.deadline
            && state.sends.iter().any(|send| {
                send.req.op == self.op && send.outcome.is_none() && !send.decision.is_withdrawn()
            })
    }

    /// Notify after storing the SDK result. The shared condvar also
    /// wakes the blocked sender on stop, cancellation and timer expiry.
    pub fn returned(&self) {
        if let Some(owner) = self.owner.upgrade() {
            let _state = owner.lock();
            self.returned.store(true, Ordering::Release);
            owner.signal();
        }
    }

    pub fn wait(&self) -> Result<(), Error> {
        let owner = self.owner.upgrade().ok_or(Error::Expired)?;
        let mut state = owner.lock();
        loop {
            let time = now();
            if state.settle(time) {
                owner.signal();
            }
            if self.returned.load(Ordering::Acquire) {
                return Ok(());
            }
            if state.stopped
                || !state
                    .sends
                    .iter()
                    .any(|send| send.req.op == self.op && send.outcome.is_none())
            {
                return if self.resolve().is_some() {
                    Err(Error::Unknown(io::Error::other(
                        "store publication still outstanding",
                    )))
                } else {
                    Err(Error::Expired)
                };
            }
            state = owner.wait(state, Some(self.deadline));
        }
    }

    /// Called under the control mutex before advancing to the next
    /// dispatch. A retained permit cannot grant I/O to a later attempt.
    pub(super) fn resolve(&self) -> Option<Attempt> {
        *self.grant.get_or_init(|| None)
    }
}

pub trait Transport: Send + Sync + 'static {
    /// Defer the I/O grant until the provider has its local capacity or key lock.
    fn deferred_start(&self) -> bool {
        false
    }

    /// A deferred SDK host with no capacity has not attempted publication.
    /// In contrast, a contended SHM key consumes a retry.
    fn busy_is_capacity(&self) -> bool {
        true
    }

    /// Record publication exactly once when a peer can discover the bytes.
    /// Returning success without this callback cannot prove publication.
    /// Retain a payload clone for any SDK access outliving this call.
    fn publish(
        &self,
        request: &Request,
        to_stage: u32,
        payload: &SendBytes,
        permit: Option<Arc<SendPermit>>,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error>;

    /// Perform a short probe or return a token for an asynchronous claim.
    fn start_claim(&self, request: &Request, size: Option<usize>) -> Result<Claim, Error>;

    fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize>;

    /// A generation is sampled before the scan. Providers without a
    /// notification mechanism use the runtime's timed condition wait.
    fn wake_generation(&self) -> Option<u64> {
        None
    }

    fn wait_for_change(&self, _generation: u64, _timeout: Duration) {}

    /// Best effort only. Called under admission locks in some callers.
    /// Never block, attach to Python or acquire an SDK lock here.
    fn interrupt(&self) {}
}

pub struct Links {
    pub send: Arc<dyn Transport>,
    pub recv: Arc<dyn Transport>,
}

impl Links {
    pub fn shared(provider: Arc<dyn Transport>) -> Self {
        Self {
            send: Arc::clone(&provider),
            recv: provider,
        }
    }
}

impl From<ShmBackend> for Links {
    fn from(backend: ShmBackend) -> Self {
        Self::shared(Arc::new(backend))
    }
}

impl Transport for ShmBackend {
    fn deferred_start(&self) -> bool {
        self.uses_key_lock()
    }
    fn busy_is_capacity(&self) -> bool {
        false
    }
    fn publish(
        &self,
        request: &Request,
        to_stage: u32,
        payload: &SendBytes,
        permit: Option<Arc<SendPermit>>,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        if self.uses_key_lock() {
            let Some(permit) = permit else {
                return Err(Error::Permanent(io::Error::other(
                    "missing SHM send permit",
                )));
            };
            return self.publish_with_permit(
                omni_connector_shm::Publication {
                    stage: Some(to_stage),
                    key: &request.key,
                    bytes: payload.as_ref(),
                    end: Some(request.deadline),
                    owner: Some((&request.stream, request.op.0)),
                },
                Some(&|| permit.begin()),
                committed,
            );
        }
        self.publish_recorded(
            to_stage,
            &request.key,
            payload.as_ref(),
            Some(request.deadline),
            Some((&request.stream, request.op.0)),
            committed,
        )
    }

    fn start_claim(&self, request: &Request, size: Option<usize>) -> Result<Claim, Error> {
        self.claim(&request.key, size, Some(request.deadline))
            .map(Claim::Ready)
    }

    fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize> {
        ShmBackend::cleanup_generation(self, stream, generation)
    }

    fn wake_generation(&self) -> Option<u64> {
        self.get_wakeup_generation()
    }

    fn wait_for_change(&self, generation: u64, timeout: Duration) {
        ShmBackend::wait_for_change(self, generation, timeout);
    }

    fn interrupt(&self) {
        self.interrupt_wait();
    }
}

#[cfg(test)]
mod locked;
