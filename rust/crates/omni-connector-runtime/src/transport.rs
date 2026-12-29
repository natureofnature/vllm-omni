// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Byte transport for the ordered runtime. Payload policy and decoding
//! stay above this interface. Providers own the lifetime of all SDK leases.

use super::{Request, SendBytes};
pub use omni_connector_shm::transfer::{monotonic, Error};
use omni_connector_shm::ShmBackend;
use std::io;
use std::sync::Arc;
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

pub trait Transport: Send + Sync + 'static {
    /// Record publication exactly once when a peer can discover the bytes.
    /// Returning success without this callback cannot prove publication.
    /// Retain a payload clone for any SDK access outliving this call.
    fn publish(
        &self,
        request: &Request,
        to_stage: u32,
        payload: &SendBytes,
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
    fn publish(
        &self,
        request: &Request,
        to_stage: u32,
        payload: &SendBytes,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error> {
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
