// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Ordered producers reserve the physical key and bytes together. A
//! transient shortage precedes the runtime grant, so waiting for space
//! cannot consume a sequence or count as a failed send attempt.

use super::{identifier, valid_key, Lease, Offer, Phase, Source, Transfers};
use std::io;
use std::sync::Arc;

pub struct Publication {
    owner: Arc<Transfers>,
    key: String,
    generation: String,
    lease: Arc<Lease>,
    committed: bool,
}

impl Transfers {
    pub fn reserve_frame(
        self: &Arc<Self>,
        key: &str,
        size: usize,
        stream: &str,
        ordinal: u64,
    ) -> io::Result<Publication> {
        if !valid_key(key) || stream.is_empty() || size == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let generation = identifier()?;
        let mut state = self.active()?;
        if size > state.headroom(&self.arena) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ordered frame exceeds usable publication pool",
            ));
        }
        if let Some(source) = state.published.get(key) {
            if source.phase == Phase::Preparing
                || (source.phase == Phase::Writing && source.retired)
            {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "duplicate live ordered transfer",
            ));
        }
        let lease = self.arena.allocate(size)?;
        let offer = Offer {
            key: key.to_owned(),
            producer: self.incarnation.clone(),
            generation: generation.clone(),
            size,
            raw: true,
            protocol: self.protocol,
        };
        state.published.insert(
            key.to_owned(),
            Source {
                offer,
                lease: lease.clone(),
                phase: Phase::Preparing,
                operation: None,
                // A silently expired ordered publication would leave a gap.
                expiry: None,
                ordered: Some((stream.to_owned(), ordinal)),
                retired: false,
            },
        );
        Ok(Publication {
            owner: self.clone(),
            lease,
            key: key.to_owned(),
            generation,
            committed: false,
        })
    }

    pub fn cleanup_generation(&self, stream: &str, ordinal: u64) -> usize {
        self.state().retire_matching(|source| {
            source
                .ordered
                .as_ref()
                .is_some_and(|(s, n)| s == stream && *n == ordinal)
        })
    }
}

impl Publication {
    pub fn lease(&self) -> &Lease {
        &self.lease
    }

    /// The permit check must not call the SDK, acquire the interpreter
    /// or reenter this table. It is ordered with stop and stream cleanup.
    pub fn publish_if(&mut self, live: impl FnOnce() -> bool) -> io::Result<()> {
        let mut state = self.owner.active()?;
        let source = state
            .published
            .get_mut(&self.key)
            .ok_or(io::ErrorKind::Interrupted)?;
        if source.offer.generation != self.generation || source.phase != Phase::Preparing || !live()
        {
            return Err(io::ErrorKind::Interrupted.into());
        }
        source.phase = Phase::Ready;
        self.committed = true;
        Ok(())
    }
}

impl Drop for Publication {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut state = self.owner.state();
        if state.published.get(&self.key).is_some_and(|source| {
            source.offer.generation == self.generation && source.phase == Phase::Preparing
        }) {
            state.published.remove(&self.key);
        }
    }
}
