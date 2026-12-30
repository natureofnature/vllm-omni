// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Producer-side authority for one READ of one publication. The
//! listener never attaches to the interpreter or opens a connection.
use super::packet::{self, Claim, Offer, Registration};
use super::Credential;
use crate::control::{
    identifier,
    transfer::{Arena, Lease},
    wire::valid_key,
};
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

struct Entry {
    stream: Option<(String, u64)>,
    generation: String,
    storage: Arc<Lease>,
    offer: Option<Offer>,
    claim: Option<Claim>,
    retiring: bool,
    expires: Option<Instant>,
}

impl Entry {
    fn expired(&self, now: Instant) -> bool {
        self.claim.is_none() && self.expires.is_some_and(|end| end <= now)
    }
}

#[derive(Default)]
struct State {
    stopping: bool,
    peer: Option<String>,
    entries: HashMap<String, Entry>,
    granted: u64,
    released: u64,
}

#[derive(Default, Clone, Copy)]
pub struct Activity {
    pub ready: usize,
    pub claimed: usize,
    pub granted: u64,
    pub released: u64,
    pub stopping: bool,
}

pub struct Sources {
    auth: Credential,
    incarnation: String,
    registration: Registration,
    arena: Arc<Arena>,
    state: Mutex<State>,
    ordered: bool,
}

impl Sources {
    pub fn new(
        auth: Credential,
        incarnation: String,
        registration: Registration,
        arena: Arc<Arena>,
    ) -> io::Result<Arc<Self>> {
        Self::with_binding(auth, incarnation, registration, arena, false)
    }

    pub fn with_binding(
        auth: Credential,
        incarnation: String,
        registration: Registration,
        arena: Arc<Arena>,
        ordered: bool,
    ) -> io::Result<Arc<Self>> {
        registration.validate()?;
        if registration.capacity != arena.capacity()
            || incarnation.len() != 32
            || !incarnation.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(packet::malformed());
        }
        Ok(Arc::new(Self {
            auth,
            incarnation,
            registration,
            arena,
            state: Mutex::default(),
            ordered,
        }))
    }

    pub fn incarnation(&self) -> &str {
        &self.incarnation
    }

    pub fn authorized(&self) -> bool {
        self.state().peer.is_some()
    }
    pub fn stats(&self) -> Activity {
        let state = self.state();
        Activity {
            ready: state
                .entries
                .values()
                .filter(|e| e.offer.is_some() && e.claim.is_none())
                .count(),
            claimed: state.entries.values().filter(|e| e.claim.is_some()).count(),
            granted: state.granted,
            released: state.released,
            stopping: state.stopping,
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|err| {
            let mut state = err.into_inner();
            state.stopping = true;
            state
        })
    }

    pub fn reserve(
        self: &Arc<Self>,
        key: &str,
        size: usize,
        stream: Option<(&str, u64)>,
    ) -> io::Result<Reservation> {
        if !valid_key(key) || stream.is_some_and(|v| v.0.is_empty()) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let generation = identifier()?;
        let mut state = self.state();
        if state.stopping {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        if let Some(entry) = state.entries.get(key) {
            if entry.expired(Instant::now()) {
                state.entries.remove(key);
            } else if entry.retiring {
                return Err(io::ErrorKind::WouldBlock.into());
            } else {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
        }
        let storage = self.arena.allocate(size)?;
        let entry = Entry {
            stream: stream.map(|(id, index)| (id.to_owned(), index)),
            generation: generation.clone(),
            storage: storage.clone(),
            offer: None,
            claim: None,
            retiring: false,
            expires: None,
        };
        state.entries.insert(key.to_owned(), entry);
        Ok(Reservation {
            owner: self.clone(),
            storage,
            generation,
            key: key.to_owned(),
            committed: false,
        })
    }

    fn retire(&self, select: impl Fn(&str, &Entry) -> bool) -> usize {
        let mut state = self.state();
        let before = state.entries.len();
        state.entries.retain(|key, entry| {
            if !select(key, entry) {
                return true;
            }
            // Withdrawal shares the CLAIM lock. An existing claim
            // exclusively retains the exact allocation until RELEASE.
            entry.retiring = true;
            entry.claim.is_some()
        });
        before - state.entries.len()
    }
    pub fn cleanup(&self, key: &str, prefix: bool) -> usize {
        self.retire(|k, _| if prefix { k.starts_with(key) } else { k == key })
    }
    pub fn retire_stream(&self, stream: &str, epoch: u64) -> usize {
        self.retire(|_, e| {
            e.stream
                .as_ref()
                .is_some_and(|(s, g)| s == stream && *g == epoch)
        })
    }
    pub fn reap(&self, now: Instant) -> usize {
        self.retire(|_, e| e.expired(now))
    }
    pub fn close(&self) {
        let mut state = self.state();
        state.stopping = true;
        state.entries.retain(|_, e| e.claim.is_some());
    }

    pub fn respond(&self, frame: &[u8]) -> Vec<u8> {
        self.respond_if(frame, || true)
    }
    /// Invoke the nonblocking exposure hook only at the authenticated
    /// claim boundary and before publishing a registration. RELEASE
    /// remains available during shutdown.
    pub fn respond_if(&self, frame: &[u8], expose: impl FnOnce() -> bool) -> Vec<u8> {
        if self.ordered {
            if let Some(reply) = self.auth.respond_challenge(frame, |sender, receiver| {
                let mut state = self.state();
                !state.stopping
                    && sender == self.incarnation
                    && sender != receiver
                    && state.peer.get_or_insert_with(|| receiver.to_owned()) == receiver
            }) {
                return reply;
            }
        }
        self.auth.respond(frame, |body| self.handle(body, expose))
    }

    fn handle(&self, body: &[u8], expose: impl FnOnce() -> bool) -> io::Result<Vec<u8>> {
        let (&kind, input) = body.split_first().ok_or_else(packet::malformed)?;
        let mut state = self.state();
        if state.stopping && kind != packet::RELEASE {
            return Ok(vec![packet::CLOSED]);
        }
        if self.ordered && state.peer.is_none() {
            return Ok(vec![packet::REJECTED]);
        }
        match kind {
            packet::HELLO if input.is_empty() => packet::hello(&self.incarnation),
            packet::QUERY => {
                let key = packet::key(input, &self.incarnation).ok_or_else(packet::malformed)?;
                let Some(entry) = state
                    .entries
                    .get(key)
                    .filter(|v| v.claim.is_none() && !v.expired(Instant::now()))
                else {
                    return Ok(vec![packet::EMPTY]);
                };
                entry
                    .offer
                    .as_ref()
                    .map_or(Ok(vec![packet::EMPTY]), Offer::answer)
            }
            packet::CLAIM | packet::RELEASE => {
                let claim = Claim::parse(input).ok_or_else(packet::malformed)?;
                if claim.offer.producer != self.incarnation
                    || claim.receiver == self.incarnation
                    || state.peer.as_ref().is_some_and(|p| p != &claim.receiver)
                {
                    return Ok(vec![packet::REJECTED]);
                }
                let release = kind == packet::RELEASE;
                let key = &claim.offer.key;
                let Some(entry) = state
                    .entries
                    .get_mut(key)
                    .filter(|e| e.offer.as_ref() == Some(&claim.offer))
                else {
                    return Ok(vec![if release {
                        packet::ACK
                    } else {
                        packet::REJECTED
                    }]);
                };
                if entry.claim.as_ref().is_some_and(|op| op != &claim) {
                    return Ok(vec![packet::REJECTED]);
                }
                if release {
                    // A release that arrives before its claim fences that
                    // generation too. Its delayed claim can no longer win.
                    state.entries.remove(key);
                    state.released += 1;
                    return Ok(vec![packet::ACK]);
                }
                if entry.expired(Instant::now()) || !expose() {
                    return Ok(vec![packet::REJECTED]);
                }
                let offset = entry.storage.offset();
                if entry.claim.is_none() {
                    entry.claim = Some(claim.clone());
                    state.granted += 1;
                    state.peer.get_or_insert(claim.receiver);
                }
                drop(state);
                self.registration.region(offset)
            }
            _ => Err(packet::malformed()),
        }
    }
}

pub struct Reservation {
    owner: Arc<Sources>,
    storage: Arc<Lease>,
    generation: String,
    key: String,
    committed: bool,
}
impl Reservation {
    pub fn lease(&self) -> &Lease {
        &self.storage
    }
    pub fn publish(
        mut self,
        raw: bool,
        digest: [u8; 32],
        expires: Option<Instant>,
        live: impl FnOnce() -> bool,
    ) -> io::Result<Offer> {
        let offer = Offer {
            key: self.key.clone(),
            producer: self.owner.incarnation.clone(),
            generation: self.generation.clone(),
            size: self.storage.size(),
            raw,
            digest,
        };
        let mut state = self.owner.state();
        if state.stopping || expires.is_some_and(|t| t <= Instant::now()) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let entry = state
            .entries
            .get_mut(&self.key)
            .filter(|e| e.generation == self.generation)
            .ok_or(io::ErrorKind::Interrupted)?;
        if !live() {
            return Err(io::ErrorKind::Interrupted.into());
        }
        entry.offer = Some(offer.clone());
        entry.expires = expires;
        self.committed = true;
        Ok(offer)
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.committed {
            let mut state = self.owner.state();
            if state
                .entries
                .get(&self.key)
                .is_some_and(|e| e.generation == self.generation && e.offer.is_none())
            {
                state.entries.remove(&self.key);
            }
        }
    }
}
