// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One producer's publication and claim table. It contains no vendor or
//! Python objects. The SDK host owns the actual registrations and their
//! charges until deregistration succeeds.

use super::metadata::Metadata;
use super::wire::{identifier, valid_key, Discovery, Query, ACK, NOT_FOUND};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

const CLAIM_LIMIT: usize = 256;
pub const LEGACY_HISTORY: usize = 65_536;

/// Only Python wildcard GETs need history across publications. A claim
/// identifier is a fresh UUID per read. Active claims live in Entry and
/// are never evicted. An exceptionally late wildcard replay after FIFO
/// eviction can pin a publication, but cannot release another reader.
#[derive(Default)]
struct History {
    seen: HashSet<Arc<str>>,
    fifo: VecDeque<Arc<str>>,
    evictions: u64,
    refused: u64,
}

impl History {
    fn remember(&mut self, id: &str) {
        if self.seen.contains(id) {
            return;
        }
        if self.fifo.len() >= LEGACY_HISTORY {
            if let Some(old) = self.fifo.pop_front() {
                self.seen.remove(&old);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        let id = Arc::<str>::from(id);
        self.seen.insert(id.clone());
        self.fifo.push_back(id);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub bytes: usize,
    pub entries: usize,
}

#[derive(Default)]
struct Budget {
    bytes: AtomicUsize,
    entries: AtomicUsize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Usage {
    pub held_bytes: usize,
    pub held_entries: usize,
    pub publications: usize,
    pub claims: usize,
    pub claimed_bytes: usize,
    pub oldest_claim: Duration,
    pub legacy_tombstones: usize,
    pub legacy_evictions: u64,
    pub legacy_refused: u64,
    pub retired: usize,
}

/// The registration owner retains this charge through SDK cleanup, including
/// after an ACK. The address cannot become available merely by deleting a key.
pub struct Charge {
    key: String,
    generation: String,
    published: bool,
    held: Arc<Held>,
}

struct Held {
    bytes: usize,
    budget: Arc<Budget>,
    // Ordered runtime owner, independent of the wire lease generation.
    owner: Option<(String, u64)>,
}

impl Held {
    fn belongs_to(&self, stream: &str, generation: u64) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|(s, g)| s == stream && *g == generation)
    }
}

impl Charge {
    pub fn generation(&self) -> &str {
        &self.generation
    }

    pub fn size(&self) -> usize {
        self.held.bytes
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.budget.bytes.fetch_sub(self.bytes, Relaxed);
        self.budget.entries.fetch_sub(1, Relaxed);
    }
}

struct Claim {
    since: Instant,
    legacy: bool,
}

struct Entry {
    generation: String,
    deadline: Instant,
    held: Arc<Held>,
    metadata: Arc<Metadata>,
    claims: HashMap<String, Claim>,
    // Even a duplicate GET delayed until after ACK must not acquire a
    // new lease. Preserve tombstones until this generation is retired.
    acknowledged: HashSet<String>,
    sealed: bool,
}

impl Entry {
    fn open(&self, closing: bool) -> bool {
        !closing
            && !self.sealed
            && Instant::now() < self.deadline
            && self.claims.len() + self.acknowledged.len() < CLAIM_LIMIT
    }
}

#[derive(Default)]
struct State {
    history: History,
    preparing: HashMap<String, Weak<Held>>,
    published: HashMap<String, Entry>,
    retired: Vec<(String, Arc<Held>)>,
    closing: bool,
}

impl State {
    fn retire(&mut self, key: &str) -> bool {
        if let Some(entry) = self.published.get_mut(key) {
            if !entry.claims.is_empty() {
                entry.sealed = true;
                return false;
            }
        }
        if let Some(entry) = self.published.remove(key) {
            self.retired.push((entry.generation, entry.held));
            return true;
        }
        false
    }
}

pub struct Book {
    limits: Limits,
    budget: Arc<Budget>,
    state: Mutex<State>,
}

impl Book {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            budget: Arc::default(),
            state: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn usage(&self) -> Usage {
        let state = self.lock();
        let mut counts = Usage {
            held_bytes: self.budget.bytes.load(Relaxed),
            held_entries: self.budget.entries.load(Relaxed),
            publications: state.published.len(),
            retired: state.retired.len(),
            legacy_tombstones: state.history.seen.len(),
            legacy_evictions: state.history.evictions,
            legacy_refused: state.history.refused,
            ..Usage::default()
        };
        for entry in state.published.values() {
            counts.claims += entry.claims.len();
            if !entry.claims.is_empty() {
                counts.claimed_bytes += entry.held.bytes;
                for claim in entry.claims.values() {
                    counts.oldest_claim = counts.oldest_claim.max(claim.since.elapsed());
                }
            }
        }
        counts
    }

    pub fn reserve(&self, key: &str, bytes: usize) -> io::Result<Charge> {
        self.reserve_for(key, bytes, None)
    }

    pub fn reserve_for(
        &self,
        key: &str,
        bytes: usize,
        owner: Option<(String, u64)>,
    ) -> io::Result<Charge> {
        if !valid_key(key) {
            return Err(io::Error::other("invalid transfer key"));
        }
        let generation = identifier()?;
        let mut state = self.lock();
        if state.closing {
            return Err(io::Error::other("producer closing"));
        }
        if bytes > self.limits.bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "transfer exceeds registered memory limit",
            ));
        }
        if owner.is_some() {
            // A still readable ordered frame is never replaceable, even
            // before its GET. Explicit cleanup seals a pinned publication.
            // Only the delayed DONE now prevents reuse of that key.
            if let Some(previous) = state.published.get(key) {
                return Err(if previous.sealed && !previous.claims.is_empty() {
                    io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "ordered claim still pinned after cleanup",
                    )
                } else {
                    io::Error::other("duplicate live ordered frame")
                });
            }
            // Revocation can precede physical release of an unpublished
            // reservation. Await that capacity without a new SDK attempt.
            if state
                .preparing
                .get(key)
                .is_some_and(|pending| pending.strong_count() != 0)
            {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "ordered frame still being prepared",
                ));
            }
        }
        if self.budget.entries.load(Relaxed) >= self.limits.entries
            || self
                .budget
                .bytes
                .load(Relaxed)
                .checked_add(bytes)
                .is_none_or(|n| n > self.limits.bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "registered memory budget exhausted",
            ));
        }
        if state
            .published
            .get(key)
            .is_some_and(|p| !p.claims.is_empty())
        {
            return Err(io::Error::other("cannot replace a claimed transfer"));
        }
        if state
            .preparing
            .get(key)
            .is_some_and(|pending| pending.strong_count() != 0)
        {
            return Err(io::Error::other("another publication is being prepared"));
        }
        if state.preparing.len() >= self.limits.entries {
            state
                .preparing
                .retain(|_, charge| charge.strong_count() != 0);
        }
        self.budget.entries.fetch_add(1, Relaxed);
        self.budget.bytes.fetch_add(bytes, Relaxed);
        let held = Arc::new(Held {
            bytes,
            budget: self.budget.clone(),
            owner,
        });
        state
            .preparing
            .insert(key.to_owned(), Arc::downgrade(&held));
        Ok(Charge {
            key: key.to_owned(),
            generation,
            held,
            published: false,
        })
    }

    /// Visibility starts here, after registration. A racing READ on the
    /// old generation wins over a replacement prepared before that READ.
    pub fn publish(
        &self,
        charge: &mut Charge,
        metadata: Vec<u8>,
        lease: Duration,
    ) -> io::Result<()> {
        self.publish_if(charge, metadata, lease, || true)
    }

    /// The final check runs under the publication lock and must never
    /// perform I/O, reenter the book or acquire the interpreter.
    pub fn publish_if(
        &self,
        charge: &mut Charge,
        metadata: Vec<u8>,
        lease: Duration,
        live: impl FnOnce() -> bool,
    ) -> io::Result<()> {
        if charge.published || !Arc::ptr_eq(&charge.held.budget, &self.budget) {
            return Err(io::Error::other("invalid or reused publication"));
        }
        let metadata = Metadata::prepare(&metadata, charge.generation())
            .ok_or_else(|| io::Error::other("invalid registration metadata or generation"))?;
        let deadline = Instant::now()
            .checked_add(lease)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let entry = Entry {
            generation: charge.generation.clone(),
            deadline,
            held: charge.held.clone(),
            metadata: Arc::new(metadata),
            claims: HashMap::new(),
            acknowledged: HashSet::new(),
            sealed: false,
        };
        let mut state = self.lock();
        if state.closing
            || !state
                .preparing
                .get(&charge.key)
                .is_some_and(|pending| pending.ptr_eq(&Arc::downgrade(&charge.held)))
            || state
                .published
                .get(&charge.key)
                .is_some_and(|p| !p.claims.is_empty())
            || !live()
        {
            return Err(io::Error::other("publication fenced by close or claim"));
        }
        state.preparing.remove(&charge.key);
        state.retire(&charge.key);
        state.published.insert(charge.key.clone(), entry);
        charge.published = true;
        Ok(())
    }

    pub fn cleanup(&self, key: &str) -> bool {
        let mut state = self.lock();
        state.preparing.remove(key);
        state.retire(key)
    }

    /// Fence exactly one runtime owner. A live claim stays pinned until
    /// an ACK naming the independently generated wire lease arrives.
    pub fn cleanup_generation(&self, stream: &str, generation: u64) -> usize {
        let mut state = self.lock();
        state.preparing.retain(|_, pending| {
            pending
                .upgrade()
                .is_some_and(|p| !p.belongs_to(stream, generation))
        });
        let keys: Vec<_> = state
            .published
            .iter()
            .filter(|(_, entry)| entry.held.belongs_to(stream, generation))
            .map(|(key, _)| key.clone())
            .collect();
        keys.into_iter().filter(|k| state.retire(k)).count()
    }

    pub fn cleanup_prefix(&self, prefix: &str) -> usize {
        let mut state = self.lock();
        state.preparing.retain(|key, _| !key.starts_with(prefix));
        let keys: Vec<_> = state
            .published
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        keys.into_iter().filter(|k| state.retire(k)).count()
    }

    pub fn expire(&self, time: Instant) {
        let mut state = self.lock();
        let keys: Vec<_> = state
            .published
            .iter()
            .filter(|(_, entry)| entry.deadline <= time && entry.claims.is_empty())
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            state.retire(&key);
        }
    }

    /// The host can now deregister these generations. Never invoke an SDK
    /// or drop a client while holding the table lock.
    pub fn take_retired(&self) -> Vec<String> {
        let retired = std::mem::take(&mut self.lock().retired);
        retired
            .into_iter()
            .map(|(generation, _)| generation)
            .collect()
    }

    pub fn close(&self) {
        let mut state = self.lock();
        state.closing = true;
        state.preparing.clear();
        let keys: Vec<_> = state.published.keys().cloned().collect();
        for key in keys {
            state.retire(&key);
        }
    }

    pub fn respond(&self, request: &[u8]) -> Vec<u8> {
        if let Some((key, sized)) = Discovery::key(request) {
            let state = self.lock();
            return Discovery::reply(
                state
                    .published
                    .get(key)
                    .filter(|entry| entry.open(state.closing))
                    .map(|entry| (entry.generation.as_str(), entry.held.bytes)),
                sized,
            );
        }
        let Some((query, done)) = Query::decode(request) else {
            return NOT_FOUND.to_vec();
        };
        if done {
            self.ack(query);
            return ACK.to_vec();
        }
        self.claim(&query)
            .map(|metadata| metadata.reply(&query.claim_id))
            .unwrap_or_else(|| NOT_FOUND.to_vec())
    }

    fn claim(&self, query: &Query) -> Option<Arc<Metadata>> {
        let mut state = self.lock();
        let closing = state.closing;
        let legacy = query.generation.is_none();
        let State {
            history, published, ..
        } = &mut *state;
        if let Some(entry) = published.get_mut(&query.key) {
            if query
                .generation
                .as_ref()
                .is_some_and(|g| g != &entry.generation)
            {
                return None;
            }
            if let Some(claim) = entry.claims.get_mut(&query.claim_id) {
                claim.legacy |= legacy;
                return Some(entry.metadata.clone());
            }
            if legacy && history.seen.contains(query.claim_id.as_str()) {
                history.refused = history.refused.saturating_add(1);
                return None;
            }
            if entry.open(closing) && !entry.acknowledged.contains(&query.claim_id) {
                entry.claims.insert(
                    query.claim_id.clone(),
                    Claim {
                        since: Instant::now(),
                        legacy,
                    },
                );
                return Some(entry.metadata.clone());
            }
        }
        // A timed-out request on another connection can arrive after
        // this NOT_FOUND, when a new generation already exists.
        if legacy {
            history.remember(&query.claim_id);
        }
        None
    }

    fn ack(&self, query: Query) {
        let mut state = self.lock();
        let State {
            history, published, ..
        } = &mut *state;
        let Some(generation) = query.generation else {
            // No exact generation, no permission to unpin a registration.
            if !published
                .get(&query.key)
                .is_some_and(|entry| entry.claims.contains_key(&query.claim_id))
            {
                history.remember(&query.claim_id);
            }
            return;
        };
        let Some(entry) = published.get_mut(&query.key) else {
            return;
        };
        if generation != entry.generation {
            return;
        }
        if let Some(claim) = entry.claims.remove(&query.claim_id) {
            if claim.legacy {
                history.remember(&query.claim_id);
            }
            if entry.claims.is_empty() {
                state.retire(&query.key);
                return;
            }
        }
        if entry.acknowledged.len() < CLAIM_LIMIT {
            entry.acknowledged.insert(query.claim_id);
        } else {
            // Never evict a tombstone to admit a replay.
            entry.sealed = true;
        }
    }
}
