// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One unambiguous owner for every requested key, including unknown GET
//! outcomes. Control operations run without the GIL or claim table lock.

use super::super::{Pool, Reservation};
use super::admission::Admission;
use super::config::Config;
use super::regions::field;
use crate::codec;
use omni_connector_runtime::control::{Channel, Discovery, Query, ACK, NOT_FOUND};
use omni_connector_runtime::kv::lease::{Grant, ReadLease};
use omni_connector_runtime::transport::ReceivePermit;
use pyo3::exceptions::{PyBlockingIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Peer {
    pub address: (String, u16),
    pub generation: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Clear,
    Retry,
    Resolve,
    Release,
    InFlight,
}

struct Request {
    grant: Grant,
    peer: Option<Peer>,
    query: Query,
    phase: Phase,
    backoff: Duration,
    agent: Option<usize>,
    budget: Option<Reservation>,
}

#[derive(Default)]
struct Slot {
    lease: Option<Arc<ReadLease>>,
    idle: Option<Request>,
    cancelled: bool,
}

#[derive(Default)]
struct Table {
    closing: bool,
    slots: HashMap<String, Slot>,
    deferred: BinaryHeap<Reverse<(Instant, String)>>,
    exit: bool,
    agents: Admission,
    busy_peers: HashSet<(String, u16)>,
}

pub(super) struct Claims {
    pub channel: Channel,
    pub handshake: Option<Arc<super::ordered::Handshake>>,
    config: Config,
    table: Mutex<Table>,
    cv: Condvar,
}

pub(super) struct Claim {
    lease: Option<Arc<ReadLease>>,
    handshake: Option<Arc<super::ordered::Handshake>>,
    // One cancellation token follows this exact logical claim into
    // the SDK driver, never a later reader of the same physical key.
    permit: Option<ReceivePermit>,
    claims: Arc<Claims>,
    request: Option<Request>,
}

impl Claims {
    pub fn new(
        channel: Channel,
        config: Config,
        handshake: Option<Arc<super::ordered::Handshake>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            channel,
            handshake,
            config,
            table: Mutex::default(),
            cv: Condvar::new(),
        })
    }

    fn table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn count(&self) -> usize {
        self.table().slots.len()
    }

    pub fn occupancy(&self) -> (usize, usize, usize) {
        self.table().agents.counts()
    }

    pub fn open(
        self: &Arc<Self>,
        key: &str,
        peer: Option<Peer>,
        permit: Option<ReceivePermit>,
        handshake: Option<Arc<super::ordered::Handshake>>,
        lease: Option<&Arc<ReadLease>>,
    ) -> PyResult<Claim> {
        let mut table = self.table();
        if table.closing {
            return Err(PyRuntimeError::new_err("NIXL endpoint closed"));
        }
        let request = if let Some(slot) = table.slots.get_mut(key) {
            let same_owner = match (lease, &slot.lease) {
                (None, None) => true,
                (Some(ours), Some(theirs)) => Arc::ptr_eq(ours, theirs),
                _ => false,
            };
            if permit.is_some()
                && !slot
                    .idle
                    .as_ref()
                    .is_some_and(|r| r.phase == Phase::InFlight)
            {
                // A prior owner can be waiting for its terminal ACK. This
                // credit has not sent a GET and may wait for that repair.
                return Err(PyBlockingIOError::new_err("NIXL key is busy before claim"));
            }
            if !same_owner
                || handshake.is_some()
                || slot.cancelled
                || !slot
                    .idle
                    .as_ref()
                    .is_some_and(|r| r.phase == Phase::Retry && r.peer == peer)
            {
                return Err(PyRuntimeError::new_err(
                    "NIXL key has an outstanding transfer",
                ));
            }
            let mut retry = slot.idle.take().expect("retry is idle");
            table
                .agents
                .resume(retry.agent.expect("unanswered GET holds a slot"));
            retry
                .budget
                .as_mut()
                .expect("unanswered GET holds its budget")
                .resume();
            self.cv.notify_all();
            retry
        } else {
            if table.slots.len() >= self.config.max_entries {
                if permit.is_some()
                    && table.slots.values().all(|slot| {
                        slot.idle
                            .as_ref()
                            .is_some_and(|r| r.phase == Phase::InFlight)
                    })
                {
                    return Err(PyRuntimeError::new_err("NIXL claim slots quarantined"));
                }
                return Err(PyBlockingIOError::new_err(
                    "NIXL receive capacity exhausted before claim",
                ));
            }
            let query = Query::new(key, peer.as_ref().and_then(|p| p.generation.clone()))?;
            table.slots.insert(
                key.into(),
                Slot {
                    lease: lease.cloned(),
                    ..Slot::default()
                },
            );
            Request {
                grant: Grant::default(),
                peer,
                query,
                phase: Phase::Clear,
                backoff: Duration::ZERO,
                agent: None,
                budget: None,
            }
        };
        Ok(Claim {
            lease: lease.cloned(),
            handshake,
            permit,
            claims: self.clone(),
            request: Some(request),
        })
    }

    fn cancel(slot: &mut Slot, agents: &mut Admission) -> bool {
        slot.cancelled = true;
        if let Some(req) = &mut slot.idle {
            if req.phase == Phase::Retry {
                req.phase = Phase::Resolve;
                if let Some(id) = req.agent.take() {
                    agents.remove(id);
                }
                req.budget = None;
                return true;
            }
        }
        false
    }

    pub fn abandon(&self, key: &str, lease: Option<&Arc<ReadLease>>) {
        let mut table = self.table();
        let Table { slots, agents, .. } = &mut *table;
        if slots
            .get_mut(key)
            .filter(|slot| {
                lease.is_none_or(|l| {
                    slot.lease
                        .as_ref()
                        .is_some_and(|owner| Arc::ptr_eq(owner, l))
                })
            })
            .is_some_and(|slot| Self::cancel(slot, agents))
        {
            table.deferred.push(Reverse((Instant::now(), key.into())));
        }
        self.cv.notify_all();
    }

    pub fn stop(&self) {
        let mut table = self.table();
        let Table {
            slots,
            deferred,
            closing,
            agents,
            ..
        } = &mut *table;
        *closing = true;
        for (key, slot) in slots {
            if Self::cancel(slot, agents) {
                deferred.push(Reverse((Instant::now(), key.clone())));
            }
        }
        self.cv.notify_all();
    }

    pub fn settled(&self) -> bool {
        self.table()
            .slots
            .values()
            .all(|s| s.idle.as_ref().is_some_and(|r| r.phase == Phase::InFlight))
    }

    fn next_repair(&self) -> Option<Request> {
        let mut table = self.table();
        while !table.exit {
            let mut skipped = Vec::new();
            let now = Instant::now();
            let mut wait = None;
            while let Some(Reverse((due, key))) = table.deferred.pop() {
                if due > now {
                    wait = Some(due - now);
                    skipped.push(Reverse((due, key)));
                    break;
                }
                let peer = table.slots[&key]
                    .idle
                    .as_ref()?
                    .peer
                    .as_ref()?
                    .address
                    .clone();
                if !table.busy_peers.insert(peer) {
                    skipped.push(Reverse((due, key)));
                    continue;
                }
                table.deferred.extend(skipped);
                let mut req = table.slots.get_mut(&key)?.idle.take()?;
                req.backoff =
                    (req.backoff * 2).clamp(Duration::from_millis(10), Duration::from_secs(1));
                return Some(req);
            }
            table.deferred.extend(skipped);
            table = match wait {
                Some(time) => {
                    self.cv
                        .wait_timeout(table, time)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
                None => self.cv.wait(table).unwrap_or_else(|e| e.into_inner()),
            };
        }
        None
    }

    pub fn start(self: &Arc<Self>) -> std::io::Result<Reaper> {
        let mut reaper = Reaper {
            claims: self.clone(),
            threads: Vec::new(),
        };
        for _ in 0..2 {
            let claims = self.clone();
            let worker = thread::Builder::new()
                .name("omni-nixl-reaper".into())
                .spawn(move || {
                    while let Some(request) = claims.next_repair() {
                        let peer = request
                            .peer
                            .as_ref()
                            .expect("managed repair")
                            .address
                            .clone();
                        let mut claim = Claim {
                            lease: None,
                            handshake: None,
                            permit: None,
                            claims: claims.clone(),
                            request: Some(request),
                        };
                        claim.repair();
                        drop(claim);
                        claims.table().busy_peers.remove(&peer);
                        claims.cv.notify_all();
                    }
                })?;
            reaper.threads.push(worker);
        }
        Ok(reaper)
    }
}

/// Dedicated control workers never attach to the interpreter or touch
/// SDK handles. At most one repair is in flight per remote endpoint.
pub(super) struct Reaper {
    claims: Arc<Claims>,
    threads: Vec<JoinHandle<()>>,
}

impl Reaper {
    pub fn running(&self) -> bool {
        self.threads.iter().all(|t| !t.is_finished())
    }

    fn stop(&self) {
        self.claims.table().exit = true;
        self.claims.cv.notify_all();
    }

    pub fn close(mut self) -> bool {
        self.stop();
        let mut joined = true;
        for thread in self.threads.drain(..) {
            joined &= thread.join().is_ok();
        }
        joined
    }
}

impl Drop for Reaper {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut req = self.request.take().expect("live claim");
        let mut table = self.claims.table();
        let key = req.query.key.clone();
        if req.phase == Phase::Retry && table.slots.get(&key).is_some_and(|s| s.cancelled) {
            req.phase = Phase::Resolve;
        }
        if !matches!(req.phase, Phase::Retry | Phase::InFlight) {
            if let Some(id) = req.agent.take() {
                table.agents.remove(id);
            }
            req.budget = None;
        } else {
            if let Some(id) = req.agent {
                if req.phase == Phase::Retry {
                    table.agents.unanswered(id);
                } else {
                    table.agents.fault(id);
                }
            }
            if let Some(memory) = &mut req.budget {
                memory.retain();
            }
        }
        self.claims.cv.notify_all();
        let slot = table.slots.get_mut(&key).expect("claim retains its slot");
        if req.phase == Phase::Clear {
            table.slots.remove(&key);
            return;
        }
        let repair = matches!(req.phase, Phase::Resolve | Phase::Release);
        let jitter = if req.backoff.is_zero() {
            0
        } else {
            req.query.claim_id.as_bytes()[0] % 11
        };
        let due = Instant::now() + req.backoff + Duration::from_millis(u64::from(jitter));
        slot.idle = Some(req);
        if repair {
            table.deferred.push(Reverse((due, key)));
            self.claims.cv.notify_one();
        }
    }
}

impl Claim {
    pub fn issued(&self) -> bool {
        self.current().phase != Phase::Clear
    }

    fn current(&self) -> &Request {
        self.request.as_ref().expect("live request")
    }

    fn active(&mut self) -> &mut Request {
        self.request.as_mut().expect("live request")
    }

    pub fn cancelled(&self) -> bool {
        self.lease.as_ref().is_some_and(|l| l.revoked())
            || self.permit.as_ref().is_some_and(ReceivePermit::withdrawn)
            || self
                .claims
                .table()
                .slots
                .get(&self.current().query.key)
                .is_none_or(|s| s.cancelled)
    }

    /// The final permission check for the GET and for each DMA. A
    /// revoked transaction cannot take another grant after preparation.
    pub fn grant(&mut self) -> bool {
        if self.cancelled() {
            return false;
        }
        if let Some(lease) = &self.lease {
            let Some(grant) = lease.grant() else {
                return false;
            };
            let request = self.active();
            if request.phase == Phase::Retry {
                request.grant.handoff(grant);
            } else {
                request.grant = grant;
            }
        }
        true
    }

    pub fn discover(
        &mut self,
        py: Python<'_>,
        end: Instant,
        size: &mut Option<usize>,
    ) -> PyResult<bool> {
        if self.current().phase != Phase::Clear
            || (self.current().query.generation.is_some() && size.is_some())
        {
            return Ok(true);
        }
        let deadline = end.min(Instant::now() + self.claims.config.query);
        let key = &self.current().query.key;
        let (host, port) = &self.current().peer.as_ref().expect("managed probe").address;
        let channel = &self.claims.channel;
        let query = |data: Vec<u8>| py.detach(|| channel.request(host, *port, &data, deadline));
        let handshake = self.handshake.as_ref();
        let probe = match handshake {
            Some(version) => version.request(key),
            None => Discovery::sized_request(key)?,
        };
        let Ok(answer) = query(probe) else {
            return Ok(false);
        };
        let (mut result, bytes) = match handshake {
            Some(version) => version.decode(&answer)?,
            None => Discovery::decode_sized(&answer)?,
        };
        if handshake.is_none()
            && result == Discovery::Legacy
            && self.current().query.generation.is_none()
        {
            // Do not cache capabilities across REQ sockets. A process may
            // restart with a different implementation at the same address.
            let Ok(legacy) = query(Discovery::request(key)?) else {
                return Ok(false);
            };
            result = Discovery::decode(&legacy)?;
        }
        match result {
            Discovery::Published(g) => {
                if self
                    .current()
                    .query
                    .generation
                    .as_ref()
                    .is_some_and(|old| *old != g)
                {
                    return Ok(false);
                }
                self.active().query.generation = Some(g);
                *size = bytes;
            }
            Discovery::Absent => return Ok(false),
            Discovery::Legacy if self.handshake.is_some() => {
                return Err(PyValueError::new_err(
                    "ordered NIXL requires generation discovery",
                ));
            }
            Discovery::Legacy => {}
        }
        Ok(true)
    }

    /// Admit capacity before a destructive GET. An unanswered prior GET
    /// already holds the same slot and budget.
    pub fn reserve(
        &mut self,
        py: Python<'_>,
        pool: &Arc<Pool>,
        size: Option<usize>,
        end: Instant,
    ) -> PyResult<bool> {
        if self.current().agent.is_some() {
            return Ok(true);
        }
        let config = &self.claims.config;
        if size.is_some_and(|bytes| bytes > config.max_payload || bytes > config.pool_bytes) {
            return Err(crate::provider::permanent(
                py,
                "NIXL payload exceeds configured receiver limit",
            ));
        }
        let peer = self
            .current()
            .peer
            .as_ref()
            .map(|peer| peer.address.clone());
        let key = &self.current().query.key;
        let shared = &self.claims;
        let permit = &self.permit;
        let lease = &self.lease;
        let result = py.detach(|| {
            // Consult the runtime before locking the admission table.
            // Ordered grants never wait here and fetch rechecks before GET.
            if permit.as_ref().is_some_and(ReceivePermit::withdrawn) {
                return Ok(None);
            }
            let mut table = shared.table();
            table.agents.queue(key.clone(), peer, size);
            let result = loop {
                let budget = end.saturating_duration_since(Instant::now());
                if budget.is_zero()
                    || table.closing
                    || table.slots[key].cancelled
                    || lease.as_ref().is_some_and(|l| l.revoked())
                {
                    break Ok(None);
                }
                match table.agents.grant(key, &shared.config, pool) {
                    // Ordered work returns contention to the fair runtime
                    // scan. Never park the one inbound host on this CV.
                    Ok(None) if permit.is_some() => break Ok(None),
                    Ok(None) => {
                        table = shared
                            .cv
                            .wait_timeout(table, budget.min(Duration::from_millis(5)))
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                    result => break result,
                }
            };
            table.agents.dequeue(key);
            shared.cv.notify_all();
            result
        });
        let Some((id, budget)) = result.map_err(|()| {
            if permit.is_some() {
                PyRuntimeError::new_err("NIXL receiver capacity quarantined before claim")
            } else {
                PyBlockingIOError::new_err("NIXL receiver capacity exhausted before claim")
            }
        })?
        else {
            if permit.is_some() && !self.cancelled() && Instant::now() < end {
                return Err(PyBlockingIOError::new_err(
                    "NIXL capacity busy before claim",
                ));
            }
            return Ok(false);
        };
        self.active().budget = Some(budget);
        self.active().agent = Some(id);
        Ok(true)
    }

    pub fn fault(&self) {
        self.claims.table().agents.fault(self.slot());
        self.claims.cv.notify_all();
    }

    pub fn slot(&self) -> usize {
        self.current().agent.expect("pre-claimed READ slot")
    }

    pub fn budget(&mut self) -> Reservation {
        self.active()
            .budget
            .take()
            .expect("pre-claimed READ budget")
    }

    fn get_reply(&mut self, end: Instant, repair: bool) -> std::io::Result<Option<Vec<u8>>> {
        let data = self.current().query.encode(false)?;
        if !repair && !self.grant() {
            return Ok(None);
        }
        let (host, port) = &self.current().peer.as_ref().expect("managed query").address;
        let mut sent = false;
        let result = self
            .claims
            .channel
            .request_tracked(host, *port, &data, end, &mut sent);
        let Ok(answer) = result else {
            if sent && !repair {
                self.active().phase = Phase::Retry;
            } else if !sent && self.current().phase == Phase::Clear {
                // Without even one send the peer cannot have a claim.
                // A failed reconnect after a send keeps the old grant.
                std::mem::take(&mut self.active().grant).miss();
            }
            return Ok(None);
        };
        if answer == NOT_FOUND {
            std::mem::take(&mut self.active().grant).miss();
            self.active().phase = Phase::Clear;
            return Ok(None);
        }
        self.active().phase = if self.current().query.generation.is_some() {
            Phase::Release
        } else {
            Phase::Resolve
        };
        Ok(Some(answer))
    }

    fn accept(&mut self, generation: &str, id: &str) -> bool {
        let query = &mut self.active().query;
        if generation.is_empty()
            || generation.len() > 128
            || id != query.claim_id
            || query.generation.as_deref().is_some_and(|g| g != generation)
        {
            return false;
        }
        query.generation = Some(generation.to_owned());
        self.active().phase = Phase::Release;
        true
    }

    pub fn fetch(&mut self, py: Python<'_>, end: Instant) -> PyResult<Option<Py<PyDict>>> {
        // Ordered discovery proved the generation exists. A lost reply
        // to the following GET is not another miss. Return the claim by
        // its exact generation and ID without retrying the destructive GET.
        let ordered = self.handshake.is_some();
        let budget = if ordered {
            self.claims.config.handshake
        } else {
            self.claims.config.query
        };
        let deadline = end.min(Instant::now() + budget);
        let Some(answer) = py.detach(|| self.get_reply(deadline, false))? else {
            if ordered && self.current().phase == Phase::Retry {
                self.active().phase = Phase::Release;
                return Err(PyRuntimeError::new_err("ordered NIXL claim reply lost"));
            }
            return Ok(None);
        };
        let metadata = codec::decode_metadata(py, &answer)?;
        let reply = metadata.bind(py);
        if !self.accept(
            field(reply, "generation")?.extract::<&str>()?,
            field(reply, "claim_id")?.extract::<&str>()?,
        ) {
            return Err(PyValueError::new_err("NIXL claim identity mismatch"));
        }
        Ok(Some(metadata))
    }

    fn repair(&mut self) {
        if self.current().phase == Phase::Resolve {
            let deadline = Instant::now() + self.claims.config.query.min(Duration::from_millis(50));
            // Python producers need the same GET to recover the actual
            // generation. A timeout or malformed reply cannot end the lease.
            if let Ok(Some(reply)) = self.get_reply(deadline, true) {
                if let Some((generation, id)) = codec::claim_identity(&reply) {
                    self.accept(generation, id);
                }
            }
        }
        self.ack(None);
    }

    pub fn dispatched(&mut self) {
        // A host panic is not proof of quiescence. Only an explicit
        // decision covering every submitted handle can allow an ACK.
        self.active().phase = Phase::InFlight;
    }

    pub fn terminal(&mut self, quarantine: bool) {
        if quarantine {
            // Keep the local slot permanently charged, independently of
            // returning the source whose READ has proven terminal.
            let slot = self
                .active()
                .agent
                .take()
                .expect("a dispatched READ holds a slot");
            self.claims.table().agents.fault(slot);
            self.claims.cv.notify_all();
        }
        self.active().phase = if self.current().peer.is_some() {
            Phase::Release
        } else {
            Phase::Clear
        };
    }

    pub fn ack(&mut self, deadline: Option<Instant>) {
        if self.current().phase != Phase::Release {
            return;
        }
        let end = Instant::now() + self.claims.config.handshake.min(Duration::from_millis(50));
        let end = deadline.map_or(end, |d| d.min(end));
        if let Ok(frame) = self.current().query.encode(true) {
            let (host, port) = &self.current().peer.as_ref().expect("managed ACK").address;
            if self
                .claims
                .channel
                .request(host, *port, &frame, end)
                .is_ok_and(|reply| reply == ACK)
            {
                self.active().phase = Phase::Clear;
            }
        }
    }
}
