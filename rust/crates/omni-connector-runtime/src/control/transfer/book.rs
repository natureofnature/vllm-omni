// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One producer generation permits one write. The status journal is
//! bounded. Retiring a status cannot permit replay, since both success
//! and a fence also retire the exact source generation. An evicted
//! status is never treated as evidence of quiescence.

use super::packet::{ERROR, MISSING};
use super::{Arena, Lease, Offer, Operation, Protocol, Region, Request, Status};
use crate::control::{identifier, wire::valid_key};
use crate::transport::ReceivePermit;
use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const RECORDS: usize = 4096;
const STATUS_GRACE: Duration = Duration::from_secs(1);
const REPAIR: Duration = Duration::from_millis(50);
const MAX_REPAIRS: usize = 64;

#[path = "reservation.rs"]
mod reservation;
pub use reservation::Publication;

#[derive(Default, Clone, Copy)]
pub struct Activity {
    pub writes: u64,
    pub completed: u64,
    pub fenced: u64,
    pub recovered: u64,
    pub quarantined: usize,
    pub quarantined_bytes: usize,
    pub max_admissible: usize,
    pub awaiting_status: usize,
    pub published: usize,
    pub exposed: usize,
    pub reconciling: usize,
    pub stopping: bool,
}

#[derive(PartialEq, Eq)]
enum Phase {
    Preparing,
    Ready,
    Queued,
    Writing,
    Quarantined,
}

struct Source {
    offer: Offer,
    lease: Arc<Lease>,
    phase: Phase,
    operation: Option<Operation>,
    expiry: Option<Instant>,
    ordered: Option<(String, u64)>,
    retired: bool,
}

struct Destination {
    op: Operation,
    lease: Arc<Lease>,
    region: Region,
    exposed: bool,
    deadline: Instant,
    permit: Option<Arc<ReceivePermit>>,
    abandoned: bool,
    retry: Option<Instant>,
    repairs: usize,
}

pub enum Job {
    Write(Operation),
    Reconcile(Operation),
}

pub struct Completion {
    pub lease: Arc<Lease>,
    pub digest: [u8; 32],
}

#[derive(Default)]
struct State {
    published: HashMap<String, Source>,
    destinations: HashMap<String, Destination>,
    queue: VecDeque<Operation>,
    journal: HashMap<String, (Operation, Status)>,
    completed: VecDeque<String>,
    // Held only while queued, writing or in the bounded completion
    // journal. Shutdown gives a peer time to collect an in-flight result.
    awaiting_status: HashMap<String, Option<Instant>>,
    // Quarantined storage has no release path other than process exit.
    held: Vec<Arc<Lease>>,
    stats: Activity,
    prefer_repair: bool,
}

impl State {
    fn headroom(&self, arena: &Arena) -> usize {
        if self.stats.quarantined == 0 {
            return arena.capacity() - super::PAGE - super::GUARD;
        }
        let writes = self
            .published
            .values()
            .filter(|s| s.phase == Phase::Quarantined)
            .map(|s| s.lease.as_ref());
        arena.headroom(self.held.iter().map(AsRef::as_ref).chain(writes))
    }

    fn quarantine(&mut self, lease: Arc<Lease>) {
        self.stats.quarantined += 1;
        self.stats.quarantined_bytes += lease.size();
        self.held.push(lease);
    }

    fn record(&mut self, op: Operation, status: Status) -> Status {
        self.terminal(&op);
        if status == Status::Never {
            self.stats.fenced += 1;
        }
        if self.completed.len() == RECORDS {
            if let Some(old) = self.completed.pop_front() {
                self.journal.remove(&old);
                self.awaiting_status.remove(&old);
            }
        }
        self.completed.push_back(op.id.clone());
        self.journal.insert(op.id.clone(), (op, status));
        status
    }

    fn terminal(&mut self, op: &Operation) {
        if let Some(completed) = self.awaiting_status.get_mut(&op.id) {
            *completed = Some(Instant::now());
        }
    }

    fn action(&mut self, op: Operation, request: Request) -> Status {
        if let Some((existing, status)) = self.journal.get(&op.id) {
            return if existing == &op {
                *status
            } else {
                Status::Unknown
            };
        }
        if self.published.values().any(|v| {
            v.operation
                .as_ref()
                .is_some_and(|v| v.id == op.id && v != &op)
        }) {
            return Status::Unknown;
        }
        let Some(source) = self.published.get_mut(&op.offer.key) else {
            return Status::Unknown;
        };
        if source.offer != op.offer
            || source
                .operation
                .as_ref()
                .is_some_and(|active| active != &op)
        {
            return Status::Unknown;
        }
        match source.phase {
            Phase::Preparing => return Status::Unknown,
            Phase::Quarantined => return Status::Uncertain,
            Phase::Writing => return Status::Pending,
            _ => (),
        }
        if request == Request::Fence
            || self.stats.stopping
            || source.expiry.is_some_and(|at| at <= Instant::now())
        {
            self.published.remove(&op.offer.key);
            self.queue.retain(|item| item != &op);
            return self.record(op, Status::Never);
        }
        if source.phase == Phase::Queued {
            return Status::Pending;
        }
        if request != Request::Pull {
            return Status::Unknown;
        }
        source.phase = Phase::Queued;
        if source.ordered.is_some() {
            self.awaiting_status.insert(op.id.clone(), None);
        }
        source.operation = Some(op.clone());
        self.queue.push_back(op);
        Status::Pending
    }

    fn retire(&mut self, key: &str) -> bool {
        let Some(source) = self.published.get(key) else {
            return false;
        };
        if matches!(source.phase, Phase::Writing | Phase::Quarantined) {
            if let Some(source) = self.published.get_mut(key) {
                source.retired = true;
            }
            return false;
        }
        if let Some(Source {
            operation: Some(op),
            ..
        }) = self.published.remove(key)
        {
            self.queue.retain(|item| item != &op);
            self.record(op, Status::Never);
        }
        true
    }

    fn retire_matching(&mut self, matches: impl Fn(&Source) -> bool) -> usize {
        let keys: Vec<_> = self
            .published
            .values()
            .filter(|s| matches(s))
            .map(|s| s.offer.key.clone())
            .collect();
        keys.iter().filter(|key| self.retire(key)).count()
    }

    fn abandon(&mut self, id: &str) {
        let Some(dst) = self.destinations.get_mut(id) else {
            return;
        };
        if !dst.exposed {
            // This also fences a region callback still in flight.
            self.destinations.remove(id);
        } else if !dst.abandoned {
            dst.abandoned = true;
            dst.retry = Some(Instant::now());
        }
    }
}

pub struct Transfers {
    state: Mutex<State>,
    wake: Condvar,
    arena: Arc<Arena>,
    incoming: Arc<Arena>,
    protocol: Protocol,
    incarnation: String,
}

impl Transfers {
    pub fn new(arena: Arc<Arena>, protocol: Protocol) -> io::Result<Arc<Self>> {
        Self::pair(arena.clone(), arena, protocol)
    }

    /// The incoming and outgoing edges occupy disjoint page ranges in
    /// one registration. Neither can spend the other's bytes or slots.
    pub fn partitioned(
        inbound: (usize, usize),
        outbound: (usize, usize),
        protocol: Protocol,
    ) -> io::Result<Arc<Self>> {
        let incoming = Arena::new(inbound.0, inbound.1)?;
        let outgoing = Arena::at(inbound.0, outbound.0, outbound.1)?;
        Self::pair(outgoing, incoming, protocol)
    }

    fn pair(arena: Arc<Arena>, incoming: Arc<Arena>, protocol: Protocol) -> io::Result<Arc<Self>> {
        Ok(Arc::new(Self {
            arena,
            incoming,
            protocol,
            incarnation: identifier()?,
            state: Mutex::default(),
            wake: Condvar::new(),
        }))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| {
            let mut state = e.into_inner();
            state.stats.stopping = true;
            state
        })
    }

    fn active(&self) -> io::Result<MutexGuard<'_, State>> {
        let state = self.state();
        if state.stats.stopping {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        Ok(state)
    }

    pub fn incarnation(&self) -> &str {
        &self.incarnation
    }

    pub fn allocate(&self, size: usize) -> io::Result<Arc<Lease>> {
        self.allocate_from(&self.arena, size)
    }

    pub fn allocate_destination(&self, size: usize) -> io::Result<Arc<Lease>> {
        self.allocate_from(&self.incoming, size)
    }

    pub fn usage(&self) -> super::Occupancy {
        let mut total = self.arena.usage();
        if !Arc::ptr_eq(&self.arena, &self.incoming) {
            let incoming = self.incoming.usage();
            total.buffers += incoming.buffers;
            total.reserved += incoming.reserved;
            total.payload += incoming.payload;
        }
        total
    }

    fn allocate_from(&self, arena: &Arc<Arena>, size: usize) -> io::Result<Arc<Lease>> {
        // Close sees either the allocation or a stopped allocator.
        let state = self.active()?;
        if size > state.headroom(arena) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "payload exceeds usable registered memory",
            ));
        }
        arena.allocate(size)
    }

    pub fn publish(
        &self,
        key: &str,
        raw: bool,
        lease: Arc<Lease>,
        expiry: Option<Instant>,
    ) -> io::Result<Offer> {
        if !valid_key(key) || !lease.belongs(&self.arena) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let offer = Offer {
            key: key.to_owned(),
            raw,
            size: lease.size(),
            producer: self.incarnation.clone(),
            generation: identifier()?,
            protocol: self.protocol,
        };
        let mut state = self.active()?;
        if state.published.contains_key(key) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "live transfer generation",
            ));
        }
        state.published.insert(
            key.to_owned(),
            Source {
                offer: offer.clone(),
                lease,
                expiry,
                phase: Phase::Ready,
                operation: None,
                ordered: None,
                retired: false,
            },
        );
        Ok(offer)
    }

    /// Withdraw only an unclaimed direct publication. The comparison and
    /// removal share the lock with PULL admission, including replay. Once
    /// claimed, only the normal transfer protocol can settle the operation.
    pub fn withdraw(&self, offer: &Offer) -> bool {
        let mut state = self.state();
        if !state.published.get(&offer.key).is_some_and(|source| {
            source.offer == *offer
                && source.phase == Phase::Ready
                && source.operation.is_none()
                && source.ordered.is_none()
        }) {
            return false;
        }
        state.published.remove(&offer.key);
        true
    }

    pub fn cleanup(&self, key: &str, prefix: bool) -> usize {
        let mut state = self.state();
        if prefix {
            state.retire_matching(|s| s.offer.key.starts_with(key))
        } else {
            usize::from(state.retire(key))
        }
    }

    pub fn reap(&self) -> usize {
        let now = Instant::now();
        self.state()
            .retire_matching(|s| s.expiry.is_some_and(|expiry| expiry <= now))
    }

    pub fn stats(&self) -> Activity {
        let mut state = self.state();
        // A cancelled peer can drop its destination before exposure
        // and never poll again. Only terminal results age out. Keep
        // active writes pinned and leave the replay journal intact.
        let now = Instant::now();
        state
            .awaiting_status
            .retain(|_, at| at.is_none_or(|t| now.saturating_duration_since(t) < STATUS_GRACE));
        Activity {
            max_admissible: state
                .headroom(&self.arena)
                .min(state.headroom(&self.incoming)),
            awaiting_status: state.awaiting_status.len(),
            published: state.published.len(),
            exposed: state.destinations.values().filter(|v| v.exposed).count(),
            reconciling: state.destinations.values().filter(|v| v.abandoned).count(),
            ..state.stats
        }
    }

    pub fn stopping(&self) -> bool {
        self.state().stats.stopping
    }

    pub fn receive(
        &self,
        offer: Offer,
        lease: Arc<Lease>,
        port: u16,
        base: u64,
        deadline: Instant,
    ) -> io::Result<Operation> {
        self.receive_if(offer, lease, port, base, deadline, None)
    }

    pub fn receive_if(
        &self,
        offer: Offer,
        lease: Arc<Lease>,
        port: u16,
        base: u64,
        deadline: Instant,
        permit: Option<Arc<ReceivePermit>>,
    ) -> io::Result<Operation> {
        if offer.protocol != self.protocol
            || lease.size() != offer.size
            || !lease.belongs(&self.incoming)
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let region = Region::new(
            port,
            base,
            self.incoming.capacity(),
            lease.offset(),
            lease.size(),
        )
        .ok_or(io::ErrorKind::InvalidData)?;
        let op = Operation::new(offer, &self.incarnation)?;
        let mut state = self.active()?;
        if deadline <= Instant::now() || permit.as_ref().is_some_and(|p| p.withdrawn()) {
            return Err(io::ErrorKind::TimedOut.into());
        }
        if state
            .destinations
            .values()
            .any(|v| v.op.offer.key == op.offer.key || v.op.id == op.id)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        state.destinations.insert(
            op.id.clone(),
            Destination {
                op: op.clone(),
                lease,
                region,
                deadline,
                permit,
                exposed: false,
                abandoned: false,
                retry: None,
                repairs: 0,
            },
        );
        Ok(op)
    }

    pub fn handle(&self, bytes: &[u8]) -> Vec<u8> {
        self.control(bytes, None)
    }

    pub(super) fn control(&self, bytes: &[u8], right: Option<(&super::Realm, &str)>) -> Vec<u8> {
        if let Some(key) = Offer::parse_query(bytes) {
            if right.is_some_and(|(role, _)| !role.sending() || !role.owns(key)) {
                return ERROR.to_vec();
            }
            let state = self.state();
            return state
                .published
                .get(key)
                .filter(|source| {
                    !state.stats.stopping
                        && source.phase == Phase::Ready
                        && source.expiry.is_none_or(|at| at > Instant::now())
                })
                .and_then(|source| source.offer.reply().ok())
                .unwrap_or_else(|| MISSING.to_vec());
        }
        let Some((op, kind)) = Operation::decode(bytes) else {
            return ERROR.to_vec();
        };
        if let Some((role, peer)) = right {
            let remote = if role.sending() {
                &op.receiver
            } else {
                &op.offer.producer
            };
            if !role.owns(&op.offer.key)
                || role.sending() == (kind == Request::Region)
                || remote != peer
            {
                return ERROR.to_vec();
            }
        }
        let mut state = self.state();
        if kind == Request::Region {
            if !state.stats.stopping {
                if let Some(dst) = state.destinations.get_mut(&op.id) {
                    if dst.op == op
                        && !dst.exposed
                        && !dst.abandoned
                        && dst.deadline > Instant::now()
                        && dst.permit.as_ref().is_none_or(|p| !p.withdrawn())
                    {
                        dst.exposed = true;
                        return dst
                            .region
                            .reply(&op, dst.deadline.saturating_duration_since(Instant::now()))
                            .unwrap_or_else(|_| ERROR.to_vec());
                    }
                }
            }
            return ERROR.to_vec();
        }
        let status = state.action(op.clone(), kind);
        if !matches!(status, Status::Pending | Status::Unknown) {
            state.awaiting_status.remove(&op.id);
        }
        if kind == Request::Pull {
            self.wake.notify_one();
        }
        drop(state);
        op.reply(status).unwrap_or_else(|_| ERROR.to_vec())
    }

    /// Caller retires its receive on every exit, including an exception.
    pub fn abandon(&self, op: &Operation) {
        let mut state = self.state();
        if state.destinations.get(&op.id).is_some_and(|d| &d.op == op) {
            state.abandon(&op.id);
            self.wake.notify_one();
        }
    }

    pub fn cancel(&self, key: &str) {
        let mut state = self.state();
        let id = state
            .destinations
            .values()
            .find(|v| v.op.offer.key == key)
            .map(|v| v.op.id.clone());
        if let Some(id) = id {
            state.abandon(&id);
            self.wake.notify_one();
        }
    }

    pub fn wanted(&self, op: &Operation) -> bool {
        let state = self.state();
        !state.stats.stopping
            && state.destinations.get(&op.id).is_some_and(|d| {
                &d.op == op
                    && !d.abandoned
                    && d.deadline > Instant::now()
                    && d.permit.as_ref().is_none_or(|p| !p.withdrawn())
            })
    }

    /// Pending never releases memory. A late or abandoned completion
    /// proves safety but does not hand data to a different caller.
    pub fn settle(&self, op: &Operation, status: impl Into<Option<Status>>) -> Option<Completion> {
        let status = status.into();
        let mut state = self.state();
        let dst = state.destinations.get_mut(&op.id)?;
        if &dst.op != op {
            return None;
        }
        // A live sender can still be completing a long synchronous
        // write. Only unanswered requests consume the recovery budget.
        if status == Some(Status::Pending) {
            dst.repairs = 0;
        }
        if status.unwrap_or(Status::Pending) == Status::Pending && dst.repairs < MAX_REPAIRS {
            if dst.abandoned {
                dst.retry = Some(Instant::now() + REPAIR);
            }
            return None;
        }
        let status = status.unwrap_or(Status::Unknown);
        let dst = state.destinations.remove(&op.id)?;
        if let (Status::Complete(digest), true) = (status, dst.exposed) {
            if dst.abandoned {
                state.stats.recovered += 1;
            }
            // The owner verifies completed bytes even after cancellation.
            // Only the original waiting caller may surface them.
            return Some(Completion {
                lease: dst.lease,
                digest,
            });
        } else if status != Status::Never && dst.exposed {
            state.quarantine(dst.lease);
        }
        None
    }

    pub fn stop(&self) {
        let mut state = self.state();
        state.stats.stopping = true;
        state.retire_matching(|_| true);
        for id in state.destinations.keys().cloned().collect::<Vec<_>>() {
            state.abandon(&id);
        }
        self.wake.notify_all();
    }

    /// A completion that fails the independent visibility check cannot
    /// return its registration to the allocator.
    pub fn retain_failed(&self, lease: Arc<Lease>) {
        self.stop();
        self.state().quarantine(lease);
    }

    pub fn next(&self, wait: Duration) -> Option<Job> {
        let mut state = self.state();
        let ready = |s: &State| {
            s.destinations
                .values()
                .filter(|v| v.retry.is_some_and(|at| at <= Instant::now()))
                .min_by_key(|v| v.retry)
                .map(|v| v.op.clone())
        };
        if state.queue.is_empty() && ready(&state).is_none() && !state.stats.stopping {
            state = self
                .wake
                .wait_timeout(state, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if state.prefer_repair || state.queue.is_empty() {
            if let Some(op) = ready(&state) {
                state.prefer_repair = false;
                if let Some(dst) = state.destinations.get_mut(&op.id) {
                    dst.repairs += 1;
                    dst.retry = Some(Instant::now() + REPAIR);
                }
                return Some(Job::Reconcile(op));
            }
        }
        state.prefer_repair = true;
        state.queue.pop_front().map(Job::Write)
    }

    /// The only transition into the SDK. Closing or fencing during a
    /// region callback wins before this point. Once granted, the
    /// dispatch owns the source through the synchronous SDK return.
    pub fn begin(self: &Arc<Self>, op: &Operation, deadline: Instant) -> Option<Dispatch> {
        let mut state = self.active().ok()?;
        let source = state.published.get_mut(&op.offer.key)?;
        if source.phase != Phase::Queued || source.operation.as_ref()? != op {
            return None;
        }
        if deadline <= Instant::now() || source.expiry.is_some_and(|at| at <= Instant::now()) {
            state.retire(&op.offer.key);
            return None;
        }
        source.phase = Phase::Writing;
        let lease = source.lease.clone();
        state.stats.writes += 1;
        Some(Dispatch {
            transfers: self.clone(),
            operation: op.clone(),
            lease,
            digest: None,
        })
    }

    pub fn decline(&self, op: &Operation) {
        self.state().action(op.clone(), Request::Fence);
    }
}

pub struct Dispatch {
    transfers: Arc<Transfers>,
    operation: Operation,
    lease: Arc<Lease>,
    digest: Option<[u8; 32]>,
}

impl Dispatch {
    pub fn lease(&self) -> &Lease {
        &self.lease
    }
    pub fn offset(&self) -> usize {
        self.lease.offset()
    }
    pub fn size(&self) -> usize {
        self.lease.size()
    }
    pub fn operation(&self) -> &Operation {
        &self.operation
    }
    pub fn complete(mut self, digest: [u8; 32]) {
        self.digest = Some(digest);
    }
}

impl Drop for Dispatch {
    fn drop(&mut self) {
        let mut state = self.transfers.state();
        let key = &self.operation.offer.key;
        if let Some(digest) = self.digest {
            state.published.remove(key);
            state.stats.completed += 1;
            state.record(self.operation.clone(), Status::Complete(digest));
        } else {
            // No exception or nonzero result proves DMA quiescence.
            state.terminal(&self.operation);
            if let Some(source) = state.published.get_mut(key) {
                source.phase = Phase::Quarantined;
            }
            state.stats.quarantined += 1;
            state.stats.quarantined_bytes += self.lease.size();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_pending_resets_only_the_unanswered_budget() {
        for complete in [true, false] {
            let pair =
                || Transfers::new(Arena::new(8192, 1).unwrap(), Protocol::MooncakeTcpV2).unwrap();
            let sender = pair();
            let receiver = pair();
            let offer = sender
                .publish("k", true, sender.allocate(1).unwrap(), None)
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            let op = receiver
                .receive(offer, receiver.allocate(1).unwrap(), 1, 4096, deadline)
                .unwrap();
            sender.handle(&op.request(Request::Pull).unwrap());
            assert!(matches!(sender.next(Duration::ZERO), Some(Job::Write(_))));
            receiver.handle(&op.request(Request::Region).unwrap());
            let grant = sender.begin(&op, deadline).unwrap();
            receiver.abandon(&op);
            for _ in 0..=MAX_REPAIRS {
                let mut state = receiver.state();
                state.destinations.get_mut(&op.id).unwrap().retry = Some(Instant::now());
                drop(state);
                assert!(matches!(
                    receiver.next(Duration::ZERO),
                    Some(Job::Reconcile(_))
                ));
                let reply = sender.handle(&op.request(Request::Fence).unwrap());
                assert_eq!(op.status(&reply), Some(Status::Pending));
                assert!(receiver.settle(&op, op.status(&reply)).is_none());
            }
            assert_eq!(receiver.stats().quarantined, 0);
            if complete {
                grant.complete([3; 32]);
                let reply = sender.handle(&op.request(Request::Fence).unwrap());
                assert_eq!(
                    receiver.settle(&op, op.status(&reply)).unwrap().digest,
                    [3; 32]
                );
                assert_eq!(receiver.arena.usage().buffers, 0);
            } else {
                for _ in 0..MAX_REPAIRS {
                    let mut state = receiver.state();
                    state.destinations.get_mut(&op.id).unwrap().retry = Some(Instant::now());
                    drop(state);
                    assert!(matches!(
                        receiver.next(Duration::ZERO),
                        Some(Job::Reconcile(_))
                    ));
                    assert!(receiver.settle(&op, None).is_none());
                }
                assert_eq!(receiver.stats().quarantined, 1);
                assert_eq!(receiver.arena.usage().buffers, 1);
            }
        }
    }
}
