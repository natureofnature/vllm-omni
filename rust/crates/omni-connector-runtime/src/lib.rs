// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! One native endpoint. Decisions are serialized under a short-held mutex.
//! No codec, file I/O, Python call or thread join runs under that mutex.

use omni_connector_core::{OperationId, Publication, SendOperation, SendState};
use omni_connector_shm::ShmBackend;
use std::collections::HashSet;
use std::io;
use std::num::NonZeroU32;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(feature = "control-zmq")]
pub mod control;
pub mod kv;
pub mod producer;
mod progress;
pub mod transport;

use transport::{monotonic, Error, Links, Transport};

pub type Id = (u64, u64);
pub type Outcome = &'static str;
pub type Report = (Outcome, bool, Option<String>);

/// Non-consuming progress. The caller remains responsible for observing
/// and acknowledging each accepted operation, including during teardown.
#[derive(Debug, PartialEq, Eq)]
pub enum SendProgress {
    Completed(Id),
    Space,
    Expired,
    Closed,
    Unknown(Id),
}

fn now() -> Duration {
    monotonic().expect("CLOCK_MONOTONIC unavailable")
}

#[derive(Debug)]
pub struct Event {
    pub op: Id,
    pub stream: String,
    pub key: String,
    pub kind: Outcome,
    pub outcome: Outcome,
    pub bytes: Option<Vec<u8>>,
    pub detail: Option<String>,
}

impl Event {
    fn control(outcome: Outcome) -> Self {
        Self {
            op: (0, 0),
            stream: String::new(),
            key: String::new(),
            kind: "control",
            outcome,
            bytes: None,
            detail: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub op: Id,
    pub stream: String,
    pub key: String,
    pub deadline: Duration,
}

impl Request {
    fn matches(&self, stream: &str, generation: u64) -> bool {
        self.stream == stream && self.op.0 == generation
    }
}

// Both the standalone binding and the native encoder share the same
// progress loop. Wrapping an encoder Vec in Arc<[u8]> would copy the frame.
#[derive(Clone)]
pub enum SendBytes {
    Shared(Arc<[u8]>),
    Owned(Arc<Vec<u8>>),
}

impl AsRef<[u8]> for SendBytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Shared(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }
}

struct SendEntry {
    req: Request,
    stage: u32,
    bytes: SendBytes,
    decision: SendOperation,
    cleanup_after_publish: bool,
    retry_at: Duration,
    turn: u64,
    outcome: Option<Outcome>,
    observed: bool,
    detail: Option<String>,
}

struct ReceiveEntry {
    req: Request,
    size: Option<usize>,
    running: bool,
    observed: bool,
    acked: bool,
    outcome: Option<Outcome>,
    bytes: Option<Vec<u8>>,
    detail: Option<String>,
}

#[derive(Default)]
struct State {
    producer_revision: u64,
    sequence: u64,
    turn: u64,
    closing: bool,
    discarded_claims: u64,
    fence_limit: usize,
    sends: Vec<SendEntry>,
    receives: Vec<ReceiveEntry>,
    fenced: HashSet<(String, u64)>,
    space: bool,
    stopped: bool,
    quarantine: bool,
    report_quarantine: bool,
}

impl State {
    fn busy(&self, stream: &str, generation: u64, key: &str) -> bool {
        self.sends.iter().any(|t| {
            t.outcome.is_none()
                && (t.req.key == key || (t.req.stream == stream && t.req.op.0 != generation))
        })
    }

    fn check(&self, req: &Request) -> Outcome {
        if self.closing || self.stopped {
            return "closed";
        }
        if self.sequence.checked_add(1) != Some(req.op.1) {
            return "invalid";
        }
        if self.fenced.contains(&(req.stream.clone(), req.op.0)) {
            return "fenced";
        }
        "accepted"
    }

    fn stop(&mut self, quarantine: bool) {
        self.stopped = true;
        if quarantine && !self.quarantine {
            self.report_quarantine = true;
            self.quarantine = true;
        }
        for send in &mut self.sends {
            if send.outcome.is_none() {
                send.outcome = Some(if quarantine {
                    "quarantined"
                } else {
                    "cancelled"
                });
            }
        }
        for recv in &mut self.receives {
            recv.outcome.get_or_insert("cancelled");
        }
    }

    fn fence(&mut self, stream: &str, generation: u64, time: Duration, explicit: bool) {
        self.fenced.insert((stream.to_owned(), generation));
        // The adapter retires each generation once its producers stop.
        // Fail closed if abandoned request lifetimes accumulate indefinitely.
        if self.fenced.len() > self.fence_limit {
            self.stop(true);
            return;
        }
        for send in &mut self.sends {
            if send.req.matches(stream, generation)
                && (explicit || send.outcome.is_none())
                && send.decision.cancel(time) == SendState::Cancelled
            {
                send.outcome = Some("cancelled");
            }
        }
        for recv in &mut self.receives {
            if recv.req.matches(stream, generation) && !recv.observed {
                if matches!(recv.outcome, Some("claimed" | "consumed_error")) {
                    self.discarded_claims += 1;
                }
                recv.outcome = Some("cancelled");
                recv.bytes = None;
            }
        }
    }

    // The timer and every I/O completion use the owner's current time.
    fn settle(&mut self, time: Duration) -> bool {
        if self.stopped {
            return false;
        }
        let mut changed = false;
        let mut failed = Vec::new();
        let mut quarantine = false;
        for send in self.sends.iter_mut().filter(|s| s.outcome.is_none()) {
            let outcome = match send.decision.observe(time) {
                SendState::Ready | SendState::InFlight => continue,
                SendState::Published => "published",
                SendState::Cancelled => "cancelled",
                SendState::Expired => "expired",
                SendState::AttemptsExhausted => "attempts_exhausted",
                SendState::PermanentFailure => "permanent",
                SendState::Quarantined(_) => {
                    quarantine = true;
                    "quarantined"
                }
            };
            if !matches!(outcome, "published" | "cancelled") {
                failed.push((send.req.stream.clone(), send.req.op.0));
            }
            send.outcome = Some(outcome);
            changed = true;
        }
        for recv in self.receives.iter_mut().filter(|r| r.outcome.is_none()) {
            if time >= recv.req.deadline {
                recv.outcome = Some("expired");
                changed = true;
            }
        }
        for (stream, generation) in failed {
            if self.stopped {
                break;
            }
            self.fence(&stream, generation, time, false);
        }
        if quarantine {
            self.stop(true);
        } else if self.closing {
            // No new work after the close fence. Preserve the result of
            // an already-started write, but never start another attempt.
            let mut draining = false;
            for send in self.sends.iter_mut().filter(|s| s.outcome.is_none()) {
                if send.decision.observe(time) == SendState::InFlight {
                    draining = true;
                } else {
                    send.decision.cancel(time);
                    send.outcome = Some("cancelled");
                    changed = true;
                }
            }
            for recv in &mut self.receives {
                recv.outcome.get_or_insert("cancelled");
            }
            if !draining {
                self.stop(false);
                changed = true;
            }
        }
        changed
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    backend: Weak<Links>,
    interrupt_target: RwLock<Option<Arc<dyn Transport>>>,
    send_slots: usize,
    recv_slots: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(
        &self,
        state: MutexGuard<'a, State>,
        until: Option<Duration>,
    ) -> MutexGuard<'a, State> {
        match until {
            Some(end) => {
                self.changed
                    .wait_timeout(state, end.saturating_sub(now()))
                    .unwrap_or_else(|e| e.into_inner())
                    .0
            }
            None => self.changed.wait(state).unwrap_or_else(|e| e.into_inner()),
        }
    }

    fn signal(&self) {
        self.changed.notify_all();
    }

    fn interrupt(&self) {
        self.signal();
        // An interrupt can run under the producer's registry lock. Never
        // wait for another interrupt or risk dropping the last provider
        // reference (and running SDK shutdown) in this caller.
        // Only receiver registration and retirement take the write side.
        // A second interrupt must advance the generation even if the
        // previous interrupt has signalled but has not returned yet.
        if let Ok(slot) = self.interrupt_target.try_read() {
            if let Some(backend) = &*slot {
                backend.interrupt();
            }
        }
    }

    fn watch(&self, receiver: &Arc<dyn Transport>) -> Watch<'_> {
        *self.interrupt_target.write().unwrap() = Some(Arc::clone(receiver));
        Watch(self)
    }
}

struct Watch<'a>(&'a Shared);

impl Drop for Watch<'_> {
    fn drop(&mut self) {
        let mut slot = self
            .0
            .interrupt_target
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let provider = slot.take();
        drop(slot);
        drop(provider);
    }
}

pub struct Runtime {
    shared: Arc<Shared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

/// Non-joining notification for an external I/O host. Weak so the host
/// never owns its own runtime or has to join a worker waiting on that host.
pub struct Shutdown(Weak<Shared>);

impl Shutdown {
    pub fn quarantine(&self) {
        if let Some(shared) = self.0.upgrade() {
            shared.lock().stop(true);
            shared.interrupt();
        }
    }
}

impl Runtime {
    pub fn shutdown_handle(&self) -> Shutdown {
        Shutdown(Arc::downgrade(&self.shared))
    }

    pub fn is_stopped(&self) -> bool {
        let state = self.shared.lock();
        state.stopped || state.closing
    }

    pub fn new(backend: ShmBackend, send_slots: usize, recv_slots: usize) -> io::Result<Self> {
        Self::with_links(backend.into(), send_slots, recv_slots)
    }

    pub fn with_links(links: Links, send_slots: usize, recv_slots: usize) -> io::Result<Self> {
        Self::start(links, send_slots, recv_slots, &progress::WORKERS)
    }

    fn start(
        backend: impl Into<Links>,
        send_slots: usize,
        recv_slots: usize,
        workers: &[progress::Worker],
    ) -> io::Result<Self> {
        if send_slots == 0 || recv_slots == 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let backend = Arc::new(backend.into());
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                fence_limit: send_slots.saturating_add(recv_slots),
                ..State::default()
            }),
            changed: Condvar::new(),
            backend: Arc::downgrade(&backend),
            interrupt_target: RwLock::default(),
            send_slots,
            recv_slots,
        });
        let runtime = Self {
            shared,
            workers: Mutex::default(),
        };
        for &(name, work) in workers {
            let owner = Arc::clone(&runtime.shared);
            let transport = Arc::clone(&backend);
            let worker = thread::Builder::new().name(name.into()).spawn(move || {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    work(&owner, &transport)
                }))
                .is_err()
                {
                    owner.lock().stop(true);
                    owner.interrupt();
                }
            })?;
            runtime.workers.lock().unwrap().push(worker);
        }
        Ok(runtime)
    }

    pub fn lookup(&self, op: Id) -> Outcome {
        let s = self.shared.lock();
        if op.1 == 0 || op.1 > s.sequence {
            return "absent";
        }
        let active = s
            .sends
            .iter()
            .map(|t| t.req.op)
            .chain(s.receives.iter().filter(|r| !r.acked).map(|r| r.req.op))
            .find(|id| id.1 == op.1);
        match active {
            None => "acknowledged",
            Some(id) if id == op => "active",
            _ => "invalid",
        }
    }

    pub fn try_send(
        &self,
        req: Request,
        stage: u32,
        bytes: Arc<[u8]>,
        attempts: NonZeroU32,
    ) -> Outcome {
        self.admit_send(req, stage, SendBytes::Shared(bytes), attempts)
    }

    pub fn try_send_owned(
        &self,
        req: Request,
        stage: u32,
        bytes: Arc<Vec<u8>>,
        attempts: NonZeroU32,
    ) -> Outcome {
        self.admit_send(req, stage, SendBytes::Owned(bytes), attempts)
    }

    fn admit_send(
        &self,
        req: Request,
        stage: u32,
        bytes: SendBytes,
        attempts: NonZeroU32,
    ) -> Outcome {
        let mut s = self.shared.lock();
        let result = s.check(&req);
        if result != "accepted" {
            return result;
        }
        if s.busy(&req.stream, req.op.0, &req.key) {
            return "busy";
        }
        if s.sends.len() >= self.shared.send_slots {
            return "full";
        }
        let time = now();
        let decision = SendOperation::admit(
            OperationId {
                generation: req.op.0,
                sequence: req.op.1,
            },
            req.deadline,
            attempts,
            time,
        );
        s.sequence = req.op.1;
        s.turn += 1;
        let turn = s.turn;
        s.sends.push(SendEntry {
            req,
            turn,
            stage,
            bytes,
            decision,
            cleanup_after_publish: false,
            retry_at: time,
            outcome: None,
            observed: false,
            detail: None,
        });
        s.settle(time);
        self.shared.signal();
        "accepted"
    }

    pub fn authorize_recv(&self, req: Request, size: Option<usize>) -> Outcome {
        let mut s = self.shared.lock();
        let result = s.check(&req);
        if result != "accepted" {
            return result;
        }
        if s.receives
            .iter()
            .any(|r| r.req.stream == req.stream || r.req.key == req.key)
        {
            return "busy";
        }
        if s.receives.len() >= self.shared.recv_slots {
            return "full";
        }
        s.sequence = req.op.1;
        let outcome = (now() >= req.deadline).then_some("expired");
        s.receives.push(ReceiveEntry {
            req,
            size,
            running: false,
            observed: false,
            acked: false,
            outcome,
            bytes: None,
            detail: None,
        });
        drop(s);
        self.shared.interrupt();
        "accepted"
    }

    /// Wait for an owned decision or room to admit another frame. A
    /// different producer may free the only other slot. Check all three
    /// predicates under the condition mutex, without observing foreign ops.
    /// With no admission deadline only the outstanding sends are of interest.
    pub fn wait_send_progress(
        &self,
        owned: impl Iterator<Item = Id> + Clone,
        end: Option<Duration>,
        targets: &[(&str, u64, &str)],
    ) -> SendProgress {
        self.wait_send_activity(owned, end, targets, None)
            .expect("unwatched sender cannot be interrupted by producer input")
    }

    /// Sample before examining the producer queue. Never hold that queue
    /// while sampling or notifying this condition.
    pub fn producer_revision(&self) -> u64 {
        self.shared.lock().producer_revision
    }

    pub fn notify_producer_input(&self) {
        let mut s = self.shared.lock();
        s.producer_revision = s.producer_revision.wrapping_add(1);
        drop(s);
        self.shared.signal();
    }

    /// None asks the pump to inspect its own queue again. Checking revision
    /// under the wait mutex closes the gap between queue inspection and wait.
    /// An already settled owned operation always has priority.
    pub fn wait_send_activity(
        &self,
        owned: impl Iterator<Item = Id> + Clone,
        end: Option<Duration>,
        targets: &[(&str, u64, &str)],
        revision: Option<u64>,
    ) -> Option<SendProgress> {
        let mut s = self.shared.lock();
        loop {
            for id in owned.clone() {
                let Some(send) = s.sends.iter().find(|t| t.req.op == id) else {
                    return Some(SendProgress::Unknown(id));
                };
                if send.outcome.is_some() {
                    return Some(SendProgress::Completed(id));
                }
            }
            if let Some(deadline) = end {
                if s.closing || s.stopped {
                    return Some(SendProgress::Closed);
                }
                if now() >= deadline {
                    return Some(SendProgress::Expired);
                }
                // Admission checks fencing before capacity. A cancelled
                // target can therefore be removed even with no free slot.
                let space = s.sends.len() < self.shared.send_slots;
                if (space && targets.is_empty())
                    || targets.iter().any(|&(stream, generation, key)| {
                        s.fenced.contains(&(stream.to_owned(), generation))
                            || (space && !s.busy(stream, generation, key))
                    })
                {
                    return Some(SendProgress::Space);
                }
            } else if owned.clone().next().is_none() {
                return Some(SendProgress::Closed);
            }
            // A producer update interrupts a blocking wait. It must not
            // starve a ready lane when inputs keep arriving.
            if revision.is_some_and(|value| value != s.producer_revision) {
                return None;
            }
            s = self.shared.wait(s, end);
        }
    }

    pub fn wait_send_space(&self, end: Duration, target: Option<(&str, u64, &str)>) -> bool {
        let mut s = self.shared.lock();
        while !(s.stopped || s.closing) && now() < end {
            let mut blocked = s.sends.len() >= self.shared.send_slots;
            if let Some((stream, generation, key)) = target {
                if s.fenced.contains(&(stream.to_owned(), generation)) {
                    return false;
                }
                blocked |= s.busy(stream, generation, key);
            }
            if !blocked {
                return true;
            }
            s = self.shared.wait(s, Some(end));
        }
        false
    }

    pub fn wait_send(&self, op: Id) -> Option<Report> {
        let mut s = self.shared.lock();
        loop {
            let send = s.sends.iter_mut().find(|t| t.req.op == op)?;
            if let Some(outcome) = send.outcome {
                send.observed = true;
                return Some((outcome, send.decision.is_withdrawn(), send.detail.clone()));
            }
            s = self.shared.wait(s, None);
        }
    }

    pub fn wait_events(&self, limit: usize) -> Vec<Event> {
        let mut s = self.shared.lock();
        let mut out = Vec::new();
        loop {
            if std::mem::take(&mut s.report_quarantine) {
                out.push(Event::control("quarantined"));
            }
            for r in &mut s.receives {
                if out.len() >= limit {
                    break;
                }
                if r.observed {
                    continue;
                }
                if let Some(outcome) = r.outcome {
                    r.observed = true;
                    out.push(Event {
                        op: r.req.op,
                        stream: r.req.stream.clone(),
                        key: r.req.key.clone(),
                        kind: "recv",
                        outcome,
                        bytes: r.bytes.take(),
                        detail: r.detail.take(),
                    });
                }
            }
            if out.len() < limit && std::mem::take(&mut s.space) {
                out.push(Event::control("space"));
            }
            if !out.is_empty() || s.stopped {
                return out;
            }
            s = self.shared.wait(s, None);
        }
    }

    pub fn ack(&self, op: Id) -> bool {
        let mut s = self.shared.lock();
        if let Some(i) = s.sends.iter().position(|t| t.req.op == op && t.observed) {
            s.sends.remove(i);
        } else if let Some(i) = s
            .receives
            .iter()
            .position(|r| r.req.op == op && r.observed && !r.acked)
        {
            if s.receives[i].running {
                s.receives[i].acked = true;
            } else {
                s.receives.remove(i);
                s.space = true;
            }
        } else {
            return false;
        }
        self.shared.signal();
        true
    }

    pub fn cancel(&self, stream: &str, generation: u64) {
        let mut s = self.shared.lock();
        let time = now();
        s.settle(time);
        if !s.stopped {
            s.fence(stream, generation, time, true);
        }
        drop(s);
        self.shared.interrupt();
    }

    pub fn retire(&self, stream: &str, generation: u64) {
        self.shared
            .lock()
            .fenced
            .remove(&(stream.to_owned(), generation));
    }

    pub fn cleanup(&self, stream: &str, generation: u64) -> io::Result<usize> {
        // A racing commit can still be waiting on the publication lock.
        // Its worker repeats this exact-generation cleanup after recording.
        {
            // Publication can recheck its grant while holding a provider
            // lock. Drop the runtime lock before entering the provider.
            let mut state = self.shared.lock();
            for t in &mut state.sends {
                if t.req.matches(stream, generation) && t.outcome.is_none() {
                    t.cleanup_after_publish = true;
                }
            }
        }
        self.shared
            .backend
            .upgrade()
            .ok_or(io::ErrorKind::NotConnected)?
            .send
            .cleanup_generation(stream, generation)
    }

    pub fn discarded_claims(&self) -> u64 {
        self.shared.lock().discarded_claims
    }

    fn stop(&self) {
        let mut s = self.shared.lock();
        s.closing = true;
        s.settle(now());
        drop(s);
        self.shared.interrupt();
    }

    pub fn close(&self, timeout: Duration) -> Outcome {
        let start = Instant::now();
        self.stop();
        // Concurrent callers must not inherit one another's timeout. Only
        // serialize the final join, after all workers have finished.
        loop {
            let mut workers = self.workers.lock().unwrap();
            if workers.iter().all(JoinHandle::is_finished) {
                for worker in workers.drain(..) {
                    if worker.join().is_err() {
                        self.shared.lock().stop(true);
                    }
                }
                break;
            }
            drop(workers);
            if start.elapsed() >= timeout {
                self.shared.lock().stop(true);
                self.shared.signal();
                return "quarantined";
            }
            thread::sleep(Duration::from_millis(1).min(timeout.saturating_sub(start.elapsed())));
        }
        if self.shared.lock().quarantine {
            "quarantined"
        } else {
            "clean"
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod send_progress;

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime(label: &str, worker: progress::Worker) -> Runtime {
        let scope = format!("runtime-test-{label}-{}", std::process::id());
        let backend = ShmBackend::new(&scope, 0, true, false).unwrap();
        Runtime::start(backend, 1, 1, &[worker, ("timer", progress::timer)]).unwrap()
    }

    #[test]
    fn encoded_frames_share_the_original_storage_through_dispatch() {
        let bytes = vec![1, 2, 3];
        let ptr = bytes.as_ptr();
        let owned = SendBytes::Owned(Arc::new(bytes));
        let shared = SendBytes::Shared(Arc::from([1, 2, 3]));
        assert_eq!(owned.clone().as_ref().as_ptr(), ptr);
        assert_eq!(owned.as_ref(), shared.as_ref());
    }

    fn submit(rt: &Runtime) {
        let req = Request {
            op: (1, 1),
            stream: "s".into(),
            key: "k".into(),
            deadline: now() + Duration::from_secs(2),
        };
        assert_eq!(
            rt.try_send(req, 1, Arc::from([1]), NonZeroU32::MIN),
            "accepted"
        );
    }

    fn stalled(owner: &Arc<Shared>, _: &Links) {
        let mut state = owner.lock();
        while state.sends.is_empty() && !state.stopped {
            state = owner.wait(state, None);
        }
        if state.stopped {
            return;
        }
        // Hold physical work unresolved. Only the timer can end this wait.
        let send = &mut state.sends[0];
        send.decision.start(now()).unwrap();
        while !state.stopped {
            state = owner.wait(state, None);
        }
    }

    #[test]
    fn deadline_thread_settles_unresolved_io_and_wakes_event_bridge() {
        let rt = runtime("stall", ("stall", stalled));
        submit(&rt);
        assert_eq!(rt.wait_send((1, 1)).unwrap().0, "quarantined");
        assert_eq!(rt.wait_events(1)[0].outcome, "quarantined");
        assert_eq!(rt.close(Duration::from_secs(1)), "quarantined");
    }

    #[test]
    fn worker_panic_fences_admission_and_releases_waiters_even_with_poisoned_mutex() {
        let rt = runtime(
            "panic",
            ("panic", |owner, _| {
                let mut state = owner.lock();
                while state.sends.is_empty() && !state.stopped {
                    state = owner.wait(state, None);
                }
                panic!("injected failure inside worker decision");
            }),
        );
        submit(&rt);
        assert_eq!(rt.wait_send((1, 1)).unwrap().0, "quarantined");
        assert_eq!(rt.wait_events(1)[0].outcome, "quarantined");
        assert!(!rt.wait_send_space(now() + Duration::from_secs(1), None));
        assert_eq!(rt.close(Duration::from_secs(1)), "quarantined");
    }

    #[test]
    fn timed_out_close_keeps_a_live_backend_until_the_worker_exits() {
        use std::sync::{Barrier, LazyLock};
        static GATE: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        let rt = runtime(
            "late-close",
            ("blocked", |_, _| {
                GATE.wait();
                GATE.wait();
            }),
        );
        GATE.wait();
        assert_eq!(rt.close(Duration::ZERO), "quarantined");
        assert!(rt.shared.backend.upgrade().is_some());
        assert_eq!(rt.wait_events(1)[0].outcome, "quarantined");
        GATE.wait();
        assert_eq!(rt.close(Duration::from_secs(1)), "quarantined");
        assert!(rt.shared.backend.upgrade().is_none());
    }

    #[test]
    fn cancelled_receive_cannot_release_a_running_claim() {
        let rt = runtime("cancel-recv", ("idle", |_, _| {}));
        let mut req = Request {
            op: (1, 1),
            stream: "s".into(),
            key: "k".into(),
            deadline: Duration::MAX,
        };
        assert_eq!(rt.authorize_recv(req.clone(), None), "accepted");
        // Force cancellation and ack after the worker drops the mutex for I/O.
        rt.shared.lock().receives[0].running = true;
        rt.cancel("s", 1);
        let event = rt.wait_events(1).pop().unwrap();
        assert_eq!(event.outcome, "cancelled");
        assert!(rt.ack(event.op));
        assert_eq!(rt.lookup(event.op), "acknowledged");
        rt.retire("s", 1);
        req.op = (2, 2);
        assert_eq!(rt.authorize_recv(req.clone(), None), "busy");
        req.stream = "other".into();
        req.key = "other".into();
        assert_eq!(rt.authorize_recv(req, None), "full");
        assert_eq!(rt.close(Duration::from_secs(1)), "clean");
    }

    #[test]
    fn ready_retry_and_waiting_stream_get_turns_ahead_of_fresh_arrivals() {
        let backend =
            ShmBackend::new(&format!("fair-{}", std::process::id()), 0, true, false).unwrap();
        let rt = Runtime::start(backend, 5, 1, &[]).unwrap();
        let enqueue = |seq, stream: &str| {
            let req = Request {
                op: (1, seq),
                stream: stream.into(),
                key: format!("k{seq}"),
                deadline: Duration::MAX,
            };
            assert_eq!(
                rt.try_send(req, 1, Arc::from([1]), NonZeroU32::new(3).unwrap()),
                "accepted"
            );
        };
        enqueue(1, "retry");
        enqueue(2, "retry");
        enqueue(3, "other");
        {
            let mut s = rt.shared.lock();
            let t = now();
            assert_eq!(s.select_head(t).0, Some(0));
            let op = &mut s.sends[0].decision;
            let attempt = op.start(t).unwrap();
            op.complete(attempt, Publication::RetryableUnpublished, t);
            s.sends[0].retry_at = t + Duration::from_millis(2);
            assert_eq!(s.select_head(t).0, Some(2));
            s.sends[2].outcome = Some("published");
        }
        enqueue(4, "incoming");
        let mut s = rt.shared.lock();
        let ready = now().max(s.sends[0].retry_at);
        assert_eq!(s.select_head(ready).0, Some(0));
        s.sends[0].outcome = Some("published");
        // The retry's follower cannot monopolize the progress loop.
        assert_eq!(s.select_head(ready).0, Some(3));
    }

    #[test]
    fn close_preserves_publication_of_an_already_started_write() {
        use std::sync::{Barrier, LazyLock};
        static ACTIVE: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        let rt = runtime(
            "drain",
            ("delayed", |owner, _| {
                let mut s = owner.lock();
                while s.sends.is_empty() {
                    s = owner.wait(s, None);
                }
                let attempt = s.sends[0].decision.start(now()).unwrap();
                ACTIVE.wait();
                while !s.closing {
                    s = owner.wait(s, None);
                }
                let t = now();
                s.sends[0]
                    .decision
                    .complete(attempt, Publication::Published, t);
                s.settle(t);
                owner.signal();
            }),
        );
        submit(&rt);
        ACTIVE.wait();
        assert_eq!(rt.close(Duration::from_secs(1)), "clean");
        assert_eq!(rt.wait_send((1, 1)).unwrap(), ("published", false, None));
        assert!(rt.ack((1, 1)));
    }

    #[test]
    fn repeated_cancel_counts_a_claim_exactly_once_before_observation() {
        let rt = runtime("drop-claimed", ("idle", |_, _| {}));
        let req = Request {
            op: (1, 1),
            stream: "s".into(),
            key: "k".into(),
            deadline: Duration::MAX,
        };
        assert_eq!(rt.authorize_recv(req, None), "accepted");
        {
            let mut state = rt.shared.lock();
            let credit = &mut state.receives[0];
            credit.outcome = Some("claimed");
            credit.bytes = Some(vec![1]);
        }
        rt.cancel("s", 1);
        rt.cancel("s", 1);
        assert_eq!(rt.discarded_claims(), 1);
        let event = rt.wait_events(1).pop().unwrap();
        assert_eq!(event.outcome, "cancelled");
        assert!(event.bytes.is_none());
        assert!(rt.ack(event.op));
        assert_eq!(rt.close(Duration::from_secs(1)), "clean");
    }
}
