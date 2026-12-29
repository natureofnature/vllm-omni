// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Provider contract tests using the production three-worker runtime.

use omni_connector_runtime::transport::{
    monotonic, Claim, Error, Links, PendingClaim, SendPermit, Transport,
};
use omni_connector_runtime::{Event, Request, Runtime, SendBytes};
use std::io;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::thread;
use std::time::{Duration, Instant};

const BOUND: Duration = Duration::from_secs(3);

fn wait_until(ready: impl Fn() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < BOUND, "runtime did not make progress");
        thread::sleep(Duration::from_millis(1));
    }
}

#[derive(Default)]
struct Probe {
    starts: AtomicUsize,
    polls: AtomicUsize,
    abandons: AtomicUsize,
    releases: AtomicUsize,
    finish: AtomicBool,
    quarantined: AtomicBool,
}

struct Token {
    io: Arc<Probe>,
    key: String,
}

impl PendingClaim for Token {
    fn poll(&mut self) -> Poll<Result<Vec<u8>, Error>> {
        self.io.polls.fetch_add(1, SeqCst);
        if !self.io.finish.load(SeqCst) {
            return Poll::Pending;
        }
        Poll::Ready(match self.key.as_str() {
            "pending-miss" => Err(Error::Miss),
            "unknown-read" => {
                self.io.quarantined.store(true, SeqCst);
                Err(Error::Unknown(io::Error::other("lost completion")))
            }
            "consumed" => Err(Error::Consumed(io::Error::other("bad frame"))),
            _ => Ok(vec![9]),
        })
    }

    fn abandon(&mut self) {
        self.io.abandons.fetch_add(1, SeqCst);
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        assert!(self.io.finish.load(SeqCst));
        self.io.releases.fetch_add(1, SeqCst);
    }
}

#[derive(Default)]
struct Wake {
    generation: AtomicU64,
    observed: AtomicU64,
    park: AtomicBool,
    parked: AtomicBool,
    resume: AtomicBool,
    panic: AtomicBool,
}

#[derive(Default)]
struct Script {
    deferred: bool,
    permits: Mutex<Vec<Arc<SendPermit>>>,
    io: Arc<Probe>,
    writes: AtomicUsize,
    cleanups: AtomicUsize,
    wake: Option<Arc<Wake>>,
}

impl Transport for Script {
    fn deferred_start(&self) -> bool {
        self.deferred
    }

    fn publish(
        &self,
        req: &Request,
        to_stage: u32,
        payload: &SendBytes,
        permit: Option<Arc<SendPermit>>,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        assert_eq!(to_stage, 4);
        assert_eq!(payload.as_ref(), &[7, 8]);
        let attempt = self.writes.fetch_add(1, SeqCst);
        if let Some(permit) = permit {
            self.permits.lock().unwrap().push(permit.clone());
            match req.key.as_str() {
                "missing-begin" => {}
                "stop" => return permit.wait(),
                "retry" if attempt == 0 => {}
                _ => {
                    if attempt != 0 {
                        assert!(self.permits.lock().unwrap()[0].begin().is_err());
                    }
                    permit.begin()?;
                    assert!(permit.begin().is_err());
                }
            }
        }
        match req.key.as_str() {
            "retry" if attempt == 0 => {
                return Err(Error::Retryable(io::ErrorKind::WouldBlock.into()))
            }
            "missing-commit" => return Ok(()),
            "unknown-write" => return Err(Error::Unknown(io::Error::other("lost reply"))),
            "blocked" => wait_until(|| self.io.finish.load(SeqCst)),
            _ => {}
        }
        committed();
        if req.key == "post-commit" {
            wait_until(|| self.io.finish.load(SeqCst));
            committed();
            return Err(Error::Unknown(io::Error::other("post-commit error")));
        }
        Ok(())
    }

    fn start_claim(&self, req: &Request, size: Option<usize>) -> Result<Claim, Error> {
        assert_eq!(size, Some(1));
        if req.key == "fast" {
            return Ok(Claim::Ready(vec![5]));
        }
        let attempt = self.io.starts.fetch_add(1, SeqCst);
        match req.key.as_str() {
            "miss" if attempt == 0 => Err(Error::Miss),
            "miss" | "pending-miss" if attempt == 1 => Ok(Claim::Ready(vec![3])),
            _ => Ok(Claim::Pending(Box::new(Token {
                io: Arc::clone(&self.io),
                key: req.key.clone(),
            }))),
        }
    }

    fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize> {
        assert_eq!((stream, generation), ("send", 1));
        self.cleanups.fetch_add(1, SeqCst);
        Ok(1)
    }

    fn wake_generation(&self) -> Option<u64> {
        self.wake.as_ref().map(|w| w.generation.load(SeqCst))
    }

    fn wait_for_change(&self, generation: u64, timeout: Duration) {
        let wake = self.wake.as_ref().unwrap();
        wake.observed.store(generation, SeqCst);
        thread::sleep(timeout);
    }

    fn interrupt(&self) {
        if let Some(wake) = &self.wake {
            wake.generation.fetch_add(1, SeqCst);
            if wake.park.swap(false, SeqCst) {
                // Force preemption precisely after the first bump.
                wake.parked.store(true, SeqCst);
                wait_until(|| wake.resume.load(SeqCst));
            }
            assert!(!wake.panic.swap(false, SeqCst), "injected interrupt panic");
        }
    }
}

fn request(seq: u64, stream: &str, key: &str) -> Request {
    Request {
        op: (1, seq),
        stream: stream.into(),
        key: key.into(),
        deadline: Duration::MAX,
    }
}

fn start(provider: &Arc<Script>, slots: usize) -> Runtime {
    Runtime::with_links(Links::shared(provider.clone()), 1, slots).unwrap()
}

fn send(rt: &Runtime, key: &str) {
    let mut req = request(1, "send", key);
    req.deadline = monotonic().unwrap() + BOUND;
    assert_eq!(
        rt.try_send_owned(req, 4, Arc::new(vec![7, 8]), NonZeroU32::new(3).unwrap()),
        "accepted"
    );
}

fn event(rt: &Runtime) -> Event {
    loop {
        let item = rt.wait_events(1).pop().expect("missing runtime event");
        if item.outcome != "space" {
            return item;
        }
    }
}

#[test]
fn external_shutdown_wakes_waiters_and_retires_live_claims_only_after_return() {
    let provider = Arc::new(Script::default());
    let rt = start(&provider, 1);
    let signal = rt.shutdown_handle();
    assert_eq!(
        rt.authorize_recv(request(1, "a", "slow"), Some(1)),
        "accepted"
    );
    wait_until(|| provider.io.polls.load(SeqCst) != 0);
    let failure = thread::scope(|threads| {
        let waiter = threads.spawn(|| event(&rt));
        signal.quarantine();
        waiter.join().unwrap()
    });
    assert_eq!(failure.outcome, "quarantined");
    let cancelled = event(&rt);
    assert_eq!(cancelled.outcome, "cancelled");
    assert!(rt.ack(cancelled.op));
    signal.quarantine();
    assert_eq!(
        rt.authorize_recv(request(2, "b", "fast"), Some(1)),
        "closed"
    );
    wait_until(|| provider.io.abandons.load(SeqCst) != 0);
    assert_eq!(provider.io.releases.load(SeqCst), 0);
    assert_eq!(rt.close(Duration::ZERO), "quarantined");
    provider.io.finish.store(true, SeqCst);
    assert_eq!(rt.close(BOUND), "quarantined");
    assert_eq!(provider.io.releases.load(SeqCst), 1);
    assert_eq!(provider.io.abandons.load(SeqCst), 1);
}

#[test]
fn host_notification_can_race_close_and_does_not_own_the_runtime() {
    let provider = Arc::new(Script::default());
    for _ in 0..12 {
        let rt = start(&provider, 1);
        let signal = rt.shutdown_handle();
        thread::scope(|threads| {
            threads.spawn(|| signal.quarantine());
            assert!(matches!(rt.close(BOUND), "clean" | "quarantined"));
            drop(rt);
        });
        signal.quarantine();
        assert_eq!(Arc::strong_count(&provider), 1);
    }
}

#[test]
fn overlapping_interrupts_bump_independently_and_retire_after_a_reader_panic() {
    let wake = Arc::new(Wake::default());
    let provider = Arc::new(Script {
        wake: Some(wake.clone()),
        ..Script::default()
    });
    let rt = start(&provider, 2);
    assert_eq!(
        rt.authorize_recv(request(1, "slow", "slow"), Some(1)),
        "accepted"
    );
    wait_until(|| provider.io.polls.load(SeqCst) > 0);
    wake.park.store(true, SeqCst);
    let (accepted, bumps) = thread::scope(|threads| {
        let first = threads.spawn(|| rt.cancel("unrelated", 1));
        wait_until(|| wake.parked.load(SeqCst));
        let generation = wake.generation.load(SeqCst);
        // Ensure the receiver sampled the first signal before admission B.
        wait_until(|| wake.observed.load(SeqCst) == generation);
        let accepted = rt.authorize_recv(request(2, "fast", "fast"), Some(1));
        let bumps = wake.generation.load(SeqCst) - generation;
        wake.resume.store(true, SeqCst);
        first.join().unwrap();
        (accepted, bumps)
    });
    wake.panic.store(true, SeqCst);
    let failure =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.cancel("unrelated", 1)));
    let before = wake.generation.load(SeqCst);
    rt.cancel("unrelated", 1);
    let after = wake.generation.load(SeqCst);
    provider.io.finish.store(true, SeqCst);
    let retained = Arc::downgrade(&provider);
    drop(provider);
    assert_eq!(rt.close(BOUND), "clean");
    assert_eq!((accepted, bumps), ("accepted", 1));
    assert!(failure.is_err());
    assert_eq!(after, before + 1);
    assert!(retained.upgrade().is_none());
}

#[test]
fn expired_receive_never_reaches_the_provider() {
    let provider = Arc::new(Script::default());
    let rt = start(&provider, 1);
    let mut expired = request(1, "late", "miss");
    expired.deadline = Duration::ZERO;
    assert_eq!(rt.authorize_recv(expired, Some(1)), "accepted");
    let notification = event(&rt);
    assert_eq!(notification.outcome, "expired");
    assert!(rt.ack(notification.op));
    assert_eq!(rt.close(BOUND), "clean");
    assert_eq!(provider.io.starts.load(SeqCst), 0);
}

#[test]
fn pending_receive_does_not_reissue_or_block_another_stream() {
    let provider = Arc::new(Script::default());
    let rt = start(&provider, 2);
    assert_eq!(
        rt.authorize_recv(request(1, "a", "slow"), Some(1)),
        "accepted"
    );
    wait_until(|| provider.io.polls.load(SeqCst) > 1);
    assert_eq!(
        rt.authorize_recv(request(2, "b", "fast"), Some(1)),
        "accepted"
    );
    let fast = event(&rt);
    assert_eq!((fast.op, fast.bytes), ((1, 2), Some(vec![5])));
    assert!(rt.ack(fast.op));
    assert_eq!(provider.io.starts.load(SeqCst), 1);
    provider.io.finish.store(true, SeqCst);
    let slow = event(&rt);
    assert_eq!((slow.op, slow.bytes), ((1, 1), Some(vec![9])));
    assert!(rt.ack(slow.op));
    assert_eq!(provider.io.releases.load(SeqCst), 1);
    assert_eq!(provider.io.abandons.load(SeqCst), 0);
    assert_eq!(rt.close(BOUND), "clean");
}

#[test]
fn cancelled_and_expired_pending_claims_hold_credit_until_real_completion() {
    for key in ["slow", "consumed"] {
        for expire in [false, true] {
            let provider = Arc::new(Script::default());
            let rt = start(&provider, 1);
            let mut req = request(1, "a", key);
            if expire {
                req.deadline = monotonic().unwrap() + Duration::from_millis(150);
            }
            assert_eq!(rt.authorize_recv(req, Some(1)), "accepted");
            wait_until(|| provider.io.polls.load(SeqCst) > 0);
            if !expire {
                rt.cancel("a", 1);
                rt.cancel("a", 1);
            }
            let notification = event(&rt);
            assert_eq!(
                notification.outcome,
                if expire { "expired" } else { "cancelled" }
            );
            assert!(notification.bytes.is_none() && rt.ack(notification.op));
            rt.retire("a", 1);
            wait_until(|| provider.io.abandons.load(SeqCst) == 1);
            let mut replacement = request(2, "a", key);
            replacement.op.0 = 2;
            assert_eq!(rt.authorize_recv(replacement.clone(), Some(1)), "busy");
            assert_eq!(rt.authorize_recv(request(2, "b", "fast"), Some(1)), "full");
            assert_eq!(provider.io.releases.load(SeqCst), 0);
            provider.io.finish.store(true, SeqCst);
            assert_eq!(rt.wait_events(1)[0].outcome, "space");
            assert_eq!(rt.discarded_claims(), 1);
            assert_eq!(provider.io.abandons.load(SeqCst), 1);
            assert_eq!(rt.authorize_recv(replacement, Some(1)), "accepted");
            let fresh = event(&rt);
            assert_eq!(fresh.op, (2, 2));
            assert_eq!(
                fresh.outcome,
                if key == "slow" {
                    "claimed"
                } else {
                    "consumed_error"
                }
            );
            assert!(rt.ack(fresh.op));
            assert_eq!(rt.close(BOUND), "clean");
        }
    }
}

#[test]
fn only_a_definite_miss_can_reissue_a_claim() {
    for key in ["miss", "pending-miss"] {
        let provider = Arc::new(Script::default());
        let rt = start(&provider, 1);
        provider.io.finish.store(true, SeqCst);
        assert_eq!(rt.authorize_recv(request(1, "a", key), Some(1)), "accepted");
        let received = event(&rt);
        assert_eq!(received.bytes, Some(vec![3]));
        assert!(rt.ack(received.op));
        assert_eq!(provider.io.starts.load(SeqCst), 2);
        assert_eq!(rt.close(BOUND), "clean");
    }
}

#[test]
fn unknown_reads_are_terminal_and_quarantined_by_the_provider() {
    let provider = Arc::new(Script::default());
    let rt = start(&provider, 1);
    provider.io.finish.store(true, SeqCst);
    assert_eq!(
        rt.authorize_recv(request(1, "a", "unknown-read"), Some(1)),
        "accepted"
    );
    let received = event(&rt);
    assert_eq!(received.outcome, "permanent");
    assert!(provider.io.quarantined.load(SeqCst));
    assert!(rt.ack(received.op));
    assert_eq!(provider.io.starts.load(SeqCst), 1);
    assert_eq!(rt.close(BOUND), "clean");
}

#[test]
fn deferred_grants_are_one_shot_and_never_retargeted_to_another_attempt() {
    let provider = Arc::new(Script {
        deferred: true,
        ..Script::default()
    });
    let rt = start(&provider, 1);
    send(&rt, "retry");
    assert_eq!(rt.wait_send((1, 1)).unwrap().0, "published");
    assert_eq!(provider.writes.load(SeqCst), 2);
    assert_eq!(rt.close(BOUND), "clean");
    drop(rt);
    for permit in provider.permits.lock().unwrap().iter() {
        assert!(permit.begin().is_err());
    }
}

#[test]
fn stop_wakes_reserved_sender_and_denies_late_dispatch() {
    let provider = Arc::new(Script {
        deferred: true,
        ..Script::default()
    });
    let rt = start(&provider, 1);
    send(&rt, "stop");
    wait_until(|| !provider.permits.lock().unwrap().is_empty());
    assert_eq!(rt.close(Duration::from_secs(1)), "clean");
    let permit = provider.permits.lock().unwrap()[0].clone();
    assert!(permit.begin().is_err());
    drop(rt);
    assert!(permit.begin().is_err());
}

#[test]
fn a_publication_without_a_grant_is_ambiguous() {
    let provider = Arc::new(Script {
        deferred: true,
        ..Script::default()
    });
    let rt = start(&provider, 1);
    send(&rt, "missing-begin");
    assert_eq!(rt.wait_send((1, 1)).unwrap().0, "quarantined");
    assert_eq!(rt.close(BOUND), "quarantined");
    assert_eq!(provider.writes.load(SeqCst), 1);
    assert!(provider.permits.lock().unwrap()[0].begin().is_err());
}

#[test]
fn ambiguous_writes_and_missing_callbacks_quarantine_without_retry() {
    for key in ["unknown-write", "missing-commit"] {
        let provider = Arc::new(Script::default());
        let rt = start(&provider, 1);
        send(&rt, key);
        assert_eq!(rt.wait_send((1, 1)).unwrap().0, "quarantined");
        assert_eq!(event(&rt).outcome, "quarantined");
        assert_eq!(provider.writes.load(SeqCst), 1);
        assert_eq!(rt.close(BOUND), "quarantined");
    }
}

#[test]
fn separate_links_retry_only_unpublished_writes_and_record_commit_immediately() {
    for key in ["retry", "post-commit"] {
        let tx = Arc::new(Script::default());
        let rx = Arc::new(Script::default());
        let rt = Runtime::with_links(
            Links {
                send: tx.clone(),
                recv: rx.clone(),
            },
            1,
            1,
        )
        .unwrap();
        send(&rt, key);
        assert_eq!(rt.wait_send((1, 1)).unwrap().0, "published");
        assert_eq!(rt.cleanup("send", 1).unwrap(), 1);
        assert_eq!(tx.cleanups.load(SeqCst), 1);
        assert_eq!(rx.cleanups.load(SeqCst), 0);
        assert_eq!(tx.writes.load(SeqCst), if key == "retry" { 2 } else { 1 });
        assert_eq!(rx.writes.load(SeqCst), 0);
        assert!(rt.ack((1, 1)));
        assert_eq!(
            rt.authorize_recv(request(2, "b", "miss"), Some(1)),
            "accepted"
        );
        assert_eq!(event(&rt).bytes, Some(vec![3]));
        assert_eq!(rx.io.starts.load(SeqCst), 2);
        assert_eq!(tx.io.starts.load(SeqCst), 0);
        tx.io.finish.store(true, SeqCst);
        assert_eq!(rt.close(BOUND), "clean");
    }
}

#[test]
fn close_during_reads_and_writes_preserves_ownership_and_quarantine() {
    for receive in [false, true] {
        let provider = Arc::new(Script::default());
        let rt = start(&provider, 1);
        if receive {
            assert_eq!(
                rt.authorize_recv(request(1, "a", "slow"), Some(1)),
                "accepted"
            );
            wait_until(|| provider.io.polls.load(SeqCst) > 0);
        } else {
            send(&rt, "blocked");
            wait_until(|| provider.writes.load(SeqCst) == 1);
        }
        assert_eq!(rt.close(Duration::from_millis(20)), "quarantined");
        if receive {
            wait_until(|| provider.io.abandons.load(SeqCst) > 0);
            assert_eq!(provider.io.releases.load(SeqCst), 0);
        }
        provider.io.finish.store(true, SeqCst);
        assert_eq!(rt.close(BOUND), "quarantined");
        if receive {
            assert_eq!(provider.io.releases.load(SeqCst), 1);
            assert_eq!(provider.io.abandons.load(SeqCst), 1);
        }
    }
}
