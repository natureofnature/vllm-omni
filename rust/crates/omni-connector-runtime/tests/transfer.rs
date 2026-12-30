// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![cfg(feature = "control-zmq")]

use omni_connector_runtime::control::transfer::{
    Arena, Job, Offer, Operation, Protocol, Region, Request, Status, Transfers, GUARD, PAGE,
};
use std::io::ErrorKind;
use std::sync::Arc;
use std::time::{Duration, Instant};

const MODE: Protocol = Protocol::MooncakeTcpV2;

fn book() -> (Arc<Arena>, Arc<Transfers>) {
    let pool = Arena::new(4 * PAGE, 2).unwrap();
    let transfers = Transfers::new(pool.clone(), MODE).unwrap();
    (pool, transfers)
}

fn receive(sender: &Transfers, receiver: &Transfers, key: &str, len: usize) -> Operation {
    let offer = sender
        .publish(key, true, sender.allocate(len).unwrap(), None)
        .unwrap();
    let query = Offer::query(key).unwrap();
    let data = sender.handle(&query);
    assert_eq!(
        Offer::discover(key, MODE, &data).unwrap().as_ref(),
        Some(&offer)
    );
    receiver
        .receive(
            offer,
            receiver.allocate(len).unwrap(),
            1234,
            0x10000,
            Instant::now() + Duration::from_secs(5),
        )
        .unwrap()
}

fn send(sender: &Transfers, op: &Operation, action: Request) -> Status {
    op.status(&sender.handle(&op.request(action).unwrap()))
        .unwrap()
}

fn grant(sender: &Transfers, receiver: &Transfers, op: &Operation) {
    assert_eq!(send(sender, op, Request::Pull), Status::Pending);
    assert_eq!(send(sender, op, Request::Pull), Status::Pending);
    assert!(matches!(sender.next(Duration::ZERO), Some(Job::Write(worker)) if worker == *op));
    assert!(sender.next(Duration::ZERO).is_none());
    let frame = op.request(Request::Region).unwrap();
    let address = Region::decode(op, &receiver.handle(&frame))
        .unwrap()
        .address();
    assert_eq!(address, 0x11000);
    assert!(Region::decode(op, &receiver.handle(&frame)).is_none());
}

#[test]
fn checked_nonoverlapping_aligned_ownership() {
    let pool = Arena::new(6 * PAGE, 3).unwrap();
    for len in [0, usize::MAX, 5 * PAGE - GUARD + 1] {
        assert_eq!(
            pool.allocate(len).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let a = pool.allocate(1).unwrap();
    let b = pool.allocate(2).unwrap();
    let c = pool.allocate(PAGE - GUARD).unwrap();
    assert_eq!(
        (a.offset(), b.offset(), c.offset()),
        (PAGE, 3 * PAGE, 5 * PAGE)
    );
    let held = b.clone();
    drop(b);
    assert_eq!(pool.allocate(1).unwrap_err().kind(), ErrorKind::WouldBlock);
    drop(held);
    assert_eq!(pool.allocate(1).unwrap().offset(), 3 * PAGE);
    drop(a);
    drop(c);
    assert_eq!(pool.usage().reserved, 0);
    assert_eq!(pool.allocate(5 * PAGE - GUARD).unwrap().offset(), PAGE);
    assert!(Region::new(123, u64::MAX - 4095, 2 * PAGE, PAGE, 1).is_none());
    assert!(Region::new(123, 4096, 2 * PAGE, PAGE, PAGE).is_none());
    assert!(Region::new(123, 4096, 2 * PAGE, PAGE + 1, 1).is_none());
}

#[test]
fn lost_replies_reconcile_without_repeating_write() {
    let (src, sender) = book();
    let (dst, receiver) = book();
    let op = receive(&sender, &receiver, "k", 17);
    grant(&sender, &receiver, &op);
    let permit = sender
        .begin(&op, Instant::now() + Duration::from_secs(1))
        .unwrap();
    assert!(sender
        .begin(&op, Instant::now() + Duration::from_secs(1))
        .is_none());
    assert_eq!(sender.cleanup("k", false), 0);
    assert_eq!(
        sender
            .publish("k", true, sender.allocate(1000).unwrap(), None)
            .unwrap_err()
            .kind(),
        ErrorKind::AlreadyExists
    );
    assert_eq!(send(&sender, &op, Request::Fence), Status::Pending);
    receiver.abandon(&op);
    assert_eq!(src.usage().payload, 17);
    assert_eq!(dst.usage().payload, 17);
    permit.complete([42; 32]);
    assert_eq!(src.usage().payload, 0);
    assert_eq!(
        send(&sender, &op, Request::Pull),
        Status::Complete([42; 32])
    );
    assert_eq!(sender.stats().writes, 1);
    assert!(matches!(receiver.next(Duration::ZERO), Some(Job::Reconcile(worker)) if worker == op));
    assert!(receiver
        .settle(&op, send(&sender, &op, Request::Fence))
        .is_some());
    assert_eq!(receiver.stats().recovered, 1);
    assert_eq!(dst.usage().payload, 0);
}

#[test]
fn late_write_after_shutdown_or_error_never_reuses_either_buffer() {
    let (src, sender) = book();
    let (dst, receiver) = book();
    let op = receive(&sender, &receiver, "k", 32);
    grant(&sender, &receiver, &op);
    let permit = sender
        .begin(&op, Instant::now() + Duration::from_secs(1))
        .unwrap();
    sender.stop();
    receiver.stop();
    assert_eq!(send(&sender, &op, Request::Fence), Status::Pending);
    drop(permit);
    assert_eq!(send(&sender, &op, Request::Poll), Status::Uncertain);
    receiver.settle(&op, Status::Uncertain);
    for (arena, transfers) in [(src, sender), (dst, receiver)] {
        assert_eq!(arena.usage().payload, 32);
        assert_eq!(transfers.stats().quarantined_bytes, 32);
        assert_eq!(transfers.cleanup("k", false), 0);
        assert_eq!(
            transfers.allocate(1).unwrap_err().kind(),
            ErrorKind::BrokenPipe
        );
    }
}

#[test]
fn delayed_replay_before_or_after_fence_eviction_cannot_claim_a_new_generation() {
    let (_, sender) = book();
    let (dst, receiver) = book();
    let old = receive(&sender, &receiver, "k", 1);
    assert_eq!(send(&sender, &old, Request::Fence), Status::Never);
    assert_eq!(send(&sender, &old, Request::Pull), Status::Never);
    receiver.abandon(&old);
    assert_eq!(dst.usage().payload, 0);
    for _ in 0..4100 {
        let op = receive(&sender, &receiver, "k", 2);
        assert_eq!(send(&sender, &op, Request::Fence), Status::Never);
        receiver.abandon(&op);
    }
    let op = receive(&sender, &receiver, "k", 100);
    assert_eq!(send(&sender, &old, Request::Pull), Status::Unknown);
    assert!(sender.next(Duration::ZERO).is_none());
    grant(&sender, &receiver, &op);
    assert_eq!(send(&sender, &op, Request::Fence), Status::Never);
    assert!(sender
        .begin(&op, Instant::now() + Duration::from_secs(1))
        .is_none());
    receiver.settle(&op, Status::Never);
    assert_eq!(dst.usage().payload, 0);
}

#[test]
fn legacy_pulls_and_partial_or_modified_frames_cannot_post() {
    let (_, sender) = book();
    let (_, receiver) = book();
    let op = receive(&sender, &receiver, "k", 33);
    assert_eq!(sender.handle(b"legacy"), b"trans_error");
    let frame = op.request(Request::Pull).unwrap();
    for i in 0..frame.len() {
        assert_eq!(sender.handle(&frame[..i]), b"trans_error");
    }
    let mut changed = op.clone();
    changed.offer.size = 17;
    assert_eq!(send(&sender, &changed, Request::Pull), Status::Unknown);
    assert!(sender.next(Duration::ZERO).is_none());
    assert!(Region::decode(
        &changed,
        &receiver.handle(&changed.request(Request::Region).unwrap())
    )
    .is_none());
    receiver.abandon(&op);
    assert!(Region::decode(&op, &receiver.handle(&op.request(Request::Region).unwrap())).is_none());
}

#[test]
fn settlement_status_binds_proof_to_the_operation() {
    let (_, sender) = book();
    let (_, receiver) = book();
    let op = receive(&sender, &receiver, "verified", 42);
    grant(&sender, &receiver, &op);
    sender
        .begin(&op, Instant::now() + Duration::from_secs(1))
        .unwrap()
        .complete([7; 32]);
    let status = sender.handle(&op.request(Request::Poll).unwrap());
    assert_eq!(op.status(&status), Some(Status::Complete([7; 32])));
    assert_eq!(op.status(&status[..status.len() - 1]), None);
    let other = Operation::new(op.offer.clone(), &op.receiver).unwrap();
    assert_eq!(other.status(&status), None);
    let completed = receiver.settle(&op, op.status(&status).unwrap()).unwrap();
    assert_eq!(completed.digest, [7; 32]);
    assert_eq!(completed.lease.size(), 42);
}

#[test]
fn a_late_callback_cannot_grant_a_write_after_the_remaining_budget() {
    let (_, sender) = book();
    let (dst, receiver) = book();
    let op = receive(&sender, &receiver, "expired", 128);
    grant(&sender, &receiver, &op);
    assert!(sender.begin(&op, Instant::now()).is_none());
    assert_eq!(send(&sender, &op, Request::Pull), Status::Never);
    receiver.settle(&op, Status::Never);
    assert_eq!(dst.usage().buffers, 0);
    assert_eq!(sender.stats().writes, 0);
}
