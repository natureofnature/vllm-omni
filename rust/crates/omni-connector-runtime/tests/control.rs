// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![cfg(feature = "control-zmq")]

use omni_connector_runtime::control::{
    Book, Channel, Charge, Discovery, Limits, Query, ACK, LEGACY_HISTORY, NOT_FOUND,
};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

// Golden frames captured with msgspec.msgpack.encode on Python.
const GET: &[u8] = b"nixl_get_meta\x83\xa3key\xa1k\xaageneration\xc0\xa8claim_id\xa1c";
const DONE: &[u8] = b"nixl_xfer_done\x83\xa3key\xa1k\xaageneration\xa1g\xa8claim_id\xa1c";
const META: &[u8] = b"\x82\xaeschema_version\x01\xaeagent_metadata\xc4\x02\x00\x01";
const BOUND: Duration = Duration::from_secs(2);

fn book() -> Arc<Book> {
    Arc::new(Book::new(Limits {
        bytes: 32,
        entries: 2,
    }))
}

fn publish(table: &Book) -> Charge {
    let mut charge = table.reserve("k", 16).unwrap();
    commit(table, &mut charge).unwrap();
    charge
}

fn metadata(charge: &Charge) -> Vec<u8> {
    let mut bytes = META.to_vec();
    bytes[0] = 0x83;
    bytes.extend_from_slice(b"\xaageneration\xd9\x20");
    bytes.extend_from_slice(charge.generation().as_bytes());
    bytes
}

fn commit(table: &Book, charge: &mut Charge) -> std::io::Result<()> {
    table.publish(charge, metadata(charge), BOUND)
}

fn reader(charge: &Charge) -> Query {
    Query::new("k", Some(charge.generation().into())).unwrap()
}

#[test]
fn ordered_book_budget_is_retryable_until_charge_retires() {
    let table = Book::new(Limits {
        bytes: 64,
        entries: 1,
    });
    let first = table.reserve_for("k", 16, Some(("old".into(), 1))).unwrap();
    // Model a pool slot already available while a book reference is
    // still live, e.g. a retiring publication retained by its driver.
    let error = table
        .reserve_for("other", 16, Some(("new".into(), 2)))
        .err()
        .unwrap();
    assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
    drop(first);
    let mut next = table
        .reserve_for("other", 16, Some(("new".into(), 2)))
        .unwrap();
    commit(&table, &mut next).unwrap();
    assert_eq!(table.cleanup_generation("new", 2), 1);
}
#[test]
fn ordered_cleanup_is_exact_and_preserves_active_claims() {
    let table = book();
    let mut first = table
        .reserve_for("k", 16, Some(("stream".into(), 7)))
        .unwrap();
    commit(&table, &mut first).unwrap();
    assert_eq!(
        table
            .reserve_for("k", 16, Some(("stream".into(), 8)))
            .err()
            .unwrap()
            .kind(),
        std::io::ErrorKind::Other
    );
    assert_eq!(table.cleanup_generation("stream", 7), 1);
    let mut next = table
        .reserve_for("k", 16, Some(("stream".into(), 8)))
        .unwrap();
    assert_eq!(table.cleanup_generation("stream", 7), 0);
    assert_eq!(table.take_retired(), vec![first.generation()]);
    drop(first);
    commit(&table, &mut next).unwrap();
    assert_eq!(table.cleanup_generation("stream", 7), 0);
    assert_eq!(table.cleanup_generation("other", 8), 0);
    let claim = reader(&next);
    assert_ne!(table.respond(&claim.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.cleanup_generation("stream", 8), 0);
    assert!(table.take_retired().is_empty());
    assert_eq!(
        table.respond(&reader(&next).encode(false).unwrap()),
        NOT_FOUND
    );
    assert_eq!(table.respond(&claim.encode(true).unwrap()), ACK);
    assert_eq!(table.take_retired(), vec![next.generation()]);
    let mut pending = table
        .reserve_for("other", 16, Some(("stream".into(), 9)))
        .unwrap();
    assert_eq!(
        table
            .reserve_for("other", 16, Some(("stream".into(), 10)))
            .err()
            .unwrap()
            .kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert_eq!(
        table
            .reserve_for("too-big", 33, Some(("stream".into(), 11)))
            .err()
            .unwrap()
            .kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert_eq!(table.cleanup_generation("stream", 9), 0);
    assert!(commit(&table, &mut pending).is_err());
}

#[test]
fn discovery_discloses_no_addresses_and_does_not_grow_legacy_history() {
    let table = book();
    let probe = Discovery::request("k").unwrap();
    assert_eq!(probe, b"nixl_get_meta\x81\xa3key\xa1k");
    assert_eq!(Discovery::decode(NOT_FOUND).unwrap(), Discovery::Legacy);
    assert!(Discovery::decode(b"").is_err());
    assert!(Discovery::decode(b"nixl_generationx").is_err());
    let inspect = || Discovery::decode(&table.respond(&probe)).unwrap();
    assert_eq!(inspect(), Discovery::Absent);
    let charge = publish(&table);
    assert_eq!(
        inspect(),
        Discovery::Published(charge.generation().to_owned())
    );
    let sized = Discovery::sized_request("k").unwrap();
    let reply = table.respond(&sized);
    assert_eq!(
        Discovery::decode_sized(&reply).unwrap(),
        (inspect(), Some(charge.size()))
    );
    assert!(Discovery::decode_sized(&reply[..reply.len() - 1]).is_err());
    assert_eq!(
        Discovery::decode_sized(NOT_FOUND).unwrap(),
        (Discovery::Legacy, None)
    );
    assert_eq!(table.respond(&[sized.as_slice(), b"x"].concat()), NOT_FOUND);
    assert_eq!(table.usage().claims, 0);
    let exact = reader(&charge);
    assert_ne!(table.respond(&exact.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.respond(&exact.encode(true).unwrap()), ACK);
    assert_eq!(inspect(), Discovery::Absent);
    let _next = publish(&table);
    assert_eq!(table.respond(&exact.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.usage().legacy_tombstones, 0);
}

#[test]
fn invalid_publication_never_opens_a_claim() {
    let table = book();
    let mut charge = table.reserve("k", 16).unwrap();
    let valid = metadata(&charge);
    for truncated in 0..valid.len() {
        assert!(table
            .publish(&mut charge, valid[..truncated].to_vec(), BOUND)
            .is_err());
    }
    for bad in [
        &b"\xdf\xff\xff\xff\xff"[..],
        b"\x81",
        META,
        b"\x81\xaageneration\xa1g",
    ] {
        assert!(table.publish(&mut charge, bad.to_vec(), BOUND).is_err());
    }
    for extra in [
        &b"\xa8claim_id\xa1x"[..],
        &valid[META.len()..],
        b"\xa1x\xc1",
        b"\xa1x\x81",
        b"\xa1x\x91\xc4\x02\x00",
        b"\xa1x\xa1\xff",
        b"\xa1x\xcf\x00",
        b"\xa1x\xdd\xff\xff\xff\xff",
        b"\xa1x\xc0\xc0",
    ] {
        let mut bytes = valid.clone();
        bytes[0] = 0x84;
        bytes.extend_from_slice(extra);
        assert!(table.publish(&mut charge, bytes, BOUND).is_err());
    }
    assert_eq!(table.respond(GET), NOT_FOUND);
    assert_eq!(table.usage().claims, 0);
    assert_eq!(table.usage().publications, 0);
    commit(&table, &mut charge).unwrap();
    assert_ne!(
        table.respond(&reader(&charge).encode(false).unwrap()),
        NOT_FOUND
    );
}

#[test]
fn legacy_replay_before_publication_after_a_miss_or_across_generations() {
    let table = book();
    let missing = Query::new("k", None).unwrap();
    let cancelled = Query::new("k", None).unwrap();
    let preparing = Query::new("k", None).unwrap();
    assert_eq!(table.respond(&missing.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.respond(&cancelled.encode(true).unwrap()), ACK);
    let mut charge = table.reserve("k", 16).unwrap();
    assert_eq!(table.respond(&preparing.encode(true).unwrap()), ACK);
    commit(&table, &mut charge).unwrap();
    for q in [&missing, &cancelled, &preparing] {
        assert_eq!(table.respond(&q.encode(false).unwrap()), NOT_FOUND);
    }
    assert_eq!(table.usage().legacy_refused, 3);
    assert_eq!(table.usage().claims, 0);
    let mut active = Query::new("k", None).unwrap();
    let req = active.encode(false).unwrap();
    let response = table.respond(&req);
    assert_ne!(response, NOT_FOUND);
    assert_eq!(table.respond(&active.encode(true).unwrap()), ACK);
    assert_eq!(table.usage().claims, 1);
    assert_eq!(table.respond(&req), response);
    active.generation = Some(charge.generation().into());
    assert_eq!(table.respond(&active.encode(true).unwrap()), ACK);
    let _next = publish(&table);
    assert_eq!(table.respond(&req), NOT_FOUND);
    assert_eq!(table.usage().claims, 0);
    assert_eq!(table.usage().legacy_refused, 4);
}

#[test]
fn evicted_legacy_replay_may_pin_but_never_releases_an_active_reader() {
    let table = book();
    let replay = Query::new("k", None).unwrap();
    let delayed = replay.encode(false).unwrap();
    assert_eq!(table.respond(&delayed), NOT_FOUND);
    let charge = publish(&table);
    let exact = reader(&charge);
    assert_ne!(table.respond(&exact.encode(false).unwrap()), NOT_FOUND);
    let mut miss = Query::new("absent", None).unwrap();
    for i in 0..LEGACY_HISTORY {
        miss.claim_id = i.to_string();
        assert_eq!(table.respond(&miss.encode(false).unwrap()), NOT_FOUND);
    }
    assert_eq!(table.usage().legacy_tombstones, LEGACY_HISTORY);
    assert_eq!(table.usage().legacy_evictions, 1);
    assert_ne!(table.respond(&delayed), NOT_FOUND);
    let mut fresh = Query::new("k", None).unwrap();
    assert_ne!(table.respond(&fresh.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.usage().claims, 3);
    fresh.generation = Some(charge.generation().into());
    assert_eq!(table.respond(&fresh.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&exact.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&replay.encode(true).unwrap()), ACK);
    table.expire(Instant::now() + BOUND);
    table.close();
    assert!(table.take_retired().is_empty());
    assert_eq!(table.usage().claims, 1);
    assert_eq!(table.usage().claimed_bytes, 16);
    assert!(!table.usage().oldest_claim.is_zero());
}

#[test]
fn sub_millisecond_poll_rounding_never_admits_a_late_reply() {
    let start = Instant::now();
    let channel = Channel::default();
    let mut listener = channel
        .listen("127.0.0.1", 0, move |body| {
            let target = start + Duration::from_nanos(u64::from_le_bytes(body.try_into().unwrap()));
            thread::sleep(
                (target + Duration::from_micros(150)).saturating_duration_since(Instant::now()),
            );
            b"late".to_vec()
        })
        .unwrap();
    for _ in 0..16 {
        let deadline = Instant::now() + Duration::from_millis(5);
        let when = (deadline.duration_since(start).as_nanos() as u64).to_le_bytes();
        let error = channel
            .request("127.0.0.1", listener.port, &when, deadline)
            .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
    }
    listener.close().unwrap();
}

#[test]
fn python_wire_and_invalid_queries() {
    for (frame, done) in [(GET, false), (DONE, true)] {
        let (query, op) = Query::decode(frame).unwrap();
        assert_eq!(op, done);
        assert_eq!(query.encode(done).unwrap(), frame);
        for i in 0..frame.len() {
            assert!(Query::decode(&frame[..i]).is_none());
        }
        assert!(Query::decode(&[frame, b"x"].concat()).is_none());
    }
    let table = book();
    let charge = publish(&table);
    let mut response = metadata(&charge);
    response[0] = 0x84;
    response.extend_from_slice(b"\xa8claim_id\xa1c");
    assert_eq!(table.respond(b"bad"), NOT_FOUND);
    assert_eq!(table.respond(GET), response);
    assert_eq!(table.respond(GET), response);
    assert_eq!(table.respond(DONE), ACK); // stale generation
    assert_eq!(table.usage().claims, 1);
}

#[test]
fn claims_expire_replace_and_retire_only_their_own_generation() {
    let table = book();
    let first = publish(&table);
    let mut next = table.reserve("k", 16).unwrap();
    let a = reader(&first);
    let b = reader(&first);
    for q in [&a, &b] {
        assert_ne!(table.respond(&q.encode(false).unwrap()), NOT_FOUND);
    }
    assert!(commit(&table, &mut next).is_err());
    assert!(!table.cleanup("k"));
    table.expire(Instant::now() + BOUND);
    assert_eq!(table.usage().claimed_bytes, 16);
    assert!(table.take_retired().is_empty());
    assert_eq!(table.respond(&a.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&a.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&a.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.usage().claims, 1);
    assert_eq!(table.respond(&b.encode(true).unwrap()), ACK);
    assert_eq!(table.take_retired(), vec![first.generation()]);
    // A dropped key is not free space until the host releases its charge.
    assert!(table.reserve("new", 1).is_err());
    drop(first);
    assert!(commit(&table, &mut next).is_err());
    drop(next);
    let mut next = table.reserve("k", 16).unwrap();
    commit(&table, &mut next).unwrap();
    assert_eq!(table.respond(&a.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&a.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.usage().publications, 1);
    table.expire(Instant::now() + BOUND);
    assert_eq!(table.take_retired(), vec![next.generation()]);
    drop(next);
    assert_eq!(table.usage().held_bytes, 0);
}

#[test]
fn cleanup_fences_staged_work_and_accounting_survives_a_dropped_handle() {
    let table = book();
    let mut abandoned = table.reserve("k", 8).unwrap();
    assert!(table.reserve("k", 8).is_err());
    assert!(!table.cleanup("k"));
    let charge = publish(&table);
    assert!(commit(&table, &mut abandoned).is_err());
    drop(abandoned);
    assert_ne!(table.respond(GET), NOT_FOUND);
    drop(charge);
    assert_eq!(table.usage().held_bytes, 16);
    assert!(table.reserve("other", 17).is_err());
}

#[test]
fn abandon_before_get_is_a_tombstone_and_close_preserves_replay() {
    let table = book();
    let charge = publish(&table);
    let query = reader(&charge);
    let lost = Query::new("k", None).unwrap();
    assert_eq!(table.respond(&lost.encode(true).unwrap()), ACK);
    assert_eq!(table.respond(&lost.encode(false).unwrap()), NOT_FOUND);
    assert_eq!(table.usage().claims, 0);
    let bytes = table.respond(&query.encode(false).unwrap());
    assert_ne!(bytes, NOT_FOUND);
    table.close();
    assert!(table.reserve("new", 1).is_err());
    assert_eq!(table.respond(&query.encode(false).unwrap()), bytes);
    assert_eq!(
        table.respond(&reader(&charge).encode(false).unwrap()),
        NOT_FOUND
    );
    assert_eq!(table.respond(&query.encode(true).unwrap()), ACK);
    assert_eq!(table.take_retired(), vec![charge.generation()]);
}

#[test]
fn concurrent_claim_cleanup_and_expiry_retain_every_live_reader() {
    for _ in 0..100 {
        let table = book();
        let charge = publish(&table);
        let query = reader(&charge);
        let barrier = Barrier::new(3);
        let claimed = thread::scope(|scope| {
            let claim = scope.spawn(|| {
                barrier.wait();
                table.respond(&query.encode(false).unwrap()) != NOT_FOUND
            });
            scope.spawn(|| {
                barrier.wait();
                table.cleanup("k");
            });
            barrier.wait();
            table.expire(Instant::now() + BOUND);
            claim.join().unwrap()
        });
        if claimed {
            assert_eq!(table.usage().claims, 1);
            assert!(table.take_retired().is_empty());
            table.respond(&query.encode(true).unwrap());
        }
        assert_eq!(table.take_retired(), vec![charge.generation()]);
    }
}

#[test]
fn wire_round_trip_with_lost_reply_and_a_new_request_socket() {
    let table = book();
    let charge = publish(&table);
    let channel = Channel::default();
    let (tx, rx) = std::sync::mpsc::channel();
    let mut delay = Some(tx);
    let worker = Arc::clone(&table);
    let stalled = Arc::new(Barrier::new(2));
    let resume = Arc::clone(&stalled);
    let mut listener = channel
        .listen("127.0.0.1", 0, move |data| {
            let answer = worker.respond(data);
            if let Some(entered) = delay.take() {
                entered.send(()).unwrap();
                resume.wait();
            }
            answer
        })
        .unwrap();
    assert!(listener.is_running());
    let port = listener.port;
    assert!(channel.listen("127.0.0.1", port, |_| vec![]).is_err());
    let q = reader(&charge);
    let req = q.encode(false).unwrap();
    thread::scope(|scope| {
        let first = scope.spawn(|| {
            channel.request(
                "127.0.0.1",
                port,
                &req,
                Instant::now() + Duration::from_secs(1),
            )
        });
        rx.recv_timeout(BOUND).unwrap();
        assert!(first.join().unwrap().is_err());
        assert_eq!(table.usage().claims, 1);
        stalled.wait();
    });
    assert_ne!(
        channel
            .request("127.0.0.1", port, &req, Instant::now() + BOUND)
            .unwrap(),
        NOT_FOUND
    );
    assert_eq!(table.usage().claims, 1);
    assert_eq!(
        channel
            .request(
                "127.0.0.1",
                port,
                &q.encode(true).unwrap(),
                Instant::now() + BOUND
            )
            .unwrap(),
        ACK
    );
    assert_eq!(table.take_retired(), vec![charge.generation()]);
    listener.close().unwrap();
    listener.close().unwrap();
    assert!(channel
        .request(
            "127.0.0.1",
            port,
            &req,
            Instant::now() + Duration::from_millis(30)
        )
        .is_err());
}
