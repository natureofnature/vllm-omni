// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use crate::control::transfer::{Arena, GUARD, PAGE};
use std::sync::Arc;
use std::time::Duration;

fn auth() -> Credential {
    Credential::sample(&[b"test", b"read-v1", b"0", b"1"])
}
fn open() -> (Arc<Sources>, Arc<Arena>) {
    let arena = Arena::new(PAGE * 2, 1).unwrap();
    let registration = Registration {
        capacity: PAGE * 2,
        descriptor: Descriptor::Yuanrong {
            rpc_port: 1234,
            base: 0x10000,
        },
    };
    (
        Sources::new(auth(), identifier().unwrap(), registration, arena.clone()).unwrap(),
        arena,
    )
}
fn make(source: &Arc<Sources>, key: &str) -> Offer {
    source
        .reserve(key, 31, None)
        .unwrap()
        .publish(
            true,
            [42; 32],
            Some(Instant::now() + Duration::from_secs(10)),
            || true,
        )
        .unwrap()
}
fn request(source: &Sources, claim: &Claim, kind: u8) -> Vec<u8> {
    let request = auth().request(&claim.request(kind).unwrap()).unwrap();
    auth()
        .answer(&request, &source.respond(&request))
        .unwrap()
        .to_vec()
}

#[test]
fn lease_survives_cleanup_expiry_disconnect_and_shutdown() {
    let (table, pool) = open();
    let claim = Claim::new(make(&table, "frame"), &identifier().unwrap()).unwrap();
    let first = request(&table, &claim, packet::CLAIM);
    assert_eq!(Region::decode(&first, 31).unwrap().offset, PAGE);
    assert_eq!(request(&table, &claim, packet::CLAIM), first);
    assert_eq!(table.stats().granted, 1);
    assert_eq!(table.cleanup("frame", false), 0);
    assert_eq!(table.reap(Instant::now() + Duration::from_secs(40)), 0);
    assert_eq!(
        table.reserve("other", 31, None).err().unwrap().kind(),
        io::ErrorKind::WouldBlock
    );
    let mut wrong = claim.clone();
    wrong.id = identifier().unwrap();
    for kind in [packet::CLAIM, packet::RELEASE] {
        assert_eq!(request(&table, &wrong, kind), [packet::REJECTED]);
    }
    table.close();
    assert_eq!(request(&table, &claim, packet::CLAIM), [packet::CLOSED]);
    assert_eq!(table.stats().claimed, 1);
    assert_eq!(pool.usage().buffers, 1);
    // The first release response was lost. Replaying the same release
    // must succeed without dropping a second generation or count.
    for _ in 0..2 {
        assert_eq!(request(&table, &claim, packet::RELEASE), [packet::ACK]);
    }
    assert_eq!(table.stats().released, 1);
    assert_eq!(pool.usage().buffers, 0);
}

#[test]
fn release_beating_claim_fences_that_generation_only() {
    let (source, pool) = open();
    let key = "same";
    let receiver = identifier().unwrap();
    let stale = Claim::new(make(&source, key), &receiver).unwrap();
    assert_eq!(request(&source, &stale, packet::RELEASE), [packet::ACK]);
    let live = Claim::new(make(&source, key), &receiver).unwrap();
    assert_eq!(request(&source, &stale, packet::CLAIM), [packet::REJECTED]);
    assert_eq!(request(&source, &stale, packet::RELEASE), [packet::ACK]);
    assert_eq!(pool.usage().payload, 31);
    assert!(Region::decode(&request(&source, &live, packet::CLAIM), 31).is_ok());
    let mut foreign = live.clone();
    foreign.receiver = identifier().unwrap();
    assert_eq!(
        request(&source, &foreign, packet::RELEASE),
        [packet::REJECTED]
    );
    let (restart, _) = open();
    make(&restart, key);
    assert_eq!(request(&restart, &live, packet::CLAIM), [packet::REJECTED]);
    assert_eq!(
        request(&restart, &live, packet::RELEASE),
        [packet::REJECTED]
    );
    assert_eq!(restart.stats().ready, 1);
    assert_eq!(request(&source, &live, packet::RELEASE), [packet::ACK]);
}

#[test]
fn malformed_or_unbounded_regions_never_reach_sdk() {
    for descriptor in [
        Descriptor::Yuanrong {
            rpc_port: 9999,
            base: 0x10000,
        },
        Descriptor::Mori {
            engine: vec![1; 64],
            memory: vec![42; 128],
        },
    ] {
        let r = Registration {
            capacity: 2 * PAGE,
            descriptor,
        };
        let wire = r.region(PAGE).unwrap();
        for i in 0..wire.len() {
            assert!(Region::decode(&wire[..i], 1).is_err());
        }
        for n in [0, usize::MAX, PAGE - GUARD + 1] {
            assert!(Region::decode(&wire, n).is_err())
        }
        for offset in [0, PAGE + 1, usize::MAX] {
            assert!(Region::decode(&r.region(offset).unwrap(), 1).is_err());
        }
        assert!(Region::decode(&wire, PAGE - GUARD).is_ok());
    }
}

#[test]
fn only_an_authorized_generation_can_be_released_or_retired() {
    let (source, pool) = open();
    let reserve = || source.reserve("worker", 3, Some(("stream", 2))).unwrap();
    assert!(reserve().publish(false, [0; 32], None, || false).is_err());
    assert_eq!(pool.usage().buffers, 0);
    reserve().publish(false, [0; 32], None, || true).unwrap();
    assert_eq!(source.retire_stream("stream", 1), 0);
    assert_eq!(source.retire_stream("stream", 2), 1);
}
