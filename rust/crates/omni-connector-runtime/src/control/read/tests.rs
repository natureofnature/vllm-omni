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

#[test]
fn ordered_binding_and_claim_retirement_are_incarnation_scoped() {
    let pool = Arena::new(PAGE * 2, 1).unwrap();
    let source = Sources::with_binding(
        auth(),
        identifier().unwrap(),
        Registration {
            capacity: PAGE * 2,
            descriptor: Descriptor::Yuanrong {
                rpc_port: 1001,
                base: 0x10000,
            },
        },
        pool.clone(),
        true,
    )
    .unwrap();
    let receiver = identifier().unwrap();
    let offer = source
        .reserve("frame", 31, Some(("s", 4)))
        .unwrap()
        .publish(false, [19; 32], None, || true)
        .unwrap();
    let claim = Claim::new(offer, &receiver).unwrap();
    assert_eq!(request(&source, &claim, packet::CLAIM), [packet::REJECTED]);
    let credential = auth();
    let challenge = credential
        .challenge(source.incarnation(), &receiver)
        .unwrap();
    let old = credential
        .challenge(&identifier().unwrap(), &receiver)
        .unwrap();
    assert!(source.respond(&old).is_empty());
    let other_scope = Credential::sample(&[b"other", b"read-v1", b"0", b"1"]);
    let wrong_scope = other_scope
        .challenge(source.incarnation(), &receiver)
        .unwrap();
    assert!(source.respond(&wrong_scope).is_empty());
    assert!(!source.authorized());
    let reply = source.respond(&challenge);
    assert!(other_scope.verify_peer(&challenge, &reply).is_err());
    credential.verify_peer(&challenge, &reply).unwrap();
    assert!(credential.answer(&challenge, &reply).is_err());
    let replay = credential
        .challenge(source.incarnation(), &receiver)
        .unwrap();
    assert!(credential.verify_peer(&replay, &reply).is_err());
    credential
        .verify_peer(&replay, &source.respond(&replay))
        .unwrap();

    let other = identifier().unwrap();
    let restart = credential.challenge(source.incarnation(), &other).unwrap();
    assert!(source.respond(&restart).is_empty());
    let grant = request(&source, &claim, packet::CLAIM);
    assert!(Region::decode(&grant, 31).is_ok());
    assert_eq!(source.retire_stream("s", 4), 0);
    assert_eq!(pool.usage().buffers, 1);
    assert_eq!(
        source
            .reserve("frame", 31, Some(("s", 5)))
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    let foreign = Claim::new(claim.offer.clone(), &other).unwrap();
    assert_eq!(
        request(&source, &foreign, packet::RELEASE),
        [packet::REJECTED]
    );
    assert_eq!(request(&source, &claim, packet::RELEASE), [packet::ACK]);
    let next = source
        .reserve("frame", 31, Some(("s", 5)))
        .unwrap()
        .publish(false, [24; 32], None, || true)
        .unwrap();
    assert_eq!(request(&source, &claim, packet::RELEASE), [packet::ACK]);
    assert_eq!(source.stats().ready, 1);
    assert_eq!(source.retire_stream("s", 5), 1);
    assert_eq!(
        request(
            &source,
            &Claim::new(next, &receiver).unwrap(),
            packet::CLAIM
        ),
        [packet::REJECTED]
    );
    assert_eq!(pool.usage().buffers, 0);
}
