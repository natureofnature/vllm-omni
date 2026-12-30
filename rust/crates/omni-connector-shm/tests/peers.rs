// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_connector_shm::transfer::{self, Error};
use omni_connector_shm::ShmBackend;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn scope() -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    format!(
        "test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn pair(atomic: bool) -> (ShmBackend, ShmBackend) {
    let id = scope();
    (
        ShmBackend::new(&id, 0, atomic, true).unwrap(),
        ShmBackend::new(&id, 1, atomic, true).unwrap(),
    )
}

#[test]
fn scoped_single_use_bytes_and_deadlines() {
    for atomic in [true, false] {
        let (tx, rx) = pair(atomic);
        let (other, peer) = pair(atomic);
        let end = Some(Duration::ZERO);
        assert!(matches!(
            tx.publish(1, "k", b"late", end),
            Err(Error::Expired)
        ));
        assert!(matches!(rx.claim("k", None, None), Err(Error::Miss)));
        tx.publish(1, "k", b"first", None).unwrap();
        assert!(matches!(
            tx.publish(1, "k", b"second", None),
            Err(Error::Permanent(_))
        ));
        other.publish(1, "k", b"sibling", None).unwrap();
        assert!(matches!(rx.claim("k", None, end), Err(Error::Expired)));
        assert_eq!(rx.claim("k", Some(5), None).unwrap(), b"first");
        assert!(matches!(rx.claim("k", None, None), Err(Error::Miss)));
        assert_eq!(tx.reap_consumed(1), 1);
        assert_eq!(peer.claim("k", None, None).unwrap(), b"sibling");
    }
}

#[test]
fn revoked_grant_leaves_the_locked_generation_for_its_successor() {
    for atomic in [true, false] {
        let (tx, rx) = pair(atomic);
        tx.publish(1, "key", b"owned", None).unwrap();
        assert!(matches!(
            rx.claim_limited_if("key", None, None, 16, || None::<()>),
            Err(Error::Expired)
        ));
        assert_eq!(rx.claim("key", None, None).unwrap(), b"owned");
        assert!(matches!(rx.claim("key", None, None), Err(Error::Miss)));
    }
}

#[test]
fn failure_after_claim_is_terminal() {
    for atomic in [true, false] {
        let (tx, rx) = pair(atomic);
        tx.publish(1, "k", b"bad", None).unwrap();
        assert!(matches!(
            rx.claim("k", Some(7), None),
            Err(Error::Consumed(_))
        ));
        assert!(matches!(rx.claim("k", None, None), Err(Error::Miss)));
    }
}

#[test]
fn no_visibility_across_modes_or_after_close() {
    let id = scope();
    let tx = ShmBackend::new(&id, 0, true, false).unwrap();
    let other = ShmBackend::new(&id, 1, false, false).unwrap();
    assert!(!tx.peer_visible(1));
    assert!(matches!(
        tx.publish(1, "k", b"x", None),
        Err(Error::Permanent(_))
    ));
    drop(other);
    let rx = ShmBackend::new(&id, 1, true, false).unwrap();
    assert!(tx.peer_visible(1));
    assert_eq!(rx.get_wakeup_generation(), None);
    drop(rx);
    assert!(!tx.peer_visible(1));
}

#[test]
fn wakeups_reach_each_replica_and_scope_lives_until_last_close() {
    let id = scope();
    let sender = ShmBackend::new(&id, 0, true, true).unwrap();
    let receivers = [0, 1].map(|_| ShmBackend::new(&id, 1, true, true).unwrap());
    let path = Path::new("/dev/shm").join(sender.name("k"));
    sender.publish(1, "k", b"x", None).unwrap();
    for receiver in &receivers {
        assert!(receiver.wait_for_change(0, Duration::from_millis(100)));
        assert!(receiver.wait_for_change(0, Duration::ZERO));
        let current = receiver.get_wakeup_generation().unwrap();
        assert!(!receiver.wait_for_change(current, Duration::ZERO));
    }
    drop(sender);
    assert!(!path.exists());
    assert!(path.parent().unwrap().exists());
    drop(receivers);
    assert!(!path.parent().unwrap().exists());
}

#[test]
fn an_old_owner_cannot_clean_up_a_republished_key() {
    for atomic in [true, false] {
        let id = scope();
        let old = ShmBackend::new(&id, 0, atomic, false).unwrap();
        let new = ShmBackend::new(&id, 0, atomic, false).unwrap();
        let rx = ShmBackend::new(&id, 1, atomic, false).unwrap();
        old.publish(1, "r_0", b"old", None).unwrap();
        rx.claim("r_0", None, None).unwrap();
        for key in ["r_0", "r_2", "r_22", "r_2x", "r_"] {
            new.publish(1, key, b"new", None).unwrap();
        }
        assert!(!old.cleanup("r_0").unwrap());
        assert_eq!(rx.claim("r_0", None, None).unwrap(), b"new");
        assert_eq!(new.cleanup_prefix("r_").unwrap(), 2);
        for key in ["r_2x", "r_"] {
            assert_eq!(rx.claim(key, None, None).unwrap(), b"new");
        }
        assert_eq!(new.reap_consumed(1), 1);
        assert_eq!(new.reap_consumed(64), 1);
    }
}

#[test]
fn locked_operations_do_not_block_or_consume_a_busy_key() {
    let (tx, rx) = pair(false);
    tx.publish(1, "k", b"first", None).unwrap();
    let path = format!("/dev/shm/shm_{}_lockfile.lock", tx.name("k"));
    let guard = File::open(&path).unwrap();
    guard.lock().unwrap();
    assert!(matches!(rx.claim("k", None, None), Err(Error::Miss)));
    assert!(matches!(
        tx.publish(1, "k", b"retry", None),
        Err(Error::Retryable(_))
    ));
    drop(guard);
    assert_eq!(rx.claim("k", None, None).unwrap(), b"first");
    assert!(!Path::new(&path).exists());
}

#[test]
fn arbitrary_paths_are_rejected_before_io() {
    for name in [
        "..",
        "omni_shm_v1_0_x_../bad",
        "/dev/shm/key",
        "omni_shm_visible_0_aaaa_locked_chunks/../x",
    ] {
        assert!(matches!(
            transfer::publish(name, b"data", None),
            Err(Error::Permanent(_))
        ));
        assert!(matches!(
            transfer::claim(name, None, None),
            Err(Error::Permanent(_))
        ));
    }
}

#[test]
fn concurrent_claims_have_one_winner() {
    for atomic in [true, false] {
        let (tx, rx) = pair(atomic);
        tx.publish(1, "k", b"only", None).unwrap();
        let barrier = std::sync::Barrier::new(2);
        let consume = || {
            barrier.wait();
            rx.claim("k", None, None)
        };
        let outcomes = std::thread::scope(|s| {
            let other = s.spawn(consume);
            [consume(), other.join().unwrap()]
        });
        assert_eq!(
            outcomes
                .iter()
                .filter(|result| matches!(result, Err(Error::Miss)))
                .count(),
            1
        );
        assert_eq!(outcomes.into_iter().find_map(Result::ok).unwrap(), b"only");
    }
}

#[test]
fn cleanup_continues_past_a_busy_key_and_last_peer_retires_it() {
    for atomic in [false, true] {
        let (tx, _rx) = pair(atomic);
        for key in ["r_0", "r_1"] {
            tx.publish(1, key, b"x", None).unwrap();
        }
        let path = Path::new("/dev/shm").join(tx.name("r_0"));
        let lock = if atomic {
            path.clone()
        } else {
            Path::new("/dev/shm").join(format!("shm_{}_lockfile.lock", tx.name("r_0")))
        };
        let guard = File::open(&lock).unwrap();
        guard.lock().unwrap();
        assert!(tx.cleanup_prefix("r_").is_err());
        assert!(!Path::new("/dev/shm").join(tx.name("r_1")).exists());
        drop(tx);
        assert!(path.exists());
        drop(guard);
        drop(_rx);
        assert!(!path.exists());
        assert!(!lock.exists());
    }
}

#[test]
fn empty_startup_marker_is_transient_and_real_mode_mismatch_is_permanent() {
    let id = scope();
    let tx = ShmBackend::new(&id, 0, true, false).unwrap();
    let name = tx.name("k");
    let dir = name.split_once("_locked_chunks/").unwrap().0;
    let marker = Path::new("/dev/shm")
        .join(dir)
        .join(format!("1_1_{:032x}", 42));
    let file = File::create(&marker).unwrap();
    file.lock().unwrap();
    assert!(matches!(
        tx.publish(1, "k", b"x", None),
        Err(Error::Retryable(_))
    ));
    std::fs::write(&marker, b"locked-v1").unwrap();
    assert!(matches!(
        tx.publish(1, "k", b"x", None),
        Err(Error::Permanent(_))
    ));
    std::fs::remove_file(marker).unwrap();
}
