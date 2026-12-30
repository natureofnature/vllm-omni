// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
use super::*;

fn requests(name: &str, slots: usize, count: u64) -> Runtime {
    let backend =
        ShmBackend::new(&format!("{name}-{}", std::process::id()), 0, true, false).unwrap();
    let rt = Runtime::start(backend, slots, 1, &[]).unwrap();
    for id in 1..=count {
        let req = Request {
            op: (1, id),
            stream: id.to_string(),
            key: id.to_string(),
            deadline: now() + Duration::from_secs(10),
        };
        assert_eq!(
            rt.try_send(req, 1, Arc::from([1]), NonZeroU32::MIN),
            "accepted"
        );
    }
    rt
}

fn finish(rt: &Runtime, id: Id) {
    let mut state = rt.shared.lock();
    let entry = state.sends.iter_mut().find(|t| t.req.op == id).unwrap();
    entry.outcome = Some("published");
    rt.shared.signal();
}

#[test]
fn foreign_ack_wakes_waiters_with_and_without_owned_work() {
    for own in [true, false] {
        let rt = requests("foreign", 2, 2);
        let end = now() + Duration::from_secs(2);
        let owned = own.then_some((1, 1));
        let (entered, waiting) = std::sync::mpsc::channel();
        let watch = std::iter::once_with(move || {
            // Called while the condition mutex is held. finish cannot
            // acquire it until the waiter releases it to the condvar.
            let _ = entered.send(());
            owned
        })
        .flatten();
        thread::scope(|scope| {
            let waiter = scope.spawn(|| rt.wait_send_progress(watch, Some(end), &[]));
            waiting.recv_timeout(Duration::from_secs(1)).unwrap();
            finish(&rt, (1, 2));
            assert_eq!(rt.wait_send((1, 2)).unwrap().0, "published");
            assert!(rt.ack((1, 2)));
            assert_eq!(waiter.join().unwrap(), SendProgress::Space);
        });
        assert_eq!(
            rt.wait_send_progress(
                owned.into_iter(),
                Some(now() + Duration::from_millis(2)),
                &[("1", 1, "1")]
            ),
            SendProgress::Expired
        );
        finish(&rt, (1, 1));
        assert!(!rt.ack((1, 1)));
        rt.wait_send((1, 1)).unwrap();
        assert!(rt.ack((1, 1)));
        assert_eq!(
            rt.wait_send_progress([(1, 1)].into_iter(), None, &[]),
            SendProgress::Unknown((1, 1))
        );
    }
}

#[test]
fn completion_is_owned_and_peeked_before_ack() {
    let rt = requests("ownership", 3, 3);
    let end = now() + Duration::from_secs(2);
    thread::scope(|scope| {
        let a = scope.spawn(|| rt.wait_send_progress([(1, 1), (1, 2)].into_iter(), Some(end), &[]));
        let b = scope.spawn(|| rt.wait_send_progress([(1, 3)].into_iter(), Some(end), &[]));
        finish(&rt, (1, 3));
        assert_eq!(b.join().unwrap(), SendProgress::Completed((1, 3)));
        finish(&rt, (1, 2));
        assert_eq!(a.join().unwrap(), SendProgress::Completed((1, 2)));
    });
    finish(&rt, (1, 1));
    for seq in 1..=3 {
        let op = (1, seq);
        assert!(!rt.ack(op));
        rt.wait_send(op).unwrap();
        assert!(rt.ack(op));
        assert!(!rt.ack(op));
    }
}

#[test]
fn fencing_an_unadmitted_target_wakes_even_at_capacity() {
    let rt = requests("saturated", 1, 1);
    let end = now() + Duration::from_secs(2);
    let (entered, waiting) = std::sync::mpsc::channel();
    // Iterator evaluation is inside the wait mutex. cancel() cannot
    // acquire it until the waiter releases it to the condition variable.
    let watch = std::iter::once_with(move || {
        let _ = entered.send(());
        None
    })
    .flatten();
    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            rt.wait_send_progress(watch, Some(end), &[("other", 2, "held"), ("c", 3, "c")])
        });
        waiting.recv_timeout(Duration::from_secs(1)).unwrap();
        rt.cancel("c", 3);
        assert_eq!(waiter.join().unwrap(), SendProgress::Space);
    });
    let req = Request {
        op: (3, 2),
        stream: "c".into(),
        key: "c".into(),
        deadline: end,
    };
    assert_eq!(
        rt.try_send(req, 1, Arc::from([2]), NonZeroU32::MIN),
        "fenced"
    );
    assert_eq!(
        rt.wait_send_progress(
            std::iter::empty(),
            Some(now() + Duration::from_millis(2)),
            &[("other", 2, "held")]
        ),
        SendProgress::Expired
    );
    finish(&rt, (1, 1));
    rt.wait_send((1, 1)).unwrap();
    assert!(rt.ack((1, 1)));
}

#[test]
fn producer_input_between_scan_and_wait_is_not_lost() {
    let rt = requests("input", 1, 1);
    let op = (1, 1);
    let before = rt.producer_revision();
    rt.notify_producer_input();
    let wait = |revision| {
        rt.wait_send_activity(
            [op].into_iter(),
            Some(now() + Duration::from_secs(1)),
            &[],
            Some(revision),
        )
    };
    assert_eq!(wait(before), None);
    let observed = rt.producer_revision();
    let (entered, waiting) = std::sync::mpsc::channel();
    let watch = std::iter::once_with(move || {
        let _ = entered.send(());
        op
    });
    thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            rt.wait_send_activity(
                watch,
                Some(now() + Duration::from_secs(1)),
                &[],
                Some(observed),
            )
        });
        waiting.recv_timeout(Duration::from_secs(1)).unwrap();
        rt.notify_producer_input();
        assert_eq!(waiter.join().unwrap(), None);
    });
    finish(&rt, op);
    assert_eq!(wait(observed), Some(SendProgress::Completed(op)));
    rt.wait_send(op).unwrap();
    assert!(rt.ack(op));
}
