// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Run the real SHM backend under the ordered worker, with deterministic
//! barriers at the exact transition between a local key probe and I/O.
use super::*;
use crate::Runtime;
use std::fs::{self, File};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
use std::sync::{
    mpsc::{channel, Receiver, Sender},
    Mutex,
};

struct Probe {
    shm: ShmBackend,
    attempts: AtomicUsize,
    gate: Option<(bool, Sender<()>, Mutex<Receiver<()>>)>,
}

impl Transport for Probe {
    fn deferred_start(&self) -> bool {
        self.shm.deferred_start()
    }
    fn busy_is_capacity(&self) -> bool {
        self.shm.busy_is_capacity()
    }

    fn publish(
        &self,
        req: &Request,
        stage: u32,
        payload: &SendBytes,
        permit: Option<Arc<SendPermit>>,
        committed: &mut dyn FnMut(),
    ) -> Result<(), Error> {
        self.attempts.fetch_add(1, Ordering::Relaxed);
        if let Some((before, entered, resume)) = &self.gate {
            let permit = permit.unwrap();
            return self.shm.publish_with_permit(
                omni_connector_shm::Publication {
                    stage: Some(stage),
                    key: &req.key,
                    bytes: payload.as_ref(),
                    end: Some(req.deadline),
                    owner: Some((&req.stream, req.op.0)),
                },
                Some(&|| {
                    if !before {
                        permit.begin()?;
                    }
                    entered.send(()).unwrap();
                    resume
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(3))
                        .unwrap();
                    if *before {
                        permit.begin()?;
                    }
                    Ok(())
                }),
                committed,
            );
        }
        Transport::publish(&self.shm, req, stage, payload, permit, committed)
    }

    fn start_claim(&self, req: &Request, size: Option<usize>) -> Result<Claim, Error> {
        self.shm.start_claim(req, size)
    }

    fn cleanup_generation(&self, stream: &str, generation: u64) -> io::Result<usize> {
        self.shm.cleanup_generation(stream, generation)
    }
}

fn submit(rt: &Runtime, number: u64, key: &str, deadline: Duration, attempts: u32) -> Id {
    let op = (number, number);
    let req = Request {
        op,
        stream: key.to_owned(),
        key: key.to_owned(),
        deadline,
    };
    assert_eq!(
        rt.try_send(req, 1, Arc::from([1]), NonZeroU32::new(attempts).unwrap()),
        "accepted"
    );
    op
}

#[test]
fn busy_or_failed_probe_costs_one_attempt_and_does_not_quarantine() {
    let scope = format!("locked-budget-{}", std::process::id());
    let provider = Arc::new(Probe {
        shm: ShmBackend::new(&scope, 0, false, false).unwrap(),
        attempts: AtomicUsize::new(0),
        gate: None,
    });
    let peer = ShmBackend::new(&scope, 1, false, false).unwrap();
    let rt = Runtime::with_links(Links::shared(provider.clone()), 1, 1).unwrap();
    let name = peer.name("bound");
    let lock = PathBuf::from(format!("/dev/shm/shm_{name}_lockfile.lock"));
    let file = File::create_new(&lock).unwrap();
    file.try_lock().unwrap();
    for (n, limit) in [(1, 1), (2, 4), (3, 10_000)] {
        provider.attempts.store(0, Ordering::Relaxed);
        let budget = if n == 3 {
            Duration::from_millis(40)
        } else {
            Duration::from_secs(3)
        };
        let op = submit(&rt, n, "bound", now() + budget, limit);
        let (status, _, _) = rt.wait_send(op).unwrap();
        assert!(rt.ack(op));
        rt.retire("bound", n);
        if n == 3 {
            assert_eq!(status, "expired");
        } else {
            assert_eq!(status, "attempts_exhausted");
            assert_eq!(provider.attempts.load(Ordering::Relaxed), limit as usize);
        }
        assert!(!PathBuf::from("/dev/shm").join(&name).exists());
    }
    drop(file);
    fs::remove_file(&lock).unwrap();
    // A failing open is definite non-publication, including before the
    // permit can run. No receiver lock or payload is produced.
    fs::create_dir(&lock).unwrap();
    let op = submit(&rt, 4, "bound", now() + Duration::from_secs(3), 1);
    let status = rt.wait_send(op).unwrap().0;
    fs::remove_dir(&lock).unwrap();
    assert_eq!(status, "permanent");
    assert!(rt.ack(op));
    let op = submit(&rt, 5, "ok", now() + Duration::from_secs(3), 1);
    assert_eq!(rt.wait_send(op).unwrap().0, "published");
    assert!(rt.ack(op));
    assert_eq!(peer.claim("ok", None, None).unwrap(), [1]);
    assert_eq!(rt.close(Duration::from_secs(2)), "clean");
}

#[test]
fn cancel_expiry_and_close_straddle_the_locked_grant() {
    for before in [true, false] {
        for action in ["cancel", "expiry", "close"] {
            let name = format!("locked-{action}-{before}-{}", std::process::id());
            let peer = ShmBackend::new(&name, 1, false, false).unwrap();
            let (arrived, paused) = channel();
            let (resume, allow) = channel();
            let provider = Arc::new(Probe {
                shm: ShmBackend::new(&name, 0, false, false).unwrap(),
                gate: Some((before, arrived, Mutex::new(allow))),
                attempts: AtomicUsize::new(0),
            });
            let rt = Runtime::with_links(Links::shared(provider.clone()), 1, 1).unwrap();
            let end = now()
                + if action == "expiry" {
                    Duration::from_millis(250)
                } else {
                    Duration::from_secs(4)
                };
            let op = submit(&rt, 1, "r", end, 1);
            paused.recv_timeout(Duration::from_secs(2)).unwrap();
            let key = peer.name("r");
            let path = PathBuf::from("/dev/shm").join(&key);
            assert!(!path.exists());
            match action {
                "expiry" => {
                    let _ = rt.wait_send(op).unwrap();
                }
                "cancel" => rt.cancel("r", 1),
                _ => rt.stop(),
            }
            resume.send(()).unwrap();
            let (status, withdrawn, _) = rt.wait_send(op).unwrap();
            assert!(rt.ack(op));
            let quarantined = action == "expiry" && !before;
            assert_eq!(
                rt.close(Duration::from_secs(2)),
                if quarantined { "quarantined" } else { "clean" }
            );
            if before || quarantined {
                assert!(!path.exists());
                assert!(!PathBuf::from(format!("/dev/shm/shm_{key}_lockfile.lock")).exists());
                assert_eq!(
                    status,
                    if quarantined {
                        "quarantined"
                    } else if action == "expiry" {
                        "expired"
                    } else {
                        "cancelled"
                    }
                );
            } else {
                assert_eq!(status, "published");
                assert_eq!(withdrawn, action == "cancel");
                assert_eq!(peer.claim("r", None, None).unwrap(), [1]);
            }
        }
    }
}
