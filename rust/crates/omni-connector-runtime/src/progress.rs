// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use super::*;
use crate::transport::{Claim, PendingClaim, SendPermit};
use std::collections::HashMap;
use std::task::Poll;

pub(super) type Worker = (&'static str, fn(&Arc<Shared>, &Links));
pub const WORKERS: [Worker; 3] = [
    ("omni-send", sender),
    ("omni-recv", receiver),
    ("omni-timer", timer),
];

pub(super) fn timer(owner: &Arc<Shared>, _: &Links) {
    let mut s = owner.lock();
    loop {
        if s.settle(now()) {
            owner.signal();
        }
        if s.stopped {
            return;
        }
        let next = s
            .sends
            .iter()
            .filter(|t| t.outcome.is_none())
            .map(|t| t.req.deadline)
            .chain(
                s.receives
                    .iter()
                    .filter(|r| r.outcome.is_none() && r.req.deadline != Duration::MAX)
                    .map(|r| r.req.deadline),
            )
            .min();
        s = owner.wait(s, next);
    }
}

impl State {
    pub(super) fn select_head(&mut self, time: Duration) -> (Option<usize>, Option<Duration>) {
        // Round-robin over eligible FIFO heads. A retry holds its own
        // stream in place without delaying unrelated requests.
        let mut next = None;
        let mut seen = HashSet::new();
        let selected = self
            .sends
            .iter()
            .enumerate()
            .filter(|(_, send)| {
                if send.outcome.is_some() || !seen.insert(send.req.stream.as_str()) {
                    return false;
                }
                if send.retry_at > time {
                    next = Some(send.retry_at.min(next.unwrap_or(send.retry_at)));
                    return false;
                }
                true
            })
            .min_by_key(|(_, send)| send.turn)
            .map(|(i, _)| i);

        if let Some(index) = selected {
            // Each admission and dispatch receives a fresh turn. A
            // ready retry precedes newer arrivals, and the next chunk
            // of the served stream goes behind other waiting streams.
            self.turn += 1;
            let stream = self.sends[index].req.stream.clone();
            for t in &mut self.sends[index..] {
                if t.req.stream == stream {
                    t.turn = self.turn;
                }
            }
        }
        (selected, next)
    }
}

fn sender(owner: &Arc<Shared>, links: &Links) {
    let backend = &links.send;
    let deferred = backend.deferred_start();
    loop {
        let mut s = owner.lock();
        let (req, stage, payload, token) = loop {
            let time = now();
            if s.settle(time) {
                owner.signal();
            }
            if s.stopped {
                return;
            }
            let (selected, next) = s.select_head(time);
            if let Some(index) = selected {
                let t = &mut s.sends[index];
                let attempt = (!deferred).then(|| t.decision.start(time).expect("ready FIFO head"));
                break (t.req.clone(), t.stage, t.bytes.clone(), attempt);
            }
            s = owner.wait(s, next);
        };
        drop(s);

        let permit = deferred.then(|| Arc::new(SendPermit::new(owner, &req)));
        let mut cleanup = false;
        let mut finish = |result, detail, capacity_wait: bool| {
            let mut s = owner.lock();
            let time = now();
            let granted = token.or_else(|| permit.as_ref().and_then(|p| p.resolve()));
            if granted.is_none() && matches!(result, Publication::Published | Publication::Unknown)
            {
                s.stop(true);
                owner.signal();
                return;
            }
            if let Some(t) = s
                .sends
                .iter_mut()
                .find(|t| t.req.op == req.op && t.outcome.is_none())
            {
                cleanup = t.cleanup_after_publish;
                // A retired ticket can still occupy the SDK host's only
                // slot. Waiting for that capacity consumes time, never an
                // attempt. Keep the original deadline and FIFO position.
                let token = match granted {
                    None if capacity_wait => None,
                    None => t.decision.start(time),
                    token => token,
                };
                if let Some(token) = token {
                    t.decision.complete(token, result, time);
                }
                t.retry_at = time + Duration::from_millis(1);
                t.detail = detail;
                s.settle(time);
            }
            // Admission waiters use the condition variable directly.
            // Only receive credit releases need a bridge event.
            owner.signal();
        };
        let mut committed = false;
        let result = backend.publish(&req, stage, &payload, permit.clone(), &mut || {
            if !committed {
                committed = true;
                finish(Publication::Published, None, false);
            }
        });
        if !committed {
            // An adapter returning success without a publication point
            // may have made data visible. Retrying could duplicate it.
            let error = result.err().unwrap_or_else(|| {
                Error::Unknown(io::Error::other(
                    "provider returned without recording publication",
                ))
            });
            let capacity_wait = backend.busy_is_capacity()
                && matches!(
                    &error,
                    Error::Retryable(cause) if cause.kind() == io::ErrorKind::WouldBlock
                );
            let evidence = match error {
                Error::Retryable(_) | Error::Miss => Publication::RetryableUnpublished,
                Error::Unknown(_) | Error::Consumed(_) => Publication::Unknown,
                Error::Expired | Error::Permanent(_) => Publication::PermanentUnpublished,
            };
            finish(evidence, Some(format!("{error:?}")), capacity_wait);
        } else if cleanup {
            let _ = backend.cleanup_generation(&req.stream, req.op.0);
        }
    }
}

struct Pending {
    token: Box<dyn PendingClaim>,
    abandoned: bool,
}

fn receiver(owner: &Arc<Shared>, links: &Links) {
    let backend = &links.recv;
    let _watch = owner.watch(backend);
    // Only this worker owns tokens. Neither polling nor abandoning a
    // token may hold the ordering mutex or repeat a physical claim.
    let mut pending: HashMap<Id, Pending> = HashMap::new();
    loop {
        let generation = backend.wake_generation();
        let mut s = owner.lock();
        if s.stopped && pending.is_empty() {
            return;
        }
        let work: Vec<_> = s
            .receives
            .iter()
            .filter(|r| r.running || (!s.stopped && r.outcome.is_none()))
            .map(|r| r.req.op)
            .collect();
        if work.is_empty() {
            drop(owner.wait(s, None));
            continue;
        }
        drop(s);
        for op in work {
            s = owner.lock();
            let stopped = s.stopped;
            if stopped && pending.is_empty() {
                return;
            }
            let Some(r) = s
                .receives
                .iter_mut()
                .find(|r| r.req.op == op && (r.running || (!stopped && r.outcome.is_none())))
            else {
                drop(s);
                continue;
            };
            let result = if r.running {
                let abandon = r.outcome.is_some() || now() >= r.req.deadline;
                drop(s);
                let job = pending.get_mut(&op).expect("missing in-flight claim");
                if abandon && !job.abandoned {
                    job.abandoned = true;
                    job.token.abandon();
                }
                match job.token.poll() {
                    Poll::Pending => continue,
                    Poll::Ready(result) => {
                        pending.remove(&op);
                        result
                    }
                }
            } else {
                // The scan or a previous miss may have consumed the
                // budget before the timer next acquires this mutex.
                if now() >= r.req.deadline {
                    r.outcome = Some("expired");
                    owner.signal();
                    drop(s);
                    continue;
                }
                r.running = true;
                let (req, size) = (r.req.clone(), r.size);
                drop(s);
                match backend.start_claim(&req, size) {
                    Ok(Claim::Pending(token)) => {
                        pending.insert(
                            op,
                            Pending {
                                token,
                                abandoned: false,
                            },
                        );
                        continue;
                    }
                    Ok(Claim::Ready(bytes)) => Ok(bytes),
                    Err(error) => Err(error),
                }
            };
            s = owner.lock();
            let index = s
                .receives
                .iter()
                .position(|r| r.req.op == op)
                .expect("retained physical credit");
            let late = now() >= s.receives[index].req.deadline;
            if (s.receives[index].outcome.is_some() || late)
                && matches!(&result, Ok(_) | Err(Error::Consumed(_)))
            {
                s.discarded_claims += 1;
                // A timer may have resolved this credit before I/O
                // returned. Preserve evidence until the bridge observes
                // the result, without delivering a second event.
                if let Err(Error::Consumed(err)) = &result {
                    if !s.receives[index].observed {
                        s.receives[index].detail = Some(err.to_string());
                    }
                }
            }
            let r = &mut s.receives[index];
            r.running = false;
            if r.acked {
                s.receives.remove(index);
                s.space = true;
            } else if r.outcome.is_none() {
                if late {
                    r.outcome = Some("expired");
                } else {
                    match result {
                        Ok(bytes) => {
                            r.bytes = Some(bytes);
                            r.outcome = Some("claimed");
                        }
                        Err(Error::Miss | Error::Retryable(_)) => {}
                        Err(Error::Expired) => r.outcome = Some("expired"),
                        Err(error) => {
                            r.outcome = Some(if matches!(error, Error::Consumed(_)) {
                                "consumed_error"
                            } else {
                                "permanent"
                            });
                            r.detail = Some(format!("{error:?}"));
                        }
                    }
                }
            }
            if s.space
                || s.receives
                    .iter()
                    .any(|r| r.outcome.is_some() && !r.observed)
            {
                owner.signal();
            }
            drop(s);
        }
        let poll = Duration::from_millis(2);
        match generation {
            Some(generation) => {
                backend.wait_for_change(generation, poll);
            }
            None => {
                let s = owner.lock();
                if s.stopped && pending.is_empty() {
                    return;
                }
                drop(owner.wait(s, Some(now() + poll)));
            }
        }
    }
}
