// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Deterministic send arbitration for one serialized connector owner.
//!
//! Times are absolute durations from the same monotonic clock origin. Sample
//! `now` inside the owner's critical section, including when recording an I/O
//! result. A backend timestamp cannot retroactively win a deadline race.

#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::time::Duration;

/// Unique within the owner. Never reuse the pair while a callback can arrive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperationId {
    pub generation: u64,
    pub sequence: u64,
}

/// Proof of a particular start. Return it with the corresponding I/O result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Attempt {
    id: OperationId,
    number: u32,
}

/// Publication evidence, independent of notification or cleanup success.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Publication {
    Published,
    RetryableUnpublished,
    PermanentUnpublished,
    Unknown,
}

/// The caller must fence the stage and retain potentially live resources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Quarantine {
    DeadlineInFlight,
    UnknownPublication,
}

/// Only `Ready` and `InFlight` are nonterminal. Observing the same terminal
/// decision repeatedly does not authorize duplicate notifications.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SendState {
    Ready,
    InFlight,
    Published,
    Expired,
    Cancelled,
    AttemptsExhausted,
    PermanentFailure,
    Quarantined(Quarantine),
}

/// Sole decision record for one accepted send. Keep it until the consumer
/// acknowledges the outcome. The owner drives deadlines independently of I/O.
#[derive(Debug)]
pub struct SendOperation {
    id: OperationId,
    deadline: Duration,
    max_attempts: NonZeroU32,
    attempts: u32,
    state: SendState,
    withdrawn: bool,
}

impl SendOperation {
    /// Take deadline authority after reserving capacity. The limit includes
    /// the initial attempt. An already expired admission can never start.
    pub fn admit(
        id: OperationId,
        deadline: Duration,
        max_attempts: NonZeroU32,
        now: Duration,
    ) -> Self {
        let mut operation = Self {
            id,
            deadline,
            max_attempts,
            attempts: 0,
            state: SendState::Ready,
            withdrawn: false,
        };
        operation.observe(now);
        operation
    }

    /// Arbitrate a waiter or timer against the last recorded decision.
    /// Equality belongs to expiry, including between unpublished attempts.
    pub fn observe(&mut self, now: Duration) -> SendState {
        if now >= self.deadline {
            self.state = match self.state {
                SendState::Ready => SendState::Expired,
                SendState::InFlight => SendState::Quarantined(Quarantine::DeadlineInFlight),
                settled => settled,
            };
        }
        self.state
    }

    /// Grant I/O exactly once per attempt. Never issue I/O on `None`.
    pub fn start(&mut self, now: Duration) -> Option<Attempt> {
        if self.observe(now) != SendState::Ready {
            return None;
        }
        // Only a result below the limit can return the operation to Ready.
        self.attempts += 1;
        self.state = SendState::InFlight;
        Some(Attempt {
            id: self.id,
            number: self.attempts,
        })
    }

    /// Record evidence immediately. Stale or duplicate reports can advance
    /// the clock but cannot resolve another attempt or change a decision.
    pub fn complete(&mut self, attempt: Attempt, result: Publication, now: Duration) -> SendState {
        if self.observe(now) != SendState::InFlight
            || attempt.id != self.id
            || attempt.number != self.attempts
        {
            return self.state;
        }
        self.state = match result {
            Publication::Published => SendState::Published,
            Publication::RetryableUnpublished if self.withdrawn => SendState::Cancelled,
            Publication::RetryableUnpublished if self.attempts < self.max_attempts.get() => {
                SendState::Ready
            }
            Publication::RetryableUnpublished => SendState::AttemptsExhausted,
            Publication::PermanentUnpublished => SendState::PermanentFailure,
            Publication::Unknown => SendState::Quarantined(Quarantine::UnknownPublication),
        };
        self.state
    }

    /// Stop pending sends and retries. An active attempt still needs a result
    /// or a deadline decision, even after repeated cancellation.
    pub fn cancel(&mut self, now: Duration) -> SendState {
        if self.observe(now) == SendState::Ready {
            self.state = SendState::Cancelled;
        }
        self.withdrawn = true;
        self.state
    }

    /// Suppress delivery to the caller if interest was withdrawn. The owner
    /// still handles publication, cleanup and any quarantine decision.
    pub fn is_withdrawn(&self) -> bool {
        self.withdrawn
    }
}
