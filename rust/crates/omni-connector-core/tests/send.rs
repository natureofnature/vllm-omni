// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_connector_core::{OperationId, Publication, Quarantine, SendOperation, SendState};
use std::num::NonZeroU32;
use std::time::Duration;

const ID: OperationId = OperationId {
    generation: 7,
    sequence: 11,
};
const START: Duration = Duration::from_secs(1);
const EARLY: Duration = Duration::from_millis(4900);
const DEADLINE: Duration = Duration::from_secs(5);
const LATE: Duration = Duration::from_millis(5100);

fn admit(id: OperationId) -> SendOperation {
    SendOperation::admit(id, DEADLINE, NonZeroU32::new(2).unwrap(), START)
}

#[test]
fn expiry_fences_start_at_admission_or_while_queued() {
    for admitted_at in [START, DEADLINE, LATE] {
        let mut send = SendOperation::admit(ID, DEADLINE, NonZeroU32::MIN, admitted_at);
        let now = DEADLINE.max(admitted_at);
        assert_eq!(send.start(now), None);
        assert_eq!(send.observe(now), SendState::Expired);
        assert_eq!(send.cancel(LATE), SendState::Expired);
    }
}

#[test]
fn commit_survives_late_notification_and_duplicate_callbacks() {
    let mut send = admit(ID);
    let attempt = send.start(START).unwrap();
    assert_eq!(
        send.complete(attempt, Publication::Published, EARLY),
        SendState::Published
    );
    assert_eq!(send.observe(LATE), SendState::Published);
    assert_eq!(
        send.complete(attempt, Publication::Unknown, LATE),
        SendState::Published
    );
    assert_eq!(send.cancel(LATE), SendState::Published);
    assert_eq!(send.start(LATE), None);
}

#[test]
fn unresolved_deadline_wins_in_both_waiter_and_result_orders() {
    let expected = SendState::Quarantined(Quarantine::DeadlineInFlight);
    for waiter_first in [true, false] {
        for now in [DEADLINE, LATE] {
            for result in [Publication::Published, Publication::RetryableUnpublished] {
                let mut send = admit(ID);
                let attempt = send.start(EARLY).unwrap();
                if waiter_first {
                    assert_eq!(send.observe(DEADLINE), expected);
                }
                assert_eq!(send.complete(attempt, result, now), expected);
                assert_eq!(send.observe(LATE), expected);
                assert_eq!(send.start(LATE), None);
            }
        }
    }
}

#[test]
fn retry_uses_original_deadline_without_quarantining_the_stage() {
    let mut send = admit(ID);
    let attempt = send.start(START).unwrap();
    assert_eq!(
        send.complete(attempt, Publication::RetryableUnpublished, EARLY),
        SendState::Ready
    );
    assert_eq!(send.start(DEADLINE), None);
    assert_eq!(send.observe(LATE), SendState::Expired);
}

#[test]
fn only_the_current_attempt_can_publish() {
    let mut send = admit(ID);
    let first = send.start(START).unwrap();
    assert_eq!(send.start(START), None);
    assert_eq!(
        send.complete(first, Publication::RetryableUnpublished, START),
        SendState::Ready
    );
    assert_eq!(
        send.complete(first, Publication::Published, START),
        SendState::Ready
    );
    let second = send.start(START).unwrap();
    assert_ne!(first, second);
    assert_eq!(
        send.complete(first, Publication::Published, EARLY),
        SendState::InFlight
    );
    assert_eq!(
        send.complete(second, Publication::Published, EARLY),
        SendState::Published
    );
    assert_eq!(send.start(EARLY), None);
}

#[test]
fn reject_other_operations_and_generations_even_on_the_same_attempt_number() {
    let mut send = admit(ID);
    let attempt = send.start(START).unwrap();
    for id in [
        OperationId {
            sequence: ID.sequence + 1,
            ..ID
        },
        OperationId {
            generation: ID.generation + 1,
            ..ID
        },
    ] {
        let stale = admit(id).start(START).unwrap();
        assert_eq!(
            send.complete(stale, Publication::Unknown, START),
            SendState::InFlight
        );
    }
    assert_eq!(
        send.complete(attempt, Publication::Published, EARLY),
        SendState::Published
    );
}

#[test]
fn final_attempt_distinguishes_exhaustion_and_withdrawal() {
    let retry = Publication::RetryableUnpublished;
    for expected in [SendState::AttemptsExhausted, SendState::Cancelled] {
        let mut send = admit(ID);
        let first = send.start(START).unwrap();
        assert_eq!(send.complete(first, retry, START), SendState::Ready);
        let last = send.start(EARLY).unwrap();
        if expected == SendState::Cancelled {
            assert_eq!(send.cancel(EARLY), SendState::InFlight);
        }
        assert_eq!(send.complete(last, retry, EARLY), expected);
        assert_eq!(send.start(EARLY), None);
        assert_eq!(send.observe(LATE), expected);
    }
}

#[test]
fn stale_callback_at_deadline_expires_the_live_attempt() {
    let mut send = admit(ID);
    let first = send.start(START).unwrap();
    send.complete(first, Publication::RetryableUnpublished, START);
    let second = send.start(EARLY).unwrap();
    let expired = SendState::Quarantined(Quarantine::DeadlineInFlight);
    assert_eq!(
        send.complete(first, Publication::Published, DEADLINE),
        expired
    );
    assert_eq!(send.complete(second, Publication::Published, LATE), expired);
}

#[test]
fn permanent_failure_and_unknown_publication_prevent_retry() {
    for (result, expected) in [
        (
            Publication::PermanentUnpublished,
            SendState::PermanentFailure,
        ),
        (
            Publication::Unknown,
            SendState::Quarantined(Quarantine::UnknownPublication),
        ),
    ] {
        let mut send = admit(ID);
        let attempt = send.start(START).unwrap();
        assert_eq!(send.complete(attempt, result, START), expected);
        assert_eq!(send.start(EARLY), None);
        assert_eq!(
            send.complete(attempt, Publication::Published, EARLY),
            expected
        );
    }
}

#[test]
fn queued_and_between_attempt_cancellation_is_local() {
    let mut queued = admit(ID);
    assert_eq!(queued.cancel(START), SendState::Cancelled);
    assert!(queued.is_withdrawn());
    assert_eq!(queued.start(EARLY), None);

    let mut retry = admit(ID);
    let attempt = retry.start(START).unwrap();
    assert_eq!(
        retry.complete(attempt, Publication::RetryableUnpublished, START),
        SendState::Ready
    );
    assert_eq!(retry.cancel(EARLY), SendState::Cancelled);
    assert_eq!(retry.start(EARLY), None);
    assert_eq!(retry.observe(DEADLINE), SendState::Cancelled);
}

#[test]
fn withdrawn_attempt_still_records_publication_evidence_without_retry() {
    for (result, expected) in [
        (Publication::Published, SendState::Published),
        (Publication::RetryableUnpublished, SendState::Cancelled),
        (
            Publication::PermanentUnpublished,
            SendState::PermanentFailure,
        ),
        (
            Publication::Unknown,
            SendState::Quarantined(Quarantine::UnknownPublication),
        ),
    ] {
        let mut send = admit(ID);
        let attempt = send.start(START).unwrap();
        assert!(!send.is_withdrawn());
        assert_eq!(send.cancel(START), SendState::InFlight);
        assert_eq!(send.cancel(EARLY), SendState::InFlight);
        assert!(send.is_withdrawn());
        assert_eq!(send.start(EARLY), None);
        assert_eq!(send.complete(attempt, result, EARLY), expected);
        assert!(send.is_withdrawn());
        assert_eq!(send.start(EARLY), None);
        assert_eq!(send.observe(LATE), expected);
    }
}

#[test]
fn cancellation_after_commit_withdraws_interest_and_preserves_commit() {
    let mut send = admit(ID);
    let attempt = send.start(START).unwrap();
    assert_eq!(
        send.complete(attempt, Publication::Published, EARLY),
        SendState::Published
    );
    assert!(!send.is_withdrawn());
    assert_eq!(send.cancel(EARLY), SendState::Published);
    assert!(send.is_withdrawn());
    assert_eq!(send.observe(LATE), SendState::Published);
}

#[test]
fn expiry_wins_at_equality_even_after_withdrawal() {
    let mut queued = admit(ID);
    assert_eq!(queued.cancel(DEADLINE), SendState::Expired);
    assert!(queued.is_withdrawn());

    let expected = SendState::Quarantined(Quarantine::DeadlineInFlight);
    for cancel_at in [EARLY, DEADLINE] {
        for result_first in [true, false] {
            let mut send = admit(ID);
            let attempt = send.start(START).unwrap();
            let state = send.cancel(cancel_at);
            assert_eq!(
                state,
                if cancel_at == DEADLINE {
                    expected
                } else {
                    SendState::InFlight
                }
            );
            if !result_first {
                assert_eq!(send.observe(DEADLINE), expected);
            }
            assert_eq!(
                send.complete(attempt, Publication::Published, DEADLINE),
                expected
            );
            assert_eq!(send.observe(LATE), expected);
            assert!(send.is_withdrawn());
        }
    }
}
