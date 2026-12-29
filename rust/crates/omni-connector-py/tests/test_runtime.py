# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Native progress with a Python-controlled stream and deadline."""

import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import _omni_shm
import pytest


def end():
    return time.monotonic() + 3


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def endpoints(request):
    scope = uuid.uuid4().hex
    tx = _omni_shm.Runtime(scope, 0, request.param, 2, 2)
    rx = _omni_shm.Runtime(scope, 1, request.param, 2, 2)
    try:
        yield tx, rx
    finally:
        assert tx.close() == "clean"
        assert rx.close() == "clean"


def next_receive(runtime):
    while True:
        events = runtime.wait_events(1)
        assert events
        if events[0][3] == "recv":
            return events[0]


def test_saturation_credit_rearm_and_sequences(endpoints):
    tx, rx = endpoints
    assert (tx.backend, tx.stage, tx.scope, tx.atomic) == ("rust", 0, rx.scope, rx.atomic)
    for seq in (1, 2):
        assert tx.try_send((4, seq), "q", 1, str(seq), bytes([seq]), end(), 3) == "accepted"
    assert tx.wait_send((4, 1)) == ("published", False, None)
    assert tx.wait_send((4, 2)) == ("published", False, None)
    assert tx.try_send((4, 3), "q", 1, "3", b"final", end(), 1) == "full"
    assert tx.lookup((4, 3)) == "absent"
    assert not tx.wait_send_space(time.monotonic() + 0.005)
    assert tx.ack((4, 1))
    assert not tx.ack((4, 1))
    assert tx.lookup((4, 1)) == "acknowledged"
    assert tx.wait_send_space(end())
    assert tx.try_send((4, 3), "q", 1, "3", b"final", end(), 1) == "accepted"
    assert tx.wait_send((4, 3))[0] == "published"
    for seq, data in enumerate((b"\1", b"\2", b"final"), 1):
        op = (4, seq)
        assert rx.authorize_recv(op, "q", str(seq), None, end()) == "accepted"
        assert rx.lookup(op) == "active"
        assert not rx.ack(op)
        assert next_receive(rx) == (op, "q", str(seq), "recv", "claimed", data, None)
        assert rx.authorize_recv((4, seq + 1), "q", "later", None, end()) == "busy"
        assert rx.ack(op)
        assert rx.wait_events()[0][4] == "space"
    assert tx.ack((4, 2)) and tx.ack((4, 3))
    with pytest.raises(ValueError):
        tx.try_send((5, 3), "x", 1, "invalid", b"x", end(), 1)


def test_receive_timeout_and_terminal_consumption_error_wake_idle_bridge(endpoints):
    tx, rx = endpoints
    with ThreadPoolExecutor(max_workers=1) as pool:
        wake = pool.submit(next_receive, rx)
        assert rx.authorize_recv((1, 1), "q", "missing", None, time.monotonic() + 0.02) == "accepted"
        assert wake.result(2)[4] == "expired"
        assert rx.ack((1, 1))
        wake = pool.submit(next_receive, rx)
        assert rx.authorize_recv((1, 2), "q", "chunk", 20, end()) == "accepted"
        assert tx.try_send((1, 1), "q", 1, "chunk", b"short", end(), 1) == "accepted"
        assert wake.result(2)[4] == "consumed_error"
        assert rx.ack((1, 2))
        assert tx.wait_send((1, 1))[0] == "published"
        assert tx.cleanup("q", 1) == 0


def test_request_local_expiry_and_exact_generation_cleanup(endpoints):
    tx, rx = endpoints
    assert tx.try_send((1, 1), "q", 1, "k", b"expired", 0.0, 2) == "accepted"
    assert tx.wait_send((1, 1))[0] == "expired"
    assert tx.try_send((1, 2), "q", 1, "k", b"fenced", end(), 2) == "fenced"
    assert tx.ack((1, 1))
    assert tx.try_send((2, 2), "q", 1, "k", b"live", end(), 2) == "accepted"
    assert tx.wait_send((2, 2))[0] == "published"
    tx.retire("q", 1)
    assert tx.cleanup("q", 1) == 0
    assert rx.authorize_recv((2, 1), "q", "k", None, end()) == "accepted"
    assert next_receive(rx)[5] == b"live"
    assert tx.try_send((3, 3), "r", 1, "pending", b"retired", end(), 1) == "accepted"
    assert tx.wait_send((3, 3))[0] == "published"
    tx.retire("r", 3)
    assert tx.cleanup("r", 3) == 1


def test_retry_is_ordered_and_does_not_block_another_stream(endpoints):
    tx, rx = endpoints
    # The missing receiver makes the first stream retry. Another stream
    # must be able to publish and complete while it waits.
    assert tx.try_send((1, 1), "q", 7, "missing", b"one", end(), 10000) == "accepted"
    assert tx.try_send((2, 2), "r", 1, "ready", b"two", end(), 1) == "accepted"
    assert tx.wait_send((2, 2))[0] == "published"
    assert tx.ack((2, 2))
    assert tx.try_send((1, 3), "q", 1, "late", b"three", end(), 1) == "accepted"
    assert rx.authorize_recv((1, 1), "q", "late", None, time.monotonic() + 0.02) == "accepted"
    assert next_receive(rx)[4] == "expired"
    tx.cancel("q", 1)
    assert tx.wait_send((1, 1))[:2] == ("cancelled", True)
    assert tx.wait_send((1, 3))[:2] == ("cancelled", True)


def test_cancellation_busy_retry_and_exhaustion(endpoints):
    tx, rx = endpoints
    assert tx.try_send((1, 1), "q", 7, "missing", b"one", end(), 3) == "accepted"
    assert tx.wait_send((1, 1))[0] == "attempts_exhausted"
    assert tx.wait_send_space(end(), "q", 2, "missing")
    assert rx.authorize_recv((1, 1), "q", "missing", None, end()) == "accepted"
    rx.cancel("q", 1)
    assert next_receive(rx)[4] == "cancelled"
    assert rx.ack((1, 1))
    assert rx.authorize_recv((1, 2), "q", "missing", None, end()) == "fenced"


def test_idle_event_wait_releases_gil_and_both_shutdown_orders(endpoints):
    tx, rx = endpoints
    with ThreadPoolExecutor(max_workers=1) as pool:
        blocked = pool.submit(rx.wait_events)
        assert rx.close(1.0) == "clean"
        assert blocked.result(2) == []
        assert tx.close(1.0) == "clean"


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("talker_first", [True, False])
def test_three_stage_credit_order_and_shutdown(atomic, talker_first):
    scope = uuid.uuid4().hex
    tx, talker, rx = stages = [_omni_shm.Runtime(scope, stage, atomic, 1, 1, False) for stage in range(3)]
    try:
        # One endpoint-wide sequence includes the Talker's receive and send.
        assert talker.authorize_recv((1, 1), "q", "from-0", None, None) == "accepted"
        assert tx.try_send((1, 1), "q", 1, "from-0", b"hidden", end(), 1) == "accepted"
        assert tx.wait_send((1, 1))[0] == "published"
        assert next_receive(talker)[5] == b"hidden"
        assert talker.ack((1, 1))
        assert talker.try_send((1, 2), "q", 2, "from-1", b"frames", end(), 1) == "accepted"
        assert talker.wait_send((1, 2))[0] == "published"
        # Code2Wav receives no credit until authorized by Python.
        assert rx.authorize_recv((1, 1), "q", "from-1", None, end()) == "accepted"
        assert next_receive(rx)[5] == b"frames"
        assert rx.ack((1, 1))
        assert talker.ack((1, 2))
        assert tx.ack((1, 1))
        assert talker.authorize_recv((2, 3), "idle", "missing", None, None) == "accepted"
        for endpoint in [talker, tx, rx] if talker_first else [tx, rx, talker]:
            assert endpoint.close(1.0) == "clean"
        assert next_receive(talker)[4] == "cancelled"
        assert talker.ack((2, 3))
    finally:
        for endpoint in stages:
            endpoint.close()


def test_cancel_wakes_waiter_for_unadmitted_final_chunk(endpoints):
    tx, _ = endpoints
    for seq in (1, 2):
        assert tx.try_send((1, seq), "q", 1, str(seq), b"pending", end(), 1) == "accepted"
        assert tx.wait_send((1, seq))[0] == "published"
    assert tx.try_send((1, 3), "q", 1, "last", b"final", end(), 1) == "full"
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(tx.wait_send_space, end(), "q", 1, "last")
        tx.cancel("q", 1)
        assert not waiting.result(1)
    assert tx.lookup((1, 3)) == "absent"
    assert tx.ack((1, 1))
    assert tx.try_send((1, 3), "q", 1, "last", b"final", end(), 1) == "fenced"
    assert tx.cleanup("q", 1) == 2
