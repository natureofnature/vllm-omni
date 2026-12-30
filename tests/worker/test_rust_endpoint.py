# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native bidirectional endpoint with real SHM and a single event consumer."""

import fcntl
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def native():
    return pytest.importorskip("_omni_shm")


def _until(predicate):
    end = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > end:
            raise AssertionError("endpoint did not make progress")
        time.sleep(0.002)


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def stages(native, request):
    scope = uuid.uuid4().hex
    owned = []
    errors = []

    def start(stage, mode="ar", streaming=True, *, slots=4, failure=False, **kwargs):
        extra = {
            "wakeup_scope": scope,
            "atomic_chunk_shm": request.param,
            "rust_send_slots": 1,
            "rust_recv_slots": slots,
        }
        endpoint = native.Endpoint(stage, mode, streaming, extra, 1, **kwargs)
        assert endpoint.report() == (stage, "rust_full", scope, request.param)

        def run():
            try:
                endpoint.run()
            except Exception as exc:
                errors.append(exc)

        pump = threading.Thread(target=run, name=f"endpoint-{stage}")
        pump.start()
        owned.append((endpoint, pump, failure))
        return endpoint

    yield start, scope, request.param, errors
    outcomes = [(endpoint.close(), endpoint, pump, failure) for endpoint, pump, failure in reversed(owned)]
    for status, endpoint, pump, failure in outcomes:
        pump.join(5)
        assert status == ("quarantined" if failure else "clean")
        assert not pump.is_alive()
        assert endpoint.counters()["active"] == endpoint.counters()["retiring"] == 0
    assert not errors


@pytest.mark.parametrize(
    "key,value",
    [
        ("wakeup_scope", " "),
        ("rust_send_slots", 0),
        ("rust_recv_slots", 1),
        ("rust_send_slots", True),
        ("max_send_retries", -1),
        ("delivery_timeout_s", 0),
        ("delivery_timeout_s", True),
        ("delivery_timeout_s", float("nan")),
        ("delivery_timeout_s", threading.TIMEOUT_MAX * 2),
    ],
)
def test_validate_before_opening_scope(native, key, value):
    config = {"wakeup_scope": uuid.uuid4().hex, key: value}
    with pytest.raises(ValueError, match=key):
        native.Endpoint(1, "ar", True, config, 2)


def test_talker_shares_sequence_and_ack_frees_single_slot(stages, native, monkeypatch):
    from tests.worker.test_connector_replay import _turn
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    def forbidden(*args, **kwargs):
        raise AssertionError("Python transport or payload path was invoked")

    chunks = list(_turn())
    for name in ("serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, forbidden)
    for name in ("_consume_stage_payload", "_accumulate_payload", "_extract_scheduling_metadata_update"):
        monkeypatch.setattr(OmniRunnerDataPlane, name, forbidden)

    start, *_ = stages
    tx, talker, decoder = start(0), start(1), start(2, "generation", pending_generation=True)
    wakes = []
    talker.set_sink(lambda: wakes.append(talker.drain()))
    incoming = talker.register("t", "turn", 7)
    assert incoming == talker.activate("t", "turn")
    assert talker.stream("t") == ("turn", 7)
    decoder.register("d", "turn")
    epoch = tx.activate("source", "turn")
    source = [("source", epoch, key, native.encode_payload(chunk), None) for key, chunk in chunks]
    frames = []
    for n in range(3):
        data = {"codes": {"audio": [n, n + 1]}, "meta": {"finished": n == 2}}
        frames.append(("t", incoming, f"turn_1_{n}", native.encode_payload(data), None))
    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(tx.deliver, source)
        right = pool.submit(talker.deliver, frames)
        assert left.result(timeout=5) == [("delivered", None)] * len(chunks)
        assert right.result(timeout=5) == [("delivered", None)] * len(frames)
    _until(lambda: any("t" in signal[1] for signal in wakes))
    assert all(not signal[4] for signal in wakes)
    payload = talker.pop("t")
    assert "prefill" in payload["embed"] and "decode" in payload["embed"]
    assert talker.counters()["sequence"] == len(chunks) + len(frames)
    assert talker.counters()["submitted"] == len(frames)
    assert talker.counters()["authorized"] == talker.counters()["decoded"] == len(chunks)
    assert talker.counters()["stalls"] == len(frames) - 1
    assert tx.counters()["stalls"] == len(chunks) - 1
    for n in range(3):
        _until(lambda: decoder.peek("d") is not None)
        assert decoder.pop("d")["codes"]["audio"] == [n, n + 1]
        ready, finished, metadata, full, failures = decoder.drain()
        assert ready == {"d"} and not full and not failures
        assert bool(finished) == (n == 2)
        assert metadata["d"].prompt_token_ids == (n, n + 1)
        assert decoder.counters()["sequence"] == n + 1
        decoder.hold("d", False)
    assert decoder.counters()["received"] == 3
    assert tx.retire("source", epoch)
    assert talker.retire("t", incoming)
    assert decoder.cancel_receiver("d")


def test_expiration_fences_followers_only_and_release_waits_for_retirement(stages, native):
    start, scope, atomic, _ = stages
    tx = start(0)
    peer = native.ShmBackend(scope, 1, atomic)
    try:
        first, second = tx.activate("a", "s"), tx.activate("b", "fresh")
        assert tx.release("fresh") == 0
        results = tx.deliver(
            [
                ("a", first, "s_0_0", b"expired", 0.0),
                ("a", first, "s_0_1", b"late", None),
                ("b", second, "fresh_0_0", b"live", None),
            ]
        )
        assert results[0][0] == "failed" and "expired" in results[0][1]
        assert results[1:] == [("skipped", None), ("delivered", None)]
        assert peer.claim("s_0_1")[0] == "miss"
        assert tx.retire("b", second)
        assert peer.claim("fresh_0_0")[0] == "miss"
        successor = tx.activate("a", "new")
        assert successor != first
        assert not tx.cancel("a", first)
        assert tx.retire("a", first)
        result = tx.deliver([("a", first, "s_0_1", b"late", None), ("a", successor, "new_0_0", b"ok", None)])
        assert result == [("skipped", None), ("delivered", None)]
        assert peer.claim("new_0_0")[:2] == ("claimed", b"ok")
        assert tx.cancel("a", successor)
        with pytest.raises(RuntimeError, match="cancelled"):
            tx.activate("a", "new")
        assert tx.deliver([("a", successor, "new_0_1", b"late", None)]) == [("skipped", None)]
        assert tx.retire("a", successor)
    finally:
        peer.close()


def test_repeated_cancellation_and_receiver_only_terminal_claim(stages, native):
    start, *_ = stages
    tx, rx = start(0), start(1, resumable=True)
    for index in range(20):
        wire = f"s{index}"
        assert tx.cancel("r", tx.activate("r", wire))
        assert tx.retire("r", tx.epoch("r"))
        tx.check()
    epoch = rx.register("pending", "final", 7)
    assert rx.prewarmed("pending") is None
    marker = native.encode_payload({"meta": {"finished": torch.tensor(True), "skip_generation": True}})
    send = tx.activate("src", "final")
    assert tx.deliver([("src", send, "final_0_0", marker, None)]) == [("delivered", None)]
    _until(lambda: rx.counters()["received"] == 1)
    assert rx.prewarmed("pending") == (epoch, "final", 7, True)
    assert rx.prewarmed("pending") is None and not rx.cancel_receiver("pending")
    assert rx.retire("pending", epoch)
    assert rx.epoch("pending") is None and rx.stream("pending") is None


def test_full_metadata_commit_and_catchup_wake(stages, native):
    start, *_ = stages
    rx = start(1, "generation", streaming=False, input_wait_timeout_s=0.05)
    rx.register("timeout", "t", 13)
    _until(lambda: rx.counters()["recv_errors"] == 1)
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    assert len(wakes) == 1 and "expired" in wakes[0][4]["timeout"][1]
    rx.register("bad", "b", 11, b"\xc1")
    assert len(wakes) == 2 and wakes[1][4]["bad"][0] == 11
    marker = {"meta": {"finished": True, "skip_generation": True}}
    epoch = rx.register("eof", "end", 4, native.encode_payload(marker))
    rx.register("ok", "ok", inline=native.encode_payload({"codes": {"audio": [3, 4]}}))
    assert rx.prewarmed("eof") is None
    assert rx.peek("ok") is None and not any(rx.drain())
    assert set(rx.full_inputs()) == {"eof", "ok"}
    signals = rx.drain()
    assert signals[2]["eof"].skip_generation and signals[2]["ok"].prompt_token_ids == (3, 4)
    assert rx.prewarmed("eof") == (epoch, "end", 4, True)
    assert rx.prewarmed("ok") is None
    assert rx.full_inputs() is None
    assert rx.pop("ok") == {"codes": {"audio": [3, 4]}}
    with pytest.raises(RuntimeError, match="already started"):
        rx.run()


@pytest.mark.parametrize("action", ["replace", "cancel", "close"])
@pytest.mark.parametrize("decode_error", [False, True])
def test_unlocked_decode_is_fenced_before_publish(stages, native, monkeypatch, action, decode_error):
    start, *_ = stages
    tx, rx = start(0), start(1, slots=1)
    entered, resume = threading.Event(), threading.Event()
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    started = rx.register("r", "old")
    assert started == rx.activate("r", "old")
    original = torch.empty

    def block(*args, **kwargs):
        if threading.current_thread().name == "endpoint-1":
            entered.set()
            assert resume.wait(5)
            if decode_error:
                raise ValueError("injected malformed tensor")
        return original(*args, **kwargs)

    data = native.encode_payload({"embed": {"decode": torch.ones(2, 4)}})
    monkeypatch.setattr(torch, "empty", block)
    try:
        epoch = tx.activate("r", "old")
        assert tx.deliver([("r", epoch, "old_0_0", data, None)]) == [("delivered", None)]
        assert entered.wait(5)
        if action == "replace":
            assert rx.register("r", "new") != started
            assert rx.counters()["retiring"] == 1
            assert rx.retire("r", started)
        elif action == "cancel":
            assert rx.cancel("r", started)
            rx.register("r", "old")
        else:
            assert rx.close() == "clean"
    finally:
        resume.set()
    _until(lambda: rx.counters()["stale"] == 1)
    assert not wakes and rx.peek("r") is None
    assert rx.counters()["received"] == 0 and rx.counters()["recv_errors"] == 0
    if action == "replace":
        new_epoch = tx.activate("r", "new")
        data = native.encode_payload({"feature": [8], "meta": {"finished": True}})
        assert tx.deliver([("r", new_epoch, "new_0_0", data, None)]) == [("delivered", None)]
        _until(lambda: len(wakes) == 1)
        assert wakes[0][1] == {"r"} and rx.pop("r")["feature"] == [8]


def test_quarantine_fails_waiting_requests_once(stages):
    start, *_ = stages
    rx = start(1, failure=True)
    rx.register("a", "a")
    rx.register("b", "b")
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    rx.quarantine("original")
    rx.quarantine("duplicate")
    assert len(wakes) == 1 and set(wakes[0][4]) == {"a", "b"}
    with pytest.raises(RuntimeError, match="original"):
        rx.check()


def test_sink_error_stops_pump_and_releases_waiters(stages):
    start, _, _, errors = stages
    rx = start(1, streaming=False, failure=True, input_wait_timeout_s=0.05)

    def fail():
        assert "a" in rx.drain()[4]
        raise RuntimeError("broken sink")

    rx.set_sink(fail)
    rx.register("a", "a")
    _until(lambda: bool(errors))
    assert "broken sink" in str(errors.pop())
    with pytest.raises(RuntimeError, match="broken sink"):
        rx.check()


def test_claimed_invalid_full_input_wakes_without_valid_sibling(stages, native):
    start, *_ = stages
    tx = start(0)
    rx = start(1, "generation", streaming=False)
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    rx.register("bad", "broken", 31)
    epoch = tx.activate("bad", "broken")
    invalid = native.encode_payload({"engine_inputs": {"meta": {"next_stage_prompt_ids": ["bad"]}}})
    assert tx.deliver([("bad", epoch, "broken_0_0", invalid, None)]) == [("delivered", None)]
    _until(lambda: rx.counters()["received"] == 1)
    assert not wakes
    assert rx.full_inputs() is None
    assert len(wakes) == 1 and wakes[0][4]["bad"][0] == 31
    assert rx.peek("bad") is None and rx.prewarmed("bad") is None
    assert rx.full_inputs() is None and len(wakes) == 1


def test_oversubscribed_indefinite_credits_fail_immediately(stages):
    start, *_ = stages
    rx = start(1, slots=1)
    rx.register("r", "one")
    with pytest.raises(RuntimeError, match="rust_recv_slots"):
        rx.register("another", "two")
    assert set(rx.drain()[4]) == {"another"}
    assert rx.cancel_receiver("r")


def test_numpy_empty_audio_and_longdouble_roundtrip(stages, native):
    start, *_ = stages
    tx = start(0)
    rx = start(1, "generation", slots=1)
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    rx.register("r", "s")
    epoch = tx.activate("r", "s")
    empty = native.encode_payload({"codes": {"audio": np.array([], dtype=np.int64)}})
    valid = native.encode_payload(
        {
            "codes": {"audio": [1]},
            "meta": {"finished": True, "next_stage_prompt_ids": np.array([7], dtype=np.longdouble)},
        }
    )
    assert tx.deliver([("r", epoch, "s_0_0", empty, None), ("r", epoch, "s_0_1", valid, None)]) == [
        ("delivered", None),
        ("delivered", None),
    ]
    _until(lambda: len(wakes) == 2)
    assert not wakes[0][0] and not wakes[0][4]
    assert wakes[1][0] == wakes[1][1] == {"r"}
    assert wakes[1][2]["r"].prompt_token_ids == (7,)
    assert rx.pop("r")["codes"]["audio"] == [1]
    assert rx.counters()["authorized"] == 2


@pytest.mark.parametrize("drain_first", [False, True])
def test_generation_rearm_exhaustion_preserves_committed_handoff(stages, native, drain_first):
    start, *_ = stages
    tx, rx = start(0), start(1, "generation", slots=1)
    epoch = tx.activate("a", "a")
    rx.register("a", "a")
    data = {"codes": {"audio": [7]}}
    tx.deliver([("a", epoch, "a_0_0", native.encode_payload(data), None)])
    _until(lambda: rx.peek("a") is not None)
    if drain_first:
        assert rx.drain()[0] == {"a"}
    else:
        assert rx.pop("a") == data
    rx.register("b", "b")
    if drain_first:
        assert rx.pop("a") == data
        outcome = rx.drain()
    else:
        outcome = rx.drain()
        assert outcome[0] == {"a"} and outcome[2]["a"].prompt_token_ids == (7,)
    assert set(outcome[4]) == {"a"} and "rust_recv_slots" in outcome[4]["a"][1]
    assert not any(rx.drain())
    rx.check()


def test_multiple_waiters_on_one_revoked_credit_fail_request_locally(stages, native, monkeypatch):
    start, *_ = stages
    tx, rx = start(0), start(1, slots=1)
    entered, resume = threading.Event(), threading.Event()
    original = torch.empty

    def block(*args, **kwargs):
        if threading.current_thread().name == "endpoint-1":
            entered.set()
            assert resume.wait(5)
        return original(*args, **kwargs)

    data = native.encode_payload({"feature": torch.ones(1)})
    monkeypatch.setattr(torch, "empty", block)
    rx.register("a", "a")
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    try:
        epoch = tx.activate("a", "a")
        tx.deliver([("a", epoch, "a_0_0", data, None)])
        assert entered.wait(5)
        assert rx.cancel_receiver("a")
        rx.register("b", "b")
        rx.register("c", "c")
    finally:
        resume.set()
    _until(lambda: bool(wakes))
    assert len(wakes[0][4]) == 1 and set(wakes[0][4]) <= {"b", "c"}
    rx.check()
    winner = ({"b", "c"} - set(wakes[0][4])).pop()
    new_epoch = tx.activate(winner, winner)
    tx.deliver([(winner, new_epoch, f"{winner}_0_0", native.encode_payload({"feature": [42]}), None)])
    _until(lambda: len(wakes) == 2)
    assert wakes[1][0] == {winner} and rx.pop(winner)["feature"] == [42]


def test_quarantine_between_inline_decode_and_registration_wakes_failure(stages, native, monkeypatch):
    start, *_ = stages
    rx = start(1, streaming=False, failure=True)
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    entered, resume = threading.Event(), threading.Event()
    original = torch.empty

    def block(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    data = native.encode_payload({"feature": torch.ones(1)})
    monkeypatch.setattr(torch, "empty", block)
    with ThreadPoolExecutor(max_workers=1) as pool:
        registering = pool.submit(rx.register, "a", "a", 8, data)
        try:
            assert entered.wait(5)
            rx.quarantine("injected")
        finally:
            resume.set()
        registering.result(timeout=5)
    assert len(wakes) == 2
    assert wakes[-1][4]["a"][0] == 8 and "injected" in wakes[-1][4]["a"][1]
    assert rx.full_inputs() is None and rx.pop("a") is None


def test_deferred_releases_retry_failed_key_and_still_process_siblings(stages, native):
    start, scope, atomic, _ = stages
    tx, peer = start(0), native.ShmBackend(scope, 1, atomic)
    try:
        epochs = {s: tx.activate(s, s) for s in "abc"}
        for s, epoch in epochs.items():
            assert tx.release(s) == 0
            assert tx.deliver([(s, epoch, f"{s}_0_0", b"data", None)]) == [("delivered", None)]
        name = peer.name("a_0_0")
        path = Path("/dev/shm", name if atomic else f"shm_{name}_lockfile.lock")
        with path.open("rb+") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            assert tx.retire("a", epochs["a"])
            assert tx.retire("b", epochs["b"])
            assert tx.counters()["cleanup_errors"] == 2
            assert tx.counters()["deferred_releases"] == 1
            assert peer.claim("b_0_0")[0] == "miss"
        assert tx.retire("c", epochs["c"])
        assert tx.counters()["deferred_releases"] == 0
        assert peer.claim("a_0_0")[0] == "miss"
    finally:
        peer.close()


def test_close_releases_still_active_publication(stages, native):
    start, scope, atomic, _ = stages
    tx, peer = start(0), native.ShmBackend(scope, 1, atomic)
    try:
        epoch = tx.activate("r", "pending")
        assert tx.release("pending") == 0
        assert tx.deliver([("r", epoch, "pending_0_0", b"data", None)]) == [("delivered", None)]
        assert tx.close() == "clean"
        assert peer.claim("pending_0_0")[0] == "miss"
    finally:
        peer.close()


def test_handoff_only_strips_rows_from_top_level_sections(stages, native):
    start, *_ = stages
    tx, rx = start(0), start(1)
    epoch = tx.activate("r", "s")
    rx.register("r", "s")
    nested = {"ids": {"output": [1]}, "embed": {"decode": [2]}, "hidden_states": {"output": [3]}}
    first = {"extra": nested, "ids": {"output": [4]}}
    tx.deliver([("r", epoch, "s_0_0", native.encode_payload(first), None)])
    _until(lambda: rx.peek("r") is not None)
    assert rx.pop("r") == first
    tx.deliver([("r", epoch, "s_0_1", native.encode_payload({"feature": [5]}), None)])
    _until(lambda: rx.peek("r") is not None)
    actual = rx.pop("r")
    assert actual["extra"] == nested and "output" not in actual["ids"]


def test_close_deadline_also_covers_receiver_lock(stages, native, monkeypatch):
    start, *_ = stages
    rx = start(1, "generation", streaming=False, failure=True)
    wakes = []
    rx.set_sink(lambda: wakes.append(rx.drain()))
    rx.register("r", "s", inline=native.encode_payload({"codes": {"audio": torch.tensor([7])}}))
    entered, resume = threading.Event(), threading.Event()
    original = torch.Tensor.tolist

    def block(tensor):
        entered.set()
        assert resume.wait(5)
        return original(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", block)
    with ThreadPoolExecutor(max_workers=2) as pool:
        handoff = pool.submit(rx.full_inputs)
        try:
            assert entered.wait(5)
            closing = pool.submit(rx.close, 0.025)
            assert closing.result(timeout=0.3) == "quarantined"
            assert rx.counters()["closed"] and rx.counters()["quarantined"]
        finally:
            resume.set()
        assert handoff.result(timeout=5) is None
    assert rx.pop("r") is None and not wakes and not any(rx.drain())


def test_busy_cleanup_cannot_undo_registration_or_suppress_inline_failure(stages, native):
    start, scope, atomic, _ = stages
    ep, peer = start(1, streaming=False), native.ShmBackend(scope, 2, atomic)
    wakes = []
    ep.set_sink(lambda: wakes.append(ep.drain()))
    try:
        epoch = ep.activate("a", "a")
        ep.release("a")
        assert ep.deliver([("a", epoch, "a_1_0", b"data", None)]) == [("delivered", None)]
        name = peer.name("a_1_0")
        path = Path("/dev/shm", name if atomic else f"shm_{name}_lockfile.lock")
        with path.open("rb+") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            assert ep.retire("a", epoch)
            assert ep.register("valid", "v") == ep.epoch("valid")
            assert ep.register("invalid", "i", 19, b"\xc1") == ep.epoch("invalid")
            assert len(wakes) == 1 and wakes[0][4]["invalid"][0] == 19
            assert ep.counters()["deferred_releases"] == 1
            assert ep.counters()["cleanup_errors"] >= 3
            assert ep.cancel_receiver("valid")
            with pytest.raises(OSError):
                ep.release("a")
        assert ep.release("a") == 1
        assert ep.counters()["deferred_releases"] == 0
    finally:
        peer.close()


@pytest.mark.parametrize("drain_first", [False, True])
def test_runtime_stop_during_rearm_preserves_committed_data(stages, native, monkeypatch, drain_first):
    start, _, _, errors = stages
    tx, rx = start(0), start(1, "generation", slots=3, failure=True)
    for key in ("f", "g"):
        rx.register(key, key)
        data = {"codes": {"audio": [7]}, "meta": {"finished": key == "f"}}
        tx.deliver([(key, tx.activate(key, key), f"{key}_0_0", native.encode_payload(data), None)])
    _until(lambda: rx.counters()["received"] == 2)
    if drain_first:
        assert rx.drain()[1] == {"f"}
    else:
        assert rx.pop("g")["codes"]["audio"] == [7]

    entered, resume = threading.Event(), threading.Event()
    original = torch.empty

    def block(*args, **kwargs):
        if threading.current_thread().name == "endpoint-1":
            entered.set()
            assert resume.wait(5)
        return original(*args, **kwargs)

    held = native.encode_payload({"codes": {"audio": torch.tensor([8])}})
    monkeypatch.setattr(torch, "empty", block)
    try:
        rx.register("h", "h")
        tx.deliver([("h", tx.activate("h", "h"), "h_0_0", held, None)])
        assert entered.wait(5)
        # Exceed the runtime's fence limit while the pump is outside the lock.
        for index in range(5):
            key = f"blocked-{index}"
            rx.cancel(key, rx.activate(key, key))
        if drain_first:
            assert rx.pop("g")["codes"]["audio"] == [7]
        else:
            ready, finished, metadata, _, _ = rx.drain()
            assert ready == {"f", "g"} and finished == {"f"} and metadata["f"].input_terminal
        assert rx.counters()["quarantined"] == 1
    finally:
        resume.set()
    _until(lambda: bool(errors))
    assert "quarantined" in str(errors.pop())


def test_sender_stop_fences_receiver_only_promotion_and_direct_delivery(stages, native):
    start, scope, atomic, _ = stages
    ep, peer = start(1, streaming=False), native.ShmBackend(scope, 2, atomic)
    try:
        data = native.encode_payload({"meta": {"finished": True, "skip_generation": True}})
        epoch = ep.register("end", "end", 7, data)
        assert ep.full_inputs() is not None
        ep.stop_senders()
        with pytest.raises(RuntimeError, match="stopped"):
            ep.activate("new", "new")
        assert ep.prewarmed("end") is None
        ep.stop_senders()
        assert ep.deliver([("end", epoch, "end_1_0", data, None)]) == [("skipped", None)]
        assert peer.claim("end_1_0")[0] == "miss"
    finally:
        peer.close()


def test_full_inputs_survive_failure_sink_exception(stages, native):
    start, *_ = stages
    rx = start(1, "generation", streaming=False, failure=True)

    def fail():
        raise RuntimeError("sink rejected failure")

    rx.set_sink(fail)
    rx.register("valid", "v", inline=native.encode_payload({"codes": {"audio": [7]}}))
    rx.register("invalid", "i", inline=native.encode_payload({"meta": {"next_stage_prompt_ids": ["bad"]}}))
    assert rx.full_inputs() == {"valid": {"codes": {"audio": [7]}}}
    with pytest.raises(RuntimeError, match="sink rejected failure"):
        rx.check()


def test_tensor_finalizers_can_reenter_endpoint_after_unlock(native):
    # A regression would self-deadlock in __del__. Keep this in a bounded
    # subprocess so a failed assertion cannot strand the test runner's GIL.
    script = """
import gc
import threading
import uuid
import weakref
import torch
from _omni_shm import Endpoint, encode_payload

for atomic in (False, True):
    for action in ("stop", "close", "replace", "retire"):
        ep = Endpoint(1, "ar", False, {"wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": atomic}, 1)
        try:
            seen = []
            def finalizer():
                ep.counters()
                ep.peek("r")
                seen.append(True)
            epoch = ep.register("r", "s", 0, encode_payload({"feature": torch.ones(1)}))
            assert ep.activate("r", "s") == epoch
            ep.full_inputs()
            weakref.finalize(ep.peek("r")["feature"], finalizer)
            if action == "stop":
                ep.stop_senders()
            elif action == "close":
                assert ep.close() == "clean"
            elif action == "replace":
                ep.register("r", "next")
            else:
                ep.retire("r", epoch)
            assert ep.peek("r") is None
            gc.collect()
            assert seen == [True], (atomic, action, seen)
        finally:
            ep.close()

for atomic in (False, True):
    for action in ("empty", "invalid", "cancel", "inline", "partial"):
        cfg = {"wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": atomic}
        tx = Endpoint(0, "ar", True, cfg, 1)
        rx = Endpoint(1, "generation", True, cfg, 1)
        seen = threading.Event()
        def finalizer():
            rx.counters()
            rx.peek("r")
            seen.set()
        class Watch(torch.overrides.TorchFunctionMode):
            count = 0
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.empty:
                    self.count += 1
                    if action == "partial" and self.count == 2:
                        raise RuntimeError("invalid second tensor")
                    out = func(*args, **(kwargs or {}))
                    weakref.finalize(out, finalizer)
                    if action == "cancel":
                        assert rx.cancel_receiver("r")
                    return out
                return func(*args, **(kwargs or {}))
        def run():
            with Watch():
                rx.run()
        pump = threading.Thread(target=run)
        pump.start()
        try:
            data = {"codes": {"audio": torch.empty(0, dtype=torch.int64)}}
            if action == "partial":
                data["extra"] = torch.tensor([2])
            if action == "invalid":
                data["meta"] = {"finished": True, "next_stage_prompt_ids": ["bad"]}
            frame = encode_payload(data)
            if action == "inline":
                with Watch():
                    rx.register("r", "s", 0, frame)
            else:
                rx.register("r", "s")
                epoch = tx.activate("r", "s")
                assert tx.deliver([("r", epoch, "s_0_0", frame, None)]) == [("delivered", None)]
            assert seen.wait(3), (atomic, action)
        finally:
            rx.close()
            tx.close()
            pump.join(5)
            assert not pump.is_alive()
"""
    subprocess.run([sys.executable, "-c", script], timeout=60, check=True)


@pytest.mark.parametrize("held_index", [0, 1])
def test_oversized_cohort_refills_after_any_owned_completion_in_order(native, held_index):
    scope = uuid.uuid4().hex
    opts = dict(wakeup_scope=scope, rust_send_slots=2, max_send_retries=10000, delivery_timeout_s=0.5)
    tx = native.Endpoint(0, "ar", True, opts, 1)
    peer = native.ShmBackend(scope, 1, False)
    blocker = "ab"[held_index]
    lock = Path("/dev/shm", f"shm_{peer.name(f'{blocker}_0_0')}_lockfile.lock")
    try:
        items = [(k, tx.activate(k, k), f"{k}_0_0", k.encode(), None) for k in "abcd"]
        with lock.open("xb+") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            results = tx.deliver(items)
        assert len(results) == len(items)
        for (req, epoch, key, data, _), (decision, detail) in zip(items, results, strict=True):
            if req == blocker:
                assert decision == "failed" and "expired" in detail
                assert peer.claim(key)[0] == "miss"
            else:
                assert decision == "delivered" and detail is None
                assert peer.claim(key)[:2] == ("claimed", data)
            assert tx.retire(req, epoch)
        assert tx.counters()["send_errors"] == 1
        assert tx.counters()["sent"] == 3
    finally:
        lock.unlink(missing_ok=True)
        peer.close()
        assert tx.close() == "clean"


@pytest.mark.parametrize("action", ["release", "deadline", "close", "quarantine"])
def test_saturated_cohort_waits_for_progress_preserving_fifo_and_result_slots(native, action):
    from contextlib import ExitStack

    scope = uuid.uuid4().hex
    opts = dict(wakeup_scope=scope, rust_send_slots=2, max_send_retries=100000, delivery_timeout_s=5.0)
    tx = native.Endpoint(0, "ar", True, opts, 1)
    peer = native.ShmBackend(scope, 1, False)
    try:
        # Force a key collision when b is released. A remains blocked.
        assert peer.publish(0, "b_0_0", b"original")[0] == "published"
        with ThreadPoolExecutor(1) as pool, ExitStack() as gates:
            locks = []
            for k in "ab":
                lock = Path("/dev/shm", f"shm_{peer.name(f'{k}_0_0')}_lockfile.lock")
                gates.callback(lock.unlink, missing_ok=True)
                held = gates.enter_context(lock.open("ab+"))
                fcntl.flock(held, fcntl.LOCK_EX)
                locks.append(held)
            items: list[tuple[str, int, str, bytes, float | None]] = [
                (k, tx.activate(k, k), f"{k}_0_0", k.encode(), None) for k in "ab"
            ]
            a = items[0][1]
            if action == "deadline":
                items.append(("a", a, "a_0_1", b"later", 0.0))
            else:
                items.append(("c", tx.activate("c", "c"), "c_0_0", b"c", None))
                items.append(("a", a, "a_0_1", b"later", None))
            pending = pool.submit(tx.deliver, items)
            _until(lambda: tx.counters()["stalls"] > 0)
            assert tx.counters()["submitted"] == 2 and not pending.done()
            if action == "close":
                assert tx.close() == "clean"
                assert pending.result(5) == [("skipped", None)] * len(items)
            elif action == "quarantine":
                tx.quarantine("external failure")
                with pytest.raises(RuntimeError, match="quarantined"):
                    pending.result(5)
            else:
                locks[1].close()
                if action == "release":
                    _until(lambda: peer.claim("c_0_0")[:2] == ("claimed", b"c"))
                    _until(lambda: tx.counters()["submitted"] == 4)
                    assert not pending.done() and peer.claim("a_0_1")[0] == "miss"
                    locks[0].close()
                results = pending.result(5)
                assert results[1][0] == "failed" and "AlreadyExists" in results[1][1]
                assert peer.claim("b_0_0")[:2] == ("claimed", b"original")
                if action == "release":
                    assert results[0] == ("delivered", None)
                    assert results[2:] == [("delivered", None)] * 2
                    assert peer.claim("a_0_0")[:2] == ("claimed", b"a")
                    assert peer.claim("a_0_1")[:2] == ("claimed", b"later")
                else:
                    assert results[0][0] == "skipped"
                    assert results[2][0] == "failed" and "admission expired" in results[2][1]
    finally:
        assert tx.close() == ("quarantined" if action == "quarantine" else "clean")
        peer.close()
