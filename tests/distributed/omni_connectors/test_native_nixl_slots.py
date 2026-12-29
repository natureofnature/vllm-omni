# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NIXL receiver isolation and pre-dispatch races with real control sockets."""

import contextlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.distributed.omni_connectors import test_native_nixl as contracts
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
sdk = contracts.sdk
HOST = contracts.HOST
_open = contracts._open
_wait = contracts._wait
_relay = contracts._relay


def _peer(tx):
    return {"source_host": HOST, "source_port": tx.get_connection_info()["zmq_port"]}


@pytest.mark.parametrize("reason", ["second-error", "cancel-after-first"])
def test_partial_multi_group_never_redrives_completed_or_unsubmitted_handles(sdk, monkeypatch, reason):
    with contracts._pair() as (tx, rx):
        _, _, receipt = tx.put("0", "1", "groups", [torch.arange(2), torch.arange(3)])
        receipt.pop("generation")
        g = receipt["descriptor_groups"][0]
        receipt["descriptor_groups"] = [dict(g, regions=[r], tensor_indices=[i]) for i, r in enumerate(g["regions"])]
        reader = sdk.agents[-1]
        dispatched = []
        polls = []
        transfer = reader.transfer
        poll = reader.check_xfer_state

        def record(handle):
            dispatched.append(handle)
            transfer(handle)
            if reason == "cancel-after-first":
                rx.abandon_get("groups")

        def check(handle):
            polls.append(handle)
            return poll(handle)

        monkeypatch.setattr(reader, "transfer", record)
        monkeypatch.setattr(reader, "check_xfer_state", check)
        reader.states[1] = "ERR"
        try:
            with pytest.raises(PermanentTransferError):
                rx.get("0", "1", "groups", receipt)
            if reason == "second-error":
                assert dispatched == [0, 1] and not reader.released
                assert len(reader.registered) == 2
            else:
                assert dispatched == [0] and 1 not in polls
        finally:
            reader.states[1] = "DONE"
        _wait(lambda: not reader.registered)
        assert polls.count(0) == 1 and sorted(reader.released) == [0, 1]
        assert tx.cleanup("groups")


@pytest.mark.parametrize("device", ["invalid", "meta"])
def test_invalid_explicit_device_fails_before_sdk_start(sdk, device):
    with pytest.raises((RuntimeError, ValueError)):
        _open(role="receiver", receive_device=device)
    assert not sdk.agents


@pytest.mark.parametrize("fault", ["poll", "err", "release", "remove", "dlist", "deregister"])
def test_poisoned_wrapper_cannot_block_other_metadata_or_peers(sdk, fault):
    with contextlib.ExitStack() as opened:
        tx = opened.enter_context(contextlib.closing(_open()))
        other = opened.enter_context(contextlib.closing(_open(False)))
        rx = opened.enter_context(
            contextlib.closing(_open(role="receiver", max_read_agents=3, max_payload_bytes=32, max_pinned_bytes=32))
        )
        broken = sdk.agents[-1]
        _, _, first = tx.put("0", "1", "a", torch.arange(1))
        # Preserve an externally held source across an ambiguous SDK release.
        # These tests only deregister that source after the CPU READ is done.
        first.pop("generation")
        broken.fault = fault
        recoverable = fault in {"poll", "err"}
        try:
            with pytest.raises(PermanentTransferError):
                rx.get("0", "1", "a", first)
            _wait(lambda: rx.health()["status"] == "degraded")
            assert rx.health()["unavailable_bytes"] == 8
            assert rx.get("0", "1", "same-metadata", first)[0].tolist() == [0]
            assert sdk.agents[-1] is not broken
            _, _, second = tx.put("0", "1", "b", torch.arange(2))
            assert first["agent_metadata"] != second["agent_metadata"]
            assert rx.get("0", "1", "b", _peer(tx))[0].tolist() == [0, 1]
            other.put("0", "1", "c", torch.arange(3))
            # A legacy peer supplies no size hint. Quarantine leaves exactly
            # 24 bytes for this transfer in a 32-byte pool.
            assert rx.get("0", "1", "c", _peer(other))[0].tolist() == [0, 1, 2]
            assert rx.health()["read_agents"] == 2
            assert len(broken.handles) == 1
            assert broken.released == ([] if recoverable else [0])
            assert rx.health()["held_bytes"] == 8
        finally:
            if recoverable:
                broken.fault = None
                _wait(lambda: rx.health()["held_bytes"] == 0)
            tx.cleanup("a")
    assert rx.drain(timeout=2) is recoverable
    assert tx.drain(timeout=2)


@pytest.mark.parametrize("reason", ["deadline", "abandon", "close"])
def test_stalled_preparation_fences_every_dma_submission(sdk, monkeypatch, reason):
    with contracts._pair() as (tx, rx), ThreadPoolExecutor(max_workers=1) as pool:
        reader = sdk.agents[-1]
        waiting = threading.Event()
        resume = threading.Event()
        register = reader.register_memory

        def blocked(*args, **kwargs):
            register(*args, **kwargs)
            waiting.set()
            assert resume.wait(5)

        monkeypatch.setattr(reader, "register_memory", blocked)
        tx.put("0", "1", "k", torch.arange(3))
        deadline = time.monotonic() + (0.25 if reason == "deadline" else 5)
        future = pool.submit(rx.get_with_deadline, "0", "1", "k", None, deadline=deadline)
        try:
            assert waiting.wait(2)
            if reason == "deadline":
                with pytest.raises(PermanentTransferError):
                    future.result(timeout=2)
            elif reason == "abandon":
                rx.abandon_get("k")
            else:
                rx.close()
        finally:
            resume.set()
        with pytest.raises(PermanentTransferError):
            future.result(timeout=2)
        _wait(lambda: not reader.registered and not sdk.agents[0].registered)
        assert not reader.started.is_set() and reader.released == [0]
        assert tx.health()["claims"] == 0


@pytest.mark.parametrize("src", [True, False])
def test_call_expiry_does_not_cancel_lost_get_or_reuse_budget(sdk, src):
    with contextlib.closing(_open(src)) as tx:
        tx.put("0", "1", "k", torch.arange(3))
        with _relay(tx.get_connection_info()["zmq_port"], lost_get=True) as relay:
            with contextlib.closing(
                _open(role="receiver", max_read_agents=1, sender_host=HOST, sender_zmq_port=relay.port)
            ) as rx:
                assert rx.get_with_deadline("0", "1", "k", None, deadline=time.monotonic() + 0.1) is None
                assert len(relay.claims) == 1
                time.sleep(0.15)
                assert rx.health()["pending_reads"] == 1 and rx.health()["occupied_read_slots"] == 1
                assert rx.health()["status"] == "unhealthy" and rx.health()["unanswered_gets"] == 1
                assert len(relay.claims) == 1 and not relay.acks
                reader = sdk.agents[-1]
                reader.gate.clear()
                tx.put("0", "1", "sibling", torch.arange(2))
                with ThreadPoolExecutor(max_workers=1) as pool:
                    retry = pool.submit(rx.get, "0", "1", "k")
                    try:
                        assert reader.started.wait(2)
                        assert rx.health()["unanswered_gets"] == 0 and rx.health()["status"] == "healthy"
                        assert rx.get_with_deadline("0", "1", "sibling", None, deadline=time.monotonic() + 0.05) is None
                    finally:
                        reader.gate.set()
                    assert retry.result(timeout=2)[0].tolist() == [0, 1, 2]
                assert relay.claims[0] == relay.claims[1] and len(relay.acks) == 1
                assert rx.get("0", "1", "sibling")[0].tolist() == [0, 1]
    assert rx.drain(timeout=2)


@pytest.mark.parametrize("fault", ["add", "release", "remove", "deregister", "dlist"])
def test_quiescent_source_drains_despite_receiver_quarantine(sdk, monkeypatch, fault):
    def fail_add(_):
        raise RuntimeError("uncertain agent setup")

    with contextlib.closing(_open()) as tx, contextlib.closing(_open(role="receiver")) as rx:
        source, reader = sdk.agents
        if fault == "add":
            monkeypatch.setattr(reader, "add_remote_agent", fail_add)
        else:
            reader.fault = fault
        _, size, receipt = tx.put("0", "1", "key", torch.arange(9))
        with pytest.raises(PermanentTransferError):
            rx.get("0", "1", "key", receipt)
        _wait(lambda: tx.health()["claims"] == 0 and not source.registered)
        assert reader.started.is_set() == (fault != "add")
        assert rx.health()["quarantined"] == 1 and rx.health()["unavailable_bytes"] == size
        assert rx.health()["occupied_read_slots"] == 1
        assert tx.put("0", "1", "key", torch.arange(3))[0]
        _wait(lambda: rx.health()["pending_reads"] == 0)
        assert rx.get("0", "1", "key", _peer(tx))[0].tolist() == [0, 1, 2]
        assert len(sdk.agents) == 3
    assert tx.drain(timeout=2)
    assert not rx.drain(timeout=0.05)


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("limit", ["max_payload_bytes", "max_pinned_bytes"])
def test_permanent_payload_limit_is_not_capacity_contention(sdk, direct, limit):
    with contextlib.closing(_open()) as tx, contextlib.closing(_open(role="receiver", **{limit: 8})) as rx:
        _, _, receipt = tx.put("0", "1", "large", torch.arange(9))
        with pytest.raises(PermanentTransferError, match="configured receiver limit"):
            rx.get("0", "1", "large", receipt if direct else _peer(tx))
        assert tx.health()["claims"] == 0 and tx.cleanup("large")
        assert rx.health()["occupied_read_slots"] == 0 and not sdk.agents[-1].handles
        tx.put("0", "1", "small", torch.arange(1))
        assert rx.get("0", "1", "small", _peer(tx))[0].item() == 0
    assert rx.drain(timeout=2) and tx.drain(timeout=2)


def test_exhaustion_precedes_claim_and_producer_stays_available(sdk, monkeypatch):
    recovered = threading.Event()
    with contextlib.closing(_open()) as tx, contextlib.closing(_open(max_read_agents=1)) as rx:

        def poll(agent, handle):
            return "DONE" if recovered.is_set() else "ERR"

        monkeypatch.setattr(contracts._Agent, "check_xfer_state", poll)
        try:
            tx.put("0", "1", "stuck", torch.arange(2))
            with pytest.raises(PermanentTransferError):
                rx.get("0", "1", "stuck", _peer(tx))
            assert rx.health()["status"] == "unhealthy"
            tx.put("0", "1", "fresh", torch.arange(2))
            with pytest.raises(BlockingIOError, match="before claim"):
                rx.get("0", "1", "fresh", _peer(tx))
            assert tx.health()["claims"] == 1
            assert rx.put("1", "2", "outgoing", torch.arange(5))[0]
            assert rx.cleanup("outgoing")
        finally:
            recovered.set()
        _wait(lambda: rx.health()["occupied_read_slots"] == 0)
        assert rx.get("0", "1", "fresh", _peer(tx))[0].tolist() == [0, 1]
        assert rx.health()["status"] == "healthy"
    assert tx.drain(timeout=2) and rx.drain(timeout=2)


def test_slot_queue_cancellation_spends_no_claim(sdk):
    with contextlib.closing(_open()) as tx, contextlib.closing(_open(role="receiver", max_read_agents=1)) as rx:
        reader = sdk.agents[-1]
        reader.gate.clear()
        for key in ("a", "b"):
            tx.put("0", "1", key, torch.arange(2))
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(rx.get, "0", "1", "a", _peer(tx))
            try:
                assert reader.started.wait(2)
                second = pool.submit(rx.get, "0", "1", "b", _peer(tx))
                _wait(lambda: rx.health()["pending_reads"] == 2)
                rx.abandon_get("b")
                assert second.result(timeout=2) is None
                assert rx.get_with_deadline("0", "1", "b", _peer(tx), deadline=time.monotonic() + 0.05) is None
                assert tx.health()["claims"] == 1
            finally:
                reader.gate.set()
            assert first.result(timeout=2)[0].tolist() == [0, 1]
        assert rx.get("0", "1", "b", _peer(tx))[0].tolist() == [0, 1]
    assert tx.drain(timeout=2) and rx.drain(timeout=2)


@pytest.mark.parametrize("mode", ["native", "old-native", "python"])
def test_overlapping_distinct_metadata_images(sdk, monkeypatch, mode):
    done = threading.Event()
    monkeypatch.setattr(contracts._Agent, "check_xfer_state", lambda agent, h: "DONE" if done.is_set() else "PROC")
    with contextlib.ExitStack() as opened:
        tx = opened.enter_context(contextlib.closing(_open(mode != "python")))
        peer = _peer(tx)
        if mode == "old-native":
            relay = opened.enter_context(_relay(peer["source_port"], old_discovery=True))
            peer["source_port"] = relay.port
        rx = opened.enter_context(contextlib.closing(_open(role="receiver", metadata_query_timeout_ms=2000)))
        images = set()
        for i in range(12):
            _, _, receipt = tx.put("0", "1", str(i), torch.arange(i + 1))
            images.add(receipt["agent_metadata"])
        assert len(images) == 12
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(rx.get, "0", "1", str(i), peer) for i in range(12)]
            try:
                _wait(lambda: sum(a.started.is_set() for a in sdk.agents) == 12, timeout=6)
                assert len({a.name for a in sdk.agents[1:]}) == 12
                assert rx.health()["read_agents"] == 12
                assert rx.health()["held_bytes"] == sum(range(1, 13)) * 8
            finally:
                done.set()
            for i, f in enumerate(futures):
                assert f.result(timeout=4)[0].tolist() == list(range(i + 1))
        assert all(a.released == [0] and not a.remotes for a in sdk.agents[1:])
    assert rx.drain(timeout=2)


@pytest.mark.parametrize("reason", ["deadline", "abandon"])
def test_stalled_ack_cannot_handoff_after_expiry(sdk, reason):
    recover = threading.Event()
    with contracts._pair() as (tx, rx):
        _, _, receipt = tx.put("0", "1", "stall", torch.arange(3))
        with _relay(receipt["sender_zmq_port"], blackhole=recover) as relay:
            receipt["sender_zmq_port"] = relay.port
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(
                        rx.get_with_deadline,
                        "0",
                        "1",
                        "stall",
                        receipt,
                        deadline=time.monotonic() + (0.04 if reason == "deadline" else 2),
                    )
                    _wait(lambda: relay.acks)
                    if reason == "abandon":
                        rx.abandon_get("stall")
                    with pytest.raises(PermanentTransferError):
                        future.result(timeout=1)
                    assert sdk.agents[1].released == [0]
            finally:
                recover.set()
            _wait(lambda: rx.health()["pending_reads"] == 0)
            assert len(relay.claims) == 1 and len(relay.acks) >= 2


def test_dead_peers_do_not_block_healthy_reads(sdk):
    with contextlib.ExitStack() as opened:
        src = opened.enter_context(contextlib.closing(_open()))
        rx = opened.enter_context(contextlib.closing(_open(role="receiver")))
        recover = threading.Event()
        try:
            relays = []
            for key in ("missing-ack-1", "missing-ack-2", "missing-ack-3"):
                _, _, receipt = src.put("0", "1", key, torch.tensor(3))
                relay = opened.enter_context(_relay(receipt["sender_zmq_port"], blackhole=recover))
                relays.append(relay)
                receipt["sender_zmq_port"] = relay.port
                assert rx.get("0", "1", key, receipt)[0].item() == 3
            _wait(lambda: all(len(r.acks) >= 2 for r in relays))
            assert rx.health()["pending_reads"] == 3
            for i in range(30):
                key = f"live-{i}"
                _, _, receipt = src.put("0", "1", key, torch.tensor(i))
                actual = rx.get_with_deadline("0", "1", key, receipt, deadline=time.monotonic() + 0.5)
                assert actual[0].item() == i
            assert all(len(r.claims) == 1 for r in relays)
        finally:
            recover.set()
        _wait(lambda: rx.health()["pending_reads"] == 0)
    assert src.drain(timeout=2) and rx.drain(timeout=2)


def test_credit_is_rechecked_before_allocation_and_dma(sdk, monkeypatch):
    with contracts._pair() as (tx, rx):
        _, _, receipt = tx.put("0", "1", "large", torch.arange(9))
        receipt["size"] = 4
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", contracts._deny)
            with pytest.raises(PermanentTransferError, match="reserved bytes"):
                rx.get("0", "1", "large", receipt)
        assert not sdk.agents[-1].handles
        _wait(lambda: tx.health()["held_entries"] == 0)
        assert rx.health()["occupied_read_slots"] == 0


def test_size_and_generation_discovered_together(sdk):
    with contracts._pair() as (tx, rx):
        _, _, old = tx.put("0", "1", "a", torch.arange(2))

        def replace():
            tx.put("0", "1", "a", torch.arange(5))

        with _relay(old["sender_zmq_port"], before_get=replace) as relay:
            peer = {"sender_host": HOST, "sender_zmq_port": relay.port}
            assert rx.get("0", "1", "a", peer) is None
            assert relay.claims[0]["generation"] == old["generation"]
            assert tx.health()["claims"] == 0
        assert rx.get("0", "1", "a")[0].tolist() == list(range(5))


def test_known_small_read_overtakes_unavailable_unknown_credit(sdk):
    with contextlib.ExitStack() as opened:
        tx = opened.enter_context(contextlib.closing(_open()))
        legacy = opened.enter_context(contextlib.closing(_open(False)))
        rx = opened.enter_context(contextlib.closing(_open(role="receiver", max_pinned_bytes=32, max_payload_bytes=32)))
        reader = sdk.agents[-1]
        reader.gate.clear()
        tx.put("0", "1", "a", torch.arange(2))
        legacy.put("0", "1", "b", torch.arange(3))
        tx.put("0", "1", "c", torch.arange(1))
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                active = pool.submit(rx.get, "0", "1", "a", _peer(tx))
                assert reader.started.wait(2)
                waiting = pool.submit(rx.get, "0", "1", "b", _peer(legacy))
                _wait(lambda: rx.health()["pending_reads"] == 2)
                assert rx.get_with_deadline("0", "1", "c", _peer(tx), deadline=time.monotonic() + 1)[0].item() == 0
                assert not waiting.done() and not legacy._pending["b"].claims
            finally:
                reader.gate.set()
            assert active.result(timeout=2)[0].tolist() == [0, 1]
            assert waiting.result(timeout=2)[0].tolist() == [0, 1, 2]
    assert rx.drain(timeout=2)


@pytest.mark.parametrize("host", ["auto", "*", "0.0.0.0", "::", ""])
def test_dynamic_sender_and_vram_control_header(sdk, host):
    with contextlib.closing(_open(memory_type="VRAM")) as tx:
        with contextlib.closing(
            _open(role="receiver", memory_type="VRAM", sender_host=host, sender_zmq_port=50099)
        ) as rx:
            data = {"hello": 42}
            _, _, receipt = tx.put("0", "1", "opaque", data)
            assert receipt["descriptor_groups"][0]["memory_type"] == "DRAM"
            assert rx.get("0", "1", "opaque", receipt)[0] == data
            with pytest.raises(PermanentTransferError, match="producer endpoint"):
                rx.get("0", "1", "missing")
    assert rx.drain(timeout=2) and tx.drain(timeout=2)
    with pytest.raises(ValueError, match="port"):
        _open(role="receiver", sender_host=host, sender_zmq_port=65536)
