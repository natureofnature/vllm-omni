# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered device READ tests using CPU SDK doubles and real control sockets."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.distributed.omni_connectors import _read_double as hw
from tests.distributed.omni_connectors import test_native_mooncake_transfer as mc
from tests.distributed.omni_connectors import test_ordered_mooncake as paired
from tests.distributed.omni_connectors import test_ordered_stores as stores

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
native = stores.native
setup = stores.setup
devices = hw.devices
mori_device = hw.mori_device
OTHER = "VLLM_OMNI_READ_KEY_OUT"


def _edge(devices, source=0, **options):
    extra = devices.options(True, role="auto", receiver_host=hw.HOST, control_timeout_ms=500, transfer_timeout_ms=4000)
    for key in ("wakeup_scope", "from_stage", "to_stage"):
        del extra[key]
    extra.update(options)
    return stores._edge(source, devices.name, **extra)


def _edges(devices, monkeypatch):
    monkeypatch.setenv(OTHER, bytes(reversed(range(32))).hex())
    first, second = mc._ports(2)
    return (
        _edge(devices, zmq_port=first, max_pending_transfers=1),
        _edge(devices, 1, zmq_port=second - 1, max_pending_transfers=1, control_key_env=OTHER),
    )


def _report(endpoint, side="outbound"):
    return endpoint.providers()[side]["transfer"]


def _start_pair(setup, devices, *, tx_failure=False, rx_failure=False, **settings):
    start, _, _ = setup
    edge = _edge(devices, **settings)
    tx, _ = start(0, tx=edge, failure=tx_failure)
    rx, _ = start(1, rx=edge, failure=rx_failure)
    assert paired._authorize(tx, rx) == [[], ["request_forwarding"]]
    return tx, rx


@pytest.mark.parametrize("reverse", [False, True])
def test_adjacent_reads_start_independently_with_two_distinct_pools(setup, native, devices, monkeypatch, reverse):
    start, _, _ = setup
    first, second = _edges(devices, monkeypatch)
    roles = [dict(tx=first), dict(rx=first, tx=second), dict(rx=second)]
    endpoints = {i: start(i, **roles[i])[0] for i in ([2, 1, 0] if reverse else [0, 1, 2])}
    tx, middle, rx = (endpoints[i] for i in range(3))
    assert len(devices.engines) == 4
    assert len({agent.owner for agent in devices.engines}) == 4
    assert len({agent.registered[0] for agent in devices.engines}) == 4
    with pytest.raises(RuntimeError, match="authorized"):
        middle.activate("early", "early")
    assert paired._authorize(tx, middle, rx) == [[], ["request_forwarding"], ["request_forwarding"]]
    assert "bound" not in middle.providers()["inbound"]
    assert middle.providers()["outbound"]["bound"]["incarnation"] != tx.providers()["outbound"]["bound"]["incarnation"]
    for i in range(3):
        key = f"r{i}"
        # Fill all outbound capacity. Inbound release still has its own
        # registered pool, transfer engine, thread and control channel.
        assert stores._send(middle, key, paired._audio(native, i), 1) == [("delivered", None)]
        assert stores._send(tx, key, paired._feature(native, i)) == [("delivered", None)]
        middle.register(key, key)
        stores._eventually(lambda: middle.peek(key) is not None)
        assert torch.equal(middle.pop(key)["feature"], torch.arange(6, dtype=torch.bfloat16) + i)
        stores._eventually(lambda: _report(tx)["released"] == i + 1)
        assert _report(middle)["held_entries"] == 1
        rx.register(key, key)
        stores._eventually(lambda: rx.peek(key) is not None)
        assert rx.pop(key)["codes"]["audio"] == [i, 17]
        stores._eventually(lambda: _report(middle)["released"] == i + 1)
    assert devices.reads == 6
    assert middle.counters()["sent"] == middle.counters()["decoded"] == 3


def test_stalled_outbound_staging_cannot_block_inbound_release(setup, devices, native, monkeypatch):
    start, _, _ = setup
    first, second = _edges(devices, monkeypatch)
    tx, _ = start(0, tx=first)
    middle, _ = start(1, rx=first, tx=second, delivery_timeout_s=6)
    rx, _ = start(2, rx=second)
    paired._authorize(tx, middle, rx)
    entered, resume = threading.Event(), threading.Event()
    frombuffer = torch.frombuffer

    def stalled(*args, **kwargs):
        if threading.current_thread().name == "omni-sdk-1-outbound":
            entered.set()
            assert resume.wait(7)
        return frombuffer(*args, **kwargs)

    monkeypatch.setattr(torch, "frombuffer", stalled)
    assert stores._send(tx, "upstream", paired._feature(native, 7)) == [("delivered", None)]
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(stores._send, middle, "downstream", paired._audio(native, 3), 1)
        try:
            assert entered.wait(2)
            middle.register("upstream", "upstream")
            stores._eventually(lambda: _report(tx)["released"] == 1)
            stores._eventually(lambda: middle.peek("upstream") is not None)
            assert torch.equal(middle.pop("upstream")["feature"], torch.arange(6, dtype=torch.bfloat16) + 7)
            assert not pending.done()
            assert not _report(middle)["grants"]
        finally:
            resume.set()
        assert pending.result(timeout=3) == [("delivered", None)]
    rx.register("downstream", "downstream")
    stores._eventually(lambda: rx.peek("downstream") is not None)
    assert rx.pop("downstream")["codes"]["audio"] == [3, 17]
    stores._eventually(lambda: _report(middle)["released"] == 1)


def test_equal_decoded_keys_refuse_both_edges_before_registration(setup, devices, monkeypatch):
    start, _, _ = setup
    first, second = _edges(devices, monkeypatch)
    monkeypatch.setenv(OTHER, bytes(range(32)).hex().upper())
    with pytest.raises(ValueError, match="distinct per-edge credentials"):
        start(1, rx=first, tx=second)
    assert not devices.engines


@pytest.mark.parametrize(
    "bad",
    [
        {"experimental_read": False},
        {"buffer_ttl_seconds": 300},
        {"receiver_host": "auto"},
        {"sender_host": hw.HOST},
        {"role": "receiver"},
        {"zmq_port": 0},
    ],
)
def test_invalid_ordered_profile_refused_before_open(setup, devices, native, bad):
    assert native.NATIVE_DEVICE_READ_ORDERED_API_VERSION == 1
    start, _, _ = setup
    edge = _edge(devices)
    edge["extra"].update(bad)
    with pytest.raises((ValueError, RuntimeError)):
        start(0, tx=edge)
    assert not devices.engines


def test_duplicate_read_declarations_must_agree_on_target_and_pin(devices, native):
    extra = _edge(devices)["extra"]
    for change in ({"receiver_host": "127.0.0.2"}, {"control_key_env": OTHER}, {"transfer_timeout_ms": 4567}):
        with pytest.raises(ValueError):
            native.validate_runtime_edge(0, 1, devices.name, extra, {**extra, **change})
        with pytest.raises(ValueError):
            native.validate_runtime_edge(0, 1, devices.name, {**extra, **change}, extra)
    assert not devices.engines


@pytest.mark.parametrize("change", ["provider", "scope", "incarnation", "host", "port", "credential"])
def test_authentication_rejects_changed_origin_before_credit(setup, devices, monkeypatch, change):
    start, _, _ = setup
    edge = _edge(devices)
    tx, _ = start(0, tx=edge)
    origin = tx.providers()["outbound"]["bound"].copy()
    if change == "credential":
        monkeypatch.setenv(hw.VARIABLE, bytes(reversed(range(32))).hex())
    elif change == "port":
        origin["zmq_port"] += 1
    elif change == "host":
        origin[change] = "127.0.0.2"
    else:
        origin[change] = "a" * 32
    rx, _ = start(1, rx=edge)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        rx.authorize_peer(origin)
    for ep in (tx, rx):
        with pytest.raises(RuntimeError, match="authorized"):
            ep.activate("early", "early")
    assert devices.reads == _report(tx)["grants"] == 0


def test_second_device_owner_failure_rolls_back_open_peer(setup, devices, monkeypatch):
    start, _, _ = setup
    first, second = _edges(devices, monkeypatch)
    init = hw._Engine.__init__

    def open_once(engine, *args, **kwargs):
        if devices.engines:
            raise RuntimeError("second SDK instance unsupported")
        init(engine, *args, **kwargs)

    monkeypatch.setattr(hw._Engine, "__init__", open_once)
    with pytest.raises(RuntimeError):
        start(1, rx=first, tx=second)
    assert len(devices.engines) == 1
    stores._eventually(lambda: devices.engines[0].finalized)
    assert devices.engines[0].registered is None and devices.engines[0].closed == 1


@pytest.mark.parametrize("phase", ["after_claim", "after_submission"])
def test_cancelled_read_retires_exact_claim_after_quiescence(setup, native, mori_device, phase):
    tx, rx = _start_pair(setup, mori_device)
    gate, reached = (
        (mori_device.submit, mori_device.prepared)
        if phase == "after_claim"
        else (mori_device.resume, mori_device.started)
    )
    gate.clear()
    try:
        assert stores._send(tx, "old", paired._feature(native)) == [("delivered", None)]
        epoch = rx.register("old", "old")
        assert reached.wait(2)
        assert _report(tx)["live_claims"] == 1
        assert rx.cancel("old", epoch)
        tx.release("old")
        assert tx.retire("old", tx.epoch("old"))
        assert _report(tx)["held_entries"] == _report(rx, "inbound")["held_entries"] == 1
        assert rx.peek("old") is None
    finally:
        gate.set()
    stores._eventually(lambda: _report(tx)["released"] == 1)
    assert _report(tx)["held_entries"] == _report(rx, "inbound")["held_entries"] == 0
    assert rx.peek("old") is None
    assert mori_device.reads == int(phase == "after_submission")
    assert stores._send(tx, "next", paired._feature(native, 7)) == [("delivered", None)]
    rx.register("next", "next")
    stores._eventually(lambda: rx.peek("next") is not None)
    assert rx.pop("next")["feature"][0] == 7


def test_restarting_a_reader_cannot_steal_an_outstanding_claim(setup, native, devices):
    start, _, _ = setup
    edge = _edge(devices, max_pending_transfers=1)
    tx, _ = start(0, tx=edge)
    old, _ = start(1, rx=edge)
    paired._authorize(tx, old)
    devices.resume.clear()
    try:
        assert stores._send(tx, "old", paired._feature(native)) == [("delivered", None)]
        old.register("old", "old")
        assert devices.started.wait(2)
        new, _ = start(1, rx=edge)
        with pytest.raises(OSError):
            new.authorize_peer(tx.providers()["outbound"]["bound"])
        with pytest.raises(RuntimeError, match="authorized"):
            new.register("old", "old")
        assert _report(tx)["live_claims"] == _report(tx)["grants"] == 1
    finally:
        devices.resume.set()
    stores._eventually(lambda: old.peek("old") is not None)
    stores._eventually(lambda: _report(tx)["released"] == 1)
    assert _report(tx)["grants"] == devices.reads == 1


def test_ambiguous_device_status_quarantines_both_live_registrations(setup, native, devices):
    tx, rx = _start_pair(setup, devices, tx_failure=True, rx_failure=True, shutdown_grace_ms=150)
    devices.fault = "error"
    assert stores._send(tx, "bad", paired._feature(native)) == [("delivered", None)]
    rx.register("bad", "bad")
    stores._eventually(lambda: rx.providers()["inbound"]["stopped"] == 1)
    assert _report(tx)["live_claims"] == _report(rx, "inbound")["held_entries"] == 1
    assert _report(tx)["released"] == 0
    assert devices.reads == 1
    with pytest.raises(RuntimeError):
        rx.activate("next", "next")
    assert all(engine.registered for engine in devices.engines)


def test_lost_release_seals_the_lane_at_capacity(setup, native, devices):
    tx, rx = _start_pair(
        setup,
        devices,
        tx_failure=True,
        rx_failure=True,
        shutdown_grace_ms=150,
        control_timeout_ms=80,
        max_pending_transfers=1,
    )
    devices.resume.clear()
    try:
        assert stores._send(tx, "a", paired._feature(native)) == [("delivered", None)]
        rx.register("a", "a")
        assert devices.started.wait(2)
        assert tx.close(0.5) == "quarantined"
        stores._eventually(lambda: _report(tx)["status"] == "unhealthy")
        assert _report(tx)["live_claims"] == 1
    finally:
        devices.resume.set()
    stores._eventually(lambda: _report(rx, "inbound")["release_errors"] == 1)
    stores._eventually(lambda: rx.providers()["inbound"]["stopped"] == 1)
    with pytest.raises(RuntimeError):
        rx.register("other", "other")
    assert _report(tx)["released"] == 0
    assert _report(rx, "inbound")["pending_releases"] == 0
    assert devices.reads == 1


def test_one_slot_preserves_stream_order_without_charging_retries(setup, devices, native):
    start, _, _ = setup
    edge = _edge(devices, source=1, zmq_port=devices.port - 1, max_pending_transfers=1)
    tx, _ = start(1, tx=edge, delivery_timeout_s=4, max_send_retries=0)
    rx, _ = start(2, rx=edge)
    rx.authorize_peer(tx.providers()["outbound"]["bound"])
    epoch = tx.activate("a", "a")
    items = [
        ("a", epoch, f"a_1_{i}", native.encode_payload({"codes": {"audio": [i]}, "meta": {"finished": i == 1}}), None)
        for i in range(2)
    ]
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(tx.deliver, items)
        stores._eventually(lambda: _report(tx)["pending_requests"] == 1)
        with pytest.raises(TimeoutError):
            pending.result(timeout=0.08)
        assert _report(tx)["held_entries"] == tx.providers()["outbound"]["sdk_calls"] == 1
        rx.register("a", "a")
        for i in range(2):
            stores._eventually(lambda: rx.peek("a") is not None)
            assert "a" in rx.drain()[0]
            assert rx.pop("a")["codes"]["audio"] == [i]
        assert pending.result(timeout=3) == [("delivered", None)] * 2
    stores._eventually(lambda: _report(tx)["released"] == 2)
    assert _report(tx)["grants"] == devices.reads == 2


@pytest.fixture(scope="module")
def worker():
    # Framework discovery must run before installing accelerator doubles.
    from tests.worker import test_rust_full

    return test_rust_full


@pytest.mark.parametrize("streaming", [False, True])
def test_real_policy_from_shared_worker_declarations(worker, devices, monkeypatch, streaming):
    reports = paired._exercise_workers(worker, monkeypatch, streaming, _edges(devices, monkeypatch))
    assert len(devices.engines) == 4
    for stage in range(2):
        tx = reports[stage]["providers"]["outbound"]
        rx = reports[stage + 1]["providers"]["inbound"]
        assert tx["name"] == rx["name"] == devices.name
        assert tx["shared_sha256"] == rx["shared_sha256"]
        assert tx["credentials_present"] and rx["credentials_present"]
        assert tx["transfer"]["grants"] == rx["transfer"]["guards_verified"] > 0


def test_attempt_timeout_while_waiting_for_a_cancelled_read_keeps_credit(setup, native, devices):
    tx, rx = _start_pair(setup, devices, transfer_timeout_ms=140, max_pending_transfers=2)
    for name in ("blocked", "next"):
        assert stores._send(tx, name, paired._feature(native, 9)) == [("delivered", None)]
    devices.resume.clear()
    try:
        epoch = rx.register("blocked", "blocked")
        assert devices.started.wait(2)
        assert rx.cancel("blocked", epoch)
        rx.register("next", "next")
        stores._eventually(lambda: rx.providers()["inbound"]["misses"] >= 1)
        assert _report(tx)["grants"] == 1
    finally:
        devices.resume.set()
    stores._eventually(lambda: rx.peek("next") is not None)
    assert rx.pop("next")["feature"][0] == 9
    assert _report(tx)["grants"] == devices.reads == 2
    assert rx.counters()["authorized"] == 2


def test_many_short_credit_deadlines_do_not_stop_discovery(setup, native, devices):
    start, _, _ = setup
    edge = _edge(devices, source=1, zmq_port=devices.port - 1)
    tx, _ = start(1, tx=edge, streaming=False)
    rx, _ = start(2, rx=edge, streaming=False, input_wait_timeout_s=0.15)
    rx.authorize_peer(tx.providers()["outbound"]["bound"])
    # Repeated polls spend the final sub-millisecond portion of the same
    # input deadline. A truncated poll cannot prove loss of this peer.
    for batch in range(4):
        keys = [f"absent{batch}_{i}" for i in range(3)]
        for key in keys:
            rx.register(key, key)
        stores._eventually(lambda: rx.counters()["recv_errors"] == 3 * (batch + 1))
        assert set(rx.drain()[4]) == set(keys)
        for key in keys:
            rx.release(key)
            assert rx.retire(key, rx.epoch(key))
    assert not rx.providers()["inbound"]["failed"]
    frame = {"codes": {"audio": [10, 11]}}
    assert stores._send(tx, "live", native.encode_payload({"engine_inputs": frame}), 1) == [("delivered", None)]
    rx.register("live", "live")
    stores._eventually(lambda: rx.counters()["received"] == 1)
    assert set(rx.full_inputs()) == {"live"} and rx.pop("live") == frame
    assert _report(tx)["grants"] == devices.reads == 1


def _delayed_release_source(pipe, directory, scope, edge):
    from contextlib import contextmanager

    import _omni_shm as native

    with pytest.MonkeyPatch.context() as patch, contextmanager(hw._device)(hw.MORI, patch, directory) as env:
        extra = {"wakeup_scope": scope, "runtime_links": {"outbound": edge}}
        tx = native.Endpoint(0, "ar", True, extra, 4)
        worker = threading.Thread(target=tx.run)
        worker.start()
        try:
            data = paired._feature(native, 7)
            pipe.send((tx.providers()["outbound"]["bound"], env.engines[0].key, data))
            assert pipe.recv() == "start"
            for index, key in enumerate(("a", "b"), 1):
                assert stores._send(tx, key, data) == [("delivered", None)]
                pipe.send(key)
                stores._eventually(lambda: _report(tx)["released"] == index)
        finally:
            assert tx.close(3) == "clean"
            worker.join(3)
            assert not worker.is_alive()


def test_one_slot_pending_release_does_not_end_the_next_credit(setup, mori_device, tmp_path):
    import multiprocessing
    import os
    import signal
    import uuid
    from types import SimpleNamespace

    scope = uuid.uuid4().hex
    edge = _edge(mori_device, max_pending_transfers=1, transfer_timeout_ms=65, control_timeout_ms=2000)
    context = multiprocessing.get_context("spawn")
    pipe, child = context.Pipe()
    producer = context.Process(target=_delayed_release_source, args=(child, tmp_path / "other", scope, edge))
    producer.start()
    child.close()
    try:
        assert pipe.poll(80)
        bound, key, data = pipe.recv()
        # Never dereference the peer's memory. This SDK double copies a
        # known local value but uses the real claim and release protocol.
        mori_device.engines.append(SimpleNamespace(key=key, data=data))
        start, _, _ = setup
        rx, _ = start(1, rx=edge, scope=scope)
        rx.authorize_peer(bound)
        pipe.send("start")
        assert pipe.poll(3) and pipe.recv() == "a"
        mori_device.resume.clear()
        rx.register("a", "a")
        assert mori_device.started.wait(2) and producer.pid is not None
        os.kill(producer.pid, signal.SIGSTOP)
        try:
            mori_device.resume.set()
            stores._eventually(lambda: rx.peek("a") is not None)
            assert rx.pop("a")["feature"][0] == 7
            assert _report(rx, "inbound")["pending_releases"] == 1
            rx.register("b", "b")
            stores._eventually(lambda: rx.providers()["inbound"]["misses"] >= 1)
        finally:
            os.kill(producer.pid, signal.SIGCONT)
        assert pipe.poll(4) and pipe.recv() == "b"
        stores._eventually(lambda: rx.peek("b") is not None)
        assert rx.pop("b")["feature"][0] == 7
        assert rx.counters()["authorized"] == mori_device.reads == 2
        producer.join(10)
        assert producer.exitcode == 0
    finally:
        mori_device.resume.set()
        pipe.close()
        if producer.is_alive():
            producer.kill()
            producer.join(5)


def test_loss_of_the_full_discovery_budget_still_stops_the_lane(setup, devices):
    tx, rx = _start_pair(setup, devices, rx_failure=True, transfer_timeout_ms=50, control_timeout_ms=300)
    assert tx.close(2) == "clean"
    rx.register("lost", "lost")
    stores._eventually(lambda: rx.providers()["inbound"]["stopped"] == 1)
    assert rx.providers()["inbound"]["failed"] == 1
    assert not devices.reads
