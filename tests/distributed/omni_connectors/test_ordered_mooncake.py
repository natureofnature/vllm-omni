# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered pair permissions and ownership with a copying SDK double."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.distributed.omni_connectors import test_native_mooncake_transfer as mc
from tests.distributed.omni_connectors import test_ordered_stores as stores
from vllm_omni.distributed.omni_connectors.utils.ordered import authorize_ordered_peers

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
native = stores.native
setup = stores.setup
sdk = mc.sdk


def _edges():
    ports = mc._ports(3)
    result = []
    for stage in range(2):
        result.append(
            stores._edge(
                stage,
                mc.NAME,
                host=mc.HOST,
                zmq_port=ports[stage] - stage,
                receiver_host=mc.HOST,
                receiver_zmq_port=ports[stage + 1],
                protocol="tcp",
                memory_pool_size=8192,
                max_pending_transfers=1,
                control_timeout_ms=300,
                transfer_timeout_ms=5000,
            )
        )
    return result


class _Pool:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.calls = []

    def live_replica_ids(self):
        return [0]

    async def collective_rpc(self, *, replica_id, method, args, timeout):
        assert replica_id == 0 and method == "authorize_omni_connector_peer" and timeout > 0
        self.calls.append(args[0]["purpose"])
        self.endpoint.authorize_peer(*args)
        return [True]


def _authorize(*endpoints):
    pools = [_Pool(p) for p in endpoints]
    asyncio.run(authorize_ordered_peers(pools, [p.providers() for p in endpoints]))
    return [p.calls for p in pools]


def _audio(native, i=0):
    return native.encode_payload({"codes": {"audio": [i, 17]}, "meta": {"finished": True}})


def _feature(native, i=0):
    return native.encode_payload({"feature": torch.arange(6, dtype=torch.bfloat16) + i, "meta": {"finished": True}})


@pytest.mark.parametrize("reverse", [True, False])
def test_one_middle_registration_and_two_independent_minimum_pools(setup, sdk, native, reverse):
    start, _, _ = setup
    first, second = _edges()
    positions = [{"tx": first}, {"tx": second, "rx": first}, {"rx": second}]
    order = [2, 1, 0] if reverse else [0, 1, 2]
    owners = {i: start(i, **positions[i])[0] for i in order}
    tx, middle, rx = (owners[i] for i in range(3))
    assert len(sdk.engines) == 3
    assert sorted(engine.registered[1] for engine in sdk.engines.values()) == [8192, 8192, 16384]
    with pytest.raises(RuntimeError, match="authorized"):
        middle.activate("early", "early")
    assert _authorize(tx, middle, rx) == [
        ["transfer_callback"],
        ["request_forwarding", "transfer_callback"],
        ["request_forwarding"],
    ]
    right = middle.providers()["outbound"]["bound"]
    left = middle.providers()["inbound"]["bound"]
    for key in ["incarnation", "host", "zmq_port"]:
        assert left[key] == right[key]
    assert left["purpose"] != right["purpose"]
    for i in range(3):
        key = f"r{i}"
        # Occupy the entire outgoing quota before receiving. The source
        # remains discoverable even though no downstream credit exists.
        assert stores._send(middle, key, _audio(native, i), 1) == [("delivered", None)]
        assert stores._send(tx, key, _feature(native, i)) == [("delivered", None)]
        middle.register(key, key)
        stores._eventually(lambda: middle.peek(key) is not None)
        assert torch.equal(middle.pop(key)["feature"], torch.arange(6, dtype=torch.bfloat16) + i)
        rx.register(key, key)
        stores._eventually(lambda: rx.peek(key) is not None)
        assert rx.pop(key)["codes"]["audio"] == [i, 17]
    assert middle.counters()["sent"] == middle.counters()["decoded"] == 3
    assert sum(e.calls for e in sdk.engines.values()) == 6


def _report(endpoint, side="outbound"):
    return endpoint.providers()[side]["transfer"]


def _start_pair(setup, *, fail_tx=False, fail_rx=False, **extra):
    start, _, _ = setup
    edge, _ = _edges()
    tx, _ = start(0, tx=edge, failure=fail_tx, **extra)
    rx, _ = start(1, rx=edge, failure=fail_rx)
    _authorize(tx, rx)
    return tx, rx


def test_each_direction_requires_a_matching_configured_contact_and_incarnation(setup, sdk):
    start, _, _ = setup
    first, second = _edges()
    tx, _ = start(0, tx=first)
    middle, _ = start(1, rx=first, tx=second)
    rx, _ = start(2, rx=second)
    before = tx.providers()["outbound"]["bound"]
    after = rx.providers()["inbound"]["bound"]
    for expected in [before, after]:
        wrong = "request_forwarding" if expected is after else "transfer_callback"
        for attr, invalid in [
            ("purpose", wrong),
            ("host", "127.0.0.2"),
            ("zmq_port", 0),
            ("scope", "untrusted"),
            ("provider", stores.MC),
            ("source", 7),
            ("target", 8),
            ("replica_id", 1),
            ("rank", 1),
            ("incarnation", "a" * 32),
        ]:
            with pytest.raises((ValueError, PermissionError)):
                middle.authorize_peer({**expected, attr: invalid})
    middle.authorize_peer(before)
    with pytest.raises(RuntimeError, match="authorized"):
        middle.register("r", "r")
    assert middle.counters()["active"] == 0
    _authorize(tx, middle, rx)
    assert middle.activate("r", "r")
    assert not any(e.calls for e in sdk.engines.values())


def test_either_restarted_peer_fails_closed_without_writes(setup, sdk):
    start, _, _ = setup
    edge, _ = _edges()
    tx, _ = start(0, tx=edge)
    rx, _ = start(1, rx=edge)
    _authorize(tx, rx)
    assert tx.close(2) == "clean"
    new, _ = start(0, tx=edge)
    with pytest.raises(PermissionError):
        new.authorize_peer(rx.providers()["inbound"]["bound"])
    with pytest.raises(PermissionError):
        rx.authorize_peer(new.providers()["outbound"]["bound"])
    with pytest.raises(RuntimeError, match="authorized"):
        new.activate("r", "r")
    assert all(e.calls == 0 for e in sdk.engines.values())


def test_full_pool_defers_without_grant_or_retry_charge(setup, sdk, native):
    tx, rx = _start_pair(setup, max_send_retries=0, delivery_timeout_s=3)
    frame = _feature(native)
    assert stores._send(tx, "first", frame) == [("delivered", None)]
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(stores._send, tx, "second", frame)
        stores._eventually(lambda: tx.counters()["submitted"] == 2)
        with pytest.raises(TimeoutError):
            future.result(timeout=0.08)
        assert _report(tx)["held_entries"] == 1 and _report(tx)["writes"] == 0
        assert tx.providers()["outbound"]["sdk_calls"] == 1
        rx.register("first", "first")
        stores._eventually(lambda: rx.peek("first") is not None)
        assert future.result(timeout=2) == [("delivered", None)]
    assert _report(tx)["writes"] == 1
    assert _report(rx, "inbound")["guards_verified"] == 1
    assert tx.providers()["outbound"]["sdk_calls"] == 2


def test_oversized_frame_fails_without_authorizing_a_write(setup, sdk, native):
    tx, _ = _start_pair(setup)
    (result,) = stores._send(tx, "oversize", b"x" * 8192)
    assert result[0] == "failed"
    assert tx.providers()["outbound"]["sdk_calls"] == 0
    assert _report(tx)["held_entries"] == 0
    assert stores._send(tx, "small", _feature(native)) == [("delivered", None)]


@pytest.mark.parametrize("provider", [stores.MC, stores.YR, stores.SHM])
@pytest.mark.parametrize("first", [True, False])
def test_pair_combines_with_other_ordered_transports(setup, sdk, native, provider, first):
    start, _, _ = setup
    edges = _edges()
    i = int(first)
    edges[i] = stores._edge(i, provider, **({"atomic_chunk_shm": True} if provider == stores.SHM else {}))
    tx, _ = start(0, tx=edges[0])
    mid, _ = start(1, rx=edges[0], tx=edges[1])
    rx, _ = start(2, rx=edges[1])
    _authorize(tx, mid, rx)
    mid.register("a", "a")
    rx.register("a", "a")
    assert stores._send(tx, "a", _feature(native)) == [("delivered", None)]
    stores._eventually(lambda: mid.peek("a") is not None)
    torch.testing.assert_close(mid.pop("a")["feature"], torch.arange(6, dtype=torch.bfloat16))
    assert stores._send(mid, "a", _audio(native), 1) == [("delivered", None)]
    stores._eventually(lambda: rx.peek("a") is not None)
    assert rx.pop("a")["codes"]["audio"] == [0, 17]
    assert len(sdk.engines) == 2
    assert sum(engine.calls for engine in sdk.engines.values()) == 1


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_busy_registered_regions_live_until_sdk_settles(setup, sdk, native, action):
    tx, rx = _start_pair(setup, fail_rx=action == "close")
    producer, consumer = sdk.engines.values()
    producer.resume.clear()
    try:
        assert stores._send(tx, "busy", _feature(native)) == [("delivered", None)]
        epoch = rx.register("busy", "busy")
        assert producer.started.wait(3)
        tx.release("busy")
        assert tx.retire("busy", tx.epoch("busy"))
        if action == "close":
            start = time.monotonic()
            assert rx.close(0.04) == "quarantined"
            assert time.monotonic() - start < 1.0
        else:
            assert rx.cancel("busy", epoch)
        assert producer.registered and consumer.registered
        assert _report(tx)["held_entries"] == _report(rx, "inbound")["held_entries"] == 1
        assert rx.peek("busy") is None
    finally:
        producer.resume.set()
    stores._eventually(lambda: _report(tx)["held_entries"] == 0)
    stores._eventually(lambda: _report(rx, "inbound")["held_entries"] == 0)
    assert rx.peek("busy") is None and producer.calls == 1


@pytest.mark.parametrize("defect", ["raise", "late", "guard", "digest"])
def test_ambiguous_or_damaged_transfer_does_not_republish(setup, sdk, native, defect):
    tx, rx = _start_pair(setup, fail_tx=defect in ("raise", "late"), fail_rx=True)
    producer, consumer = sdk.engines.values()
    producer.fault = defect
    assert stores._send(tx, "fault", _feature(native)) == [("delivered", None)]
    rx.register("fault", "fault")
    stores._eventually(lambda: _report(rx, "inbound")["quarantined"] == 1)
    assert _report(rx, "inbound")["guards_verified"] == 0
    assert consumer.registered and rx.peek("fault") is None
    assert tx.counters()["sent"] == producer.calls == 1
    if defect in ("raise", "late"):
        assert _report(tx)["quarantined"] == 1 and producer.registered
    else:
        stores._eventually(lambda: rx.providers()["inbound"]["failed"] == 1)
        with pytest.raises(RuntimeError):
            rx.check()
    if defect == "late":
        producer.delayed()


def test_unregister_failure_is_visible_without_republishing(setup, sdk, native, monkeypatch):
    tx, rx = _start_pair(setup, fail_tx=True)
    producer = sdk.engines[21001]
    monkeypatch.setattr(producer, "unregister_memory", lambda base: -1)
    assert stores._send(tx, "ok", _feature(native)) == [("delivered", None)]
    rx.register("ok", "ok")
    stores._eventually(lambda: rx.peek("ok") is not None)
    assert rx.pop("ok") is not None
    assert tx.close(2) == "quarantined"
    assert producer.registered and producer.calls == 1
    assert _report(rx, "inbound")["guards_verified"] == 1


def test_one_idle_sdk_fault_closes_both_ordered_lanes(setup, sdk, monkeypatch):
    start, _, _ = setup
    inbound, outbound = _edges()
    middle, _ = start(1, rx=inbound, tx=outbound, failure=True)
    main = threading.main_thread()
    real = main.is_alive

    def fail_worker():
        if threading.current_thread().name == "omni-transfer-sdk":
            raise RuntimeError("owner loop failed")
        return real()

    monkeypatch.setattr(main, "is_alive", fail_worker)
    stores._eventually(lambda: all(p["stopped"] for p in middle.providers().values()))
    with pytest.raises(RuntimeError):
        middle.check()
    assert sdk.engines[21001].closed == 1


def test_sdk_failure_at_startup_does_not_open_second_owner(setup, sdk, monkeypatch):
    start, _, _ = setup
    first, second = _edges()
    monkeypatch.setattr(mc._Engine, "initialize", lambda *args: -1)
    with pytest.raises(RuntimeError):
        start(1, rx=first, tx=second)
    assert len(sdk.engines) == 1 and not sdk.engines[21001].registered


def test_missing_callback_rejected_before_granting_first_peer(setup, sdk):
    start, _, _ = setup
    first, second = _edges()
    owners = [start(0, tx=first)[0], start(1, rx=first, tx=second)[0], start(2, rx=second)[0]]
    reports = [p.providers() for p in owners]
    del reports[2]["inbound"]["bound"]
    pools = [_Pool(p) for p in owners]
    with pytest.raises(RuntimeError, match="Missing paired callback"):
        asyncio.run(authorize_ordered_peers(pools, reports))
    assert all(not p.calls for p in pools)


@pytest.mark.parametrize(
    "change",
    [
        {"receiver_host": "127.0.0.2"},
        {"host": "0.0.0.0"},
        {"sender_host": mc.HOST},
        {"zmq_port": 0},
        {"role": "receiver"},
        {"receiver_zmq_port": 32000},
        {"atomic_chunk_shm": False},
    ],
)
def test_invalid_or_untrusted_pair_cannot_start_an_sdk(native, sdk, change):
    tx, _ = _edges()
    tx["extra"].update(zmq_port=32000, receiver_zmq_port=32001)
    tx["extra"].update(change)
    config = {"wakeup_scope": "scope", "runtime_links": {"outbound": tx}}
    with pytest.raises(ValueError):
        native.Endpoint(0, "ar", True, config, 4)
    assert not sdk.engines


def test_worker_propagates_only_its_own_purpose_offset(native, sdk):
    # A transient KV projection would overflow the 16-bit port range,
    # despite the worker and its callback each being valid.
    _, out = _edges()
    out["extra"].update(zmq_port=65530, receiver_zmq_port=32000)
    sender = native.describe_runtime_links(1, "scope", {"outbound": out})["outbound"]
    receiver = native.describe_runtime_links(2, "scope", {"inbound": out})["inbound"]
    assert sender["shared_sha256"] == receiver["shared_sha256"]
    out["extra"].update(receiver_zmq_port=65531)
    with pytest.raises(ValueError):
        native.describe_runtime_links(1, "scope", {"outbound": out})
    assert not sdk.engines


@pytest.mark.parametrize("fault", ["callback", "overlap", "query", "timeout"])
def test_incompatible_middle_pair_rejected_before_open(native, sdk, fault):
    left, right = _edges()
    left["extra"].update(zmq_port=32000, receiver_zmq_port=32500)
    right["extra"].update(zmq_port=32499, receiver_zmq_port=33000)
    right["extra"].update(
        {
            "callback": {"zmq_port": 32498},
            "overlap": {"receiver_zmq_port": 32000},
            "query": {"control_timeout_ms": 220},
            "timeout": {"transfer_timeout_ms": 8800},
        }[fault]
    )
    config = {"wakeup_scope": "scope", "runtime_links": {"inbound": left, "outbound": right}}
    with pytest.raises(ValueError):
        native.Endpoint(1, "ar", True, config, 4)
    assert not sdk.engines


@pytest.mark.parametrize("streaming", [False, True])
def test_real_three_stage_policy_from_named_runtime_declarations(sdk, monkeypatch, streaming):
    from tests.worker import test_rust_full as worker

    reports = _exercise_workers(worker, monkeypatch, streaming, _edges())
    assert len(sdk.engines) == 3
    for i in range(2):
        tx = reports[i]["providers"]["outbound"]
        rx = reports[i + 1]["providers"]["inbound"]
        assert tx["name"] == rx["name"] == mc.NAME
        assert tx["shared_sha256"] == rx["shared_sha256"]
        assert tx["transfer"]["writes"] == rx["transfer"]["guards_verified"] > 0


def _exercise_workers(worker, monkeypatch, streaming, edges):
    import uuid

    from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    declarations = {}
    for name, spec in zip(("first", "second"), edges):
        options = {**spec["extra"], "codec_chunk_frames": 1, "memory_pool_size": 1 << 20, "max_pending_transfers": 8}
        declarations[name] = {"name": spec["name"], "extra": options}
    raw = {
        "connectors": declarations,
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "first"}},
            {
                "stage_id": 1,
                "input_connectors": {"from_stage_0": "first"},
                "output_connectors": {"to_stage_2": "second"},
            },
            {"stage_id": 2, "input_connectors": {"from_stage_1": "second"}},
        ],
    }
    scope = uuid.uuid4().hex
    transfer = load_omni_transfer_config(config_dict=raw, deployment_scope=scope)
    models = []
    for stage in range(3):
        config = worker._config(stage, scope, streaming=streaming)
        spec = get_stage_connector_spec(transfer, stage, streaming)
        spec["extra"]["stage_id"] = stage
        config.model_config.stage_connector_config = spec
        models.append(config)

    return worker._exercise_three_stages(models, streaming, authorize=_authorize)


def test_closing_sender_retains_status_through_active_write(setup, sdk, native):
    tx, rx = _start_pair(setup)
    producer = sdk.engines[21001]
    producer.resume.clear()
    assert stores._send(tx, "closing", _feature(native)) == [("delivered", None)]
    rx.register("closing", "closing")
    assert producer.started.wait(3)
    try:
        with ThreadPoolExecutor(1) as pool:
            closing = pool.submit(tx.close, 3)
            try:
                stores._eventually(lambda: tx.providers()["outbound"]["stopped"])
                before = _report(rx, "inbound")["status_polls"]
                stores._eventually(
                    lambda: _report(rx, "inbound")["status_polls"] > before or rx.providers()["inbound"]["failed"]
                )
                rx.check()
            finally:
                producer.resume.set()
            assert closing.result(timeout=4) == "clean"
        stores._eventually(lambda: rx.peek("closing") is not None)
        torch.testing.assert_close(rx.pop("closing")["feature"], torch.arange(6, dtype=torch.bfloat16))
        assert _report(rx, "inbound")["held_entries"] == 0 and not rx.providers()["inbound"]["failed"]
    finally:
        producer.resume.set()


def test_upstream_orderly_shutdown_does_not_disable_a_healthy_downstream(setup, sdk, native, monkeypatch):
    start, _, _ = setup
    first, second = _edges()
    tx, _ = start(0, tx=first)
    middle, _ = start(1, rx=first, tx=second)
    rx, _ = start(2, rx=second)
    _authorize(tx, middle, rx)
    producer = sdk.engines[21001]
    real = producer.unregister_memory
    retiring, finish = threading.Event(), threading.Event()

    def delayed_unregister(base):
        retiring.set()
        assert finish.wait(8)
        return real(base)

    monkeypatch.setattr(producer, "unregister_memory", delayed_unregister)
    middle.register("unsent", "unsent")
    stores._eventually(lambda: middle.providers()["inbound"]["misses"] > 0)
    with ThreadPoolExecutor(1) as pool:
        closing = pool.submit(tx.close, 4)
        try:
            assert retiring.wait(2)
            stores._eventually(lambda: middle.counters()["recv_errors"] == 1 or middle.providers()["inbound"]["failed"])
            middle.check()
            assert stores._send(middle, "other", _audio(native), 1) == [("delivered", None)]
            rx.register("other", "other")
            stores._eventually(lambda: rx.peek("other") is not None)
            assert rx.pop("other")["codes"]["audio"] == [0, 17]
        finally:
            finish.set()
        assert closing.result(timeout=5) == "clean"
    assert not any(v["failed"] for v in middle.providers().values())


def test_one_quarantined_input_pool_reports_exhaustion_without_spending_output_quota(setup, sdk, native):
    start, _, _ = setup
    first, second = _edges()
    tx, _ = start(0, tx=first, failure=True)
    middle, _ = start(1, rx=first, tx=second, failure=True)
    rx, _ = start(2, rx=second)
    _authorize(tx, middle, rx)
    sdk.engines[21001].fault = "raise"
    assert stores._send(tx, "bad", _feature(native)) == [("delivered", None)]
    middle.register("bad", "bad")
    stores._eventually(lambda: _report(middle, "inbound")["quarantined"] == 1)
    assert _report(middle)["status"] == "unhealthy"
    assert _report(middle)["max_admissible_bytes"] == 0
    assert stores._send(middle, "healthy", _audio(native), 1) == [("delivered", None)]
    rx.register("healthy", "healthy")
    stores._eventually(lambda: rx.peek("healthy") is not None)
    assert rx.pop("healthy")["codes"]["audio"] == [0, 17]


def test_cancel_before_exposure_does_not_charge_a_later_idle_close(setup, sdk, native, monkeypatch):
    tx, rx = _start_pair(setup)
    main = threading.main_thread()
    real = main.is_alive
    block, resume = threading.Event(), threading.Event()
    owner = sdk.engines[21001]

    def park():
        if threading.get_ident() == owner.owner and not resume.is_set():
            block.set()
            assert resume.wait(8)
        return real()

    monkeypatch.setattr(main, "is_alive", park)
    try:
        assert block.wait(3)
        assert stores._send(tx, "cancel", _feature(native)) == [("delivered", None)]
        epoch = rx.register("cancel", "cancel")
        stores._eventually(lambda: _report(tx)["awaiting_status"] == 1)
        assert _report(rx, "inbound")["exposed"] == 0
        assert rx.cancel("cancel", epoch)
        stores._eventually(lambda: _report(rx, "inbound")["held_entries"] == 0)
    finally:
        resume.set()
    stores._eventually(lambda: _report(tx)["held_entries"] == 0)
    assert owner.calls == 0
    # The peer no longer needs a terminal result, and its grace period
    # has elapsed while the sender remained active.
    time.sleep(1.05)
    assert tx.close(0.5) == "clean"
    assert _report(tx)["awaiting_status"] == 0
