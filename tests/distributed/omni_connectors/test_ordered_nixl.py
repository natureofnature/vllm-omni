# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered NIXL tests use real Rust worker, control sockets and a copying SDK double."""

import asyncio
import hashlib
import socket
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors import test_native_nixl as device
from tests.distributed.omni_connectors import test_ordered_stores as stores
from tests.helpers.runtime import get_open_port

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
native = stores.native
setup = stores.setup
NIXL = "NixlConnector"


@pytest.fixture
def sdk(monkeypatch, native):
    if getattr(native, "NATIVE_NIXL_ORDERED_API_VERSION", None) != 1:
        pytest.skip("requires --features control-zmq")
    monkeypatch.setattr(device.NixlConnector, "__init__", device._deny)
    return device._sdk(monkeypatch)


def _edge(source=0, **extra):
    # Automatic selection may bind a non-loopback interface. Probe all
    # interfaces before handing the chosen fixed port to the worker.
    if "zmq_port" not in extra:
        extra["zmq_port"] = get_open_port("0.0.0.0") - source
    extra.setdefault("host", device.HOST)
    extra.setdefault("metadata_query_timeout_ms", 500)
    return stores._edge(source, NIXL, **extra)


def _authorize(tx, rx):
    receipt = tx.providers()["outbound"]["bound"]
    rx.authorize_peer(receipt)
    return receipt


@pytest.mark.parametrize("reverse", [False, True])
def test_ordered_talker_binds_both_edges_and_decodes_once(setup, sdk, native, reverse):
    start, _, _ = setup
    first, second = _edge(), _edge(1)
    while abs(first["extra"]["zmq_port"] - second["extra"]["zmq_port"] - 1) <= 100:
        second = _edge(1)
    if reverse:
        decoder, _ = start(2, rx=second)
        talker, _ = start(1, rx=first, tx=second)
        tx, _ = start(0, tx=first)
    else:
        tx, _ = start(0, tx=first)
        talker, _ = start(1, rx=first, tx=second)
        decoder, _ = start(2, rx=second)
    left = _authorize(tx, talker)
    right = _authorize(talker, decoder)
    assert left["zmq_port"] == first["extra"]["zmq_port"]
    assert right["zmq_port"] == second["extra"]["zmq_port"] + 1
    assert left["incarnation"] != right["incarnation"]
    talker.register("r", "r", 2)
    decoder.register("r", "r")
    stores._eventually(lambda: talker.providers()["inbound"]["misses"] > 0)
    tensor = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    feature = native.encode_payload({"feature": tensor, "meta": {"finished": True}})
    assert stores._send(tx, data=feature) == [("delivered", None)]
    stores._eventually(lambda: talker.peek("r") is not None)
    assert torch.equal(talker.pop("r")["feature"], tensor)
    audio = native.encode_payload({"codes": {"audio": [3, 4]}, "meta": {"finished": True}})
    assert stores._send(talker, data=audio, stage=1) == [("delivered", None)]
    stores._eventually(lambda: decoder.peek("r") is not None)
    assert decoder.pop("r")["codes"]["audio"] == [3, 4]
    assert talker.counters()["decoded"] == talker.counters()["sent"] == 1
    assert decoder.counters()["decoded"] == 1
    stores._eventually(lambda: all(not agent.registered for agent in sdk.agents))


def test_pinned_receipt_required_before_credit_and_sealed_after(setup, sdk):
    start, _, _ = setup
    edge = _edge(host="auto")
    receiver, _ = start(1, rx=edge)
    sender, _ = start(0, tx=edge)
    receipt = sender.providers()["outbound"]["bound"]
    assert receipt["host"] not in ("auto", "0.0.0.0", "*", "")
    assert receipt["purpose"] == "request_forwarding" and receipt["rank"] == 0
    assert len(receipt["incarnation"]) == 32
    assert receipt["provider"] == NIXL
    with pytest.raises(RuntimeError, match="authorized"):
        receiver.register("r", "r")
    with pytest.raises(RuntimeError, match="authorized"):
        receiver.activate("r", "r")
    assert receiver.counters()["active"] == 0
    for field, bad in (
        ("source", 1),
        ("target", 2),
        ("purpose", "kv_transfer"),
        ("rank", 1),
        ("replica_id", 1),
        ("provider", stores.MC),
        ("scope", "other"),
        ("host", "*"),
        ("zmq_port", receipt["zmq_port"] + 1),
        ("incarnation", "invalid"),
    ):
        with pytest.raises(ValueError):
            receiver.authorize_peer({**receipt, field: bad})
    receiver.authorize_peer(receipt)
    receiver.authorize_peer(receipt.copy())
    for field, bad in (("incarnation", uuid.uuid4().hex), ("host", "example.invalid")):
        with pytest.raises(ValueError):
            receiver.authorize_peer({**receipt, field: bad})
    assert receiver.providers()["inbound"]["submitted"] == 0
    assert not any(agent.registered for agent in sdk.agents)


def test_receiver_rejects_restarted_producer_without_claim(setup, sdk, native):
    start, _, _ = setup
    edge = _edge()
    tx, _ = start(0, tx=edge)
    rx, _ = start(1, rx=edge)
    bound = _authorize(tx, rx)
    assert tx.close(2) == "clean"
    other, _ = start(0, tx=edge)
    new = other.providers()["outbound"]["bound"]
    assert bound["incarnation"] != new["incarnation"]
    with pytest.raises(ValueError):
        rx.authorize_peer(new)
    data = native.encode_payload({"feature": torch.tensor([1]), "meta": {"finished": True}})
    assert stores._send(other, data=data) == [("delivered", None)]
    rx.register("r", "r", 12)
    stores._eventually(lambda: rx.counters()["recv_errors"] == 1)
    assert rx.providers()["inbound"]["sdk_calls"] == 1
    assert not any(agent.handles for agent in sdk.agents)
    other.release("r")
    assert other.retire("r", other.epoch("r"))
    stores._eventually(lambda: all(not agent.registered for agent in sdk.agents))


def test_full_inputs_rejection_retains_no_registration_or_credit(setup, sdk, native):
    start, _, _ = setup
    spec = _edge(1)
    tx, _ = start(1, tx=spec, streaming=False)
    rx, _ = start(2, rx=spec, streaming=False)
    _authorize(tx, rx)
    payload = {"codes": {"audio": [10, 11]}}
    good = native.encode_payload({"engine_inputs": payload})
    assert stores._send(tx, data=good, stage=1) == [("delivered", None)]
    assert stores._send(tx, key="bad", data=b"\xc1", stage=1) == [("delivered", None)]
    rx.register("r", "r")
    rx.register("bad", "bad", 13)
    stores._eventually(lambda: rx.counters()["received"] == rx.counters()["recv_errors"] == 1)
    assert rx.drain()[4]["bad"][0] == 13
    assert rx.peek("r") is None and set(rx.full_inputs()) == {"r"}
    assert rx.full_inputs() is None and rx.pop("r") == payload
    assert rx.providers()["inbound"]["sdk_calls"] == 2
    stores._eventually(lambda: all(not agent.registered for agent in sdk.agents))


def test_actual_worker_contact_handoff_to_native_diffusion_endpoint(setup, sdk, native):
    start, _, _ = setup
    scope = uuid.uuid4().hex
    tx, _ = start(0, tx=_edge(host="auto"), scope=scope)
    report = tx.providers()["outbound"]
    contact = report["bound"]
    assert contact["rank"] == contact["replica_id"] == 0
    assert contact["scope"] == scope and contact["provider"] == NIXL
    metadata = {
        "source_host": contact["host"],
        "source_port": contact["zmq_port"],
        "ordered_incarnation": contact["incarnation"],
        "ordered_identity": report["shared_sha256"],
    }
    payload = {"feature": torch.arange(3, dtype=torch.bfloat16), "meta": {"finished": True}}
    assert stores._send(tx, data=native.encode_payload(payload)) == [("delivered", None)]
    digest = hashlib.sha256(len(scope).to_bytes(8, "little") + scope.encode() + b"r_0_0")
    key = f"omni_{digest.hexdigest()}@0_1"
    with native.NativeEndpoint(NIXL, {"role": "receiver", "metadata_query_timeout_ms": 500}) as rx:
        with pytest.raises(ValueError, match="restarted"):
            rx.verify_ordered_source({**contact, "incarnation": uuid.uuid4().hex}, report["shared_sha256"])
        rx.verify_ordered_source(contact, report["shared_sha256"])
        with pytest.raises(ValueError, match="restarted"):
            rx.get("0", "1", key, {**metadata, "ordered_incarnation": uuid.uuid4().hex})
        assert not any(agent.handles for agent in sdk.agents)
        decoded, _ = rx.get("0", "1", key, metadata)
        torch.testing.assert_close(decoded["feature"], payload["feature"])
    stores._eventually(lambda: all(not agent.registered for agent in sdk.agents))


@pytest.mark.parametrize("method", ["authorize_omni_connector_peer", "authorize_ordered_stage_source"])
@pytest.mark.asyncio
async def test_external_rpc_cannot_mint_authority(monkeypatch, method):
    from vllm_omni.engine.messages import CollectiveRPCRequestMessage
    from vllm_omni.engine.orchestrator import Orchestrator

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    pool = SimpleNamespace(stage_id=0, stage_type="llm", live_replica_ids=lambda: [0], collective_rpc=device._deny)
    engine = SimpleNamespace(stage_pools=[pool], num_stages=1, weight_sharing=None, rpc_async_queue=asyncio.Queue())
    command = CollectiveRPCRequestMessage(rpc_id="request", method=method, stage_ids=[0], args=({},), kwargs={})
    await Orchestrator._handle_collective_rpc(engine, command)
    result = await engine.rpc_async_queue.get()
    assert result.stage_ids == [0] and result.results[0]["supported"] is False
    assert "engine-only" in result.results[0]["error"]


@pytest.mark.parametrize("action", ["cancel", "expire", "close"])
def test_queued_frame_revoked_before_sdk_and_stream_gap_fenced(setup, sdk, monkeypatch, action):
    start, _, _ = setup
    tx, _ = start(0, tx=_edge(), delivery_timeout_s=3, rust_send_slots=3)
    entered, resume = threading.Event(), threading.Event()
    original = torch.frombuffer

    def delay(*args, **kwargs):
        if threading.current_thread().name == "omni-sdk-0-outbound":
            entered.set()
            assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "frombuffer", delay)
    epoch = tx.activate("a", "a")
    limit = time.monotonic() + 0.4 if action == "expire" else None
    items = [("a", epoch, "a_0_0", b"first", limit), ("a", epoch, "a_0_1", b"next", None)]
    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(tx.deliver, items)
        try:
            assert entered.wait(2)
            if action == "cancel":
                assert tx.cancel("a", epoch)
            elif action == "close":
                closing = pool.submit(tx.close, 4)
            first, second = future.result(timeout=2)
            assert first[0] == ("failed" if action == "expire" else "skipped")
            assert second == ("skipped", None)
            assert not any(agent.registered for agent in sdk.agents)
            assert tx.providers()["outbound"]["sdk_calls"] == 0
        finally:
            resume.set()
        if action == "close":
            assert closing.result(timeout=4) == "clean"
            return
    stores._eventually(lambda: not tx.providers()["outbound"]["in_flight"])
    assert tx.providers()["outbound"]["sdk_calls"] == 0
    assert stores._send(tx, key="sibling") == [("delivered", None)]


@pytest.mark.parametrize("action", ["cancel", "expire", "close"])
def test_registration_race_never_publishes_after_revocation(setup, sdk, monkeypatch, action):
    start, _, _ = setup
    tx, _ = start(0, tx=_edge(), delivery_timeout_s=3, failure=action != "cancel")
    entered, resume = threading.Event(), threading.Event()
    sender = sdk.agents[0]
    original = sender.register_memory

    def slow_register(*args, **kwargs):
        original(*args, **kwargs)
        entered.set()
        assert resume.wait(5)

    monkeypatch.setattr(sender, "register_memory", slow_register)
    epoch = tx.activate("r", "r")
    limit = time.monotonic() + 0.4 if action == "expire" else None
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(tx.deliver, [("r", epoch, "r_0_0", b"frame", limit)])
        try:
            assert entered.wait(2)
            assert sender.registered
            if action == "cancel":
                assert tx.cancel("r", epoch)
                assert tx.retire("r", epoch)
            elif action == "expire":
                with pytest.raises(RuntimeError, match="quarantined"):
                    future.result(timeout=2)
                assert sender.registered
            else:
                assert tx.close(0.05) == "quarantined"
        finally:
            resume.set()
        if action == "cancel":
            assert future.result(timeout=2)[0][0] == "skipped"
        elif action == "close":
            with pytest.raises(RuntimeError, match="quarantined"):
                future.result(timeout=2)
    stores._eventually(lambda: not sender.registered)
    assert sender.calls.count("deregister") == 1
    assert tx.providers()["outbound"]["successes"] == 0


@pytest.mark.parametrize("action", ["cancel", "expire", "close"])
def test_pending_dma_keeps_both_registrations_until_terminal(setup, sdk, native, action):
    start, _, _ = setup
    spec = _edge(transfer_timeout_s=0.4 if action == "expire" else 4)
    source, _ = start(0, tx=spec)
    reader, _ = start(1, rx=spec, failure=action == "close")
    _authorize(source, reader)
    tx, rx = sdk.agents
    rx.gate.clear()
    try:
        payload = native.encode_payload({"feature": torch.ones(1), "meta": {"finished": True}})
        assert stores._send(source, data=payload) == [("delivered", None)]
        epoch = reader.register("r", "r")
        assert rx.started.wait(2)
        source.release("r")
        assert source.retire("r", source.epoch("r"))
        if action == "cancel":
            assert reader.cancel("r", epoch)
            stores._eventually(lambda: reader.providers()["inbound"]["abandoned"] == 1)
        elif action == "close":
            assert reader.close(0.05) == "quarantined"
        else:
            stores._eventually(lambda: reader.counters()["recv_errors"] == 1)
        assert tx.registered and rx.registered
        assert rx.handles and not rx.released and reader.peek("r") is None
    finally:
        rx.gate.set()
    stores._eventually(lambda: not tx.registered and not rx.registered)
    assert rx.released == [0] and reader.peek("r") is None


def test_memory_pressure_waits_for_capacity_without_exhausting_retries(setup, sdk):
    start, _, _ = setup
    sender, _ = start(0, tx=_edge(max_pending_transfers=1), max_send_retries=0, delivery_timeout_s=3)
    assert stores._send(sender, key="first") == [("delivered", None)]
    assert sdk.agents[0].registered
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(stores._send, sender, "second")
        stores._eventually(lambda: sender.counters()["submitted"] == 2)
        with pytest.raises(TimeoutError):
            waiting.result(timeout=0.075)
        assert sender.providers()["outbound"]["sdk_calls"] == 1
        sender.release("first")
        sender.retire("first", sender.epoch("first"))
        assert waiting.result(timeout=2) == [("delivered", None)]
    assert sender.providers()["outbound"]["sdk_calls"] == 2


@pytest.mark.parametrize("fault", ["lost_get", "lost_ack", "corrupt"])
def test_ordered_claim_fault_reaps_exactly_once_without_reclaim(setup, sdk, native, fault):
    start, _, _ = setup
    scope = uuid.uuid4().hex
    producer, _ = start(0, tx=_edge(), scope=scope)
    report = producer.providers()["outbound"]
    bound = report["bound"]
    data = native.encode_payload({"meta": {"finished": True}})
    assert stores._send(producer, data=data) == [("delivered", None)]
    digest = hashlib.sha256(len(scope).to_bytes(8, "little") + scope.encode() + b"r_0_0")
    key = f"omni_{digest.hexdigest()}@0_1"
    with device._relay(bound["zmq_port"], **{fault: True}) as relay:
        meta = {
            "source_host": device.HOST,
            "source_port": relay.port,
            "ordered_identity": report["shared_sha256"],
            "ordered_incarnation": bound["incarnation"],
        }
        extra = dict(role="receiver", metadata_query_timeout_ms=300, handshake_timeout_ms=250)
        with native.NativeEndpoint(NIXL, extra) as rx:
            if fault == "lost_ack":
                assert rx.get("0", "1", key, meta)[0]["meta"]["finished"] is True
                stores._eventually(lambda: len(relay.acks) >= 2)
            else:
                with pytest.raises(device.PermanentTransferError):
                    rx.get("0", "1", key, meta)
                assert not sdk.agents[1].handles
            stores._eventually(lambda: relay.acks and not sdk.agents[0].registered and not rx.health()["pending_reads"])
            assert len(relay.claims) == 1
            assert all(ack == relay.claims[0] for ack in relay.acks)


@pytest.mark.parametrize("first,second", [(NIXL, NIXL), (NIXL, stores.YR), (stores.SHM, NIXL)])
@pytest.mark.asyncio
async def test_worker_coverage_carries_actual_bound_receipts(setup, sdk, monkeypatch, first, second):
    from contextlib import ExitStack

    from tests.worker.test_rust_full import _config, _plane
    from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec
    from vllm_omni.worker.mixins import OmniWorkerMixin
    from vllm_omni.worker.rust_full import verify_rust_full_stages

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    scope = uuid.uuid4().hex
    pending = []
    ports = [get_open_port("0.0.0.0"), get_open_port("0.0.0.0")]
    while abs(ports[0] - ports[1]) < 110:
        ports[1] = get_open_port("0.0.0.0")

    def spec(name, i):
        extra: dict[str, object] = {"codec_chunk_frames": 1}
        if name == NIXL:
            extra.update(host="auto", zmq_port=ports[i] - i, metadata_query_timeout_ms=300)
        if name == stores.SHM:
            extra["atomic_chunk_shm"] = True
        return {"name": name, "extra": extra}

    config = {
        "connectors": {"left": spec(first, 0), "right": spec(second, 1)},
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "left"}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": "left"}, "output_connectors": {"to_stage_2": "right"}},
            {"stage_id": 2, "input_connectors": {"from_stage_1": "right"}},
        ],
    }
    transfer = load_omni_transfer_config(config_dict=config, deployment_scope=scope)
    with ExitStack() as stack:
        pools = []
        for stage in range(3):
            cfg = _config(stage, scope)
            projected = get_stage_connector_spec(transfer, stage, True)
            projected["extra"]["stage_id"] = stage
            cfg.model_config.stage_connector_config = projected
            plane = _plane(cfg, stack)
            plane.set_omni_connector_output_sink(lambda output: None)
            worker = SimpleNamespace(model_runner=SimpleNamespace(_omni_data_plane=plane))

            async def rpc(*, replica_id, method, timeout, args=(), worker=worker):
                assert replica_id == 0 and timeout <= 30
                if method == "authorize_omni_connector_peer":
                    pending.append(args[0])
                return [getattr(OmniWorkerMixin, method)(worker, *args)]

            pools.append(
                SimpleNamespace(
                    stage_type="llm",
                    stage_vllm_config=cfg,
                    collective_rpc=rpc,
                    live_replica_ids=lambda: [0],
                    stage_client=SimpleNamespace(
                        engine_input_source=[stage - 1] if stage else [], custom_process_input_func=None
                    ),
                )
            )
        await verify_rust_full_stages(pools)
        assert [v["zmq_port"] for v in pending] == [p for p, n in zip(ports, [first, second]) if n == NIXL]
        assert all(r["scope"] == scope and r["host"] != "auto" for r in pending)


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_receiver_rechecks_authority_after_sdk_preparation(setup, sdk, native, monkeypatch, action):
    start, _, _ = setup
    spec = _edge()
    tx, _ = start(0, tx=spec)
    rx, _ = start(1, rx=spec, failure=action == "close")
    _authorize(tx, rx)
    assert stores._send(tx, data=native.encode_payload({"meta": {"finished": True}})) == [("delivered", None)]
    source, reader = sdk.agents
    entered, resume = threading.Event(), threading.Event()
    prepare = reader.make_prepped_xfer

    def blocked(*args, **kwargs):
        result = prepare(*args, **kwargs)
        entered.set()
        assert resume.wait(4)
        return result

    monkeypatch.setattr(reader, "make_prepped_xfer", blocked)
    try:
        epoch = rx.register("r", "r")
        assert entered.wait(2)
        assert reader.registered and source.registered
        if action == "cancel":
            assert rx.cancel("r", epoch)
        else:
            assert rx.close(0.03) == "quarantined"
    finally:
        resume.set()
    stores._eventually(lambda: not reader.registered and not source.registered)
    assert not reader.started.is_set()
    assert reader.released == [0]
    assert rx.peek("r") is None


@pytest.mark.parametrize(
    "extra",
    [
        {"zmq_port": 0},
        {"zmq_port": 65535},
        {"sender_host": "*", "sender_zmq_port": 32000},
        {"sender_host": "0.0.0.0", "sender_zmq_port": 32000},
        {"host": "*"},
        {"memory_type": "VRAM"},
        {"receive_device": "cuda:0"},
        {"atomic_chunk_shm": False},
        {"sender_host": "192.0.2.1", "sender_zmq_port": 32000},
        {"sender_host": device.HOST, "sender_zmq_port": 32001},
    ],
)
def test_invalid_ordered_device_projection_never_opens_sdk(native, sdk, extra):
    options = {"host": device.HOST, "zmq_port": 31999, **extra}
    links = {"outbound": _edge(1, **options)}
    with pytest.raises(ValueError):
        native.Endpoint(1, "ar", True, {"wakeup_scope": "deployment", "runtime_links": links}, 1)
    assert not sdk.agents


@pytest.mark.parametrize("delta", [0, 100, -100])
def test_talker_rejects_overlapping_projected_ports_before_open(native, sdk, delta):
    inbound = _edge(0, zmq_port=32000)
    outbound = _edge(1, zmq_port=31999 + delta)
    links = {"inbound": inbound, "outbound": outbound}
    with pytest.raises(ValueError, match="overlapping"):
        native.Endpoint(1, "ar", True, {"wakeup_scope": "deployment", "runtime_links": links}, 1)
    assert not sdk.agents


def test_idle_sender_fault_seals_lane_and_wakes_waiters(setup, sdk):
    start, _, _ = setup
    tx, errors = start(0, tx=_edge(), failure=True)
    assert stores._send(tx) == [("delivered", None)]
    agent = sdk.agents[0]
    agent.fault = "deregister"
    tx.release("r")
    assert tx.retire("r", tx.epoch("r"))
    stores._eventually(lambda: tx.providers()["outbound"]["failed"] == 1)
    with pytest.raises(RuntimeError):
        tx.check()
    stores._eventually(lambda: tx.providers()["outbound"]["stopped"] == 1)
    assert tx.close(0.5) == "quarantined"
    assert agent.registered and agent.calls.count("deregister") == 1
    assert tx.providers()["outbound"]["joined"] == 0


def test_ordered_teardown_keeps_direct_kv_driver_alive(setup, sdk, native):
    start, _, _ = setup
    with native.NativeEndpoint(NIXL, {"host": device.HOST, "role": "sender", "zmq_port": 0}) as kv:
        value = torch.arange(8)
        ok, _, metadata = kv.put("0", "1", "kv", value)
        assert ok and sdk.agents[0].registered
        sender, _ = start(0, tx=_edge())
        assert stores._send(sender) == [("delivered", None)]
        assert sender.close(3) == "clean"
        assert sdk.agents[0].registered and not sdk.agents[1].registered
        with native.NativeEndpoint(NIXL, {"role": "receiver", "metadata_query_timeout_ms": 500}) as rx:
            restored, _ = rx.get("0", "1", "kv", metadata)
            torch.testing.assert_close(restored, value)
    stores._eventually(lambda: all(not agent.registered for agent in sdk.agents))


def test_ordered_nixl_requires_rank_zero_and_explicit_base(native, sdk, monkeypatch):
    edge = _edge()
    spec = {"wakeup_scope": "s", "runtime_links": {"outbound": edge}}
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "1")
    with pytest.raises(ValueError, match="replica"):
        native.Endpoint(0, "ar", True, spec, 1)
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    del edge["extra"]["zmq_port"]
    with pytest.raises(ValueError):
        native.Endpoint(0, "ar", True, spec, 1)
    assert not sdk.agents


def test_split_binding_and_advertised_host_rejected_during_projection(sdk, native):
    edge = _edge(host="127.0.0.1", sender_host="localhost", sender_zmq_port=32170, zmq_port=32170)
    for stage, direction in ((0, "outbound"), (1, "inbound")):
        with pytest.raises(ValueError, match="sender_host"):
            native.describe_runtime_links(stage, "test", {direction: edge})
    assert not sdk.agents


def test_failed_handshake_requires_fresh_receiver(setup, sdk):
    start, _, _ = setup
    edge = _edge()
    tx, _ = start(0, tx=edge)
    rx, _ = start(1, rx=edge)
    stale = {**tx.providers()["outbound"]["bound"], "incarnation": uuid.uuid4().hex}
    with pytest.raises(ValueError):
        rx.authorize_peer(stale)
    with pytest.raises(ValueError, match="fresh endpoint"):
        rx.authorize_peer(stale)


@pytest.mark.parametrize("next_req", ["r", "sibling"])
def test_pending_ack_reuse_waits_before_claim_and_cancellation_frees_the_host(setup, sdk, native, next_req):
    start, _, _ = setup
    edge = _edge(host="auto", handshake_timeout_ms=300)
    tx, _ = start(0, tx=edge)
    edge["extra"]["max_pending_transfers"] = 1
    rx, _ = start(1, rx=edge)
    bound = tx.providers()["outbound"]["bound"]
    listener = "127.0.0.2" if bound["host"] == "127.0.0.1" else "127.0.0.1"
    resume = threading.Event()
    with device._relay(bound["zmq_port"], listener=listener, upstream_host=bound["host"], blackhole=resume) as relay:
        rx.authorize_peer({**bound, "host": listener})
        try:
            data = native.encode_payload({"value": 1, "meta": {"finished": True}})
            assert stores._send(tx, data=data) == [("delivered", None)]
            first = rx.register("r", "r")
            stores._eventually(lambda: rx.peek("r") is not None)
            assert rx.pop("r")["value"] == 1
            assert rx.cancel("r", first) and rx.retire("r", first)
            assert tx.retire("r", tx.epoch("r"))
            stores._eventually(lambda: len(relay.acks) >= 2)
            assert stores._send(
                tx, key=next_req, data=native.encode_payload({"value": 2, "meta": {"finished": True}})
            ) == [("delivered", None)]
            calls = rx.providers()["inbound"]["sdk_calls"]
            second = rx.register(next_req, next_req)
            stores._eventually(
                lambda: rx.providers()["inbound"]["sdk_calls"] >= calls + 2 or rx.counters()["recv_errors"]
            )
            assert rx.counters()["recv_errors"] == 0 and len(relay.claims) == 1
            assert rx.cancel(next_req, second) and rx.retire(next_req, second)
            stores._eventually(lambda: rx.providers()["inbound"]["in_flight"] == 0)
            third = rx.register(next_req, next_req)
            assert third > second
        finally:
            resume.set()
        stores._eventually(lambda: rx.peek(next_req) is not None)
        assert rx.pop(next_req)["value"] == 2
        assert rx.counters()["recv_errors"] == 0
        assert len(relay.claims) == 2 and relay.claims[0]["generation"] != relay.claims[1]["generation"]


@pytest.mark.parametrize("release", [True, False])
@pytest.mark.parametrize("limit", [1, 4])
def test_sender_reuse_with_done_blocked_before_producer(setup, sdk, native, release, limit):
    start, _, _ = setup
    edge = _edge(host="auto", handshake_timeout_ms=300, max_pending_transfers=limit)
    tx, _ = start(0, tx=edge, max_send_retries=0, delivery_timeout_s=3)
    rx, _ = start(1, rx=edge)
    bound = tx.providers()["outbound"]["bound"]
    listener = "127.0.0.2" if bound["host"] == device.HOST else device.HOST
    resume = threading.Event()
    with device._relay(bound["zmq_port"], listener=listener, upstream_host=bound["host"], hold_done=resume) as relay:
        rx.authorize_peer({**bound, "host": listener})
        first = native.encode_payload({"value": 1, "meta": {"finished": True}})
        second = native.encode_payload({"value": 2, "meta": {"finished": True}})
        assert stores._send(tx, data=first) == [("delivered", None)]
        epoch = rx.register("r", "r")
        stores._eventually(lambda: rx.peek("r") is not None)
        assert rx.pop("r")["value"] == 1
        assert rx.cancel("r", epoch) and rx.retire("r", epoch)
        if release:
            tx.release("r")
        assert tx.retire("r", tx.epoch("r"))
        stores._eventually(lambda: len(relay.acks) >= 2)
        assert sdk.agents[0].registered
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(stores._send, tx, "r", second)
            try:
                stores._eventually(lambda: tx.counters()["submitted"] == 2)
                if release:
                    with pytest.raises(TimeoutError):
                        waiting.result(timeout=0.08)
                else:
                    status, reason = waiting.result(timeout=1)[0]
                    assert status == "failed" and "permanent" in reason
                assert tx.providers()["outbound"]["sdk_calls"] == 1
                assert sdk.agents[0].registered
            finally:
                resume.set()
            if release:
                assert waiting.result(timeout=2) == [("delivered", None)]
                rx.register("r", "r")
                stores._eventually(lambda: rx.peek("r") is not None)
                assert rx.pop("r")["value"] == 2
                assert relay.claims[0]["generation"] != relay.claims[1]["generation"]
            stores._eventually(lambda: not sdk.agents[0].registered)


def test_ordered_fixed_listener_conflict_is_fatal(native, sdk):
    with socket.socket() as occupied:
        occupied.bind((device.HOST, 0))
        occupied.listen()
        edge = _edge(zmq_port=occupied.getsockname()[1])
        extra = {"wakeup_scope": "scope", "runtime_links": {"outbound": edge}}
        with pytest.raises(RuntimeError, match="Address already in use"):
            native.Endpoint(0, "ar", True, extra, 1)
