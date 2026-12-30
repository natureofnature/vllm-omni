# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native control and tensor ownership through a deterministic SDK double."""

import contextlib
import ctypes
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch
import zmq

from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import NixlConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
HOST = "127.0.0.1"


class _Agent:
    """Copy only between regions actually registered by the sender and reader."""

    def __init__(self, sdk, name, config):
        assert config["sync_mode"] == "strict"
        self.sdk = sdk
        self.name = name
        self.config = config
        self.registered = []
        self.states = {}
        self.started = threading.Event()
        self.gate = threading.Event()
        self.gate.set()
        self.fault = None
        self.handles = []
        self.released = []
        self.remotes = []
        self.removed = []
        self.calls = []

    def get_reg_descs(self, regions, memory):
        assert memory == "DRAM" and regions
        assert all(len(r) == 4 and r[0] > 0 and r[1] > 0 and r[2] == 0 for r in regions)
        return tuple(tuple(r[:3]) for r in regions)

    def register_memory(self, descs, backends):
        assert backends == self.config.get("backends", ["UCX"])
        self.registered.append(descs)
        if self.fault == "register":
            raise RuntimeError("after registration")

    def deregister_memory(self, descs):
        self.calls.append("deregister")
        if self.fault == "deregister":
            raise RuntimeError("deregistration uncertain")
        self.registered.remove(descs)

    def get_agent_metadata(self):
        return msgspec.msgpack.encode({"name": self.name, "regions": self.registered})

    def add_remote_agent(self, metadata):
        remote = msgspec.msgpack.decode(metadata)["name"]
        self.remotes.append(remote)
        return remote

    def remove_remote_agent(self, name):
        self.removed.append(name)
        self.remotes.remove(name)
        if self.fault == "remove":
            raise RuntimeError("remote removal uncertain")

    def get_xfer_descs(self, regions, memory):
        assert memory == "DRAM"
        return regions

    def prep_xfer_dlist(self, agent, descs):
        assert agent in self.remotes or agent == "NIXL_INIT_AGENT"
        return descs

    def make_prepped_xfer(self, operation, local, ids, remote, remote_ids):
        assert operation == "READ" and ids == remote_ids == list(range(len(local)))
        handle = len(self.handles)
        self.handles.append(list(zip(local, remote, strict=True)))
        return handle

    def transfer(self, handle):
        for dest, source in self.handles[handle]:
            assert any(dest in group for group in self.registered)
            assert any(source in group for agent in self.sdk.agents for group in agent.registered)
            assert dest[1] == source[1] > 0
            ctypes.memmove(dest[0], source[0], source[1])
        self.started.set()

    def check_xfer_state(self, handle):
        assert handle not in self.released
        if self.fault == "poll":
            raise RuntimeError("poll failed")
        if self.fault == "err":
            return "ERR"
        return self.states.get(handle, "DONE" if self.gate.is_set() else "PROC")

    def release_xfer_handle(self, handle):
        assert handle not in self.released
        self.released.append(handle)
        if self.fault == "release":
            raise RuntimeError("release uncertain")

    def release_dlist_handle(self, handle):
        self.calls.append("dlist")
        if self.fault == "dlist":
            raise RuntimeError("list release uncertain")


def _sdk(monkeypatch):
    api = ModuleType("vllm.distributed.nixl_utils")
    sdk = SimpleNamespace(agents=[])

    def create(name, options):
        agent = _Agent(sdk, name, options)
        sdk.agents.append(agent)
        return agent

    def config(**options):
        return options

    config.__module__ = api.__name__
    api.NixlWrapper = create  # type: ignore[attr-defined]
    api.nixl_agent_config = config  # type: ignore[attr-defined]
    api.nixl_thread_sync_t = SimpleNamespace(NIXL_THREAD_SYNC_STRICT="strict")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, api.__name__, api)
    return sdk


@pytest.fixture
def sdk(monkeypatch):
    native = pytest.importorskip("_omni_shm")
    if getattr(native, "NATIVE_NIXL_API_VERSION", None) != 1:
        pytest.skip("requires --features control-zmq")
    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_BACKEND", raising=False)
    return _sdk(monkeypatch)


def _open(rust=True, role="sender", **options):
    extra = {"role": role, "host": HOST, "metadata_query_timeout_ms": 500, **options}
    if not rust:
        return NixlConnector(extra)
    return OmniConnectorFactory.create_connector(ConnectorSpec("NixlConnector", {"implementation": "rust", **extra}))


def _wait(predicate, timeout=3):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= end:
            pytest.fail("NIXL state failed to settle")
        time.sleep(0.005)


def _deny(*args, **kwargs):
    pytest.fail("native endpoint reached Python NixlConnector or OmniSerde")


@contextlib.contextmanager
def _pair(src=True, dst=True, **options):
    tx = _open(src, **options)
    try:
        info = tx.get_connection_info()
        rx = _open(dst, role="receiver", sender_host=info["host"], sender_zmq_port=info["zmq_port"])
        try:
            yield tx, rx
        finally:
            rx.close()
            if dst:
                assert rx.drain(timeout=2)
    finally:
        tx.close()
        if src:
            assert tx.drain(timeout=2)


@pytest.mark.parametrize("src", [True, False])
@pytest.mark.parametrize("dst", [True, False])
@pytest.mark.parametrize("direct", [True, False])
def test_reference_interop_and_fresh_id_after_miss(sdk, src, dst, direct):
    with _pair(src, dst) as (tx, rx):
        assert rx.get("0", "1", "k") is None
        payload = torch.arange(12, dtype=torch.bfloat16)
        data = {"parts": (torch.empty(0, 2), payload[::2], payload[1::2]), "v": 9}
        ok, size, receipt = tx.put("0", "1", "k", data)
        assert ok and size and receipt["generation"]
        payload.zero_()
        result, n = rx.get("0", "1", "k", receipt if direct else None)
        assert n == size and result["v"] == 9
        empty, even, odd = result["parts"]
        assert empty.shape == (0, 2)
        assert even.tolist() == [0, 2, 4, 6, 8, 10]
        assert odd.tolist() == [1, 3, 5, 7, 9, 11]
        assert rx.get("0", "1", "k", receipt) is None
        _wait(lambda: not sdk.agents[0].registered)


def test_native_no_reference_paths_and_sender_also_reads(sdk, monkeypatch):
    monkeypatch.setattr(NixlConnector, "__init__", _deny)
    for name in ("serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, _deny, raising=False)
    with contextlib.closing(_open()) as source, contextlib.closing(_open()) as middle:
        info = source.get_connection_info()
        assert source.supports_raw_data
        assert middle.backend == "rust"
        assert middle.put("1", "2", "outgoing", torch.tensor(5))[0]
        expected = {"prompt": [1, 3, 7], "attention": {"token": b"opaque"}}
        _, _, md = source.put("0", "1", "incoming", expected)
        handle = {"generation": md["generation"], "source_host": info["host"], "source_port": info["zmq_port"]}
        assert middle.get("0", "1", "incoming", handle)[0] == expected
        source.update_sender_info(**{"sender_host": HOST, "sender_zmq_port": middle.get_connection_info()["zmq_port"]})
        assert source.get("1", "2", "outgoing")[0].item() == 5
    assert source.drain(timeout=2) and middle.drain(timeout=2)


@contextlib.contextmanager
def _relay(
    port,
    *,
    lost_get=False,
    lost_ack=False,
    corrupt=False,
    old_discovery=False,
    blackhole=None,
    hold_done=None,
    before_get=None,
    upstream_host=HOST,
    listener=None,
    listen_port=None,
):
    """Delay a DONE before the producer, or drop replies after the peer handles a frame."""
    events = SimpleNamespace(discoveries=[], claims=[], acks=[], failure=None)
    ready = threading.Event()
    stop = threading.Event()

    def run():
        try:
            with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as router, ctx.socket(zmq.REQ) as upstream:
                upstream.setsockopt(zmq.LINGER, 0)
                router.setsockopt(zmq.LINGER, 0)
                if listener is None and listen_port is None:
                    events.port = router.bind_to_random_port(f"tcp://{HOST}")
                else:
                    events.port = listen_port or port
                    router.bind(f"tcp://{listener or HOST}:{events.port}")
                upstream.connect(f"tcp://{upstream_host}:{port}")
                ready.set()
                while not stop.is_set():
                    if not router.poll(20):
                        continue
                    identity, empty, frame = router.recv_multipart()
                    if hold_done is not None and not hold_done.is_set() and frame.startswith(b"nixl_xfer_done"):
                        events.acks.append(msgspec.msgpack.decode(frame[len(b"nixl_xfer_done") :]))
                        continue
                    if (
                        before_get
                        and frame.startswith(b"nixl_get_meta")
                        and "claim_id" in msgspec.msgpack.decode(frame[len(b"nixl_get_meta") :])
                    ):
                        before_get()
                    upstream.send(frame)
                    assert upstream.poll(2000)
                    response = upstream.recv()
                    if frame.startswith(b"omni_nixl_ordered_v1\0"):
                        router.send_multipart([identity, empty, response])
                        continue
                    if frame.startswith(b"nixl_get_meta"):
                        query = msgspec.msgpack.decode(frame[len(b"nixl_get_meta") :])
                        if old_discovery and "size" in query:
                            response = b"nixl_meta_not_found"
                        if "claim_id" in query:
                            events.claims.append(query)
                            if lost_get and len(events.claims) == 1:
                                continue
                            if corrupt:
                                data = msgspec.msgpack.decode(response)
                                data["tensor_specs"][0]["size"] += 1
                                response = msgspec.msgpack.encode(data)
                        else:
                            events.discoveries.append(query)
                    else:
                        assert frame.startswith(b"nixl_xfer_done")
                        events.acks.append(msgspec.msgpack.decode(frame[len(b"nixl_xfer_done") :]))
                        if lost_ack and len(events.acks) == 1:
                            continue
                        if blackhole is not None and not blackhole.is_set():
                            continue
                    router.send_multipart([identity, empty, response])
        except BaseException as exc:
            events.failure = exc
            ready.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert ready.wait(3) and events.failure is None
        yield events
    finally:
        stop.set()
        worker.join(timeout=4)
        assert not worker.is_alive() and events.failure is None


@pytest.mark.parametrize("src", [True, False])
@pytest.mark.parametrize("dst", [True, False])
def test_lost_get_abandon_replays_real_claim_before_exact_done(sdk, src, dst):
    with contextlib.closing(_open(src)) as tx:
        _, _, receipt = tx.put("0", "1", "lost", torch.arange(8))
        with _relay(tx.get_connection_info()["zmq_port"], lost_get=True) as relay:
            with contextlib.closing(
                _open(dst, role="receiver", sender_host=HOST, sender_zmq_port=relay.port, metadata_query_timeout_ms=150)
            ) as rx:
                assert rx.get("0", "1", "lost") is None
                assert len(relay.claims) == 1 and sdk.agents[0].registered
                rx.abandon_get("lost")
                _wait(lambda: not sdk.agents[0].registered)
                assert len(relay.claims) >= 2 and all(q == relay.claims[0] for q in relay.claims)
                assert relay.claims[0]["generation"] == (receipt["generation"] if src and dst else None)
                assert not sdk.agents[1].handles
                if dst:
                    assert relay.acks[-1]["generation"] == receipt["generation"]
                    assert relay.acks[-1]["claim_id"] == relay.claims[0]["claim_id"]
    if src:
        assert tx.drain(timeout=2)
    if dst:
        assert rx.drain(timeout=2)


@pytest.mark.parametrize("corrupt", [True, False])
def test_lost_ack_retries_only_done_and_bad_reply_is_terminal(sdk, corrupt):
    with contextlib.closing(_open()) as tx:
        _, _, receipt = tx.put("0", "1", "k", torch.arange(8))
        with _relay(tx.get_connection_info()["zmq_port"], lost_ack=True, corrupt=corrupt) as relay:
            with contextlib.closing(_open(role="receiver", sender_host=HOST, sender_zmq_port=relay.port)) as rx:
                if corrupt:
                    with pytest.raises(PermanentTransferError):
                        rx.get("0", "1", "k")
                    assert not sdk.agents[1].handles
                else:
                    assert torch.equal(rx.get("0", "1", "k")[0], torch.arange(8))
                _wait(lambda: len(relay.acks) >= 2 and rx.health()["pending_reads"] == 0)
                assert len(relay.claims) == 1
                assert relay.acks[0] == relay.acks[1]
                assert relay.acks[0]["generation"] == receipt["generation"]
    assert tx.drain(timeout=2) and rx.drain(timeout=2)


def test_last_registered_reader_retains_capacity_through_deregistration(sdk, monkeypatch):
    with (
        _pair(max_pending_transfers=1) as (tx, b),
        _relay(tx.get_connection_info()["zmq_port"], lost_ack=True) as relay,
        contextlib.closing(_open(role="receiver", sender_host=HOST, sender_zmq_port=relay.port)) as a,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        owner, reader_b, reader_a = sdk.agents
        retiring, resume = threading.Event(), threading.Event()
        deregister = owner.deregister_memory

        def blocked(desc):
            retiring.set()
            assert resume.wait(5)
            deregister(desc)

        monkeypatch.setattr(owner, "deregister_memory", blocked)
        payload = torch.arange(8)
        ok, size, receipt = tx.put("0", "1", "k", payload)
        assert ok and size == payload.nbytes
        (registered,) = owner.registered
        reader_a.gate.clear()
        reader_b.gate.clear()
        try:
            first = pool.submit(a.get, "0", "1", "k")
            second = pool.submit(b.get, "0", "1", "k", receipt)
            assert reader_a.started.wait(3) and reader_b.started.wait(3)
            assert tx.health()["claims"] == 2
            reader_a.gate.set()
            assert torch.equal(first.result(timeout=3)[0], payload)
            _wait(lambda: len(relay.acks) >= 2 and a.health()["pending_reads"] == 0)
            assert len(relay.claims) == 1 and relay.acks[0] == relay.acks[1]
            assert relay.acks[0]["generation"] == receipt["generation"]
            assert not tx.cleanup("k")
            assert tx.health()["claims"] == 1 and owner.registered == [registered]
            assert not retiring.is_set() and not reader_b.released
            with pytest.raises(RuntimeError, match="capacity"):
                tx.put("0", "1", "next", payload)
            assert a.get("0", "1", "next") is None
            reader_b.gate.set()
            assert torch.equal(second.result(timeout=3)[0], payload)
            assert retiring.wait(3)
            stats = tx.health()
            assert stats["pending_requests"] == stats["claims"] == 0
            assert stats["held_entries"] == 1 and stats["held_bytes"] == size
            assert owner.registered == [registered]
        finally:
            reader_a.gate.set()
            reader_b.gate.set()
            resume.set()
        _wait(lambda: tx.health()["held_entries"] == 0)
        assert owner.calls == ["deregister"] and not owner.registered
        assert not tx.health()["sender_fault"] and not tx.health()["quarantined"]
        assert tx.put("0", "1", "next", payload)[0]
        assert torch.equal(a.get("0", "1", "next")[0], payload)
    assert a.drain(timeout=2)


def test_buffer_normalization_snapshots_aliases_and_struct(sdk):
    class Nested(msgspec.Struct):
        x: tuple[torch.Tensor, torch.Tensor]
        label: str

    with _pair() as (tx, rx):
        vector = torch.arange(8, dtype=torch.float32)
        complex_ = torch.complex(vector, vector)
        tensors = [
            vector,
            vector[::2],
            vector[::2][:1],
            vector[::2][:0],
            torch._neg_view(vector),
            complex_.conj(),
            vector[0],
        ]
        expected = [t.clone() for t in tensors]
        _, _, receipt = tx.put("0", "1", "v", tensors)
        addresses = [r[0] for g in receipt["descriptor_groups"] for r in g["regions"]]
        assert len(addresses) == len(set(addresses)) == len(tensors) - 1
        vector.fill_(-8)
        complex_.fill_(-4)
        actual = rx.get("0", "1", "v")[0]
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert tx.put("0", "1", "empty", Nested((vector[:0], vector), "tag"))[0]
        restored = rx.get("0", "1", "empty")[0]
        assert restored["label"] == "tag" and isinstance(restored["x"], tuple)
        assert restored["x"][0].numel() == 0 and torch.equal(restored["x"][1], vector)
        assert tx.put("0", "1", "empty-raw", torch.empty(0, 2))[1] == 0
        assert rx.get("0", "1", "empty-raw")[0].shape == (0, 2)


@pytest.mark.parametrize("fault", ["proc", "err", "poll"])
def test_deadline_or_sdk_fault_holds_every_reference_until_done(sdk, fault):
    with _pair() as (tx, rx):
        producer, reader = sdk.agents
        reader.gate.clear()
        reader.fault = fault
        tx.put("0", "1", "k", torch.arange(10))
        try:
            with pytest.raises(PermanentTransferError):
                rx.get_with_deadline("0", "1", "k", None, deadline=time.monotonic() + 0.15)
            assert reader.started.is_set()
            assert tx.health()["claims"] == 1 and not tx.cleanup("k")
            assert producer.registered and reader.registered
            assert reader.remotes and not reader.released and not reader.removed
            with pytest.raises(RuntimeError, match="outstanding"):
                rx.get("0", "1", "k")
            assert len(reader.handles) == 1
            tx.close()
            rx.close()
            assert not tx.drain(timeout=0) and not rx.drain(timeout=0)
        finally:
            reader.fault = None
            reader.gate.set()
        _wait(lambda: not reader.registered and not producer.registered)
        assert reader.released == [0] and len(reader.removed) == 1


def test_concurrent_reads_own_independent_remote_registrations(sdk):
    with _pair() as (tx, rx):
        _, reader = sdk.agents
        reader.gate.clear()
        for key in ("a", "b"):
            tx.put("0", "1", key, torch.arange(5))
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                first = pool.submit(rx.get, "0", "1", "a")
                assert reader.started.wait(2)
                second = pool.submit(rx.get, "0", "1", "b")
                assert second.result(timeout=2)[0].tolist() == list(range(5))
                sibling = sdk.agents[-1]
                assert sibling is not reader and sibling.name != reader.name
                assert sibling.released == [0] and len(sibling.removed) == 1
                assert len(reader.remotes) == 1 and not reader.removed
                assert tx.health()["claims"] == 1
                reader.states[0] = "DONE"
                assert first.result(timeout=2)[0].tolist() == list(range(5))
            finally:
                reader.gate.set()
        assert reader.released == [0] and len(reader.removed) == 1


@pytest.mark.parametrize(
    "invalid",
    [
        "size",
        "shape",
        "rank",
        "dtype",
        "duplicate",
        "overflow",
        "missing",
        "length",
        "capacity",
        "kind",
        "agent",
        "bool",
    ],
)
def test_invalid_metadata_never_allocates_or_calls_sdk(sdk, invalid, monkeypatch):
    with _pair() as (tx, rx):
        _, _, receipt = tx.put("0", "1", "key", torch.arange(3))
        receipt.pop("generation")  # explicitly caller-owned metadata
        spec = receipt["tensor_specs"][0]
        group = receipt["descriptor_groups"][0]
        if invalid == "size":
            spec["size"] = 0
        elif invalid == "shape":
            spec["shape"] = [-3]
        elif invalid == "rank":
            spec["shape"] = [3] + [1] * 64
        elif invalid == "dtype":
            spec["dtype"] = "torch.Tensor"
        elif invalid == "duplicate":
            receipt["descriptor_groups"].append(group)
        elif invalid == "overflow":
            group["regions"][0] = ((1 << 64) - 1, 24, 0)
        elif invalid == "missing":
            receipt["descriptor_groups"] = []
        elif invalid == "length":
            group["regions"][0] = (123, 8, 0)
        elif invalid == "capacity":
            spec["shape"] = [1 << 28]
            spec["size"] = receipt["size"] = 1 << 31
            group["regions"][0] = (123, 1 << 31, 0)
        elif invalid == "kind":
            receipt["kind"] = "structured"
        elif invalid == "agent":
            receipt["agent_metadata"] = []
        else:
            group["tensor_indices"][0] = False
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", _deny)
            with pytest.raises(PermanentTransferError):
                rx.get("0", "1", "key", receipt)
        assert rx.health()["unprotected_reads"] == 1
        assert not sdk.agents[1].registered and not sdk.agents[1].handles
        assert tx.cleanup("key")


def test_legacy_direct_regions_and_real_memory_budget(sdk):
    with _pair(max_pinned_bytes=32) as (tx, rx):
        _, _, receipt = tx.put("0", "1", "prefix:a", torch.arange(4))
        with pytest.raises(RuntimeError, match="capacity"):
            tx.put("0", "1", "prefix:b", torch.ones(1))
        receipt.pop("generation")
        group = receipt["descriptor_groups"][0]
        group["regions"] = [r[:3] for r in group["regions"]]
        assert rx.get("0", "1", "prefix:a", receipt)[0].tolist() == list(range(4))
        assert tx.health()["held_bytes"] == 32
        assert tx.cleanup_prefix("prefix:") == 1
        _wait(lambda: tx.health()["held_entries"] == 0)
        assert tx.put("0", "1", "prefix:b", torch.ones(1))[0]


def test_multi_stage_receipts_and_registration_failure_do_not_publish(sdk):
    with _pair() as (tx, rx):
        sdk.agents[0].fault = "register"
        with pytest.raises(RuntimeError, match="after registration"):
            tx.put("0", "1", "k", torch.arange(3))
        assert not sdk.agents[0].registered and tx.health()["held_entries"] == 0
        assert rx.get("0", "1", "k") is None
        sdk.agents[0].fault = None
        _, _, old = tx.put("0", "1", "k", torch.arange(3))
        _, _, new = tx.put("0", "1", "k", torch.arange(7))
        assert rx.get("0", "1", "k", old) is None
        assert rx.get("0", "1", "k", new)[0].tolist() == list(range(7))


def test_expired_deadline_cannot_dispatch(sdk):
    with _pair() as (tx, rx):
        tx.put("0", "1", "deadline", torch.arange(3))
        assert rx.get_with_deadline("0", "1", "deadline", None, deadline=time.monotonic() - 0.1) is None
        assert tx.health()["claims"] == 0
        assert not sdk.agents[1].handles
        assert rx.get("0", "1", "deadline")[0].tolist() == [0, 1, 2]


def _shutdown_probe():
    sdk = _sdk(pytest.MonkeyPatch())
    resources: list[object] = []
    for fault in ("release", "stalled", "deregister"):
        tx = _open()
        info = tx.get_connection_info()
        rx = _open(role="receiver", sender_host=HOST, sender_zmq_port=info["zmq_port"])
        producer, reader = sdk.agents[-2:]
        tx.put("0", "1", "k", torch.arange(3))
        if fault == "deregister":
            producer.fault = "deregister"
            assert tx.cleanup("k")
            _wait(lambda: tx.health()["quarantined"] == 1)
            assert tx.health()["status"] == "unhealthy" and tx.health()["sender_fault"]
            with pytest.raises(RuntimeError, match="source agent quarantined"):
                tx.put("0", "1", "future", torch.arange(2))
            tx.close()
            assert not tx.drain(timeout=0.01) and producer.registered
            assert producer.calls == ["deregister"]
        else:
            reader.fault = fault
            if fault == "stalled":
                reader.gate.clear()
            with pytest.raises(PermanentTransferError):
                rx.get_with_deadline("0", "1", "k", None, deadline=time.monotonic() + 0.4)
            if fault == "release":
                _wait(lambda: not producer.registered)
                assert not tx.health()["claims"] and reader.registered
                rx.close()
                assert rx.health()["quarantined"] == 1
                assert not rx.drain(timeout=0.01)
                assert reader.released == [0]
            else:
                assert tx.health()["claims"] == 1 and reader.registered and producer.registered
                assert not reader.released
        resources.extend((tx, rx))
    print("retained unresolved NIXL resources", flush=True)
    return resources


def test_interpreter_exit_keeps_uncertain_owners(sdk):
    probe = "from tests.distributed.omni_connectors.test_native_nixl import _shutdown_probe; keep = _shutdown_probe()"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=50)
    assert result.returncode == 0, result.stderr[-600:]
    assert "retained unresolved NIXL resources" in result.stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork unavailable")
def test_inherited_endpoint_fails_closed_and_parent_continues(sdk):
    with _pair() as (tx, rx):
        child = os.fork()
        if child == 0:
            try:
                tx.close()
                assert not tx.drain(timeout=0)
                with pytest.raises(RuntimeError, match="fork"):
                    rx.get("0", "1", "child")
            except BaseException:
                os._exit(1)
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        assert tx.put("0", "1", "parent", torch.arange(3))[0]
        assert rx.get("0", "1", "parent")[0].tolist() == [0, 1, 2]


@pytest.mark.parametrize("direction", ["read", "publish"])
def test_blocked_sdk_close_cannot_reclaim_a_live_buffer(sdk, direction, monkeypatch):
    with _pair() as (tx, rx), ThreadPoolExecutor(max_workers=1) as pool:
        producer, reader = sdk.agents
        entered = threading.Event()
        resume = threading.Event()
        target, name = (reader, "transfer") if direction == "read" else (producer, "register_memory")
        original = getattr(target, name)

        def blocked(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert resume.wait(5)
            return result

        monkeypatch.setattr(target, name, blocked)
        try:
            if direction == "read":
                tx.put("0", "1", "k", torch.arange(4))
                future = pool.submit(rx.get_with_deadline, "0", "1", "k", None, deadline=time.monotonic() + 0.3)
                assert entered.wait(2)
                with pytest.raises(PermanentTransferError):
                    future.result(timeout=2)
            else:
                future = pool.submit(tx.put, "0", "1", "k", torch.arange(4))
                assert entered.wait(2)
            started = time.monotonic()
            rx.close()
            tx.close()
            assert time.monotonic() < started + 1
            assert producer.registered and not tx.drain(timeout=0)
            if direction == "read":
                assert reader.registered and not rx.drain(timeout=0)
        finally:
            resume.set()
        if direction == "publish":
            with pytest.raises((OSError, RuntimeError)):
                future.result(timeout=2)
        _wait(lambda: not reader.registered and not producer.registered)


def test_three_stage_dual_role_and_port_projection(sdk):
    from tests.helpers.runtime import get_open_port
    from vllm_omni.distributed.omni_connectors.utils.config import OmniTransferConfig
    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_connector_spec
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

    links = {}
    ports = []
    with contextlib.ExitStack() as opened:
        for stage in (0, 1):
            port = get_open_port()
            while port in ports:
                port = get_open_port()
            ports.append(port)
            extra = {"implementation": "rust", "host": HOST, "zmq_port": port - stage, "metadata_query_timeout_ms": 500}
            links[str(stage), str(stage + 1)] = ConnectorSpec("NixlConnector", extra)
        config = OmniTransferConfig(connectors=links)
        chain = []
        for stage in range(3):
            spec = get_stage_connector_spec(config, stage, True)
            resolved = resolve_connector_spec(ConnectorSpec(**spec), stage_id=stage, role=spec["extra"]["role"])
            endpoint = OmniConnectorFactory.create_connector(resolved)
            chain.append(opened.enter_context(contextlib.closing(endpoint)))
        first, middle, last = chain
        assert first.get_connection_info()["zmq_port"] == ports[0]
        assert middle.get_connection_info()["zmq_port"] == ports[1]
        assert last.get_connection_info()["zmq_port"] is None
        for stage, (tx, rx) in enumerate(zip(chain[:-1], chain[1:], strict=True)):
            key = f"stage-{stage}"
            assert tx.put(str(stage), str(stage + 1), key, torch.arange(3))[0]
            assert rx.get(str(stage), str(stage + 1), key)[0].tolist() == [0, 1, 2]


def test_native_port_roles_match_reference_and_preserve_explicit_ports(sdk, monkeypatch):
    import _omni_shm

    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_connector_spec

    monkeypatch.setenv("NIXL_BASE_PORT", "30000")
    for purpose in ("request_forwarding", "kv_transfer", "orchestrator"):
        for role in ("sender", "receiver"):
            extra = {"host": HOST, "zmq_port": "${NIXL_BASE_PORT}", "from_stage": 2, "to_stage": 3}
            expected = resolve_connector_spec(
                ConnectorSpec("NixlConnector", extra),
                stage_id=2 if role == "sender" else 3,
                role=role,
                purpose=purpose,
                local_rank=3,
                replica_id=2,
            )
            actual = resolve_connector_spec(
                ConnectorSpec("NixlConnector", dict(extra, implementation="rust")),
                stage_id=2 if role == "sender" else 3,
                role=role,
                purpose=purpose,
                local_rank=3,
                replica_id=2,
            )
            assert actual.extra == dict(expected.extra, implementation="rust")
    standalone = {"implementation": "rust", "zmq_port": "${UNUSED_PORT}", "sender_zmq_port": 54001}
    rx = resolve_connector_spec(ConnectorSpec("NixlConnector", standalone), stage_id=1, role="receiver", replica_id=2)
    assert rx.extra["sender_zmq_port"] == 54001 and "zmq_port" not in rx.extra
    cfg = _omni_shm.resolve_native_spec(
        "NixlConnector",
        {"host": HOST, "zmq_port": 50051},
        stage_id=1,
        role="receiver",
        purpose="kv_transfer",
        request_scoped=True,
    )
    assert not {"sender_host", "sender_zmq_port", "zmq_port"}.intersection(cfg)
    with pytest.raises(ValueError, match="port"):
        _omni_shm.resolve_native_spec("NixlConnector", {"zmq_port": 65530}, role="sender", purpose="kv_transfer")
