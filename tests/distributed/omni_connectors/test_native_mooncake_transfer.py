# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The SDK double only copies between two checked local registrations."""

import contextlib
import ctypes
import hashlib
import importlib.metadata
import mmap
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import msgspec
import pytest
import torch
import zmq

from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
HOST = "127.0.0.1"
NAME = "MooncakeTransferEngineConnector"
LIBRARIES = {
    "mooncake/engine.so": "8921c3cf08dec4585405a476edfd81c2a677005889395c2e3090fc6860a7a044",
    "mooncake/libasio.so": "0622c80bcf2a065337f0ca222a550c7dd3b98b3636c38be02304a22195ff68b3",
    "mooncake/libetcd_wrapper.so": "879bbbb89352f724c382211306bd4b80afa305d023db5c05103d6c23d82a8fc1",
    "mooncake_transfer_engine.libs/libgflags-8aee0f6c.so.2.1.2": "6f3a4e124ad1a85cafbacac893322933f39256e2e626f7721980d4654c63f166",
    "mooncake_transfer_engine.libs/libglog-6ed04f2c.so.0.0.0": "92e900f57aebe5978ffcd5fb4cb01bcf4ef46b55b2aa7d284df14ef8c2ff42ef",
    "mooncake_transfer_engine.libs/libjsoncpp-4b349785.so.1.8.4": "b41bff01b044a40d169111ab62aca6c7c6e312b756f4b2fd8f51c594e41d70ab",
    "mooncake_transfer_engine.libs/libyaml-cpp-2ec4b324.so.0.7.0": "cdc2da7b8b5ba62764a09d9a8bd2b9588c273995fc37470ac9194b0cf2543b9a",
}


class _Engine:
    def __init__(self, sdk):
        self.sdk = sdk
        self.port = 21001 + len(sdk.engines)
        self.owner = threading.get_ident()
        sdk.engines[self.port] = self
        self.registered = None
        self.closed = 0
        self.calls = 0
        self.started = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.fault = None
        self.delayed = None

    def initialize(self, host, strategy, protocol, device):
        assert (host, strategy, protocol, device) == (HOST, "P2PHANDSHAKE", "tcp", "")
        return 0

    def get_rpc_port(self):
        return self.port

    def register_memory(self, base, size):
        assert base % 4096 == 0 and size % 4096 == 0
        self.registered = base, size
        return 0

    def unregister_memory(self, base):
        assert threading.get_ident() == self.owner
        assert self.registered is not None and self.registered[0] == base
        self.closed += 1
        self.registered = None
        return 0

    def check(self, addresses, count):
        assert self.registered is not None and len(addresses) == 1
        base, total = self.registered
        start = addresses[0]
        assert start % 4096 == 0 and count > 0
        assert base + 4096 <= start < start + count + 32 <= base + total
        return start

    def batch_transfer_sync_write(self, endpoint, sources, destinations, sizes):
        assert threading.get_ident() == self.owner and len(sizes) == 1
        host, port = endpoint.split(":")
        assert host == HOST
        receiver = self.sdk.engines[int(port)]
        src = self.check(sources, sizes[0])
        dst = receiver.check(destinations, sizes[0])
        self.calls += 1
        self.started.set()
        assert self.resume.wait(10)
        if self.fault == "raise":
            raise RuntimeError("ambiguous completion")
        if self.fault == "late":
            self.delayed = lambda: ctypes.memmove(dst, src, sizes[0])
            return -1
        ctypes.memmove(dst, src, sizes[0])
        if self.fault == "digest":
            # Packed KV frames often begin with a zero length-prefix byte.
            ctypes.c_uint8.from_address(dst).value ^= 1
        if self.fault == "guard":
            ctypes.memset(dst + sizes[0], 0, 1)
        return 0


def _profile(monkeypatch, tmp_path, sdk, engine):
    paths = {tmp_path / name: digest for name, digest in LIBRARIES.items()}
    lines = []
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"\0" * mmap.PAGESIZE)
        with path.open("rb") as source, mmap.mmap(source.fileno(), 0, mmap.MAP_PRIVATE, mmap.PROT_READ):
            # overlayfs may expose a different device in the kernel's map.
            line = next(s for s in Path("/proc/self/maps").read_bytes().splitlines() if s.endswith(bytes(path)))
        dev, inode = line.split()[3:5]
        lines.append(f"1-2 r-xp 0 {dev.decode()} {inode.decode()} {path}\n")
    engine.__file__ = str(tmp_path / "mooncake/engine.so")
    original_read = Path.read_bytes
    real_digest = vars(hashlib).get("file_digest")
    if real_digest is None:
        pytest.skip("requires Python 3.11 or newer")
    sdk.maps = "".join(lines).encode()
    sdk.environment = b"MC_FORCE_TCP=1\0"
    sdk.loaded = False
    sdk.paths = paths

    def read(path):
        if str(path) == "/proc/self/maps":
            extra = [s for s in original_read(path).splitlines() if bytes(tmp_path) in s]
            if extra:
                return sdk.maps + b"\n".join(extra)
            sdk.loaded = not sdk.loaded
            return b"" if sdk.loaded else sdk.maps
        if str(path) == "/proc/self/environ":
            return sdk.environment
        return original_read(path)

    def digest_file(file, algorithm, **options):
        if Path(file.name) in paths:
            return SimpleNamespace(hexdigest=lambda: paths[Path(file.name)])
        assert real_digest is not None
        return real_digest(file, algorithm, **options)

    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(hashlib, "file_digest", digest_file)


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    native = pytest.importorskip("_omni_shm")
    if getattr(native, "NATIVE_MOONCAKE_TRANSFER_API_VERSION", None) != 1:
        pytest.skip("requires native transfer support with --features control-zmq")
    for name in ("VLLM_OMNI_CONNECTOR_BACKEND", "MC_USE_TENT", "MC_TCP_PROTO"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    sdk = SimpleNamespace(engines={}, version="0.3.14")
    version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda key: sdk.version if key == "mooncake-transfer-engine" else version(key)
    )
    engine = ModuleType("mooncake.engine")
    _profile(monkeypatch, tmp_path, sdk, engine)
    engine.TransferEngine = lambda: _Engine(sdk)  # type: ignore[attr-defined]
    package = ModuleType("mooncake")
    package.engine = engine  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    return sdk


def _ports(count=2):
    with contextlib.ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for listener in sockets:
            listener.bind((HOST, 0))
        return [listener.getsockname()[1] for listener in sockets]


def _open(port, role, **extra):
    config = {
        "implementation": "rust",
        "protocol": "tcp",
        "host": HOST,
        "role": role,
        "zmq_port": port,
        "memory_pool_size": 64 * 1024,
        "transfer_timeout_ms": 1500,
        "control_timeout_ms": 300,
        **extra,
    }
    return OmniConnectorFactory.create_connector(ConnectorSpec(NAME, config))


@contextlib.contextmanager
def _pair(**options):
    tx, rx = _ports()
    with _open(tx, "sender", receiver_host=HOST, receiver_zmq_port=rx, **options) as writer:
        with _open(rx, "receiver", sender_host=HOST, sender_zmq_port=tx, **options) as reader:
            yield writer, reader


def _wait(predicate):
    end = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.005)


@pytest.mark.parametrize("direct", [False, True])
def test_object_raw_and_owned_view_through_native_only(sdk, monkeypatch, direct):
    def deny(*args, **kwargs):
        pytest.fail("unexpected Python reference path")

    for name in ("encode", "decode", "serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, deny, raising=False)
    with _pair() as (tx, rx):
        assert tx.supports_raw_data and rx.supports_raw_data
        assert rx.get(1, 4, "missing") is None
        data = torch.arange(16, dtype=torch.bfloat16)[::2]
        payload = {"tokens": [3, 4], "hidden": data}
        for value in (payload, data, b"abc", torch._neg_view(data[:1])):
            ok, n, receipt = tx.put(1, 4, "key", value)
            assert ok and n == receipt["data_size"]
            assert receipt["request_id"] == "key@1_4"
            item, size = rx.get(1, 4, "key", receipt if direct else None)
            assert n == size
            if isinstance(value, dict):
                assert torch.equal(item["hidden"], data)
            elif isinstance(value, bytes):
                assert item.to_bytes() == value
                item.release()
            else:
                view = item.as_tensor(dtype=value.dtype, shape=tuple(value.shape))
                assert torch.equal(view, value)
                with pytest.raises(ValueError):
                    item.as_tensor(value.dtype, (-1,))
                item.release()
                assert torch.equal(view, value)
            assert rx.health()["held_entries"] == tx.health()["held_entries"] == 0
        assert tx.health()["writes"] == rx.health()["guards_verified"] == 4
    assert tx.drain(timeout=2) and rx.drain(timeout=2)
    assert all(engine.closed == 1 for engine in sdk.engines.values())


@pytest.mark.parametrize("failure", ["late", "raise"])
def test_ambiguous_writes_pin_both_registrations_across_close(sdk, failure):
    with _pair(max_pending_transfers=1) as (tx, rx):
        engine = sdk.engines[21001]
        engine.fault = failure
        assert tx.put(0, 1, "k", b"unchanged")[0]
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "k")
        for peer in (tx, rx):
            status = peer.health()
            assert status["quarantined"] == 1
            assert status["held_entries"] == 1
            assert status["status"] == "unhealthy"
        assert tx.put(0, 1, "next", b"no capacity") == (False, 0, None)
        assert not tx.cleanup("k@0_1")
    assert not tx.drain(timeout=1) and not rx.drain(timeout=1)
    assert all(not e.closed for e in sdk.engines.values())
    if failure == "late":
        assert engine.delayed is not None
        engine.delayed()


@pytest.mark.parametrize("failure", ["guard", "digest"])
def test_changed_bytes_are_not_delivered(sdk, failure):
    with _pair() as (tx, rx):
        sdk.engines[21001].fault = failure
        assert tx.put(0, 1, "k", b"one")[0]
        with pytest.raises(PermanentTransferError, match=failure):
            rx.get(0, 1, "k")
        assert rx.health()["status"] == "unhealthy"
        assert rx.health()["quarantined"] == 1
    assert not rx.drain(timeout=1)
    assert not sdk.engines[21002].closed


@pytest.mark.parametrize("finish", ["close", "expire", "cancel"])
def test_inflight_cleanup_replacement_and_stop_preserve_regions(sdk, finish):
    with _pair() as (tx, rx), ThreadPoolExecutor(2) as executor:
        engine = sdk.engines[21001]
        engine.resume.clear()
        assert tx.put(0, 1, "k", b"first")[0]
        deadline = time.monotonic() + (0.25 if finish == "expire" else 3)
        work = executor.submit(rx.get_with_deadline, 0, 1, "k", deadline=deadline)
        try:
            assert engine.started.wait(2)
            with pytest.raises(BlockingIOError):
                rx.get(0, 1, "k")
            assert tx.cleanup_prefix("k") == 0
            assert tx.put(0, 1, "k", b"larger" * 100) == (False, 0, None)
            if finish == "cancel":
                rx.abandon_get("k")
            if finish == "close":
                start = time.monotonic()
                rx.close()
                tx.close()
                assert time.monotonic() - start < 0.8
                assert not tx.drain(timeout=0) and not rx.drain(timeout=0)
            with pytest.raises(PermanentTransferError):
                work.result(timeout=2)
            assert engine.calls == 1
            assert tx.health()["held_entries"] == rx.health()["held_entries"] == 1
        finally:
            engine.resume.set()
        if finish != "close":
            _wait(lambda: rx.health()["held_entries"] == 0)
            assert rx.health()["recovered"] == 1
            assert tx.put(0, 1, "k", b"second")[0]
            assert rx.get(0, 1, "k")[0].to_bytes() == b"second"


@pytest.mark.parametrize(
    "fault", ["launch", "runtime", "tent", "force", "version", "mapping", "hash", "dependency", "preloaded"]
)
def test_unsupported_sdk_cannot_initialize(sdk, monkeypatch, fault):
    if fault == "launch":
        sdk.environment += b"MC_TCP_PROTO=1\0"
    elif fault == "runtime":
        monkeypatch.setenv("MC_TCP_PROTO", "1")
    elif fault == "tent":
        monkeypatch.setenv("MC_USE_TENT", "1")
    elif fault == "force":
        monkeypatch.delenv("MC_FORCE_TCP")
    elif fault == "version":
        sdk.version = "0.3.15"
    elif fault == "mapping":
        sdk.maps = b""
    elif fault == "preloaded":
        sdk.loaded = True
    else:
        sdk.paths[list(sdk.paths)[0 if fault == "hash" else -1]] = "0" * 64
    with pytest.raises(ValueError, match="(?i)mooncake|MC_FORCE_TCP"):
        with _pair():
            pytest.fail("unqualified SDK started")
    assert not sdk.engines


@pytest.mark.parametrize(
    "bad",
    [
        {"host": "auto"},
        {"protocol": "rdma"},
        {"memory_pool_device": "gpu"},
        {"receiver_host": "untrusted/path"},
        {"receiver_zmq_port": True},
        {"receiver_zmq_port": None},
        {"memory_pool_size": 4096},
        {"max_pending_transfers": 0},
        {"transfer_timeout_ms": 0},
        {"control_timeout_ms": False},
    ],
)
def test_refuse_bad_profile_before_sdk_or_listener(sdk, bad):
    tx, rx = _ports()
    options = {"receiver_host": HOST, "receiver_zmq_port": rx, **bad}
    with pytest.raises(ValueError):
        _open(tx, "sender", **options)
    assert not sdk.engines


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("source_host", "127.0.0.2"),
        ("source_port", True),
        ("request_id", "other"),
        ("producer_incarnation", "f" * 32),
        ("generation", "f" * 32),
        ("native_protocol", "v1"),
        ("sdk_sha256", "0" * 64),
        ("is_fast_path", False),
        ("data_size", 300),
    ],
)
def test_receipt_fields_are_not_authority(sdk, field, replacement):
    with _pair() as (tx, rx):
        _, _, receipt = tx.put(0, 1, "k", b"one")
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "k", {**receipt, field: replacement})
        assert tx.health()["writes"] == 0
        assert rx.get(0, 1, "k", receipt)[0].to_bytes() == b"one"


def test_oversized_replacement_stale_receipt_and_qualified_cleanup(sdk):
    with _pair() as (tx, rx):
        _, _, first = tx.put(0, 1, "k", b"1")
        assert not tx.put(0, 1, "k", b"2" * 100)[0]
        assert tx.cleanup("k", 0, 1)
        _, _, second = tx.put(0, 1, "k", b"2" * 100)
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "k", first)
        assert tx.health()["writes"] == 0
        assert rx.get(0, 1, "k", second)[0].to_bytes() == b"2" * 100
        with pytest.raises(ValueError):
            tx.cleanup("k", 0)


def test_legacy_query_reads_discovery_but_pull_cannot_expose_a_registration(sdk):
    from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as reference

    with _pair() as (tx, _), zmq.Context() as context, context.socket(zmq.REQ) as sock:
        sock.linger = 0
        sock.connect(f"tcp://{HOST}:{tx.get_connection_info()['zmq_port']}")
        _, n, receipt = tx.put(0, 1, "legacy", b"123")
        key = receipt["request_id"]
        sock.send(reference.QUERY_INFO + msgspec.msgpack.encode(reference.QueryRequest(key)))
        assert sock.poll(2000)
        frame = sock.recv()
        # Older readers ignore additional fields. They do not check the
        # capability before submitting a legacy MessagePack PULL.
        assert msgspec.msgpack.decode(frame, type=reference.QueryResponse) == reference.QueryResponse(key, n, True)
        assert msgspec.msgpack.decode(frame)["generation"] == receipt["generation"]
        legacy = reference.MooncakeAgentMetadata(HOST, 123, key, [0], [n])
        sock.send(msgspec.msgpack.encode(legacy))
        assert sock.poll(2000) and sock.recv() == reference.TRANS_ERROR
        assert tx.health()["writes"] == 0
        assert tx.health()["pending_requests"] == 1


def test_legacy_offer_has_no_native_pull_capability(sdk):
    from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as reference

    source, target = _ports()
    with zmq.Context() as context, context.socket(zmq.REP) as sock, ThreadPoolExecutor(1) as pool:
        sock.linger = 0
        sock.bind(f"tcp://{HOST}:{source}")
        with _open(target, "receiver", sender_host=HOST, sender_zmq_port=source) as rx:
            work = pool.submit(rx.get, 0, 1, "legacy")
            assert sock.poll(2000)
            frame = sock.recv()
            assert frame == reference.QUERY_INFO + msgspec.msgpack.encode(reference.QueryRequest("legacy@0_1"))
            sock.send(msgspec.msgpack.encode(reference.QueryResponse("legacy@0_1", 3, True)))
            with pytest.raises(PermanentTransferError, match="capability"):
                work.result(timeout=2)
            assert not sock.poll(100)
            assert rx.health()["held_entries"] == 0


def test_stalled_registration_cannot_starve_distinct_capacity(sdk):
    with _pair(memory_pool_size=16 * 1024, max_pending_transfers=4) as (tx, rx):
        engine = sdk.engines[21001]
        engine.fault = "raise"
        assert tx.put(0, 1, "first", b"1")[0]
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "first")
        assert tx.health()["max_admissible_bytes"] == 4096 - 32
        assert tx.health()["status"] == rx.health()["status"] == "degraded"
        assert tx.put(0, 1, "oversized", b"2" * 4096) == (False, 0, None)
        engine.fault = None
        assert tx.put(0, 1, "next", b"3")[0]
        assert rx.get(0, 1, "next")[0].to_bytes() == b"3"
        assert engine.calls == 2


def test_owned_buffer_republication_and_reuse(sdk):
    with _pair() as (tx, rx):
        assert not tx.put(0, 1, "empty", torch.empty(0))[0]
        assert not tx.put(0, 1, "empty", b"")[0]
        source = torch.arange(32, dtype=torch.int16)[::2]
        original = source.clone()
        assert tx.put(0, 1, "first", source)[0]
        source.zero_()
        owned, _ = rx.get(0, 1, "first")
        view = owned.as_tensor(torch.int16, (16,))
        assert torch.equal(view, original)
        assert tx.put(0, 1, "second", owned)[0]
        owned.release()
        view.zero_()
        got, _ = rx.get(0, 1, "second")
        assert torch.equal(got.as_tensor(torch.int16, (16,)), original)


def _frame(context, port, payload):
    with context.socket(zmq.REQ) as downstream:
        downstream.linger = 0
        downstream.connect(f"tcp://{HOST}:{port}")
        downstream.send(payload)
        assert downstream.poll(2000)
        return downstream.recv()


@pytest.mark.parametrize("lost", [True, False])
def test_lost_pull_status_then_replay_and_legacy_decode(sdk, lost):
    from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as reference

    tx_port, rx_port, relay = _ports(3)
    with _open(tx_port, "sender", receiver_host=HOST, receiver_zmq_port=rx_port) as writer:
        with _open(rx_port, "receiver", sender_host=HOST, sender_zmq_port=relay) as reader:
            assert writer.put(0, 1, "key", b"verified")[0]
            with zmq.Context() as context, context.socket(zmq.ROUTER) as sock, ThreadPoolExecutor(1) as pool:
                sock.linger = 0
                sock.bind(f"tcp://{HOST}:{relay}")
                work = pool.submit(reader.get, 0, 1, "key")
                pulls = []
                while not work.done():
                    if not sock.poll(10):
                        continue
                    identity, empty, frame = sock.recv_multipart()
                    assert not empty
                    response = _frame(context, tx_port, frame)
                    if frame.startswith(b"\xc1OMNI\x01\x01"):
                        pulls.append(frame)
                        if lost:
                            continue
                    sock.send_multipart([identity, b"", response])
                assert work.result(timeout=2)[0].to_bytes() == b"verified"
                assert len(pulls) == 1
                with pytest.raises(msgspec.DecodeError):
                    msgspec.msgpack.decode(pulls[0], type=reference.MooncakeAgentMetadata)
                assert _frame(context, tx_port, pulls[0]).startswith(b"\xc1OMNI\x01\x0b")
                assert writer.health()["writes"] == 1


def test_delayed_region_cannot_start_a_write_after_cancellation(sdk):
    tx_port, rx_port, relay = _ports(3)
    with _open(tx_port, "sender", receiver_host=HOST, receiver_zmq_port=relay, control_timeout_ms=2000) as writer:
        with _open(rx_port, "receiver", sender_host=HOST, sender_zmq_port=tx_port) as reader:
            assert writer.put(0, 1, "key", b"fence")[0]
            with zmq.Context() as context, context.socket(zmq.REP) as sock, ThreadPoolExecutor(1) as pool:
                sock.linger = 0
                sock.bind(f"tcp://{HOST}:{relay}")
                work = pool.submit(reader.get, 0, 1, "key")
                assert sock.poll(2000)
                frame = sock.recv()
                response = _frame(context, rx_port, frame)
                assert reader.health()["exposed"] == 1
                reader.abandon_get("key")
                with pytest.raises(PermanentTransferError):
                    work.result(timeout=2)
                _wait(lambda: writer.health()["fenced"] == 1)
                sock.send(response)
                _wait(lambda: reader.health()["held_entries"] == 0)
    assert sdk.engines[21001].calls == 0
    assert writer.drain(timeout=1) and reader.drain(timeout=1)


def test_abandoned_completion_also_checks_exact_content(sdk):
    with _pair() as (tx, rx), ThreadPoolExecutor(1) as executor:
        engine = sdk.engines[21001]
        engine.resume.clear()
        engine.fault = "digest"
        assert tx.put(0, 1, "key", b"corrupt")[0]
        work = executor.submit(rx.get, 0, 1, "key")
        try:
            assert engine.started.wait(2)
            rx.abandon_get("key")
            with pytest.raises(PermanentTransferError):
                work.result(timeout=2)
        finally:
            engine.resume.set()
        _wait(lambda: rx.health()["quarantined"] == 1)
    assert not rx.drain(timeout=1)


@pytest.mark.parametrize("fault", ["device", "inode", "replaced", "deleted", "nonexec", "malformed", "changed"])
def test_mapping_must_identify_the_exact_live_executable(sdk, fault, monkeypatch):
    entry = next(iter(sdk.paths))
    line = sdk.maps.splitlines()[0]
    if fault == "device":
        sdk.maps = sdk.maps.replace(line.split()[3], b"dead:beef", 1)
    elif fault == "inode":
        sdk.maps = sdk.maps.replace(line.split()[4], b"1", 1)
    elif fault == "replaced":
        alternate = entry.with_suffix(".new")
        alternate.write_bytes(entry.read_bytes())
        alternate.replace(entry)
    elif fault == "deleted":
        sdk.maps = sdk.maps.replace(line, line + b" (deleted)")
    elif fault == "nonexec":
        sdk.maps = sdk.maps.replace(b"r-xp", b"r--p")
    elif fault == "malformed":
        sdk.maps = b"bad " + sdk.maps
    else:
        digest = vars(hashlib)["file_digest"]

        def change_file(file, algorithm):
            if Path(file.name) == entry:
                with entry.open("ab") as modified:
                    modified.write(b"changed")
            return digest(file, algorithm)

        monkeypatch.setattr(hashlib, "file_digest", change_file)
    with pytest.raises(ValueError, match="Mooncake"):
        with _pair():
            pytest.fail("unqualified SDK started")
    assert not sdk.engines


@pytest.mark.parametrize("role", ["consumer", "Sender", "receiver", "sender"])
def test_invalid_role_or_conflicting_direction_is_refused(sdk, role):
    a, b, c = _ports(3)
    with pytest.raises(ValueError):
        _open(a, role, receiver_host=HOST, receiver_zmq_port=b, sender_host=HOST, sender_zmq_port=c)
    assert not sdk.engines


def test_another_host_is_outside_the_paired_profile(sdk):
    tx, rx = _ports()
    with pytest.raises(ValueError, match="same-host"):
        _open(tx, "sender", receiver_host="127.0.0.2", receiver_zmq_port=rx)
    assert not sdk.engines


def test_changed_environment_refused_before_dispatch(sdk, monkeypatch):
    with _pair() as (tx, rx):
        assert tx.put(0, 1, "k", b"must not dispatch")[0]
        monkeypatch.setenv("MC_TCP_PROTO", "1")
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "k")
        assert tx.health()["writes"] == 0
        assert tx.health()["quarantined"] == rx.health()["quarantined"] == 0
        assert not sdk.engines[21001].calls
