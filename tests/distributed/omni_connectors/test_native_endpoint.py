# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Factory selection, lifetime and bidirectional native SHM interoperability."""

import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.distributed.omni_connectors import (
    ConnectorSpec,
    OmniConnectorBase,
    OmniConnectorFactory,
    factory,
    kv_transfer_manager,
)
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils import initialization as init
from vllm_omni.distributed.omni_connectors.utils.config import connector_hash_factors
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
NAME = "SharedMemoryConnector"
ENV = "VLLM_OMNI_CONNECTOR_BACKEND"


@pytest.fixture(autouse=True)
def native(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    assert module.NATIVE_ENDPOINT_API_VERSION == 1
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "1")
    return module


def _endpoint(**extra):
    return OmniConnectorFactory.create_connector(ConnectorSpec(NAME, {"implementation": "rust", **extra}))


def _blocked(*args, **kwargs):
    pytest.fail("native endpoint reached a Python provider or serializer")


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize("by_prefix", [False, True])
def test_busy_cleanup_can_retry(atomic, scoped, by_prefix):
    fcntl = pytest.importorskip("fcntl")
    prefix = uuid.uuid4().hex + "_"
    key = prefix + "0"
    with _endpoint(atomic_chunk_shm=atomic, wakeup_scope=uuid.uuid4().hex if scoped else None) as tx:
        ok, _, receipt = tx.put(0, 1, key, b"value")
        assert ok
        name = receipt["shm"]["name"]
        path = Path("/dev/shm") / (name if atomic else f"shm_{name}_lockfile.lock")
        with path.open("rb") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not tx.cleanup(key)
            assert tx.cleanup_prefix(prefix) == 0
            assert tx.put(0, 1, prefix + "1", b"sibling")[0]
            assert tx.cleanup_prefix(prefix) == 1
            assert tx.get(0, 1, prefix + "1") is None
            assert (Path("/dev/shm") / name).exists()
        if by_prefix:
            assert tx.cleanup_prefix(prefix) == 1
        else:
            assert tx.cleanup(key)
        assert tx.cleanup_prefix(prefix) == 0
        assert not path.exists()
        assert not (Path("/dev/shm") / name).exists()


def test_close_interrupts_wait_and_allows_late_cleanup():
    with _endpoint(wakeup_scope=uuid.uuid4().hex, stage_id=1) as endpoint:
        generation = endpoint.get_wakeup_generation()
        assert generation is not None
        started = threading.Event()

        def wait():
            started.set()
            return endpoint.wait_for_change(generation, timeout=5.0)

        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(wait)
            assert started.wait(2)
            assert not result.done()
            endpoint.close()
            # Close may also win before wait acquires its lease. Both
            # outcomes must return promptly without raising on shutdown.
            result.result(timeout=2)
        assert endpoint.get_wakeup_generation() is None
        assert not endpoint.wait_for_change(generation, timeout=5.0)
        assert not endpoint.cleanup("absent")
        assert endpoint.cleanup_prefix("old_") == 0
        endpoint.reap_consumed()


def test_close_during_encode_prevents_late_link():
    started, resume = threading.Event(), threading.Event()

    @dataclass
    class Blocked:
        x: int

        def __getattribute__(self, field):
            if field == "x":
                started.set()
                assert resume.wait(5)
            return object.__getattribute__(self, field)

    scope = uuid.uuid4().hex
    with _endpoint(wakeup_scope=scope) as tx, _endpoint(wakeup_scope=scope) as rx:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(tx.put, 0, 1, "r", Blocked(1))
            try:
                assert started.wait(2)
                tx.close()
            finally:
                resume.set()
            with pytest.raises(RuntimeError, match="closed"):
                result.result(timeout=2)
        assert rx.get(0, 1, "r") is None


@pytest.mark.parametrize("backend", ["python", "python_batch", "rust_helper"])
def test_python_worker_rejects_native_payload_endpoint_at_startup(monkeypatch, backend):
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import _OmniConnectorRuntimeMixin
    from vllm_omni.worker.connector_backend import select_connector_backend

    monkeypatch.setenv(ENV, backend)
    config = SimpleNamespace(
        stage_connector_config={"name": NAME, "extra": {"implementation": "rust", "wakeup_scope": uuid.uuid4().hex}}
    )
    worker = select_connector_backend(SimpleNamespace(), config)
    create = _OmniConnectorRuntimeMixin._create_connector
    monkeypatch.setattr(OmniConnectorFactory, "create_connector", _blocked)
    with pytest.raises(ValueError, match="ordered Rust worker"):
        if worker is None:
            create(config)
        else:
            worker.create_connector(config, create)


@pytest.mark.parametrize("atomic", [False, True])
def test_kv_transfer_manager_native_round_trip(monkeypatch, atomic):
    monkeypatch.setitem(OmniConnectorFactory._registry, NAME, _blocked)
    monkeypatch.setattr(OmniSerde, "__init__", _blocked)
    options = {"type": NAME, "implementation": "rust", "wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": atomic}

    def manager(stage):
        return kv_transfer_manager.OmniKVTransferManager(
            kv_transfer_manager.OmniKVCacheConfig(
                connector_config=options,
                from_stage="0",
                to_stage="1",
                stage_id=stage,
                need_send_cache=stage == 0,
                need_recv_cache=stage == 1,
            )
        )

    tx, rx = manager(0), manager(1)
    try:
        assert tx.connector.backend == rx.connector.backend == "rust"
        tensor = torch.arange(12, dtype=torch.bfloat16).reshape(2, 2, 3)
        data = kv_transfer_manager.KVCacheTransferData(
            "old", {"key_cache": [tensor], "value_cache": [tensor + 1]}, [7, 9], {"tokens": [11, 12]}
        )
        tx._transfer_kv_cache(data, "live")
        got, size = rx.receive_kv_cache_for_request("live", timeout=1.0)
        assert size > 0 and got["request_id"] == "live"
        assert got["block_ids"] == data.block_ids and got["metadata"] == data.metadata
        torch.testing.assert_close(got["layer_blocks"], data.layer_blocks)
        assert tx.connector.health()["puts"] == rx.connector.health()["gets"] == 1
    finally:
        tx.close()
        rx.close()


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("scoped", [False, True])
def test_python_and_native_both_directions(atomic, scoped):
    options = {"atomic_chunk_shm": atomic, "wakeup_scope": uuid.uuid4().hex if scoped else None}
    key = uuid.uuid4().hex
    payload = {"x": torch.arange(15, dtype=torch.bfloat16).reshape(3, 5).T, "meta": [1, True, b"hi"]}
    with SharedMemoryConnector(options | {"stage_id": 0}) as python, _endpoint(stage_id=1, **options) as rust:
        assert isinstance(rust, OmniConnectorBase)
        assert (rust.name, rust.stage_id, rust.backend, rust.supports_raw_data) == (NAME, 1, "rust", False)
        for src, dst, tx, rx in ((0, 1, python, rust), (1, 0, rust, python)):
            generation = rx.get_wakeup_generation()
            assert generation is not None
            ok, size, receipt = tx.put(src, dst, key, payload)
            assert ok and receipt["size"] == receipt["shm"]["size"] == size
            name = python._shm_name(key)
            assert receipt["shm"]["name"] == name
            assert (Path("/dev/shm") / name).read_bytes() == OmniSerde().serialize(payload)
            if not atomic:
                assert Path(python._lock_file(name)).is_file()
            assert rx.wait_for_change(generation, timeout=1.0)
            value, received = rx.get_with_deadline(src, dst, key, {key: receipt}, deadline=time.monotonic() + 2)
            assert size == received
            torch.testing.assert_close(value["x"], payload["x"], atol=0, rtol=0)
            assert value["meta"] == payload["meta"]
            assert rx.get(src, dst, key) is None
            tx.reap_consumed(max_keys=1)
        assert rust.health() == {"status": "healthy", "puts": 1, "gets": 1, "bytes_transferred": size}
    rust.close()
    assert rust.health()["status"] == "closed"
    with pytest.raises(RuntimeError, match="closed"):
        rust.get(0, 1, key)


def test_native_requires_no_python_provider_or_serde(monkeypatch):
    monkeypatch.setitem(OmniConnectorFactory._registry, NAME, _blocked)
    for member in ("__init__", "serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, member, _blocked)
    with _endpoint(wakeup_scope=uuid.uuid4().hex) as endpoint:
        wire = endpoint.serialize_obj({"ids": [3]})
        assert endpoint.deserialize_obj(wire) == {"ids": [3]}
        ok, size, _ = endpoint.put("s0", "s1", "key", b"kv")
        assert ok and endpoint.get("s0", "s1", "key") == (b"kv", size)
        endpoint.abandon_get("key")


def test_factory_import_does_not_load_reference_providers():
    program = """
import sys
from vllm_omni.distributed.omni_connectors import ConnectorSpec, OmniConnectorFactory
spec = ConnectorSpec("SharedMemoryConnector", {"implementation": "rust"})
with OmniConnectorFactory.create_connector(spec) as endpoint:
    assert endpoint.backend == "rust"
loaded = [n for n in sys.modules if n.startswith("vllm_omni.distributed.omni_connectors.connectors.") and not n.endswith(".base")]
assert not loaded, loaded
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-500:]


@pytest.mark.parametrize("atomic", [False, True])
def test_python_native_process_handoff_after_writer_exit(atomic):
    scope = uuid.uuid4().hex
    with SharedMemoryConnector({"wakeup_scope": scope, "atomic_chunk_shm": atomic}) as peer:
        assert peer.put(0, 1, "in", {"token": 42})[0]
        program = """
import os, sys
from _omni_shm import NativeEndpoint
endpoint = NativeEndpoint("SharedMemoryConnector", {"wakeup_scope": sys.argv[1], "atomic_chunk_shm": sys.argv[2] == "1"})
assert endpoint.get(0, 1, "in")[0] == {"token": 42}
assert endpoint.put(1, 0, "out", {"reply": b"done"})[0]
os._exit(0)  # Simulate a writer lost immediately after a committed publication.
"""
        result = subprocess.run(
            [sys.executable, "-c", program, scope, str(int(atomic))], capture_output=True, text=True, timeout=30
        )
        assert result.returncode == 0, result.stderr[-500:]
        assert peer.get(1, 0, "out")[0] == {"reply": b"done"}
        assert peer.get(1, 0, "out") is None


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("scoped", [True, False])
def test_multi_key_envelope_including_receipt_field_names(atomic, scoped):
    options = {"atomic_chunk_shm": atomic, "wakeup_scope": uuid.uuid4().hex if scoped else None}
    with _endpoint(**options) as endpoint:
        keys = ["shm", "size", "other", "name"]
        receipts = {key: endpoint.put(0, 1, key, key)[2] for key in keys}
        with pytest.raises(PermanentTransferError, match="does not match"):
            endpoint.get(0, 1, "other", receipts | {"other": receipts["size"]})
        for key in reversed(keys):
            assert endpoint.get(0, 1, key, receipts) == (key, receipts[key]["size"])


@pytest.mark.parametrize("atomic", [False, True])
def test_null_scope_in_loaded_native_spec_is_deployment_local(atomic):
    extra = {"implementation": "rust", "atomic_chunk_shm": atomic, "wakeup_scope": None}
    decl = {"name": NAME, "extra": extra}
    raw = {"stages": [{"stage_id": 0, "output_connectors": {"to_stage_1": decl}}]}
    a, b = uuid.uuid4().hex, uuid.uuid4().hex
    left, right = [
        init.load_omni_transfer_config(config_dict=raw, deployment_scope=scope).connectors["0", "1"] for scope in (a, b)
    ]
    assert extra["wakeup_scope"] is None
    assert left.extra["wakeup_scope"] == a and right.extra["wakeup_scope"] == b
    create = OmniConnectorFactory.create_connector
    with create(left) as tx, create(right) as other, create(left) as rx:
        key = uuid.uuid4().hex
        assert tx.put(0, 1, key, b"deployment-a")[0]
        assert other.get(0, 1, key) is None
        assert rx.get(0, 1, key)[0] == b"deployment-a"


@pytest.mark.parametrize("first", [None, "explicit"])
def test_null_and_explicit_native_scope_declarations_agree(first):
    def declaration(scope):
        return {"name": NAME, "extra": {"implementation": "rust", "wakeup_scope": scope}}

    raw = {
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": declaration(first)}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": declaration(None if first else "explicit")}},
        ]
    }
    config = init.load_omni_transfer_config(config_dict=raw, deployment_scope="generated")
    assert config.connectors["0", "1"].extra["wakeup_scope"] == "explicit"


def test_oversized_claim_is_consumed_before_allocating():
    with _endpoint(wakeup_scope=uuid.uuid4().hex) as endpoint:
        ok, _, meta = endpoint.put(0, 1, "large", 1)
        assert ok
        path = Path("/dev/shm") / meta["shm"]["name"]
        with path.open("r+b") as file:
            file.truncate((1 << 30) + 1)  # Sparse length, no allocation of the hole.
        with pytest.raises(PermanentTransferError, match="length"):
            endpoint.get(0, 1, "large")
        assert not path.exists() and endpoint.get(0, 1, "large") is None


@pytest.mark.parametrize("atomic", [False, True])
def test_deadline_integrity_and_claimed_failure(atomic):
    options = {"atomic_chunk_shm": atomic, "wakeup_scope": uuid.uuid4().hex}
    with _endpoint(**options) as endpoint:
        ok, size, meta = endpoint.put("0", "1", "item", {"ok": True})
        assert ok
        assert endpoint.put("0", "1", "item", "other") == (False, 0, None)
        assert endpoint.get_with_deadline("0", "1", "item", deadline=time.monotonic() - 1) is None
        with pytest.raises(PermanentTransferError, match="does not match"):
            endpoint.get("0", "1", "item", {"shm": {"name": "foreign"}})
        with pytest.raises(PermanentTransferError, match="conflicting"):
            endpoint.get("0", "1", "item", meta | {"size": size + 1})
        assert endpoint.get("0", "1", "item", meta) == ({"ok": True}, size)
        _, _, meta = endpoint.put("0", "1", "broken", 1)
        (Path("/dev/shm") / meta["shm"]["name"]).write_bytes(b"\xc1")
        with pytest.raises(PermanentTransferError, match="claimed") as exc:
            endpoint.get("0", "1", "broken", meta)
        assert isinstance(exc.value.__cause__, ValueError)
        assert endpoint.get("0", "1", "broken", meta) is None
        _, _, meta = endpoint.put("0", "1", "short", {"x": 7})
        (Path("/dev/shm") / meta["shm"]["name"]).write_bytes(b"\xc0")
        with pytest.raises(PermanentTransferError, match="length"):
            endpoint.get("0", "1", "short", meta)
        assert endpoint.get("0", "1", "short") is None


@pytest.mark.parametrize(
    "key", ["../other", "a/b", ".", "..", "", "bad\0name", "omni_shm_v1_unknown", "shm_x_lockfile.lock"]
)
def test_unscoped_locked_keys_reject_paths_and_reserved_names(key):
    with _endpoint() as endpoint:
        with pytest.raises(PermanentTransferError, match="unscoped"):
            endpoint.put("0", "1", key, 7)
        with pytest.raises(PermanentTransferError, match="unscoped"):
            endpoint.get("0", "1", key)


@pytest.mark.parametrize("atomic", [False, True])
def test_cleanup_is_generation_checked_and_bounded(atomic):
    config = {"wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": atomic}
    with _endpoint(**config) as old, _endpoint(**config) as new:
        for key in ("r_0", "r_1", "r_2", "r_other", "s_0"):
            assert old.put("0", "1", key, key)[0]
        assert new.get("0", "1", "r_0")[0] == "r_0"
        assert new.put("0", "1", "r_0", "replacement")[0]
        assert not old.cleanup("r_0")
        assert old.cleanup_prefix("r_") == 2
        assert old.get("0", "1", "r_1") is None
        assert old.get("0", "1", "r_0")[0] == "replacement"
        assert new.get("0", "1", "r_other")[0] == "r_other"
        old.close()
        assert new.get("0", "1", "s_0") is None


def test_scoped_visibility_rejects_absent_or_incompatible_peer():
    scope = uuid.uuid4().hex
    with _endpoint(wakeup_scope=scope, stage_id=0) as tx:
        assert tx.put(0, 1, "key", 1) == (False, 0, None)
        with _endpoint(wakeup_scope=scope, stage_id=1, atomic_chunk_shm=True):
            assert tx.put(0, 1, "key", 1) == (False, 0, None)
        with _endpoint(wakeup_scope=scope, stage_id=1) as rx:
            assert tx.put(0, 1, "key", 1)[0]
            assert rx.get(0, 1, "key")[0] == 1


@pytest.mark.parametrize("key", ["size", "shm"])
def test_handle_field_name_is_also_a_valid_request_key(key):
    with _endpoint(wakeup_scope=uuid.uuid4().hex) as endpoint:
        for keyed in (False, True):
            ok, size, meta = endpoint.put(0, 1, key, "valid")
            with pytest.raises(PermanentTransferError, match="does not match"):
                endpoint.get(0, 1, key, {"shm": {}})
            assert ok and endpoint.get(0, 1, key, {key: meta} if keyed else meta) == ("valid", size)


def test_transport_selection_and_canonical_config(monkeypatch):
    decl = {"name": NAME}
    raw = {
        "connectors": {"x": decl},
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "x"}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": "x"}},
        ],
    }
    monkeypatch.setenv(ENV, "rust_full")
    transfer = init.load_omni_transfer_config(config_dict=raw, deployment_scope="unit")
    edge = transfer.connectors["0", "1"]
    assert edge.extra == {"implementation": "rust", "wakeup_scope": "unit"}
    assert "extra" not in decl
    rx_config = init.get_stage_connector_config(transfer, 1)
    assert rx_config["from_stage_0"]["spec"]["extra"]["role"] == "receiver"
    (rx,) = init.create_connectors_from_config(transfer.connectors, caller_stage_id=1).values()
    with rx:
        assert rx.backend == "rust" and rx.stage_id == 1 and rx.config["role"] == "receiver"
    assert connector_hash_factors({"name": NAME, "extra": edge.extra}) == {"name": NAME, "extra": {}}
    with pytest.raises(ValueError, match="requires implementation"):
        OmniConnectorFactory.create_connector(ConnectorSpec(NAME, {"implementation": "python"}))
    monkeypatch.delenv(ENV)
    with OmniConnectorFactory.create_connector(ConnectorSpec(NAME)) as control:
        assert type(control) is SharedMemoryConnector


@pytest.mark.parametrize("choice", ["unknown", "", None, 1])
def test_invalid_implementation_cannot_fall_back(choice):
    with pytest.raises(ValueError, match="implementation"):
        OmniConnectorFactory.create_connector(ConnectorSpec(NAME, {"implementation": choice}))


@pytest.mark.parametrize(
    "bad",
    [
        {"stage_id": -2},
        {"stage_id": True},
        {"stage_id": 1 << 40},
        {"role": "maybe"},
        {"atomic_chunk_shm": "yes"},
        {"wakeup_scope": "  "},
    ],
)
def test_invalid_native_endpoint_spec_fails_before_open(bad):
    with pytest.raises((ValueError, TypeError)):
        _endpoint(**bad)


def test_reject_mixed_and_inconsistent_routes(monkeypatch):
    native = {"name": NAME, "extra": {"implementation": "rust"}}
    for fields in ({"implementation": "python"}, {"implementation": "rust", "atomic_chunk_shm": True}):
        raw = {
            "stages": [
                {"stage_id": 0, "output_connectors": {"to_stage_1": native}},
                {"stage_id": 1, "input_connectors": {"from_stage_0": {"name": NAME, "extra": fields}}},
            ]
        }
        with pytest.raises(ValueError, match="Conflicting"):
            init.load_omni_transfer_config(config_dict=raw)
    spec = ConnectorSpec(NAME, native["extra"])
    with pytest.raises(RuntimeError, match="not on the requested route"):
        init.create_connectors_from_config({("0", "1"): spec}, caller_stage_id=2)
    with pytest.raises(RuntimeError, match="role does not match"):
        init.create_connectors_from_config({("0", "1"): spec}, caller_stage_id=1, is_sender=True)
    monkeypatch.setattr(init, "get_connectors_config_for_stage", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        init.get_stage_connector_config(init.OmniTransferConfig({("0", "1"): spec}), 1)


def test_no_registry_platform_or_extension_fallback(monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setitem(OmniConnectorFactory._registry, "Unknown", _blocked)
    with pytest.raises(ValueError, match="unsupported native connector"):
        OmniConnectorFactory.create_connector(ConnectorSpec("Unknown", {"implementation": "rust"}))
    with monkeypatch.context() as mp:
        mp.setattr(factory, "import_module", lambda name: SimpleNamespace(NATIVE_ENDPOINT_API_VERSION=0))
        with pytest.raises(RuntimeError, match="version 1"):
            _endpoint()
    monkeypatch.setattr(current_omni_platform, "get_shared_memory_connector_cls", _blocked)
    with pytest.raises(ValueError, match="platform override"):
        _endpoint()


def test_native_kv_constructor_error_is_not_a_cache_miss():
    manager = object.__new__(kv_transfer_manager.OmniKVTransferManager)
    manager._connector = None
    manager.config = SimpleNamespace(connector_config={"type": "Unknown", "implementation": "rust"}, stage_id=0)
    with pytest.raises(ValueError, match="unsupported native connector"):
        _ = manager.connector
    assert manager._connector is None
