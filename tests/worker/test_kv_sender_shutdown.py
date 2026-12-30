# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR shutdown releases an owned SHM sender without withdrawing a live peer's unread KV."""

import fcntl
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch
from uuid import uuid4

import pytest
import torch

from tests.distributed.omni_connectors.test_native_kv_transfer import _config
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
BACKEND = "VLLM_OMNI_CONNECTOR_BACKEND"


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def atomic(request, monkeypatch):
    monkeypatch.setenv(BACKEND, "python")
    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "1")
    return request.param


def _manager(scope, atomic, stage=0):
    config = _config(scope, stage, atomic, enable_kv_async_prefetch=stage == 0)
    return OmniKVTransferManager.from_od_config(SimpleNamespace(omni_kv_config=config))


def _runner(manager):
    runner = object.__new__(OmniARModelRunner)
    runner.kv_transfer_manager = manager
    return runner


def _send_then_exit(channel, scope, atomic):
    os.environ[BACKEND] = "python"
    manager = _manager(scope, atomic)
    tx = manager.connector
    assert type(tx) is SharedMemoryConnector and tx.get_wakeup_generation() is not None
    marker, fifo = Path(tx._visibility_path), Path(tx._wake_path)
    runner = _runner(manager)
    runner.model = SimpleNamespace()
    runner.req_states = SimpleNamespace(req_id_to_index={})
    runner.cache_config = SimpleNamespace(block_size=1, cache_dtype="auto")
    keys = torch.arange(4, dtype=torch.float32).reshape(2, 1, 1, 2)
    runner.kv_caches = [(keys, keys + 10)]
    done = {name: dict(seq_len=1, block_ids=[i]) for i, name in enumerate(("read", "pending"))}
    runner._handle_kv_transfer_pre(SimpleNamespace(finished_requests_needing_kv_transfer=done))
    first, last = tx._pending_keys
    assert tx._shm_exists(first) and tx._shm_exists(last)
    names = [tx._shm_name(key) for key in (first, last)]
    paths = [Path(tx.shm_directory) / name for name in names]
    if not atomic:
        paths.extend(Path(tx._lock_file(name)) for name in names)
    channel.send((marker, fifo, Path(tx._scope_dir), last, paths))
    assert channel.poll(60) and channel.recv()
    assert not tx._shm_exists(first) and tx._shm_exists(last)
    with patch.object(OmniGPUModelRunner, "shutdown") as base:
        runner.shutdown()
        runner.shutdown()
        assert base.call_count == 2
    assert runner._ensure_kv_transfer_manager() is manager
    assert manager.connector is None and manager._connector is False and manager._prefetch_executor is None
    assert tx._scope_fd is None and not marker.exists() and not fifo.exists()
    manager.close()
    tx.close()
    tx.__del__()
    assert tx._shm_exists(last)


@pytest.mark.parametrize("receiver", ["python", "rust_full"])
def test_live_receiver_after_sender_process_exit(atomic, receiver, monkeypatch):
    peer_type = SharedMemoryConnector if receiver == "python" else pytest.importorskip("_omni_shm").NativeEndpoint
    monkeypatch.setenv(BACKEND, receiver)
    scope = uuid4().hex
    # Spawn, so the sender cannot inherit any of the receiver's scope leases.
    ctx = multiprocessing.get_context("spawn")
    with closing(_manager(scope, atomic, 1)) as rx:
        peer = rx.connector
        assert type(peer) is peer_type
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_send_then_exit, args=(child, scope, atomic))
        process.start()
        child.close()
        try:
            with parent:
                assert parent.poll(90)
                marker, fifo, guard, last, paths = parent.recv()
                [peer_marker] = marker.parent.glob("1_*")
                assert marker.exists() and fifo.exists()
                data, size = rx.receive_kv_cache_for_request("read")
                assert size > 0 and data["layer_blocks"]["key_cache"][0].tolist() == [[[0, 1]]]
                parent.send(True)
        finally:
            process.join(60)
        assert process.exitcode == 0
        assert not marker.exists() and not fifo.exists()
        fd = os.open(guard, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        with closing(SharedMemoryConnector(dict(wakeup_scope=uuid4().hex, atomic_chunk_shm=atomic))):
            assert not marker.exists() and peer_marker.exists()
            data, size = rx.receive_kv_cache_for_request("pending")
            assert size > 0 and data["layer_blocks"]["value_cache"][0].tolist() == [[[12, 13]]]
            assert peer.get("0", "1", last) is None
    assert not any(path.exists() for path in [guard, marker.parent, fifo.parent, *paths])


@pytest.mark.parametrize("read", [True, False])
def test_last_sender_retires_scope(atomic, read):
    scope = uuid4().hex
    manager = _manager(scope, atomic)
    tx = manager.connector
    marker, guard = Path(tx._visibility_path), Path(tx._scope_dir)
    with closing(_manager(scope, atomic, 1)) as rx:
        peer = rx.connector
        assert tx.put("0", "1", "k", 1)[0]
        if read:
            assert peer.get("0", "1", "k")[0] == 1
    assert tx._shm_exists("k") is not read
    with patch.object(OmniGPUModelRunner, "shutdown"), patch.object(tx, "_cleanup_locked", side_effect=AssertionError):
        _runner(manager).shutdown()
    assert not tx._shm_exists("k") and not marker.exists() and not guard.exists()


@pytest.mark.parametrize("phase", ["shutdown_prefetch", "_close_wakeups", "_drop_visibility"])
def test_shutdown_exception_releases_scope_and_runs_super(atomic, phase):
    manager = _manager(uuid4().hex, atomic)
    tx = manager.connector
    fd, guard = tx._scope_fd, Path(tx._scope_dir)
    owner = manager if phase == "shutdown_prefetch" else tx
    try:
        with patch.object(OmniGPUModelRunner, "shutdown") as base:
            with (
                patch.object(owner, phase, side_effect=RuntimeError("injected")),
                pytest.raises(RuntimeError, match="injected"),
            ):
                _runner(manager).shutdown()
            base.assert_called_once()
        assert manager._connector is False and tx._scope_fd is None and not guard.exists()
        with pytest.raises(OSError):
            os.fstat(fd)
        if phase != "_drop_visibility":
            assert tx._visibility_path is None
    finally:
        tx._drop_visibility()
        manager.close()


def test_shutdown_fences_after_inflight_put(atomic, monkeypatch):
    scope = uuid4().hex
    manager = _manager(scope, atomic)
    tx = manager.connector
    inside, release, fencing = Event(), Event(), Event()
    publish, fence = tx._publish_atomic, tx._fence_publications

    def blocked(*args):
        inside.set()
        assert release.wait(10)
        return publish(*args)

    def closing_sender(**kw):
        fencing.set()
        return fence(**kw)

    monkeypatch.setattr(tx, "_publish_atomic", blocked)
    monkeypatch.setattr(tx, "_fence_publications", closing_sender)
    with closing(_manager(scope, atomic, 1)) as rx, patch.object(OmniGPUModelRunner, "shutdown"):
        peer = rx.connector
        with ThreadPoolExecutor(max_workers=2) as pool:
            put = pool.submit(tx.put, "0", "1", "k", 42)
            try:
                assert inside.wait(10)
                shutdown = pool.submit(_runner(manager).shutdown)
                assert fencing.wait(10) and not shutdown.done() and not tx._closed
            finally:
                release.set()
            assert put.result(timeout=10)[0]
            shutdown.result(timeout=10)
        with pytest.raises(PermanentTransferError, match="closed"):
            tx.put("0", "1", "new", 0)
        assert manager.connector is None and peer.get("0", "1", "k")[0] == 42


@pytest.mark.parametrize(
    "kind", ["lazy", "disabled", "other", "recv", "no_send", "unscoped", "no_fd", "manager_subclass", "shm_subclass"]
)
def test_ineligible_sender_untouched(atomic, kind):
    class OtherManager(OmniKVTransferManager):
        pass

    class OtherSHM(SharedMemoryConnector):
        pass

    cls = OtherManager if kind == "manager_subclass" else OmniKVTransferManager
    cfg = OmniKVCacheConfig(need_send_cache=kind != "no_send", need_recv_cache=kind == "recv")
    with closing(cls(cfg, async_prefetch=True)) as manager:
        if kind == "disabled":
            manager._connector = False
        elif kind == "other":
            manager._connector = Mock()
        elif kind != "lazy":
            shm = OtherSHM if kind == "shm_subclass" else SharedMemoryConnector
            manager._connector = shm(
                dict(wakeup_scope=None if kind == "unscoped" else uuid4().hex, atomic_chunk_shm=atomic)
            )
        original = manager._connector
        with (
            patch.object(OmniGPUModelRunner, "shutdown") as base,
            patch.object(OmniKVTransferManager, "connector", new_callable=PropertyMock, side_effect=AssertionError),
        ):
            if kind == "no_fd":
                with patch.object(original, "_scope_fd", None):
                    _runner(manager).shutdown()
            else:
                _runner(manager).shutdown()
            base.assert_called_once()
        assert manager._connector is original and manager._prefetch_executor is not None
        if isinstance(original, SharedMemoryConnector):
            assert not original._closed
        if kind == "other":
            original.close.assert_not_called()


def test_native_session_keeps_native_shutdown(atomic, monkeypatch):
    native = pytest.importorskip("_omni_shm")
    monkeypatch.setenv(BACKEND, "rust_full")
    with closing(_manager(uuid4().hex, atomic)) as manager:
        assert type(manager) is native.KVTransfer
        monkeypatch.setenv(BACKEND, "python")
        with patch.object(OmniGPUModelRunner, "shutdown"):
            _runner(manager).shutdown()
        assert manager.stats()["closed"] == 1
