# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for SharedMemoryConnector focusing on TP / CFG / metadata fallback."""

import errno
import fcntl
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import (
    SharedMemoryConnector,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture()
def connector():
    c = SharedMemoryConnector({})
    yield c
    c.close()


# ── Key-based read (the fundamental SHM path) ────────────────────────


class TestKeyBasedReadWrite:
    def test_deadline_receive_does_not_wait_for_writer_lock(self, connector):
        key = "deadline_locked_payload"
        connector.put("0", "1", key, {"value": 7})
        with open(f"/dev/shm/shm_{key}_lockfile.lock", "rb+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            assert connector.get_with_deadline("0", "1", key, deadline=time.monotonic() + 1) is None
        assert connector.get_with_deadline("0", "1", key, deadline=time.monotonic() - 1) is None
        assert connector.get_with_deadline("0", "1", key, deadline=time.monotonic() + 1)[0] == {"value": 7}

    def test_put_then_get_by_key(self, connector):
        data = {"hello": "world", "n": 42}
        ok, size, meta = connector.put("s0", "s1", "test_key_1", data)
        assert ok
        assert size > 0
        assert "shm" in meta
        assert "test_key_1" in connector._pending_keys

        result = connector.get("s0", "s1", "test_key_1", metadata=None)
        assert result is not None
        obj, rsize = result
        assert obj == data
        assert rsize == size
        assert "test_key_1" not in connector._pending_keys
        assert connector._metrics["gets"] == 1

    def test_tensor_payload_removes_lock_file(self, connector):
        key = "tensor_payload"
        payload = torch.ones(2, 2)
        ok, _, metadata = connector.put("s0", "s1", key, payload)
        assert ok

        result = connector.get("s0", "s1", key, metadata=metadata)

        assert result is not None
        assert torch.equal(result[0], payload)
        assert not os.path.exists(f"/dev/shm/shm_{key}_lockfile.lock")

    def test_falsey_payload_removes_lock_file(self, connector):
        key = "falsey_payload"
        ok, _, metadata = connector.put("s0", "s1", key, 0)
        assert ok

        result = connector.get("s0", "s1", key, metadata=metadata)

        assert result is not None
        assert result[0] == 0
        assert not os.path.exists(f"/dev/shm/shm_{key}_lockfile.lock")

    def test_get_nonexistent_key_returns_none(self, connector):
        result = connector.get("s0", "s1", "no_such_key_xyz", metadata=None)
        assert result is None

    def test_get_does_not_open_shm_during_locked_write(self, connector, tmp_path, monkeypatch, mocker):
        import threading

        # Isolate the publication lock from the host's coordination directory.
        monkeypatch.setattr(connector, "shm_directory", str(tmp_path))
        entered, release = threading.Event(), threading.Event()
        original = os.write
        opens = mocker.spy(connector, "_read_bytes")

        def pause_write(fd, data):
            entered.set()
            assert release.wait(timeout=5)
            return original(fd, data)

        key = "sizing_" + uuid.uuid4().hex[:16]
        result = []
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", pause_write)
            writer = threading.Thread(target=lambda: result.append(connector.put("0", "1", key, {"ready": True})))
            writer.start()
            try:
                assert entered.wait(timeout=5)
                before_read = opens.call_count
                assert connector.get("0", "1", key) is None
                assert opens.call_count == before_read
            finally:
                release.set()
                writer.join(timeout=5)
        assert not writer.is_alive()
        assert result[0][0]
        assert connector.get("0", "1", key, metadata=result[0][2])[0] == {"ready": True}

    def test_rank_aware_keys_independent(self, connector):
        """Each TP rank writes/reads its own key — simulates homogeneous TP."""
        payloads = {}
        for rank in range(4):
            key = f"req1_s0_0_{rank}_{rank}"
            data = {"rank": rank, "values": list(range(rank, rank + 3))}
            ok, _, _ = connector.put("s0", "s1", key, data)
            assert ok
            payloads[rank] = data

        for rank in range(4):
            key = f"req1_s0_0_{rank}_{rank}"
            result = connector.get("s0", "s1", key, metadata=None)
            assert result is not None
            obj, _ = result
            assert obj == payloads[rank]


# ── Metadata fallback behaviour ──────────────────────────────────────


class TestMetadataFallback:
    def test_rdma_style_metadata_falls_back_to_key(self, connector):
        """source_host/source_port metadata should be ignored; key read used."""
        data = {"payload": True}
        connector.put("s0", "s1", "fb_key_1", data)

        rdma_meta = {"source_host": "10.0.0.1", "source_port": 12345}
        result = connector.get("s0", "s1", "fb_key_1", metadata=rdma_meta)
        assert result is not None
        obj, _ = result
        assert obj == data

    def test_non_dict_metadata_falls_back_to_key(self, connector):
        data = {"val": 99}
        connector.put("s0", "s1", "fb_key_2", data)

        result = connector.get("s0", "s1", "fb_key_2", metadata="not_a_dict")
        assert result is not None
        obj, _ = result
        assert obj == data

    def test_empty_dict_metadata_falls_back_to_key(self, connector):
        data = {"x": 1}
        connector.put("s0", "s1", "fb_key_3", data)

        result = connector.get("s0", "s1", "fb_key_3", metadata={})
        assert result is not None
        obj, _ = result
        assert obj == data

    def test_shm_handle_metadata_still_works(self, connector):
        """When metadata contains a proper 'shm' handle, use it directly."""
        data = {"direct": True}
        ok, size, meta = connector.put("s0", "s1", "shm_direct_1", data)
        assert ok
        result = connector.get("s0", "s1", "shm_direct_1", metadata=meta)
        assert result is not None
        obj, _ = result
        assert obj == data

    def test_metadata_keyed_by_request_id(self, connector):
        """Metadata wrapped as {get_key: actual_meta} should be unwrapped."""
        data = {"wrapped": True}
        ok, size, meta = connector.put("s0", "s1", "wrap_key", data)
        assert ok
        wrapped = {"wrap_key": meta}
        result = connector.get("s0", "s1", "wrap_key", metadata=wrapped)
        assert result is not None
        obj, _ = result
        assert obj == data


# ── Heterogeneous TP multi-key read ──────────────────────────────────


class TestHeteroTPMultiKey:
    def test_receiver_reads_multiple_sender_keys(self, connector):
        """Simulates from_tp=2 -> to_tp=1: receiver reads 2 keys and merges."""
        for sender_rank in range(2):
            key = f"req1_s0_0_{sender_rank}_0"
            data = {"sender": sender_rank, "shard": [sender_rank * 10]}
            connector.put("s0", "s1", key, data)

        shards = []
        for sender_rank in range(2):
            key = f"req1_s0_0_{sender_rank}_0"
            result = connector.get("s0", "s1", key, metadata=None)
            assert result is not None
            obj, _ = result
            shards.append(obj)

        assert len(shards) == 2
        assert shards[0]["sender"] == 0
        assert shards[1]["sender"] == 1

    def test_sender_writes_multiple_receiver_keys(self, connector):
        """Simulates from_tp=1 -> to_tp=2: sender writes 2 sliced keys."""
        for recv_rank in range(2):
            key = f"req1_s0_0_0_{recv_rank}"
            data = {"target": recv_rank, "slice": list(range(recv_rank, recv_rank + 2))}
            connector.put("s0", "s1", key, data)

        for recv_rank in range(2):
            key = f"req1_s0_0_0_{recv_rank}"
            result = connector.get("s0", "s1", key, metadata=None)
            assert result is not None
            obj, _ = result
            assert obj["target"] == recv_rank


# ── Cleanup ──────────────────────────────────────────────────────────


class TestCleanup:
    def test_cleanup_removes_unconsumed_segment(self, connector):
        data = {"leak": True}
        connector.put("s0", "s1", "cleanup_req_42", data)
        assert "cleanup_req_42" in connector._pending_keys

        assert connector.cleanup("cleanup_req_42") is True
        assert "cleanup_req_42" not in connector._pending_keys

        result = connector.get("s0", "s1", "cleanup_req_42", metadata=None)
        assert result is None

    def test_cleanup_noop_for_consumed_segment(self, connector):
        data = {"consumed": True}
        connector.put("s0", "s1", "consumed_req_99", data)
        connector.get("s0", "s1", "consumed_req_99", metadata=None)

        assert connector.cleanup("consumed_req_99") is False
        assert "consumed_req_99" not in connector._pending_keys

    def test_close_cleans_all_pending(self, connector):
        for i in range(3):
            connector.put("s0", "s1", f"close_test_{i}", {"i": i})

        assert len(connector._pending_keys) == 3
        connector.close()
        assert len(connector._pending_keys) == 0


@pytest.mark.parametrize("suffix", ["_1_2", "_1", "_suffix"])
def test_cleanup_preserves_other_request_keys(connector, suffix):
    request_id = f"ownership_{uuid.uuid4().hex}"
    own_key = f"{request_id}_0_0"
    sibling_key = f"{request_id}{suffix}_0_0"
    assert connector.put("0", "1", own_key, "own")[0]
    assert connector.put("0", "1", sibling_key, "sibling")[0]

    # A raw request id is not an exact key and must not match any chunks.
    connector.cleanup(request_id)
    assert connector.get("0", "1", own_key)[0] == "own"
    connector.cleanup(own_key)
    assert connector.get("0", "1", sibling_key)[0] == "sibling"


def test_sender_reaps_keys_consumed_by_another_connector(connector):
    receiver = SharedMemoryConnector({})
    prefix = f"reap_{uuid.uuid4().hex}"
    try:
        for index in range(256):
            key = f"{prefix}_{index}"
            assert connector.put("0", "1", key, index)[0]
            assert receiver.get("0", "1", key)[0] == index
            assert len(connector._pending_keys) <= 1
        connector.reap_consumed()
        assert not connector._pending_keys
    finally:
        receiver.close()


def test_reap_rotates_past_unread_keys(connector):
    receiver = SharedMemoryConnector({})
    prefix = f"rotate_{uuid.uuid4().hex}"
    try:
        for index in range(130):
            assert connector.put("0", "1", f"{prefix}_{index}", index)[0]
        for index in range(65, 130):
            assert receiver.get("0", "1", f"{prefix}_{index}")[0] == index
        for _ in range(3):
            connector.reap_consumed()
        assert len(connector._pending_keys) == 65
        assert connector.get("0", "1", f"{prefix}_0")[0] == 0
    finally:
        receiver.close()


def test_consumed_bad_payload_removes_lock_file(connector, monkeypatch):
    key = f"bad_payload_{uuid.uuid4().hex}"
    assert connector.put("0", "1", key, "payload")[0]

    def fail_deserialize(_data):
        raise ValueError("invalid payload")

    monkeypatch.setattr(connector._serde, "deserialize", fail_deserialize)
    with pytest.raises(PermanentTransferError, match="invalid payload"):
        connector.get("0", "1", key)
    assert not os.path.exists(f"/dev/shm/shm_{key}_lockfile.lock")
    connector.reap_consumed()
    assert key not in connector._pending_keys


@pytest.mark.parametrize("suffix", ["_1_2", "_1", "_0", "_suffix"])
def test_cleanup_prefix_only_matches_own_chunk_keys(connector, suffix):
    request_id = f"prefix_{uuid.uuid4().hex}"
    own_keys = [f"{request_id}_0_{i}" for i in range(3)]
    sibling_key = f"{request_id}{suffix}_0_0"
    for key in own_keys:
        assert connector.put("0", "1", key, key)[0]
    assert connector.put("0", "1", sibling_key, "sibling")[0]
    # A consumed chunk is no longer counted as reclaimed.
    assert connector.get("0", "1", own_keys[0])[0] == own_keys[0]

    assert connector.cleanup_prefix(f"{request_id}_0_") == 2
    for key in own_keys:
        assert key not in connector._pending_keys
        assert connector.get("0", "1", key) is None
    assert connector.get("0", "1", sibling_key)[0] == "sibling"


# ── Arrival wakeups ───────────────────────────────────────────────────


def _stage_connector(stage_id):
    return SharedMemoryConnector({"stage_id": stage_id})


def test_wakeup_discovery_only_scans_deployment_directory(monkeypatch, tmp_path):
    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as module

    directory = tmp_path / "deployment"
    monkeypatch.setattr(module.SharedMemoryConnector, "_wakeup_directory", lambda self: str(directory))
    original_scandir = os.scandir
    scanned = []

    def scoped_scandir(path):
        # A parent-directory scan would recreate the performance regression.
        assert os.fspath(path) == str(directory)
        scanned.append(path)
        return original_scandir(path)

    monkeypatch.setattr(module.glob.os, "scandir", scoped_scandir)
    sender, receiver = _stage_connector(86), _stage_connector(87)
    try:
        generation = receiver.get_wakeup_generation()
        assert generation is not None
        assert os.path.dirname(receiver._wake_path) == str(directory)
        sender._wake_receiver(87)
        assert receiver.wait_for_change(generation, timeout=0.5)
        assert scanned
    finally:
        sender.close()
        receiver.close()


def test_missing_wakeup_directory_keeps_payload_transport_working(monkeypatch, tmp_path):
    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as module

    directory = tmp_path / "missing"
    monkeypatch.setattr(module.SharedMemoryConnector, "_wakeup_directory", lambda self: str(directory))
    sender, receiver = _stage_connector(88), _stage_connector(89)
    key = f"wake_{uuid.uuid4().hex}"
    try:
        assert sender.put("88", "89", key, {"value": 1})[0]
        assert not directory.exists()
        assert receiver.get("88", "89", key)[0] == {"value": 1}
    finally:
        sender.close()
        receiver.close()


def test_put_wakes_waiting_receiver():
    sender, receiver = _stage_connector(70), _stage_connector(71)
    try:
        generation = receiver.get_wakeup_generation()
        assert generation is not None
        start = time.monotonic()
        assert receiver.wait_for_change(generation, timeout=0.05) is False
        assert time.monotonic() - start >= 0.04  # no arrival: blocks for the timeout

        key = f"wake_{uuid.uuid4().hex}"
        sender.put("70", "71", key, {"value": 1})
        start = time.monotonic()
        assert receiver.wait_for_change(generation, timeout=5) is True
        assert time.monotonic() - start < 0.5
        assert receiver.get("70", "71", key)[0] == {"value": 1}
        # Drained: the next wait blocks again.
        assert receiver.wait_for_change(receiver.get_wakeup_generation(), timeout=0.02) is False
    finally:
        sender.close()
        receiver.close()


def test_receiver_does_not_spin_after_sender_closes():
    sender, receiver = _stage_connector(72), _stage_connector(73)
    try:
        receiver.get_wakeup_generation()
        sender.put("72", "73", f"wake_{uuid.uuid4().hex}", {"value": 1})
        sender.close()  # the only external writer goes away
        generation = receiver.get_wakeup_generation()
        receiver.wait_for_change(generation, timeout=1)
        generation = receiver.get_wakeup_generation()
        start = time.monotonic()
        assert receiver.wait_for_change(generation, timeout=0.05) is False
        assert time.monotonic() - start >= 0.04
    finally:
        receiver.close()


def test_wakeups_can_be_disabled_and_close_unlinks_fifo(monkeypatch):
    receiver = _stage_connector(74)
    assert receiver.get_wakeup_generation() is not None
    path = receiver._wake_path
    assert os.path.exists(path)
    receiver.close()
    assert not os.path.exists(path)

    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "0")
    sender, receiver = _stage_connector(75), _stage_connector(76)
    try:
        assert receiver.get_wakeup_generation() is None  # caller keeps its timed poll
        key = f"wake_{uuid.uuid4().hex}"
        assert sender.put("75", "76", key, {"value": 2})[0]
        assert receiver.get("75", "76", key)[0] == {"value": 2}
    finally:
        sender.close()
        receiver.close()


def _sibling_receiver(stage_id, ready, result):
    receiver = _stage_connector(stage_id)
    generation = receiver.get_wakeup_generation()
    ready.set()
    start = time.monotonic()
    woke = receiver.wait_for_change(generation, timeout=5)
    result.put((woke, time.monotonic() - start))
    receiver.close()


def _sibling_sender(stage_id, key):
    with closing(_stage_connector(stage_id - 1)) as sender:
        assert sender.put(str(stage_id - 1), str(stage_id), key, {"value": 3})[0]


def test_sibling_stage_processes_share_wakeups():
    # Stage engine processes are siblings under the launching process.
    import multiprocessing

    ctx = multiprocessing.get_context("fork")
    ready, result = ctx.Event(), ctx.Queue()
    key = f"wake_{uuid.uuid4().hex}"
    receiver = ctx.Process(target=_sibling_receiver, args=(78, ready, result))
    receiver.start()
    assert ready.wait(5)
    time.sleep(0.05)
    sender = ctx.Process(target=_sibling_sender, args=(78, key))
    sender.start()
    sender.join(5)
    woke, waited = result.get(timeout=5)
    receiver.join(5)
    assert woke and waited < 1.0
    assert sender.exitcode == receiver.exitcode == 0


def test_same_stage_receivers_are_independent_across_close_and_restart():
    sender = _stage_connector(80)
    first, second = _stage_connector(81), _stage_connector(81)
    replacement = None
    try:
        first_generation = first.get_wakeup_generation()
        second_generation = second.get_wakeup_generation()
        assert first._wake_path != second._wake_path
        sender._wake_receiver(81)
        assert first.wait_for_change(first_generation, timeout=0.5)
        assert second.wait_for_change(second_generation, timeout=0.5)
        second_generation = second.get_wakeup_generation()
        first.close()
        assert first.get_wakeup_generation() is None
        assert os.path.exists(second._wake_path)
        replacement = _stage_connector(81)
        replacement_generation = replacement.get_wakeup_generation()
        sender._wake_receiver(81)
        assert second.wait_for_change(second_generation, timeout=0.5)
        assert replacement.wait_for_change(replacement_generation, timeout=0.5)
    finally:
        sender.close()
        first.close()
        second.close()
        if replacement is not None:
            replacement.close()


def test_partial_receiver_open_closes_fd_and_removes_only_own_fifo(monkeypatch, tmp_path):
    import errno

    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as module

    monkeypatch.setattr(module.SharedMemoryConnector, "_wakeup_directory", lambda self: str(tmp_path))
    receiver = _stage_connector(82)
    peer_path = tmp_path / "stage_82_peer"
    os.mkfifo(peer_path, 0o600)
    original_open = os.open
    opened = []

    def fail_hold_open(path, flags, *args, **kwargs):
        if flags & os.O_WRONLY:
            raise OSError(errno.EMFILE, "injected fd exhaustion")
        fd = original_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(module.os, "open", fail_hold_open)
    try:
        assert receiver.get_wakeup_generation() is None
        assert list(tmp_path.iterdir()) == [peer_path]
        assert len(opened) == 1
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(opened[0])
    finally:
        receiver.close()


def test_wakeup_ignores_stale_fifo_and_non_fifo_paths(monkeypatch, tmp_path):
    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as module

    monkeypatch.setattr(module.SharedMemoryConnector, "_wakeup_directory", lambda self: str(tmp_path))
    sender, receiver = _stage_connector(83), _stage_connector(84)
    plain = tmp_path / "84_plain"
    plain.write_text("unchanged")
    (tmp_path / "84_link").symlink_to(plain)
    os.mkfifo(tmp_path / "84_stale", 0o600)
    try:
        generation = receiver.get_wakeup_generation()
        sender._wake_receiver(84)
        assert receiver.wait_for_change(generation, timeout=0.5)
        assert plain.read_text() == "unchanged"
        assert (tmp_path / "84_stale").exists()
    finally:
        sender.close()
        receiver.close()


def test_waiter_does_not_read_fd_reused_after_close(monkeypatch, tmp_path):
    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as module

    receiver = _stage_connector(85)
    generation = receiver.get_wakeup_generation()
    read_fd = receiver._wake_read_fd
    path = tmp_path / "unrelated_ipc"
    path.write_bytes(b"untouched")
    reused = []

    def close_during_select(*args):
        receiver.close()
        fd = os.open(path, os.O_RDONLY)
        if fd != read_fd:
            os.dup2(fd, read_fd)
            os.close(fd)
        reused.append(read_fd)
        return [read_fd], [], []

    monkeypatch.setattr(module.select, "select", close_during_select)
    try:
        assert not receiver.wait_for_change(generation, timeout=0.1)
        assert os.lseek(read_fd, 0, os.SEEK_CUR) == 0
    finally:
        for fd in reused:
            os.close(fd)
        receiver.close()


def test_deployment_scope_survives_different_worker_parents(monkeypatch):
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        load_omni_transfer_config,
        resolve_connector_spec,
    )

    # Build connectors the way stage workers do: the launcher stores the scope
    # in the edge's extra, and the factory passes that extra as the config.
    transfer_config = load_omni_transfer_config(
        config_dict={"stage_args": [{"stage_id": 0}, {"stage_id": 1, "engine_input_source": [0]}]}
    )
    edge = transfer_config.connectors[("0", "1")]
    monkeypatch.setattr(os, "getppid", lambda: 111)
    receiver = OmniConnectorFactory.create_connector(resolve_connector_spec(edge, stage_id=1, role="receiver"))
    monkeypatch.setattr(os, "getppid", lambda: 222)
    sender = OmniConnectorFactory.create_connector(resolve_connector_spec(edge, stage_id=0, role="sender"))
    try:
        assert receiver._wake_directory == sender._wake_directory
        generation = receiver.get_wakeup_generation()
        sender._wake_receiver(1)
        assert receiver.wait_for_change(generation, timeout=0.1)
        directory = receiver._wake_directory
    finally:
        receiver.close()
        sender.close()
    assert not os.path.exists(directory)


@pytest.mark.parametrize("value,expected", [("bad", 0.005), ("nan", 0.005), ("-1", 0.005), ("20", 0.02)])
def test_receive_poll_interval_validation(monkeypatch, value, expected):
    from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import _recv_poll_seconds

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_RECV_POLL_MS", value)
    assert _recv_poll_seconds() == expected


def test_put_limits_reaping_work_with_unread_backlog(connector, monkeypatch):
    """A backlog must not turn every data send into a large filesystem sweep."""
    prefix = f"reap_budget_{uuid.uuid4().hex}"
    for index in range(128):
        assert connector.put("0", "1", f"{prefix}_{index}", index)[0]

    checked_paths = []
    exists = os.path.exists

    def track_exists(path):
        if str(path).startswith(f"/dev/shm/{prefix}"):
            checked_paths.append(path)
        return exists(path)

    monkeypatch.setattr(os.path, "exists", track_exists)
    assert connector.put("0", "1", f"{prefix}_next", "next")[0]
    # Keep per-send housekeeping small, independently of the backlog length.
    assert len(checked_paths) <= 8


def test_reaping_keeps_consumed_records_bounded_behind_unread_keys(connector):
    """Small send-time sweeps must still catch up with ongoing consumption."""
    receiver = SharedMemoryConnector({})
    prefix = f"reap_mixed_{uuid.uuid4().hex}"
    unread_count = 128
    try:
        for index in range(unread_count):
            assert connector.put("0", "1", f"{prefix}_held_{index}", index)[0]
        for index in range(2048):
            key = f"{prefix}_consumed_{index}"
            assert connector.put("0", "1", key, index)[0]
            assert receiver.get("0", "1", key)[0] == index
            assert len(connector._pending_keys) <= 2 * unread_count
        for index in range(unread_count):
            assert receiver.get("0", "1", f"{prefix}_held_{index}")[0] == index
        for _ in range(4):
            connector.reap_consumed()
        assert not connector._pending_keys
    finally:
        receiver.close()


def test_put_refuses_when_peer_shared_memory_is_not_visible():
    """A sender that cannot see the receiver's IPC namespace must not report success."""
    base = 50000 + (os.getpid() % 10000)
    sender = SharedMemoryConnector({"stage_id": base})
    key = f"peer_{uuid.uuid4().hex}"
    try:
        ok, size, meta = sender.put(str(base), str(base + 1), key, {"a": 1})
        assert ok is False
        assert size == 0
        assert meta is None
        receiver = SharedMemoryConnector({"stage_id": base + 1})
        try:
            assert sender.put(str(base), str(base + 1), key, {"a": 1})[0] is True
            assert receiver.get(str(base), str(base + 1), key)[0] == {"a": 1}
        finally:
            receiver.close()
        assert sender.put(str(base), str(base + 1), f"{key}-gone", {"a": 1})[0] is False
    finally:
        sender.close()


def test_visibility_is_scoped_to_deployment():
    """A same-numbered stage from another deployment in this namespace is not our peer."""
    base = 50000 + (os.getpid() % 10000)
    sender = SharedMemoryConnector({"stage_id": base, "wakeup_scope": f"b-{uuid.uuid4().hex}"})
    other_deployment = SharedMemoryConnector({"stage_id": base + 1, "wakeup_scope": f"a-{uuid.uuid4().hex}"})
    key = f"scoped_{uuid.uuid4().hex}"
    try:
        assert sender.put(str(base), str(base + 1), key, {"a": 1})[0] is False
        receiver = SharedMemoryConnector({"stage_id": base + 1, "wakeup_scope": sender.config["wakeup_scope"]})
        try:
            assert sender.put(str(base), str(base + 1), key, {"a": 1})[0] is True
            assert receiver.get(str(base), str(base + 1), key)[0] == {"a": 1}
        finally:
            receiver.close()
    finally:
        other_deployment.close()
        sender.close()


def test_separate_config_loads_share_one_deployment_scope():
    """Head and --headless each load the config. The same master endpoint must match."""
    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        load_omni_transfer_config,
        resolve_connector_spec,
    )

    config = {"stage_args": [{"stage_id": 0}, {"stage_id": 1, "engine_input_source": [0]}]}
    scope = f"10.0.0.8:{18000 + (os.getpid() % 1000)}"
    head = load_omni_transfer_config(config_dict=config, deployment_scope=scope)
    headless = load_omni_transfer_config(config_dict=config, deployment_scope=scope)
    other = load_omni_transfer_config(config_dict=config, deployment_scope=scope + "-other")
    sender = OmniConnectorFactory.create_connector(
        resolve_connector_spec(head.connectors[("0", "1")], stage_id=0, role="sender")
    )
    stranger = OmniConnectorFactory.create_connector(
        resolve_connector_spec(other.connectors[("0", "1")], stage_id=1, role="receiver")
    )
    key = f"deploy_{uuid.uuid4().hex}"
    receiver = None
    try:
        assert sender.put("0", "1", key, {"a": 1})[0] is False
        receiver = OmniConnectorFactory.create_connector(
            resolve_connector_spec(headless.connectors[("0", "1")], stage_id=1, role="receiver")
        )
        assert sender.put("0", "1", key, {"a": 1})[0] is True
        assert receiver.get("0", "1", key)[0] == {"a": 1}
    finally:
        if receiver is not None:
            receiver.close()
        stranger.close()
        sender.close()


def test_closing_one_receiver_keeps_the_other_visible():
    base = 60000 + (os.getpid() % 1000)
    scope = f"live-{uuid.uuid4().hex}"
    sender = SharedMemoryConnector({"stage_id": base, "wakeup_scope": scope})
    first = SharedMemoryConnector({"stage_id": base + 1, "wakeup_scope": scope})
    second = SharedMemoryConnector({"stage_id": base + 1, "wakeup_scope": scope})
    key = f"both_{uuid.uuid4().hex}"
    try:
        first.close()
        assert sender.put(str(base), str(base + 1), key, {"a": 1})[0] is True
        assert second.get(str(base), str(base + 1), key)[0] == {"a": 1}
    finally:
        second.close()
        sender.close()


def test_head_deployment_id_matches_across_master_address_spellings():
    """127.0.0.1 and localhost are one master. Connectors must share its id."""
    import msgspec
    import zmq
    from vllm.utils.network_utils import get_open_port

    from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
    from vllm_omni.distributed.omni_connectors.utils.initialization import (
        load_omni_transfer_config,
        resolve_connector_spec,
    )
    from vllm_omni.engine.stage_engine_startup import OmniMasterServer, fetch_deployment_id

    port = get_open_port()
    server = OmniMasterServer(master_address="127.0.0.1", master_port=port, stage_ids=[0, 1])
    server.start()
    config = {"stage_args": [{"stage_id": 0}, {"stage_id": 1, "engine_input_source": [0]}]}
    sender = receiver = literal_sender = literal_receiver = None
    ctx = zmq.Context()
    try:
        from vllm_omni.engine.stage_engine_startup import ensure_matching_deployment_id

        via_ip = fetch_deployment_id(omni_master_address="127.0.0.1", omni_master_port=port)
        via_name = fetch_deployment_id(omni_master_address="localhost", omni_master_port=port)
        assert via_ip == via_name == server.deployment_id
        sock = ctx.socket(zmq.DEALER)
        sock.connect(f"tcp://localhost:{port}")
        sock.send(msgspec.msgpack.encode({"stage_id": 0}))
        assert sock.poll(timeout=5_000)
        registered = msgspec.msgpack.decode(sock.recv())["deployment_id"]
        assert registered == server.deployment_id
        ensure_matching_deployment_id(expected=via_ip, actual=registered)
        sock.close(linger=0)

        head = load_omni_transfer_config(config_dict=config, deployment_scope=via_ip)
        headless = load_omni_transfer_config(config_dict=config, deployment_scope=via_name)
        sender = OmniConnectorFactory.create_connector(
            resolve_connector_spec(head.connectors[("0", "1")], stage_id=0, role="sender")
        )
        receiver = OmniConnectorFactory.create_connector(
            resolve_connector_spec(headless.connectors[("0", "1")], stage_id=1, role="receiver")
        )
        key = f"spell_{uuid.uuid4().hex}"
        assert sender.put("0", "1", key, {"a": 1})[0] is True
        assert receiver.get("0", "1", key)[0] == {"a": 1}

        literal_sender = OmniConnectorFactory.create_connector(
            resolve_connector_spec(
                load_omni_transfer_config(config_dict=config, deployment_scope=f"127.0.0.1:{port}").connectors[
                    ("0", "1")
                ],
                stage_id=0,
                role="sender",
            )
        )
        literal_receiver = OmniConnectorFactory.create_connector(
            resolve_connector_spec(
                load_omni_transfer_config(config_dict=config, deployment_scope=f"localhost:{port}").connectors[
                    ("0", "1")
                ],
                stage_id=1,
                role="receiver",
            )
        )
        assert literal_sender.put("0", "1", key + "-x", {"a": 1})[0] is False
    finally:
        for connector in (literal_receiver, literal_sender, receiver, sender):
            if connector is not None:
                connector.close()
        ctx.term()
        server.stop()


def test_registration_rejects_stale_prefetched_deployment_id():
    """Headless must not spawn after the master id drifts from the prefetch."""
    from vllm_omni.engine.stage_engine_startup import ensure_matching_deployment_id

    ensure_matching_deployment_id(expected="same-id", actual="same-id")
    with pytest.raises(RuntimeError, match="deployment id changed"):
        ensure_matching_deployment_id(expected="prefetch-old", actual="register-new")


def _consume_chunk(config, key, expected_size):
    reader = SharedMemoryConnector({**config, "stage_id": 1})
    try:
        assert reader.get("0", "1", key) == ({"tokens": [4, 25]}, expected_size)
    finally:
        reader.close()


@pytest.fixture
def atomic_directory(monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir="/dev/shm") as root:
        monkeypatch.setattr(SharedMemoryConnector, "shm_directory", root)
        yield
        assert not list(Path(root).glob("*_chunks"))


def test_shm_leak_check_detects_unread_chunks_only_in_its_scope(atomic_directory):
    from contextlib import closing
    from pathlib import Path

    from tests.helpers.shm import atomic_chunk_entries

    root = Path(SharedMemoryConnector.shm_directory)
    config = {"atomic_chunk_shm": True, "wakeup_scope": "test"}
    with (
        closing(SharedMemoryConnector(config)) as sender,
        closing(SharedMemoryConnector({**config, "wakeup_scope": "other"})) as other,
    ):
        key = "chatcmpl-request-suffix_0_0"
        assert other.put("0", "1", key, {"value": 1})[0]
        assert atomic_chunk_entries(root, "test") == []
        assert sender.put("0", "1", key, {"value": 2})[0]
        assert atomic_chunk_entries(root, "test") == [sender._shm_name(key)]
        assert sender.cleanup(key)
        assert atomic_chunk_entries(root, "test") == []
        assert other.cleanup(key)


def test_atomic_chunks_are_scoped_and_single_use(atomic_directory):
    import multiprocessing

    config = {"atomic_chunk_shm": True, "wakeup_scope": "first"}
    producer = SharedMemoryConnector({**config, "stage_id": 0})
    reader = SharedMemoryConnector({**config, "stage_id": 1})
    other = SharedMemoryConnector({**config, "stage_id": 1, "wakeup_scope": "second"})
    key = "request/0"
    try:
        ok, size, metadata = producer.put("0", "1", key, {"tokens": [4, 25]})
        assert ok and size > 0
        assert not producer.put("0", "1", key, {"tokens": [99]})[0]
        assert other.get("0", "1", key) is None
        worker = multiprocessing.get_context("fork").Process(target=_consume_chunk, args=(config, key, size))
        worker.start()
        worker.join(5)
        if worker.is_alive():
            worker.kill()
            worker.join()
        assert worker.exitcode == 0
        assert reader.get("0", "1", key, metadata) is None
        assert not producer.cleanup(key)
        assert producer.put("0", "1", "r_0", False)[0]
        assert producer.cleanup_prefix("r_") == 1
        assert reader.get("0", "1", "r_0") is None
    finally:
        reader.close()
        producer.close()
        other.close()


@pytest.fixture
def atomic_connector(atomic_directory):
    c = SharedMemoryConnector({"atomic_chunk_shm": True})
    try:
        yield c
    finally:
        c.close()


def test_atomic_new_scope_reclaims_unread_chunk_only_after_last_peer_dies(atomic_directory, monkeypatch):
    import multiprocessing
    import signal
    from contextlib import closing
    from pathlib import Path

    ctx = multiprocessing.get_context("fork")
    published = ctx.Event()
    link = os.link
    old = {"atomic_chunk_shm": True, "wakeup_scope": "old"}

    def write():
        def pause_after_link(*args, **kwargs):
            link(*args, **kwargs)
            published.set()
            signal.pause()

        writer = SharedMemoryConnector(old)
        monkeypatch.setattr(os, "link", pause_after_link)
        writer.put("0", "1", "unread", [42])

    root = Path(SharedMemoryConnector.shm_directory)
    with closing(SharedMemoryConnector({**old, "wakeup_scope": "live"})) as peer:
        assert peer.put("0", "1", "live", [1])[0]
        writer = ctx.Process(target=write)
        writer.start()
        try:
            assert published.wait(5)
            (orphan,) = (p for p in root.glob("*_chunks") if p != Path(peer._atomic_dir))
            with closing(SharedMemoryConnector({**old, "wakeup_scope": "second"})):
                assert len(list(orphan.iterdir())) == 1
        finally:
            writer.kill()
            writer.join(5)
        assert writer.exitcode == -signal.SIGKILL
        assert len(list(orphan.iterdir())) == 1
        with closing(SharedMemoryConnector({**old, "wakeup_scope": "third"})):
            assert not orphan.exists()
            assert peer.get("0", "1", "live")[0] == [1]


def test_atomic_peer_closes_before_publication(atomic_connector, monkeypatch):
    peer = SharedMemoryConnector(atomic_connector.config)
    link = os.link

    def close_peer(*args, **kwargs):
        monkeypatch.setattr(os, "link", link)
        peer.close()
        return link(*args, **kwargs)

    monkeypatch.setattr(os, "link", close_peer)
    assert atomic_connector.put("0", "1", "live", [42])[0]
    assert atomic_connector.get("0", "1", "live")[0] == [42]


@pytest.mark.parametrize("published", [False, True])
def test_atomic_writer_killed_at_publication(atomic_connector, monkeypatch, published):
    import multiprocessing
    import signal

    ctx = multiprocessing.get_context("fork")
    reached = ctx.Event()
    link = os.link

    def write():
        def pause_at_link(*args, **kwargs):
            if published:
                link(*args, **kwargs)
            reached.set()
            signal.pause()

        monkeypatch.setattr(os, "link", pause_at_link)
        atomic_connector.put("0", "1", "interrupted", [42])

    assert atomic_connector.put("0", "1", "live", [1])[0]
    writer = ctx.Process(target=write)
    writer.start()
    try:
        assert reached.wait(5)
    finally:
        writer.kill()
        writer.join(5)
    assert writer.exitcode == -signal.SIGKILL
    restarted = SharedMemoryConnector(atomic_connector.config)
    try:
        result = restarted.get("0", "1", "interrupted")
        if published:
            assert result[0] == [42]
        else:
            assert result is None
        assert restarted.get("0", "1", "live")[0] == [1]
        assert not os.listdir(restarted._atomic_dir)
    finally:
        restarted.close()


@pytest.mark.parametrize("failure", ["write", "link"])
def test_atomic_publish_failure_leaves_no_files(atomic_connector, monkeypatch, failure):
    c = atomic_connector
    write = os.write
    partial = True

    def fail(*args, **kwargs):
        nonlocal partial
        if failure == "write" and partial:
            partial = False
            return write(args[0], args[1][:1])
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(os, failure, fail)
        assert c.put("0", "1", "r_0", [1, 2]) == (False, 0, None)
    assert not os.listdir(c._atomic_dir)
    assert not c._pending_keys
    assert c.put("0", "1", "r_0", [1, 2])[0]


def test_atomic_invalid_payload_does_not_count_as_a_get(atomic_connector):
    c = atomic_connector
    assert c.put("0", "1", "bad", [1])[0]
    with open(os.path.join(c.shm_directory, c._shm_name("bad")), "wb") as stream:
        stream.write(b"")
    with pytest.raises(PermanentTransferError):
        c.get("0", "1", "bad")
    assert c.get("0", "1", "bad") is None
    assert c.health()["gets"] == 0
    assert not c._pending_keys
    assert c.put("0", "1", "good", [2])[0]
    assert c.get("0", "1", "good")[0] == [2]
    assert c.health()["gets"] == 1


@pytest.mark.parametrize("cancel", [False, True])
def test_atomic_only_one_claim_after_open(atomic_connector, monkeypatch, cancel):
    c = atomic_connector
    ok, size, _ = c.put("0", "1", "r_0", [1])
    assert ok
    barrier = Barrier(2, timeout=5)
    original = os.open

    def race(path, *args):
        fd = original(path, *args)
        barrier.wait()
        return fd

    with monkeypatch.context() as m, ThreadPoolExecutor(max_workers=2) as pool:
        m.setattr(os, "open", race)
        first = pool.submit(c.get, "0", "1", "r_0")
        second = pool.submit(c.cleanup, "r_0") if cancel else pool.submit(c.get, "0", "1", "r_0")
        a, b = first.result(), second.result()
    assert (a, b) in [(([1], size), False if cancel else None), (None, True if cancel else ([1], size))]
    assert not c._pending_keys
    assert not os.listdir(c._atomic_dir)


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def scoped(request, atomic_directory):
    config = {"atomic_chunk_shm": request.param, "wakeup_scope": uuid.uuid4().hex}
    with closing(SharedMemoryConnector(config)) as sender:
        yield sender


@pytest.mark.parametrize("handle", [False, True])
def test_claimed_corruption_is_permanent_once(scoped, handle):
    key = "bad_0_0"
    ok, _, meta = scoped.put("0", "1", key, [1])
    assert ok
    path = Path(scoped.shm_directory, scoped._shm_name(key))
    path.write_bytes(b"\xc1")
    with pytest.raises(PermanentTransferError):
        scoped.get("0", "1", key, meta if handle else None)
    assert not path.exists()
    assert not scoped._pending_keys
    assert scoped.get("0", "1", key, meta) is None
    assert scoped.health()["gets"] == 0


def test_scoped_keys_handles_and_cleanup_are_isolated(scoped):
    key = "request_0_0"
    config = {**scoped.config, "wakeup_scope": uuid.uuid4().hex}
    with closing(SharedMemoryConnector(config)) as other:
        ok, _, first = scoped.put("0", "1", key, "first")
        assert ok and other.get("0", "1", key) is None
        ok, _, second = other.put("0", "1", key, "second")
        assert ok and first["shm"]["name"] != second["shm"]["name"]
        with pytest.raises(PermanentTransferError):
            other.get("0", "1", key, {key: first})
        assert scoped.cleanup_prefix("request_0_") == 1
        assert scoped.get("0", "1", key) is None
        assert other.get("0", "1", key, second)[0] == "second"
        assert other.put("0", "1", key, "still live")[0]
        assert not scoped.cleanup(key)
        scoped.close()
        assert other.get("0", "1", key)[0] == "still live"


def test_mismatched_stage_modes_refuse_publication(scoped):
    cfg = {**scoped.config, "stage_id": 0}
    with (
        closing(SharedMemoryConnector(cfg)) as sender,
        closing(SharedMemoryConnector({**cfg, "stage_id": 1, "atomic_chunk_shm": not cfg["atomic_chunk_shm"]})) as peer,
    ):
        assert not sender.put("0", "1", "r", 1)[0]
        assert peer.get("0", "1", "r") is None


def test_wakeup_fault_after_peer_claim_never_retries(scoped, monkeypatch):
    with closing(SharedMemoryConnector(scoped.config)) as peer:
        received = []

        def claim_then_fail(_stage):
            received.append(peer.get("0", "1", "r")[0])
            raise RuntimeError("post-publication wake fault")

        monkeypatch.setattr(scoped, "_wake_receiver", claim_then_fail)
        for _ in range(3):
            if scoped.put("0", "1", "r", 9)[0]:
                break
        assert received == [9]
        assert scoped.health()["puts"] == 1
        assert peer.get("0", "1", "r") is None


@pytest.mark.parametrize("handle", [False, True])
def test_transient_open_before_claim_keeps_payload(scoped, monkeypatch, handle):
    ok, _, meta = scoped.put("0", "1", "r", 42)
    assert ok
    path = os.path.join(scoped.shm_directory, scoped._shm_name("r"))
    original = os.open

    def transient(name, *args, **kwargs):
        if name == path:
            raise OSError(errno.EMFILE, "injected descriptor exhaustion")
        return original(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", transient)
        assert scoped.get("0", "1", "r", meta if handle else None) is None
    assert os.path.exists(path)
    assert scoped.get("0", "1", "r", None if handle else meta)[0] == 42


def test_post_claim_io_error_is_not_a_miss(scoped, monkeypatch):
    assert scoped.put("0", "1", "r", 42)[0]

    def vanished(*args, **kwargs):
        raise FileNotFoundError("post-claim fault")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", vanished)
        with pytest.raises(PermanentTransferError, match="post-claim fault"):
            scoped.get_with_deadline("0", "1", "r", deadline=time.monotonic() + 10)
    assert scoped.get("0", "1", "r") is None
    assert not scoped._pending_keys
    assert scoped.health()["gets"] == 0


def test_tracking_error_still_notifies_commit_once(scoped, monkeypatch):
    events = []

    def failed_tracking(*args):
        events.append("tracking")
        raise OSError("tracking failed after publication")

    monkeypatch.setattr(scoped, "_track_publication", failed_tracking)
    result = scoped.put_with_commit(
        from_stage="0",
        to_stage="1",
        put_key="r",
        data=42,
        record_delivery=lambda: events.append("delivery"),
        on_commit=lambda: events.append("callback"),
    )
    assert result[0]
    assert events == ["delivery", "tracking", "callback"]
    assert scoped.get("0", "1", "r")[0] == 42
    assert scoped.get("0", "1", "r") is None


def test_link_commit_survives_consume_and_close_fault(atomic_connector, monkeypatch):
    events = []
    close = os.close

    def committed():
        events.append("commit")
        assert atomic_connector.get("0", "1", "r")[0] == 42
        events.append("claimed")

    def close_fault(fd):
        close(fd)
        if events == ["commit", "claimed"]:
            events.append("close")
            raise OSError(errno.EIO, "post-link close")

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", close_fault)
        result = atomic_connector.put_with_commit(
            from_stage="0", to_stage="1", put_key="r", data=42, on_commit=committed
        )
    assert result[0] and events == ["commit", "claimed", "close"]
    assert atomic_connector.get("0", "1", "r") is None


def test_uncertain_link_after_peer_claim_is_terminal(atomic_connector, monkeypatch):
    link = os.link
    received = []

    def unknown(*args, **kwargs):
        link(*args, **kwargs)
        received.append(atomic_connector.get("0", "1", "r")[0])
        raise OSError(errno.EIO, "unknown publication outcome")

    monkeypatch.setattr(os, "link", unknown)
    with pytest.raises(PermanentTransferError, match="Uncertain SHM publication"):
        atomic_connector.put("0", "1", "r", 42)
    with pytest.raises(PermanentTransferError, match="cannot be reused"):
        atomic_connector.put("0", "1", "r", 42)
    assert received == [42]


def test_pending_publication_cannot_replace_unread_key(scoped):
    assert scoped.put("0", "1", "r", "original")[0]
    assert not scoped.put("0", "1", "r", "replacement")[0]
    assert scoped.get("0", "1", "r")[0] == "original"


def test_previous_sender_cleanup_preserves_reused_key(scoped):
    key = "request_0_0"
    with closing(SharedMemoryConnector(scoped.config)) as peer:
        assert scoped.put("0", "1", key, "old")[0]
        assert peer.get("0", "1", key)[0] == "old"
        assert peer.put("0", "1", key, "new")[0]
        assert scoped.cleanup_prefix("request_0_") == 0
        scoped.close()
        assert peer.get("0", "1", key)[0] == "new"


def test_locked_partial_write_is_withdrawn(connector, monkeypatch):
    key = "partial_" + uuid.uuid4().hex
    original = os.write

    def partial_write(fd, payload):
        original(fd, payload[:1])
        raise OSError(errno.ENOSPC, "partial write")

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", partial_write)
        assert connector.put("0", "1", key, "payload") == (False, 0, None)
    assert not connector._shm_exists(key)
    assert not os.path.exists(connector._lock_file(key))
    assert connector.put("0", "1", key, "retry")[0]
    assert connector.get("0", "1", key)[0] == "retry"


@pytest.mark.parametrize("key", ["../other", "/absolute", "bad\x00key", "omni_shm_v1_test", "shm_other_lockfile.lock"])
def test_unscoped_keys_cannot_address_paths_or_reserved_names(connector, key):
    with pytest.raises(PermanentTransferError):
        connector.put("0", "1", key, 1)
    with pytest.raises(PermanentTransferError):
        connector.get("0", "1", key)
    with pytest.raises(PermanentTransferError):
        connector.cleanup(key)


def test_legacy_subclass_keeps_its_transport_hooks():
    class LegacyConnector(SharedMemoryConnector):
        def _shm_name(self, key):
            return "legacy_" + key

    config = {"wakeup_scope": uuid.uuid4().hex, "atomic_chunk_shm": True}
    with closing(LegacyConnector(config)) as legacy:
        key = uuid.uuid4().hex
        ok, _, meta = legacy.put("0", "1", key, 42)
        assert ok and meta["shm"]["name"] == "legacy_" + key
        assert legacy.get("0", "1", key, meta)[0] == 42


def test_locked_leak_check_includes_only_this_scope(atomic_directory):
    from tests.helpers.shm import locked_chunk_entries

    root = Path(SharedMemoryConnector.shm_directory)
    with (
        closing(SharedMemoryConnector({"wakeup_scope": "first"})) as sender,
        closing(SharedMemoryConnector({"wakeup_scope": "second"})) as other,
    ):
        assert other.put("0", "1", "r", 42)[0]
        assert locked_chunk_entries(root, "first") == []
        assert sender.put("0", "1", "r", 42)[0]
        name = sender._shm_name("r")
        assert set(locked_chunk_entries(root, "first")) == {name, f"shm_{name}_lockfile.lock"}
        assert sender.cleanup("r")
        assert locked_chunk_entries(root, "first") == []


def test_late_commit_bookkeeping_does_not_adopt_replacement(atomic_connector):
    with closing(SharedMemoryConnector(atomic_connector.config)) as peer:
        events = []

        def on_commit():
            events.append(peer.get("0", "1", "r")[0])
            events.append(peer.put("0", "1", "r", "replacement")[0])
            raise RuntimeError("after commit")

        assert atomic_connector.put_with_commit(
            from_stage="0", to_stage="1", put_key="r", data="first", on_commit=on_commit
        )[0]
        assert events == ["first", True]
        atomic_connector.close()
        assert peer.get("0", "1", "r")[0] == "replacement"


def test_publication_callback_allows_concurrent_prefix_cleanup(scoped):
    results = []
    with ThreadPoolExecutor(max_workers=1) as worker:

        def on_commit():
            results.append(worker.submit(scoped.cleanup_prefix, "r_0_").result(timeout=3))

        assert scoped.put_with_commit(from_stage="0", to_stage="1", put_key="r_0_0", data=42, on_commit=on_commit)[0]
    assert results == [1]
    assert not scoped._pending_keys
    assert scoped.put("0", "1", "r_0_0", "replacement")[0]


@pytest.mark.parametrize("reap", [False, True])
def test_exact_cleanup_never_owns_replacement(scoped, reap):
    with closing(SharedMemoryConnector(scoped.config)) as peer:
        assert scoped.put("0", "1", "r", 42)[0]
        assert peer.get("0", "1", "r")[0] == 42
        if reap:
            scoped.reap_consumed()
        assert peer.put("0", "1", "r", "replacement")[0]
        assert not scoped.cleanup("r")
        assert not scoped.cleanup("r")
        assert peer.get("0", "1", "r")[0] == "replacement"


def test_publication_error_does_not_pin_encode_buffer(atomic_connector, monkeypatch):
    def unknown(*args, **kwargs):
        raise OSError(errno.EIO, "unknown publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", unknown)
        with pytest.raises(PermanentTransferError) as captured:
            atomic_connector.put("0", "1", "r", 42)
    assert atomic_connector.put("0", "1", "other", b"x" * 10000)[0]
    assert captured.value.__traceback__ is not None


def test_locked_scope_reclaims_dead_sender_after_last_peer_leaves(atomic_directory):
    import multiprocessing
    import signal

    from tests.helpers.shm import locked_chunk_entries

    ctx = multiprocessing.get_context("fork")
    published = ctx.Event()
    root = Path(SharedMemoryConnector.shm_directory)

    def write():
        writer = SharedMemoryConnector({"wakeup_scope": "old"})
        assert writer.put("0", "1", "r", 42)[0]
        published.set()
        signal.pause()

    writer = ctx.Process(target=write)
    writer.start()
    try:
        assert published.wait(5)
        old = locked_chunk_entries(root, "old")
        assert len(old) == 2
        unrelated = root / (old[0] + "_suffix")
        unrelated.touch()
        with closing(SharedMemoryConnector({"wakeup_scope": "live"})):
            assert all((root / name).exists() for name in old)
    finally:
        writer.kill()
        writer.join(5)
    assert writer.exitcode == -signal.SIGKILL
    with closing(SharedMemoryConnector({"wakeup_scope": "fresh"})):
        assert all(not (root / name).exists() for name in old)
        assert unrelated.exists()
    assert not list(root.glob("*_posix_v1"))


@pytest.mark.parametrize("atomic", [False, True])
def test_same_scope_restart_after_kill_reaps_endpoint_and_payload(atomic_directory, atomic):
    import multiprocessing
    import signal

    context = multiprocessing.get_context("fork")
    published = context.Event()
    config = {"wakeup_scope": "restarted", "atomic_chunk_shm": atomic, "stage_id": 1}

    def writer():
        sender = SharedMemoryConnector(config)
        assert sender.get_wakeup_generation() is not None
        assert sender.put("1", "1", "r", "stale")[0]
        published.set()
        signal.pause()

    child = context.Process(target=writer)
    child.start()
    try:
        assert published.wait(5)
    finally:
        child.kill()
        child.join(5)
    assert child.exitcode == -signal.SIGKILL
    with closing(SharedMemoryConnector({**config, "stage_id": 0})) as restarted:
        assert restarted.get("1", "1", "r") is None
        assert not restarted._peer_visible("1")
        assert not list(Path(restarted._wake_directory).glob("1_*"))
        assert not list(Path(restarted._visibility_directory()).glob("1_*"))
        assert restarted.put("0", "0", "r", "new")[0]


def test_locked_writer_death_before_link_leaves_no_partial_payload(atomic_directory, monkeypatch):
    import multiprocessing
    import signal

    context = multiprocessing.get_context("fork")
    reached = context.Event()
    config = {"wakeup_scope": "shared"}
    original = os.write

    def writer():
        sender = SharedMemoryConnector(config)

        def pause(fd, data):
            original(fd, data[:1])
            reached.set()
            signal.pause()

        monkeypatch.setattr(os, "write", pause)
        sender.put("0", "1", "r", "never published")

    with closing(SharedMemoryConnector(config)) as live:
        child = context.Process(target=writer)
        child.start()
        try:
            assert reached.wait(5)
        finally:
            child.kill()
            child.join(5)
        assert child.exitcode == -signal.SIGKILL
        assert live.get("0", "1", "r") is None
        assert live.put("0", "1", "r", 42)[0]
        assert live.get("0", "1", "r")[0] == 42


def test_close_cannot_drop_scope_during_publish(scoped, monkeypatch):
    from threading import Event

    writing, release, closing_started = Event(), Event(), Event()
    link = os.link
    path = Path(scoped.shm_directory, scoped._shm_name("r"))

    def paused(*args, **kwargs):
        writing.set()
        assert release.wait(5)
        return link(*args, **kwargs)

    def close():
        closing_started.set()
        scoped.close()

    monkeypatch.setattr(os, "link", paused)
    with ThreadPoolExecutor(max_workers=2) as pool:
        send = pool.submit(scoped.put, "0", "1", "r", 42)
        try:
            assert writing.wait(5)
            stop = pool.submit(close)
            assert closing_started.wait(5)
            assert not stop.done()
            assert Path(scoped._scope_dir).is_dir()
        finally:
            release.set()
        assert send.result(timeout=5)[0]
        stop.result(timeout=5)
    assert not path.exists()
    with pytest.raises(PermanentTransferError, match="closed"):
        scoped.put("0", "1", "r", 42)


@pytest.mark.parametrize("atomic", [False, True])
def test_scoped_marker_retries_last_close_between_mkdir_and_link(atomic_directory, atomic, monkeypatch):
    cfg = {"stage_id": 0, "wakeup_scope": "joining", "atomic_chunk_shm": atomic}
    old = SharedMemoryConnector(cfg)
    marker_dir = Path(old._visibility_directory())
    wake_dir = Path(old._wake_directory)
    link = os.link
    attempts = 0

    def join(src, dst, **kwargs):
        nonlocal attempts
        if Path(dst).parent == marker_dir:
            attempts += 1
            if attempts == 1:
                old.close()
                assert not marker_dir.exists()
        return link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", join)
    with closing(SharedMemoryConnector(cfg)) as new:
        assert attempts == 2
        assert new._peer_visible("0")
        assert new.get_wakeup_generation() is not None
        with closing(SharedMemoryConnector(cfg)) as peer:
            assert peer._peer_visible("0")
        assert new._peer_visible("0")
    assert not marker_dir.exists()
    assert not wake_dir.exists()
