# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise both directions with the scoped Python connector and real OmniSerde."""

import time
import uuid

import _omni_shm
import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
def peers(request, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_SHM_WAKEUP", "1")
    scope = uuid.uuid4().hex
    native = _omni_shm.ShmBackend(scope, 0, request.param)
    config = {"stage_id": 1, "wakeup_scope": scope, "atomic_chunk_shm": request.param}
    python = SharedMemoryConnector(config)
    try:
        yield native, python
    finally:
        native.close()
        python.close()


def test_omni_serde_both_directions(peers):
    native, python = peers
    serde = OmniSerde()
    packet = {"audio": torch.arange(16, dtype=torch.float32).reshape(2, 8), "finished": False}
    wire = serde.serialize(packet)
    assert native.peer_visible(1)
    assert python._peer_visible("0")
    for key in ["request/α_1", "request/α_2"]:
        name = native.name(key)
        assert python._shm_name(key) == name
        generation = native.get_wakeup_generation()
        ok, size, metadata = python.put("1", "0", key, packet)
        assert ok and size == len(wire)
        assert metadata == {"shm": {"name": name, "size": size}, "size": size}
        assert native.wait_for_change(generation, timeout=0.5)
        assert native.claim(key, size) == ("claimed", wire, None)
        assert native.claim(key)[0] == "miss"
        python.reap_consumed()

        generation = python.get_wakeup_generation()
        assert native.publish(1, key, wire) == ("published", None, None)
        assert python.wait_for_change(generation, timeout=0.5)
        decoded, actual = python.get("0", "1", key, metadata if key.endswith("1") else None)
        assert actual == size and decoded["finished"] is False
        torch.testing.assert_close(decoded["audio"], packet["audio"])
        assert python.get("0", "1", key) is None
        assert native.reap_consumed() == 1


def test_batch_results_stream_before_next_io(peers):
    native, python = peers
    wire = OmniSerde().serialize({"chunk": b"\0\xff"})
    first, second = [native.name(key) for key in ("first", "second")]
    events = []

    def record(index, status, data, detail):
        events.append((index, status, data, detail))
        if index == 0:
            assert python.get("0", "1", "first")[0] == {"chunk": b"\0\xff"}
            assert python.get("0", "1", "second") is None

    _omni_shm.publish_batch([(first, wire, None), (second, wire, None)], record)
    assert [event[:3] for event in events] == [(0, "published", None), (1, "published", None)]
    assert all(int(event[3]) > 0 for event in events)
    events.clear()
    deadline = time.monotonic() - 1
    _omni_shm.claim_batch(
        [(second, None, deadline), (second, len(wire), None), (second, None, None)],
        lambda *event: events.append(event),
    )
    assert events == [(0, "expired", None, None), (1, "claimed", wire, None), (2, "miss", None, None)]


def test_callback_failure_stops_batch_without_replay(peers):
    native, _ = peers
    work = [(native.name(key), b"ok", None) for key in ("one", "two")]

    def fail(*event):
        assert event[:3] == (0, "published", None)
        raise RuntimeError("forced callback failure")

    with pytest.raises(RuntimeError, match="forced"):
        _omni_shm.publish_batch(work, fail)
    assert native.claim("one") == ("claimed", b"ok", None)
    assert native.claim("two")[0] == "miss"
    with pytest.raises(ValueError):
        _omni_shm.publish_batch(work * 33, fail)
    with pytest.raises(ValueError):
        _omni_shm.publish_batch([*work, (native.name("three"), b"x", float("nan"))], fail)
    assert native.claim("one")[0] == "miss"


def test_per_item_authorization_and_inode(peers):
    import os

    native, _ = peers
    work = [(native.name(key), b"ok", None) for key in ("one", "two")]
    events = []
    _omni_shm.publish_batch(work, lambda *event: events.append(event), start=lambda index: index == 1)
    inode = os.stat(f"/dev/shm/{work[1][0]}").st_ino
    assert events == [(1, "published", None, str(inode))]
    assert native.claim("one")[0] == "miss"
    assert native.claim("two")[1] == b"ok"


@pytest.mark.parametrize("atomic", [False, True])
def test_killed_writer_leaves_payload_until_exclusive_retirement(atomic):
    import os
    import subprocess
    import sys
    from pathlib import Path

    scope = uuid.uuid4().hex
    peer = _omni_shm.ShmBackend(scope, 1, atomic, False)
    path = Path("/dev/shm") / peer.name("abandoned")
    code = """
import _omni_shm, os, signal, sys
writer = _omni_shm.ShmBackend(sys.argv[1], 0, sys.argv[2] == "True", False)
assert writer.publish(1, "abandoned", b"data")[0] == "published"
os.kill(os.getpid(), signal.SIGKILL)
"""
    result = subprocess.run([sys.executable, "-c", code, scope, str(atomic)], timeout=10)
    assert result.returncode == -9
    unrelated = _omni_shm.ShmBackend(uuid.uuid4().hex, 0, atomic, False)
    unrelated.close()
    assert path.read_bytes() == b"data"
    peer.close()
    assert not path.exists()
    if not atomic:
        assert not os.path.exists(f"/dev/shm/shm_{path.name}_lockfile.lock")


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("reuse_scope", [True, False])
def test_restart_discards_dead_endpoints(atomic, reuse_scope):
    import hashlib
    import os
    import subprocess
    import sys
    from pathlib import Path

    scope = uuid.uuid4().hex
    code = """
import _omni_shm, os, signal, sys
endpoint = _omni_shm.ShmBackend(sys.argv[1], 4, sys.argv[2] == "True")
assert endpoint.publish(4, "old", b"stale")[0] == "published"
os.kill(os.getpid(), signal.SIGKILL)
"""
    result = subprocess.run([sys.executable, "-c", code, scope, str(atomic)], timeout=10)
    assert result.returncode == -9
    suffix = f"{os.getuid()}_{hashlib.sha256(scope.encode()).hexdigest()[:24]}"
    endpoint = _omni_shm.ShmBackend(scope if reuse_scope else uuid.uuid4().hex, 1, atomic)
    try:
        assert endpoint.claim("old")[0] == "miss"
        assert not endpoint.peer_visible(4)
        assert endpoint.publish(4, "new", b"unused")[0] == "retryable"
        for tag in ("visible", "wake"):
            assert not list(Path(f"/dev/shm/omni_shm_{tag}_{suffix}").glob("4_*"))
    finally:
        endpoint.close()
    for tag in ("visible", "wake"):
        assert not Path(f"/dev/shm/omni_shm_{tag}_{suffix}").exists()


@pytest.mark.parametrize("atomic", [False, True])
def test_last_close_racing_a_new_endpoint_retires_only_empty_directories(atomic):
    import hashlib
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from threading import Barrier

    scope = uuid.uuid4().hex
    suffix = f"{os.getuid()}_{hashlib.sha256(scope.encode()).hexdigest()[:24]}"
    gate = Barrier(2)

    def join_and_close():
        for _ in range(10):
            peer = _omni_shm.ShmBackend(scope, 0, atomic)
            try:
                assert peer.peer_visible(0)
                gate.wait(timeout=5)
            finally:
                peer.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(join_and_close) for _ in range(2)]
        for worker in workers:
            worker.result(timeout=10)
    for tag in ("visible", "wake"):
        assert not Path(f"/dev/shm/omni_shm_{tag}_{suffix}").exists()
