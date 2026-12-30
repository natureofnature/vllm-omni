# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native SHM KV lifetime after the logical request or publisher leaves."""

import fcntl
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from tests.worker import test_rust_request_cache as cache

native = cache.native
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(params=[False, True], ids=["locked", "atomic"])
async def edge(request, native, monkeypatch):
    atomic = request.param
    with ExitStack() as stack:
        d = cache._deploy("bagel", monkeypatch, stack, native, atomic=atomic)
        await cache.verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        tx, rx = d.senders[0], d.receivers[0]
        scope = tx.connector.config["wakeup_scope"]
        peer = native.ShmBackend(scope, 1, atomic)
        stack.callback(peer.close)
        paths: set[Path] = set()

        def register(name, stream=None):
            stream = stream or uuid4().hex
            tx.register_cache_stream(name, stream)
            key = cache._wire(native, tx, SimpleNamespace(request_id=name, external_req_id=stream))
            wire = peer.name(key)
            path = Path("/dev/shm", wire)
            lock = path if atomic else path.with_name(f"shm_{wire}_lockfile.lock")
            paths.update((path, lock))
            return SimpleNamespace(name=name, stream=stream, key=key, path=path, lock=lock)

        yield SimpleNamespace(tx=tx, peer=peer, register=register, read=lambda row: rx.connector.get(0, 1, row.key))
        # Check before scope teardown, which can sweep abandoned files.
        assert not [p for p in paths if p.exists() or p.is_symlink()]


def _send(edge, *rows, source=None):
    t = cache.kv._tensor() if source is None else source
    entries = {r.name: {"_native_kv_stream": r.stream, "seq_len": 5, "block_ids": [2, 0]} for r in rows}
    return edge.tx.send_outcomes(entries, [(t, t + 20), None], 4, "auto")


@contextmanager
def _held(row):
    with row.lock.open("rb+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@pytest.mark.parametrize("next_action", ["release", "consume", "unknown", "empty", "publish"])
def test_pending_release_retries_on_kv_activity(edge, next_action):
    tx = edge.tx
    row = edge.register("r")
    assert _send(edge, row) == (["r"], {})
    with _held(row):
        assert tx.release_cache_streams([row.stream]) == 0
        assert tx.release_cache_streams([row.stream]) == 0
        assert tx.stats()["cache_leases"] == 0 and tx.stats()["cache_retiring"] == 1
        assert row.path.exists() and tx.stats()["cache_last_error"] is None
    if next_action == "consume":
        assert edge.read(row) is not None
        assert tx.release_cache_streams([row.stream]) == 0
    elif next_action == "publish":
        other = edge.register("other")
        assert _send(edge, other) == (["other"], {})
        assert not row.path.exists()
        assert edge.read(other) is not None
        assert tx.release_cache_streams([other.stream]) == 0
    elif next_action == "release":
        assert tx.release_cache_streams([row.stream]) == 1
    else:
        assert tx.release_cache_streams([uuid4().hex] if next_action == "unknown" else []) == 0
    assert tx.stats()["cache_retiring"] == 0
    assert tx.stats()["cache_opportunistic"] == int(next_action in ("publish", "empty", "unknown"))
    assert tx.stats()["cache_last_error"] is None
    assert tx.stats()["cache_direct_removals"] == int(next_action == "release")
    assert tx.release_cache_streams([row.stream]) == 0


def test_late_rollback_preserves_sibling(edge, monkeypatch):
    tx = edge.tx
    old, sibling = edge.register("r"), edge.register("s")
    t = cache.kv._tensor()
    original = torch.Tensor.__getitem__
    with ExitStack() as lock:

        def retire_during_second_row(self, index):
            if self is t and old.path.exists() and tx.stats()["cache_leases"] == 2:
                lock.enter_context(_held(old))
                assert tx.release_cache_streams([old.stream]) == 0
            return original(self, index)

        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "__getitem__", retire_during_second_row)
            sent, failed = _send(edge, old, sibling, source=t)
        assert sent == ["s"] and set(failed) == {"r"}
        assert tx.stats()["cache_leases"] == tx.stats()["cache_retiring"] == 1
        assert old.path.exists()
    assert tx.release_cache_streams([old.stream]) == 1
    assert tx.stats()["cache_retiring"] == 0 and tx.stats()["cache_leases"] == 1
    assert edge.read(sibling) is not None
    assert tx.release_cache_streams([sibling.stream]) == 0


def test_cfg_release_only_retires_parent_group(edge):
    parent = edge.register("r")
    cfg = edge.register("r__cfg_text", parent.stream + "__cfg_text")
    assert _send(edge, parent, cfg) == (["r", "r__cfg_text"], {})
    tx = edge.tx
    assert tx.release_cache_streams([cfg.stream]) == 0
    assert tx.stats()["cache_leases"] == 2 and tx.stats()["cache_retiring"] == 0
    assert cfg.path.exists()
    with _held(cfg):
        assert tx.release_cache_streams([parent.stream]) == 1
        assert not parent.path.exists() and cfg.path.exists()
        assert tx.stats()["cache_leases"] == 0 and tx.stats()["cache_retiring"] == 1
    assert tx.release_cache_streams([parent.stream]) == 1
    assert tx.release_cache_streams([parent.stream]) == 0


def test_held_close_hides_writer_and_retains_cleanup_until_drain(edge):
    row = edge.register("r")
    tx = edge.tx
    assert _send(edge, row) == (["r"], {})
    connector = tx.connector
    assert edge.peer.peer_visible(0)
    with _held(row):
        tx.close()
        assert not edge.peer.peer_visible(0)
        assert not connector.drain(timeout=0)
        assert connector.health()["status"] == "closed"
        assert tx.stats()["cache_retiring"] == 1 and tx.stats()["cache_leases"] == 0
        tx.close()
        assert not connector.drain(timeout=0.003)
        assert row.path.exists()
        with pytest.raises(RuntimeError, match="closed"):
            tx.register_cache_stream("r", row.stream)
    assert connector.drain(timeout=0.5)
    assert tx.stats()["cache_retiring"] == 0
    assert not row.path.exists() and not row.lock.exists()
    assert edge.read(row) is None
    tx.close()
    assert connector.drain()


def test_retirement_io_error_preserves_ticket_and_recovers(edge):
    row, sibling = edge.register("r"), edge.register("s")
    tx = edge.tx
    assert _send(edge, row, sibling) == (["r", "s"], {})
    # O_NOFOLLOW must reject this fixture-owned obstacle on either lock.
    backup = row.lock.with_name(row.lock.name + ".backup")
    row.lock.rename(backup)
    try:
        row.lock.symlink_to(backup.name)
        with pytest.raises(OSError):
            tx.release_cache_streams([row.stream, sibling.stream])
        assert tx.stats()["cache_direct_removals"] == 1 and not sibling.path.exists()
        assert tx.stats()["cache_retiring"] == 1 and tx.stats()["cache_last_error"]
        assert tx.release_cache_streams([]) == 0
        assert tx.stats()["cache_retiring"] == 1
    finally:
        backup.replace(row.lock)
    assert tx.release_cache_streams([row.stream]) == 1
    assert tx.stats()["cache_retiring"] == 0 and tx.stats()["cache_last_error"]
    assert tx.stats()["cache_direct_removals"] == 2


def test_consumed_generation_does_not_delete_same_key_replacement(edge):
    tx = edge.tx
    first = edge.register("r")
    assert _send(edge, first) == (["r"], {})
    with _held(first):
        assert tx.release_cache_streams([first.stream]) == 0
    assert edge.read(first) is not None
    # Deliberate key reuse tests the physical fence independently of the
    # normal orchestrator contract, which mints a new admission UUID.
    second = edge.register("r", first.stream)
    assert first.key == second.key
    assert _send(edge, second) == (["r"], {})
    assert tx.stats()["cache_leases"] == 1 and not tx.stats()["cache_retiring"]
    assert tx.release_cache_streams([]) == 0
    assert edge.read(second) is not None
    assert tx.release_cache_streams([second.stream]) == 0


def test_last_inflight_lease_settles_after_close_budget_without_more_activity(edge, native, monkeypatch):
    tx = edge.tx
    connector = tx.connector
    row = edge.register("kv")
    assert _send(edge, row) == (["kv"], {})
    key = "lease"
    payload = native.encode_payload({"value": torch.ones(1)})
    assert edge.peer.publish(0, key, payload)[0] == "published"
    seen = []
    original = torch.empty

    def blocked(*args, **kwargs):
        # A synchronous decode holds a lease over the same endpoint. Closing
        # inside that operation forces it to outlive the entire close budget.
        tx.close()
        seen.append(tx.stats()["cache_retiring"])
        assert not edge.peer.peer_visible(0)
        assert not connector.drain() and row.path.exists()
        return original(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", blocked)
        assert connector.get(1, 0, key) is not None
    assert seen == [1]
    # No intervening cleanup, release, stats or drain can hide a missed drop.
    assert not row.path.exists() and not row.lock.exists()
    assert connector.drain()
    assert tx.stats()["cache_retiring"] == 0
