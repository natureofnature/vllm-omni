# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Receiver-owned reads use real native control and CPU SDK doubles."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.distributed.omni_connectors import _read_double as hw
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
devices = hw.devices
mori_device = hw.mori_device


def wait(check):
    end = time.monotonic() + 4
    while not check():
        assert time.monotonic() < end
        time.sleep(0.003)


def test_registered_device_read_receipts_and_owned_raw_buffer(devices, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("reference codec")

    monkeypatch.setattr(OmniSerde, "serialize", forbidden)
    monkeypatch.setattr(OmniSerde, "deserialize", forbidden)
    tx = devices.open(True)
    rx = devices.open(False)
    assert tx.backend == rx.backend == "rust" and rx.supports_raw_data
    assert rx.get(0, 1, "absent") is None
    value = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).T
    ok, size, receipt = tx.put(0, 1, "data", {"nested": [value]})
    assert ok and receipt["data_size"] == size
    result, actual = rx.get(0, 1, "data", metadata=receipt)
    assert actual == size and torch.equal(result["nested"][0], value)
    wait(lambda: tx.health()["released"] == 1)
    assert tx.put(0, 1, "raw", value)[0]
    raw, n = rx.get(0, 1, "raw")
    assert n == value.nbytes
    assert torch.equal(raw.as_tensor(torch.bfloat16, tuple(value.shape)).cpu(), value)
    wait(lambda: tx.health()["released"] == 2)
    assert rx.health()["guards_verified"] == 2
    assert devices.reads == 2
    for ep in (tx, rx):
        ep.close()
        assert ep.drain(timeout=2)
    assert raw.to_bytes() == value.contiguous().view(torch.uint8).numpy().tobytes()
    assert all(t.closed == 1 and t.finalized for t in devices.engines)


@pytest.mark.parametrize("action", ["expire", "abandon", "close", "producer_close"])
def test_running_sdk_keeps_source_and_destination_until_it_returns(devices, action):
    tx = devices.open(True, max_pending_transfers=1)
    rx = devices.open(False, max_pending_transfers=1)
    assert tx.put(0, 1, "item", b"owned")[0]
    devices.resume.clear()
    with ThreadPoolExecutor(1) as pool:
        deadline = time.monotonic() + (0.4 if action == "expire" else 4)
        pending = pool.submit(rx.get_with_deadline, 0, 1, "item", deadline=deadline)
        try:
            assert devices.started.wait(3)
            assert not tx.cleanup("item", 0, 1)
            assert not tx.put(0, 1, "b", b"full")[0]
            assert tx.health()["live_claims"] == 1 and rx.health()["held_entries"] == 1
            if action == "abandon":
                rx.abandon_get("item")
            elif action == "close":
                rx.close()
                assert not rx.drain()
            elif action == "producer_close":
                tx.close()
                assert not tx.drain()
            if action != "producer_close":
                with pytest.raises(PermanentTransferError):
                    pending.result(timeout=1)
            if action != "close":
                with pytest.raises(BlockingIOError):
                    rx.get(0, 1, "item")
            assert devices.reads == 1 and all(e.registered for e in devices.engines)
        finally:
            devices.resume.set()
        if action == "producer_close":
            assert pending.result(timeout=3)[0].to_bytes() == b"owned"
    wait(lambda: tx.health()["released"] == 1 and rx.health()["pending_reads"] == 0)
    assert rx.health()["guards_verified"] == 1 and devices.reads == 1
    for ep in (rx, tx):
        ep.close()
        assert ep.drain(timeout=2)


@pytest.mark.parametrize("fault", ["error", "throw", "digest", "guard"])
def test_failure_or_damaged_copy_retains_both_registrations(devices, fault):
    tx = devices.open(True, shutdown_grace_ms=500)
    # This test requires a grant before the injected SDK fault. Allow
    # the cold control handshake to complete on loaded CPU test hosts.
    rx = devices.open(False, transfer_timeout_ms=5000, control_timeout_ms=2000)
    assert tx.put(0, 1, "item", b"strongly owned")[0]
    devices.fault = fault
    with pytest.raises(PermanentTransferError):
        rx.get(0, 1, "item")
    assert devices.reads == 1
    assert tx.health()["live_claims"] == 1 and tx.health()["released"] == 0
    assert rx.health()["held_entries"] == 1 and rx.health()["guards_verified"] == 0
    assert not tx.cleanup("item", 0, 1)
    for ep in (rx, tx):
        ep.close()
        assert not ep.drain(timeout=1.2)
    assert all(engine.registered and not engine.closed for engine in devices.engines)


def test_unregister_failure_is_reported_without_second_attempt(devices):
    source = devices.open(True)
    devices.fault = "unregister"
    source.close()
    source.close()
    assert not source.drain(timeout=1)
    sdk = devices.engines[0]
    assert sdk.registered and sdk.closed == 1 and not sdk.finalized
    assert source.health()["status"] == "unhealthy"


def test_malformed_receipt_cannot_consume_a_live_generation(devices):
    tx = devices.open(True)
    rx = devices.open(False)
    success, _, report = tx.put(0, 1, "same", b"first")
    assert success
    assert tx.cleanup("same", 0, 1)
    success, _, fresh = tx.put(0, 1, "same", b"fresh")
    assert success
    for failed in [
        report,
        {**fresh, "source_port": 1},
        {**fresh, "data_size": True},
        {**fresh, "source_host": "other"},
    ]:
        with pytest.raises(PermanentTransferError):
            rx.get(0, 1, "same", failed)
    assert tx.health()["grants"] == devices.reads == 0
    assert rx.get(0, 1, "same", fresh)[0].to_bytes() == b"fresh"


@pytest.mark.parametrize("wrong", ["key", "scope"])
def test_credential_and_scope_fail_before_descriptor_exchange(devices, monkeypatch, wrong):
    secret = "cafef00d" * 8
    tx = devices.open(True)
    assert tx.put(0, 1, "item", b"x")[0]
    if wrong == "key":
        monkeypatch.setenv(hw.VARIABLE, secret)
    rx = devices.open(False, wakeup_scope="foreign" if wrong == "scope" else "pair")
    with pytest.raises(PermanentTransferError) as error:
        rx.get(0, 1, "item")
    assert secret not in str(error.value)
    assert tx.health()["grants"] == 0 and devices.reads == 0


@pytest.mark.parametrize("bad", ["", "1234", "xy" * 32, "00" * 32])
def test_unusable_secret_does_not_reach_sdk_or_logs(devices, monkeypatch, bad, caplog):
    monkeypatch.setenv(hw.VARIABLE, bad)
    with pytest.raises((ValueError, OSError)) as error:
        devices.open(True)
    if bad:
        assert bad not in str(error.value) + caplog.text
    assert not devices.engines


@pytest.mark.parametrize(
    "bad",
    [
        {"experimental_read": False},
        {"role": "auto"},
        {"sender_host": "127.0.0.1"},
        {"memory_pool_device": "cpu"},
        {"sdk_sha256": "0" * 64},
        {"stage_id": 2},
        {"host": "0.0.0.0"},
        {"from_stage": 1},
        {"protocol": "tcp"},
        {"memory_pool_size": 4096},
        {"max_pending_transfers": 0},
        {"buffer_ttl_seconds": 0},
        {"buffer_ttl_ms": 1},
        {"shutdown_grace_ms": 0},
        {"shutdown_grace_ms": 30_001},
        {"another_unknown_option": True},
    ],
)
def test_bad_platform_or_config_never_registers(devices, bad):
    with pytest.raises(ValueError):
        devices.open(True, **bad)
    assert not devices.engines


def test_restarted_producer_requires_a_new_authenticated_peer(devices):
    tx = devices.open(True)
    rx = devices.open(False)
    assert rx.get(0, 1, "absent") is None
    tx.close()
    assert tx.drain(timeout=2)
    replacement = devices.open(True)
    assert replacement.put(0, 1, "same", b"replacement")[0]
    with pytest.raises(PermanentTransferError):
        rx.get(0, 1, "same")
    assert devices.reads == 0
    another = devices.open(False)
    assert another.get(0, 1, "same")[0].to_bytes() == b"replacement"


def test_mori_abandon_during_remote_setup_never_submits(mori_device):
    devices = mori_device
    tx = devices.open(True)
    rx = devices.open(False)
    assert tx.put(0, 1, "item", b"unsubmitted")[0]
    devices.submit.clear()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(rx.get, 0, 1, "item")
        try:
            assert devices.prepared.wait(3)
            rx.abandon_get("item")
            with pytest.raises(PermanentTransferError):
                pending.result(timeout=1)
            assert devices.reads == 0 and tx.health()["live_claims"] == 1
        finally:
            devices.submit.set()
    wait(lambda: tx.health()["released"] == 1)
    assert devices.reads == 0


def test_oversize_before_claim_preserves_the_published_bytes(devices):
    tx = devices.open(True)
    rx = devices.open(False, memory_pool_size=8192)
    assert tx.put(0, 1, "big", b"a" * 5000)[0]
    with pytest.raises(PermanentTransferError):
        rx.get(0, 1, "big")
    assert devices.reads == 0 and tx.health()["grants"] == 0
    assert tx.cleanup("big", 0, 1)


def test_mori_rejects_partial_or_ambiguous_status_ownership(mori_device):
    devices = mori_device
    tx = devices.open(True)
    rx = devices.open(False)
    assert tx.put(0, 1, "unknown", b"never released")[0]
    devices.fault = "count"
    with pytest.raises(PermanentTransferError):
        rx.get(0, 1, "unknown")
    assert rx.health()["held_entries"] == 1 and rx.health()["guards_verified"] == 0
    assert tx.health()["live_claims"] == 1
    assert not tx.cleanup("unknown", 0, 1)


def test_pending_read_expiry_never_spends_a_second_claim(devices):
    tx = devices.open(True)
    rx = devices.open(False)
    for key in ["first", "next"]:
        assert tx.put(0, 1, key, b"read")[0]
    devices.resume.clear()
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(rx.get, 0, 1, "first")
        try:
            assert devices.started.wait(3)
            assert rx.get_with_deadline(0, 1, "next", deadline=time.monotonic() + 0.06) is None
            assert rx.health()["pending_reads"] == 1
            assert rx.get_with_deadline(0, 1, "next", deadline=time.monotonic() + 0.06) is None
            assert tx.health()["grants"] == 1
        finally:
            devices.resume.set()
        assert first.result(timeout=1)[0].to_bytes() == b"read"
    wait(lambda: rx.health()["pending_reads"] == 0)
    assert rx.get(0, 1, "next")[0].to_bytes() == b"read"
    assert tx.health()["grants"] == devices.reads == 2


def test_loaded_binary_must_match_before_any_registration(devices):
    path = next(
        path
        for path in devices.paths
        if path.name.startswith("_transfer_engine")
        and devices.name == hw.YR
        or path.name == "libmori_io.so"
        and devices.name == hw.MORI
    )
    devices.paths[path] = "0" * 64
    with pytest.raises(ValueError, match="mapped dependency"):
        devices.open(True)
    assert not devices.engines


def test_device_and_method_checks_fail_before_registration(devices, monkeypatch):
    backend = torch.npu if devices.name == hw.YR else torch.cuda
    with monkeypatch.context() as mp:
        mp.setattr(backend, "is_available", lambda: False)
        with pytest.raises(ValueError, match="device"):
            devices.open(True)
    if devices.name == hw.YR:
        monkeypatch.setattr(devices.sdk.TransferEngine, "batch_transfer_sync_read", None)
    else:
        monkeypatch.setattr(devices.sdk.IOEngine, "batch_read", None)
    with pytest.raises(ValueError, match="ABI"):
        devices.open(True)
    assert not devices.engines


def test_single_role_and_bound_edge_enforced_in_both_directions(devices):
    tx = devices.open(True)
    rx = devices.open(False)
    with pytest.raises(ValueError):
        rx.put(0, 1, "r", b"bad")
    with pytest.raises(RuntimeError):
        tx.get(0, 1, "r")
    with pytest.raises(ValueError, match="edge"):
        tx.put(0, 2, "r", b"bad")
    with pytest.raises(ValueError, match="edge"):
        rx.get(1, 0, "r")
    assert tx.health()["held_entries"] == devices.reads == 0


def test_unreachable_peer_after_terminal_read_cannot_trigger_replay(devices):
    tx = devices.open(True, shutdown_grace_ms=400)
    rx = devices.open(False, transfer_timeout_ms=5000, control_timeout_ms=80, shutdown_grace_ms=500)
    assert tx.put(0, 1, "pending", b"stable")[0]
    devices.resume.clear()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(rx.get, 0, 1, "pending")
        try:
            assert devices.started.wait(3)
            tx.close()
            wait(lambda: tx.health()["status"] == "unhealthy")
            assert not tx.drain() and tx.health()["live_claims"] == 1
            assert devices.engines[0].registered
        finally:
            devices.resume.set()
        assert pending.result(timeout=2)[0].to_bytes() == b"stable"
    wait(lambda: rx.health()["release_errors"] == 1)
    assert devices.reads == 1 and rx.health()["guards_verified"] == 1
    rx.close()
    assert not rx.drain(timeout=1)
    assert devices.engines[1].closed == 1


@pytest.mark.parametrize("purpose", ["request_forwarding", "stage_payload"])
def test_direct_read_fails_closed_for_unapproved_session_routes(devices, purpose):
    native = pytest.importorskip("_omni_shm")
    with pytest.raises(ValueError, match="device READ"):
        native.resolve_native_spec(
            devices.name, {}, stage_id=0, role="sender", from_stage=0, to_stage=1, purpose=purpose
        )
    assert not devices.engines


def test_mori_cannot_select_automatic_xgmi_fallback(mori_device, monkeypatch):
    monkeypatch.setenv("MORI_DISABLE_AUTO_XGMI", "0")
    with pytest.raises(ValueError):
        mori_device.open(True)
    assert not mori_device.engines


def test_bound_sdk_port_must_be_reported_before_registration(devices, monkeypatch):
    if devices.name == hw.YR:
        monkeypatch.setattr(hw._Yr, "get_rpc_port", lambda self: 0)
    else:
        monkeypatch.setattr(
            hw._Mori, "get_engine_desc", lambda self: hw._Descriptor(key=self.key, host=hw.HOST, port=0)
        )
    with pytest.raises(RuntimeError):
        devices.open(True)
    assert len(devices.engines) == 1 and not devices.engines[0].registered


def test_sender_grace_allows_a_late_verified_read(devices):
    tx = devices.open(True, shutdown_grace_ms=3500)
    rx = devices.open(False, transfer_timeout_ms=5000)
    assert tx.put(0, 1, "late", b"ok")[0]
    devices.resume.clear()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(rx.get, 0, 1, "late")
        try:
            assert devices.started.wait(3)
            tx.close()
            assert not tx.drain(timeout=1.5)
            assert tx.health()["live_claims"] == 1 and devices.engines[0].registered
        finally:
            devices.resume.set()
        assert pending.result(timeout=2)[0].to_bytes() == b"ok"
    assert tx.drain(timeout=2)
    assert tx.health()["released"] == 1 and devices.engines[0].closed == 1
    rx.close()
    assert rx.drain(timeout=2) and not rx.health()["release_errors"]


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("spoof", [False, True])
def test_preopened_read_endpoint_cannot_bypass_session_projection(devices, cache, spoof):
    native = pytest.importorskip("_omni_shm")
    sender = devices.open(True)
    config = dict(
        stage_id=0,
        omni_from_stage="0",
        omni_to_stage="1",
        need_send_cache=cache,
        rank_mapping={"from_tp": 1, "to_tp": 1},
        connector_config={"type": "SharedMemoryConnector" if spoof else devices.name},
    )
    with pytest.raises(ValueError, match="device READ"):
        native.KVTransfer(config, sender, {})
    assert not devices.reads and not sender.health()["held_entries"]
