# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""KV activation through a real native cache session and accelerator SDK doubles."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors import _read_double as hw
from tests.distributed.omni_connectors import test_native_device_ports as ports
from tests.distributed.omni_connectors import test_native_kv_transfer as kv
from vllm_omni.distributed.omni_connectors import native_kv
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData, KVPrefetchConsumeError
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
devices = hw.devices
mori_device = hw.mori_device


@pytest.fixture
def native(devices, monkeypatch):
    monkeypatch.setenv(kv.ENV, "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    return pytest.importorskip("_omni_shm")


def _edge(hw_pair):
    return hw_pair.options(
        True,
        type=hw_pair.name,
        role="auto",
        zmq_port=hw_pair.port - 100,
        receiver_host=hw.HOST,
        memory_pool_size=65536,
        transfer_timeout_ms=4000,
        control_timeout_ms=1500,
    )


@contextmanager
def _sessions(devices, *, reverse=False, timeout=4, **overrides):
    edge = _edge(devices)
    edge.update(overrides)
    with ExitStack() as stack:
        managers = {}
        for stage in [1, 0] if reverse else [0, 1]:
            cfg = kv._config("", stage, connector_config=edge, recv_timeout=timeout, enable_kv_async_prefetch=True)
            managers[stage] = native_kv.open_native_kv(cfg, None)
            stack.callback(managers[stage].close)
        yield managers[0], managers[1]


def _wait(check):
    deadline = time.monotonic() + 4
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.003)


@pytest.mark.parametrize("reverse", [False, True])
def test_device_kv_handoff_is_owned_and_not_redirectable(native, devices, monkeypatch, reverse):
    edge = _edge(devices)
    advertised = ports._advertised(kv._config("", 0, connector_config=edge), 0)
    with _sessions(devices, reverse=reverse) as (tx, rx):
        assert advertised == {"host": hw.HOST, "zmq_port": devices.port}
        assert tx.connector.get_connection_info()["zmq_port"] == advertised["zmq_port"]
        assert not rx.connector.get_connection_info()["can_put"]
        assert not rx.config.enable_kv_async_prefetch
        wrong = {**advertised, "zmq_port": advertised["zmq_port"] - 1}
        with pytest.raises(ValueError, match="configured contact"):
            rx.update_sender_info(wrong)
        rx.update_sender_info({0: advertised}, sender_stage_id=0)
        for name in ("to_bytes", "to_gpu_tensor", "from_bytes_device", "from_bytes"):
            monkeypatch.setattr(KVCacheTransferData, name, kv._forbidden)
        for name in ("encode", "decode", "serialize", "deserialize"):
            monkeypatch.setattr(OmniSerde, name, kv._forbidden, raising=False)
        assert kv._send(tx) == ["r"]
        request = kv._req()
        assert rx.consume_and_distribute_kv_cache(request, torch.device("cpu"))
        assert rx.stats()["decoded"] == rx.stats()["claimed"] == 1
        assert rx.connector.health()["guards_verified"] == 1
        _wait(lambda: tx.connector.health()["released"] == 1)
        assert devices.reads == 1
    torch.testing.assert_close(request.past_key_values.key_cache[0], kv._expected())
    torch.testing.assert_close(request.past_key_values.value_cache[0], kv._expected(50))
    assert request.past_key_values.key_cache[1] is None
    assert all(engine.closed == 1 for engine in devices.engines)


@pytest.mark.parametrize(
    ("choice", "message"),
    [
        ("both", "KV edge does not match stage and direction"),
        ("neither", "one cache direction and one rank per stage"),
        ("bad_role", "conflicting native connector role"),
        ("preprojected", "one shared edge declaration"),
        ("replica", "single-rank cache edge"),
        ("tp", "one cache direction and one rank per stage"),
        ("pp", "one pipeline rank"),
        ("input", "cannot carry diffusion payloads"),
        ("output", "cannot carry diffusion payloads"),
        ("hidden_input", "cannot carry diffusion payloads"),
        ("outer_conflict", "stage and native endpoint disagree"),
        ("opt_out", "experimental_read=True"),
        ("no_sdk", "import of .* halted"),
        ("missing_host", "expected native READ receiver_host"),
        ("disabled_runtime", "requires implementation=rust"),
    ],
)
def test_refuse_unsupported_cache_routes_before_registration(native, devices, monkeypatch, choice, message):
    import sys

    edge = _edge(devices)
    cfg = kv._config("", 0, connector_config=edge)
    outer = SimpleNamespace(stage_id=0)
    if choice == "both":
        cfg["need_recv_cache"] = True
    elif choice == "neither":
        cfg["need_send_cache"] = False
    elif choice == "bad_role":
        edge["role"] = "receiver"
    elif choice == "preprojected":
        edge["sender_host"] = hw.HOST
    elif choice == "replica":
        monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "1")
    elif choice == "tp":
        cfg["rank_mapping"]["to_tp"] = 2
    elif choice == "pp":
        import vllm.distributed.parallel_state as parallel

        group = SimpleNamespace(world_size=2)
        monkeypatch.setattr(parallel, "get_pp_group", lambda: group)
        assert native_kv._groups()["pp"] is group
    elif choice == "input":
        outer.stage_input_payload_keys = ["embedding"]
    elif choice == "output":
        outer.stage_output_payload_keys = ["latents"]
    elif choice == "hidden_input":
        cfg["stage_input_payload_keys"] = ["embedding"]
    elif choice == "outer_conflict":
        outer.stage_id = 1
    elif choice == "opt_out":
        del edge["experimental_read"]
    elif choice == "no_sdk":
        monkeypatch.setitem(sys.modules, devices.sdk.__name__, None)
    elif choice == "missing_host":
        del edge["receiver_host"]
    elif choice == "disabled_runtime":
        edge["implementation"] = "python"
    with pytest.raises(ModuleNotFoundError if choice == "no_sdk" else ValueError, match=message):
        native_kv.open_native_kv(cfg, None, stage_config=outer)
    assert not devices.engines


def test_projected_route_cannot_change_after_open(native, devices):
    with _sessions(devices) as (tx, rx):
        changed = {**_edge(devices), "wakeup_scope": "different"}
        with pytest.raises(ValueError, match="route disagree"):
            native.KVTransfer(kv._config("", 0, connector_config=changed), tx.connector, {})
        with pytest.raises(ValueError, match="diffusion payload"):
            rx.stage_transfer(SimpleNamespace(stage_id=1, stage_input_payload_keys=["embedding"]), {})
        assert kv._send(tx, "wrong") == ["wrong"]
        with pytest.raises(KVPrefetchConsumeError, match="configured contact"):
            rx.receive_kv_cache_for_request("wrong", sender_info={"host": hw.HOST, "zmq_port": devices.port - 1})
        assert devices.reads == 0 and tx.connector.health()["grants"] == 0


def test_one_missing_sample_never_installs_a_partial_cache(native, devices):
    with _sessions(devices, timeout=0.5) as (tx, rx):
        assert kv._send(tx, "r-sample0") == ["r-sample0"]
        request = kv._req(extra_args={"omni_per_sample_kv_count": 2})
        with pytest.raises(KVPrefetchConsumeError, match="deadline"):
            rx.receive_multi_kv_cache(request)
        assert not getattr(request, "past_key_values", None)
        assert devices.reads == 1 and rx.stats()["claimed"] == 1
        _wait(lambda: tx.connector.health()["released"] == 1)


def test_sdk_error_after_grant_never_retries_or_installs(native, devices):
    with _sessions(devices, shutdown_grace_ms=300) as (tx, rx):
        assert kv._send(tx) == ["r"]
        devices.fault = "error"
        request = kv._req()
        with pytest.raises(KVPrefetchConsumeError):
            rx.consume_and_distribute_kv_cache(request)
        assert not getattr(request, "past_key_values", None)
        assert devices.reads == 1 and tx.connector.health()["live_claims"] == 1
        assert rx.connector.health()["held_entries"] == 1
    assert all(e.registered for e in devices.engines)


def test_abort_during_claim_keeps_leases_then_allows_fresh_generation(native, devices):
    with _sessions(devices) as (tx, rx), ThreadPoolExecutor(1) as pool:
        assert kv._send(tx) == ["r"]
        key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
        devices.resume.clear()
        request = kv._req()
        pending = pool.submit(rx.consume_and_distribute_kv_cache, request)
        try:
            assert devices.started.wait(3)
            rx.abort_requests(["r"])
            assert not tx.connector.cleanup(key, 0, 1)
            assert not tx.connector.put(0, 1, key, b"cannot replace an active claim")[0]
            assert tx.connector.health()["live_claims"] == rx.connector.health()["held_entries"] == 1
        finally:
            devices.resume.set()
        with pytest.raises(KVPrefetchConsumeError):
            pending.result(timeout=3)
        assert not getattr(request, "past_key_values", None)
        _wait(lambda: tx.connector.health()["released"] == 1)
        assert kv._send(tx, "r", offset=7) == ["r"]
        replacement = kv._req("r")
        assert rx.consume_and_distribute_kv_cache(replacement, torch.device("cpu"))
        torch.testing.assert_close(replacement.past_key_values.key_cache[0], kv._expected(7))
        assert devices.reads == 2


def test_device_packed_sender_keeps_the_cache_independent(native, devices):
    with _sessions(devices) as (tx, rx):
        index = devices.options(True)["memory_pool_device"]
        layer = torch.empty(kv._tensor().shape, device=index)
        layer.copy_(kv._tensor())
        finished = {"r": {"seq_len": 5, "block_ids": [2, 0]}}
        assert tx.handle_finished_requests_kv_transfer(finished, [(layer, layer + 50), None], 4, "auto") == ["r"]
        layer.zero_()
        req = kv._req()
        assert rx.consume_and_distribute_kv_cache(req, torch.device("cpu"))
    torch.testing.assert_close(req.past_key_values.key_cache[0], kv._expected())
    torch.testing.assert_close(req.past_key_values.value_cache[0], kv._expected(50))
    assert devices.reads == 1


def test_outer_only_stage_selects_the_authenticated_sender(native, devices):
    cfg = kv._config("", 0, connector_config=_edge(devices))
    del cfg["stage_id"]
    tx = native_kv.open_native_kv(cfg, None, stage_config=SimpleNamespace(stage_id=0))
    try:
        assert tx.connector.get_connection_info()["zmq_port"] == devices.port
        assert "stage_id" not in cfg and "stage_id" not in cfg["connector_config"]
    finally:
        tx.close()


def test_abort_queued_kv_never_claims_the_replacement(native, devices):
    with _sessions(devices) as (tx, rx), ThreadPoolExecutor(2) as pool:
        assert kv._send(tx, "a") == ["a"]
        devices.resume.clear()
        a = pool.submit(rx.receive_kv_cache, kv._req("a"))
        try:
            assert devices.started.wait(3)
            stale = kv._req("b")
            b = pool.submit(rx.receive_kv_cache, stale)
            _wait(lambda: rx.connector.health()["pending_reads"] == 2)
            rx.abort_requests(["b"])
            assert kv._send(tx, "b", offset=7) == ["b"]
            try:
                cancelled = b.exception(timeout=0.8)
            except TimeoutError:
                cancelled = None
            pending = rx.connector.health()["pending_reads"]
        finally:
            devices.resume.set()
        assert a.result(timeout=3)
        with pytest.raises(KVPrefetchConsumeError):
            b.result(timeout=3)
        assert not getattr(stale, "past_key_values", None)
        assert tx.connector.health()["grants"] == devices.reads == 1
        assert isinstance(cancelled, KVPrefetchConsumeError)
        assert pending == 1
        replacement = kv._req("b")
        assert rx.receive_kv_cache(replacement, torch.device("cpu"))
        torch.testing.assert_close(replacement.past_key_values.key_cache[0], kv._expected(7))
        assert tx.connector.health()["grants"] == devices.reads == 2


def test_abort_sibling_while_first_sample_has_a_live_grant(native, devices):
    with _sessions(devices) as (tx, rx), ThreadPoolExecutor(1) as pool:
        for sample in ("r-sample0", "r-sample1"):
            assert kv._send(tx, sample) == [sample]
        request = kv._req(extra_args={"omni_per_sample_kv_count": 2})
        devices.resume.clear()
        op = pool.submit(rx.receive_multi_kv_cache, request)
        try:
            assert devices.started.wait(3)
            rx.abort_requests(["r-sample1"])
            with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                op.result(timeout=1)
            assert tx.connector.health()["live_claims"] == rx.connector.health()["held_entries"] == 1
            assert not getattr(request, "past_key_values", None)
        finally:
            devices.resume.set()
        _wait(lambda: tx.connector.health()["released"] == 1)
        assert tx.connector.health()["grants"] == devices.reads == 1
        assert rx.stats()["poisoned"] == 1
        with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
            rx.receive_multi_kv_cache(request)
        rx.abort_requests(["r"])
        assert rx.stats()["poisoned"] == 0
        assert rx.receive_kv_cache(kv._req("r-sample1"))
        assert tx.connector.health()["grants"] == devices.reads == 2


def test_abort_while_setting_up_remote_releases_without_submission(mori_device, monkeypatch):
    monkeypatch.setenv(kv.ENV, "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    devices = mori_device
    with _sessions(devices) as (tx, rx), ThreadPoolExecutor(1) as pool:
        assert kv._send(tx) == ["r"]
        devices.submit.clear()
        op = pool.submit(rx.receive_kv_cache_for_request, "r")
        try:
            assert devices.prepared.wait(3)
            assert tx.connector.health()["live_claims"] == 1
            rx.abort_requests(["r"])
            with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                op.result(timeout=1)
        finally:
            devices.submit.set()
        _wait(lambda: tx.connector.health()["released"] == 1)
        assert devices.reads == 0


@pytest.mark.parametrize("action", ["close", "deadline"])
def test_retire_a_queue_slot_without_releasing_the_live_device_read(native, devices, action):
    with _sessions(devices) as (tx, rx), ThreadPoolExecutor(2) as pool:
        endpoint = rx.connector
        assert kv._send(tx, "a") == ["a"]
        devices.resume.clear()
        a = pool.submit(rx.receive_kv_cache_for_request, "a")
        try:
            assert devices.started.wait(3)
            b = pool.submit(rx.receive_kv_cache_for_request, "b", timeout=0.4 if action == "deadline" else 4)
            _wait(lambda: rx.connector.health()["pending_reads"] == 2)
            if action == "close":
                rx.close()
                for op in (a, b):
                    with pytest.raises(KVPrefetchConsumeError):
                        op.result(timeout=1)
            else:
                assert b.result(timeout=1) == (None, 0)
                assert rx.connector.health()["pending_reads"] == 1
            assert kv._send(tx, "b") == ["b"]
            assert tx.connector.health()["live_claims"] == devices.reads == 1
        finally:
            devices.resume.set()
        _wait(lambda: tx.connector.health()["released"] == 1)
        assert tx.connector.health()["grants"] == devices.reads == 1
        if action == "deadline":
            assert a.result(timeout=3)[0] is not None
            assert rx.receive_kv_cache_for_request("b")[0] is not None
        else:
            assert endpoint.drain(timeout=3)


def test_revocation_before_provider_admission_keeps_new_publication(native, devices):
    with _sessions(devices) as (tx, rx):

        class Request:
            request_id = "r"

            @property
            def kv_sender_info(self):
                assert rx.stats()["in_flight"] == 1
                rx.abort_requests([self.request_id])
                assert kv._send(tx) == ["r"]
                return None

        with pytest.raises(KVPrefetchConsumeError, match="cancel"):
            rx.receive_kv_cache(Request())
        assert devices.reads == tx.connector.health()["grants"] == 0
        assert rx.receive_kv_cache(kv._req())
        assert tx.connector.health()["grants"] == devices.reads == 1
