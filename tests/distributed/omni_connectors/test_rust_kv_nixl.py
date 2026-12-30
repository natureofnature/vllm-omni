# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Packed KV interoperability at a native NIXL endpoint."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors.test_native_kv_transfer import (
    _config,
    _expected,
    _forbidden,
    _req,
    _send,
    _tensor,
)
from tests.distributed.omni_connectors.test_native_nixl import HOST, _sdk
from tests.helpers.runtime import get_open_port
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    KVPrefetchConsumeError,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def sdk(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    if getattr(module, "NATIVE_NIXL_API_VERSION", None) != 1:
        pytest.skip("NIXL integration requires --features control-zmq")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return _sdk(monkeypatch)


@pytest.fixture
def native(sdk):
    return pytest.importorskip("_omni_shm")


def _spec(role, **options):
    return dict(type="NixlConnector", role=role, host=HOST, metadata_query_timeout_ms=500, **options)


@pytest.fixture
def pair(native):
    with ExitStack() as stack:

        def start(*, prefetch=False, **receive_options):
            cfg = _config("", 0, connector_config=_spec("sender", zmq_port=get_open_port() - 100))
            tx = OmniKVTransferManager.from_vllm_config(SimpleNamespace(), SimpleNamespace(omni_kv_config=cfg))
            stack.callback(tx.close)
            peer = tx.connector.get_connection_info()
            rx_spec = _spec("receiver", sender_host=peer["host"], sender_zmq_port=peer["zmq_port"], **receive_options)
            cfg = _config("", 1, recv_timeout=5, enable_kv_async_prefetch=prefetch, connector_config=rx_spec)
            rx = OmniKVTransferManager.from_od_config(SimpleNamespace(omni_kv_config=cfg, cfg_kv_collect_func=None))
            stack.callback(rx.close)
            assert tx.connector.supports_raw_data and rx.connector.supports_raw_data
            return tx, rx

        yield start


def _prefetch_from(tx, rx):
    peer = tx.connector.get_connection_info()
    contact = {"host": peer["host"], "zmq_port": peer["zmq_port"]}
    rx.start_prefetch(dict(request_id="r", kv_sender_info=contact), torch.device("cpu"))
    assert rx.wait_prefetch(timeout=3)
    # A skipped job also satisfies wait_prefetch. Prove the actual claim
    # and decode happened before calling any foreground receive method.
    stats = rx.stats()
    assert stats["prefetched"] == stats["claimed"] == stats["decoded"] == 1


def test_raw_manager_refuses_mismatched_endpoint_capabilities(native):
    cfg = _config("", 0, connector_config=_spec("sender", zmq_port=0))
    tx = native.NativeEndpoint("SharedMemoryConnector", {})
    try:
        with pytest.raises(ValueError, match="raw tensor"):
            native.KVTransfer(cfg, tx, {})
    finally:
        tx.close()
    rx = native.NativeEndpoint("NixlConnector", dict(role="receiver"))
    try:
        with pytest.raises(ValueError, match="raw tensor"):
            native.KVTransfer(_config("", 1), rx, {})
    finally:
        rx.close()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int8, torch.uint8])
def test_host_sender_interoperates_with_python_kv_bytes(native, pair, dtype):
    tx, rx = pair()
    source = _tensor().to(dtype)
    expected = source[[2, 0]].flatten(0, 1)[:5].clone()
    request = {"r": {"seq_len": 5, "block_ids": [2, 0], "custom_metadata": {"source_dtype": str(dtype)}}}
    assert tx.handle_finished_requests_kv_transfer(request, [(source, source.clone()), None], 4, "auto") == ["r"]
    source.zero_()
    key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
    raw, size = rx.connector.get("0", "1", key)
    assert isinstance(raw, bytes)
    assert size >= len(raw) and tx.connector.health()["bytes_transferred"] == size
    restored = KVCacheTransferData.from_bytes(bytearray(raw))
    torch.testing.assert_close(restored["layer_blocks"]["key_cache"][0], expected)
    torch.testing.assert_close(restored["layer_blocks"]["value_cache"][0], expected)
    assert restored["layer_blocks"]["key_cache"][1] is None
    assert restored["metadata"]["source_dtype"] == str(dtype)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
def test_receiver_accepts_legacy_wire_and_preserves_owned_layers(native, pair, tensor, prefetch):
    tx, rx = pair(prefetch=prefetch)
    key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
    raw = KVCacheTransferData(
        "r", dict(key_cache=[_expected(), None], value_cache=[_expected(50).bfloat16(), None]), [2, 0], {"offset": 7}
    ).to_bytes()
    packed = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    assert tx.connector.put("0", "1", key, packed if tensor else raw)[0]
    packed.zero_()
    if prefetch:
        _prefetch_from(tx, rx)
    req = _req()
    assert rx.consume_and_distribute_kv_cache(req, torch.device("cpu"))
    assert rx.stats()["claimed"] == rx.stats()["decoded"] == 1
    assert req.kv_metadata["offset"] == 7
    tx.close()
    rx.close()
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())
    torch.testing.assert_close(req.past_key_values.value_cache[0], _expected(50).bfloat16())
    assert req.past_key_values.key_cache[1] is None


@pytest.mark.parametrize("prefetch", [False, True])
def test_nixl_session_avoids_python_policy_and_retries_misses(native, pair, monkeypatch, prefetch):
    tx, rx = pair(prefetch=prefetch)
    for name in ("to_bytes", "to_gpu_tensor", "from_bytes_device", "from_bytes"):
        monkeypatch.setattr(KVCacheTransferData, name, _forbidden)
    for name in ("put", "get", "get_with_deadline"):
        monkeypatch.setattr(native.NativeEndpoint, name, _forbidden)
    for name in ("serialize", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, _forbidden)
    assert rx.receive_kv_cache_for_request("r", timeout=0.01) == (None, 0)
    assert _send(tx) == ["r"]
    if prefetch:
        _prefetch_from(tx, rx)
    req = _req()
    assert rx.consume_and_distribute_kv_cache(req)
    assert tx.stats()["sent"] == rx.stats()["claimed"] == rx.stats()["decoded"] == 1
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("invalid", ["short", "oversized", "truncated", "shape", "offset", "wrong_id"])
def test_nixl_decode_failure_is_terminal_after_claim(native, pair, tensor, invalid):
    import json

    tx, rx = pair()
    key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
    frame = KVCacheTransferData("r", dict(key_cache=[_expected()], value_cache=[_expected(50)]), [2, 0], {}).to_bytes()
    if invalid == "short":
        frame = frame[:3]
    elif invalid == "oversized":
        frame = b"\xff" * 4 + frame[4:]
    elif invalid == "truncated":
        frame = frame[:-1]
    else:
        end = 4 + int.from_bytes(frame[:4], "big")
        header = json.loads(frame[4:end])
        if invalid == "shape":
            header["td"][0]["s"] = [2**62, 4]
        elif invalid == "offset":
            header["td"][0]["o"] = 1
        else:
            header["rid"] = "foreign"
        altered = json.dumps(header).encode()
        frame = len(altered).to_bytes(4, "big") + altered + frame[end:]
    data = torch.frombuffer(bytearray(frame), dtype=torch.uint8) if tensor else frame
    assert tx.connector.put("0", "1", key, data)[0]
    for _ in range(2):
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_kv_cache_for_request("r", timeout=1)
    assert rx.stats()["claimed"] == 1 and rx.stats()["decoded"] == 0
    assert _send(tx, request="next") == ["next"]
    recovered, _ = rx.receive_kv_cache_for_request("next")
    torch.testing.assert_close(recovered["layer_blocks"]["key_cache"][0], _expected())


@pytest.mark.parametrize("during", ["publish", "read"])
def test_close_holds_live_sdk_registration_until_handoff(pair, sdk, monkeypatch, during):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _wait
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVTransferBatchError

    tx, rx = pair()
    producer, reader = sdk.agents
    entered = threading.Event()
    resume = threading.Event()
    target, name = (producer, "register_memory") if during == "publish" else (reader, "transfer")
    sdk_call = getattr(target, name)

    def hold(*args, **kwargs):
        result = sdk_call(*args, **kwargs)
        entered.set()
        assert resume.wait(5)
        return result

    monkeypatch.setattr(target, name, hold)
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            if during == "read":
                assert _send(tx) == ["r"]
                future = executor.submit(rx.receive_kv_cache_for_request, "r", timeout=2)
            else:
                future = executor.submit(_send, tx)
            assert entered.wait(2)
            start = time.monotonic()
            rx.close()
            tx.close()
            assert time.monotonic() - start < 1
            assert producer.registered
            if during == "read":
                assert reader.registered
        finally:
            resume.set()
        with pytest.raises((KVTransferBatchError, KVPrefetchConsumeError, RuntimeError)):
            future.result(timeout=3)
    _wait(lambda: not producer.registered and not reader.registered)


@pytest.mark.parametrize("prefetch", [False, True])
def test_abort_while_waiting_for_a_read_slot_cannot_issue_get(pair, sdk, prefetch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _wait

    tx, rx = pair(prefetch=prefetch, max_read_agents=1)
    reader = sdk.agents[-1]
    reader.gate.clear()
    assert _send(tx, "a") == ["a"]
    assert _send(tx, "b", 7) == ["b"]
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(rx.receive_kv_cache_for_request, "a")
        try:
            assert reader.started.wait(3)
            if prefetch:
                contact = tx.connector.get_connection_info()
                rx.start_prefetch(dict(request_id="b", kv_sender_info=contact), torch.device("cpu"))
                assert rx.stats()["prefetched"] == 1
            else:
                blocked = pool.submit(rx.receive_kv_cache_for_request, "b")
            _wait(lambda: rx.connector.health()["pending_reads"] == 2)
            rx.abort_requests(["b"])
            if prefetch:
                assert rx.wait_prefetch(timeout=1)
            else:
                with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                    blocked.result(timeout=1)
            assert tx.connector.health()["claims"] == rx.connector.health()["pending_reads"] == 1
        finally:
            reader.gate.set()
        assert first.result(timeout=3)[0] is not None
    replacement = _req("b")
    assert rx.receive_kv_cache(replacement)
    torch.testing.assert_close(replacement.past_key_values.key_cache[0], _expected(7))


def test_abort_during_nixl_setup_sends_ack_without_dma(pair, sdk, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _wait

    tx, rx = pair()
    producer, reader = sdk.agents
    assert _send(tx) == ["r"]
    entered, resume = threading.Event(), threading.Event()
    register = reader.register_memory

    def blocked(*args, **kwargs):
        result = register(*args, **kwargs)
        entered.set()
        assert resume.wait(5)
        return result

    monkeypatch.setattr(reader, "register_memory", blocked)
    with ThreadPoolExecutor(1) as pool:
        op = pool.submit(rx.receive_kv_cache_for_request, "r")
        try:
            assert entered.wait(2)
            assert tx.connector.health()["claims"] == 1
            rx.abort_requests(["r"])
        finally:
            resume.set()
        with pytest.raises(KVPrefetchConsumeError):
            op.result(timeout=2)
        _wait(lambda: not producer.registered and not reader.registered)
        assert not reader.started.is_set()
        assert tx.connector.health()["claims"] == 0


def test_displacing_a_granted_prefetch_keeps_its_cache_adoptable(pair, sdk):
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _wait

    tx, rx = pair(prefetch=True)
    contact = tx.connector.get_connection_info()
    reader = sdk.agents[-1]
    assert _send(tx, "a", 17) == ["a"]
    assert _send(tx, "b", 21) == ["b"]
    reader.gate.clear()
    req = _req("a")
    with ThreadPoolExecutor(1) as pool:
        try:
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            assert reader.started.wait(2)
            rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
            consumer = pool.submit(rx.receive_kv_cache, req)
            _wait(lambda: consumer.done() or rx.stats()["in_flight"] == 2)
        finally:
            reader.gate.set()
        assert consumer.result(timeout=3)
    assert rx.stats()["prefetched"] == rx.stats()["claimed"] == 1
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected(17))
    assert rx.receive_kv_cache(_req("b"))
    assert rx.stats()["claimed"] == 2


def test_displacing_before_get_never_consumes_the_waiting_publication(pair, sdk):
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _wait

    tx, rx = pair(prefetch=True, max_read_agents=1)
    contact = tx.connector.get_connection_info()
    reader = sdk.agents[-1]
    assert _send(tx, "occupied") == ["occupied"]
    assert _send(tx, "a", 19) == ["a"]
    reader.gate.clear()
    req = _req("a")
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(rx.receive_kv_cache_for_request, "occupied")
        try:
            assert reader.started.wait(2)
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            _wait(lambda: rx.connector.health()["pending_reads"] == 2)
            rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
            assert rx.wait_prefetch(1)
            assert tx.connector.health()["claims"] == 1
            assert rx.stats()["poisoned"] == rx.stats()["claimed"] == 0
            consumer = pool.submit(rx.receive_kv_cache, req)
            _wait(lambda: rx.connector.health()["pending_reads"] == 2)
        finally:
            reader.gate.set()
        assert first.result(timeout=3)[0] is not None
        assert consumer.result(timeout=3)
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected(19))
    assert rx.stats()["claimed"] == 2


@pytest.mark.parametrize("action", ["displace", "abort_sample"])
def test_definite_nixl_miss_after_lost_get_reuses_the_unresolved_grant(pair, sdk, action):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    from tests.distributed.omni_connectors.test_native_nixl import _open, _relay, _wait

    tx, rx = pair(prefetch=True)
    with closing(_open(rust=False)) as legacy, ThreadPoolExecutor(1) as pool:
        with _relay(legacy.get_connection_info()["zmq_port"], lost_get=True) as relay:
            contact = dict(host=HOST, zmq_port=relay.port)
            if action == "displace":
                rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            else:
                req = _req("a", extra_args={"omni_per_sample_kv_count": 2})
                req.kv_sender_info = contact
                pending = pool.submit(rx.receive_multi_kv_cache, req)
            _wait(lambda: len(relay.claims) >= 2 and relay.claims[0] in relay.claims[1:])
            _wait(lambda: rx.connector.health()["pending_reads"] == 0)
            assert rx.stats()["claimed"] == 0
            if action == "displace":
                rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
                assert rx.wait_prefetch(timeout=1)
            else:
                rx.abort_requests(["a-sample1"])
                with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                    pending.result(timeout=1)
            assert rx.stats()["poisoned"] == 0
    assert _send(tx, "a", 9) == ["a"]
    request = _req("a")
    assert rx.receive_kv_cache(request)
    torch.testing.assert_close(request.past_key_values.key_cache[0], _expected(9))


def test_nixl_disconnect_before_first_get_does_not_reserve_the_request(pair, sdk):
    from concurrent.futures import ThreadPoolExecutor

    from tests.distributed.omni_connectors.test_native_nixl import _relay, _wait

    tx, rx = pair(prefetch=True, max_read_agents=1)
    assert _send(tx, "occupied") and _send(tx, "a", 17)
    reader = sdk.agents[-1]
    reader.gate.clear()
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(rx.receive_kv_cache_for_request, "occupied")
        try:
            assert reader.started.wait(2)
            with _relay(tx.connector.get_connection_info()["zmq_port"]) as relay:
                contact = dict(host=HOST, zmq_port=relay.port)
                rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
                _wait(lambda: relay.discoveries)
            assert not relay.claims
        finally:
            reader.gate.set()
        assert first.result(timeout=3)[0] is not None
        # Discovery succeeded, but the proxy was gone when capacity
        # became available for the first GET.
        _wait(lambda: not rx.connector.health()["pending_reads"])
        rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
        assert rx.wait_prefetch(timeout=1)
    request = _req("a")
    assert rx.receive_kv_cache(request)
    torch.testing.assert_close(request.past_key_values.key_cache[0], _expected(17))


def test_unsent_retry_of_lost_nixl_get_still_requires_an_exact_reply(pair):
    from contextlib import closing

    from tests.distributed.omni_connectors.test_native_nixl import _open, _relay, _wait

    _, rx = pair(prefetch=True)
    with closing(_open(rust=False)) as legacy:
        port = legacy.get_connection_info()["zmq_port"]
        with _relay(port, lost_get=True) as relay:
            contact = dict(host=HOST, zmq_port=relay.port)
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            _wait(lambda: relay.claims)
        rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
        # The initial sent request and at least one unsent retry both
        # exhaust their 500ms query budgets while the proxy is down.
        assert not rx.wait_prefetch(timeout=1.25)
        with _relay(port, listen_port=relay.port) as repaired:
            assert rx.wait_prefetch(timeout=2)
            assert repaired.claims and repaired.claims[0] == relay.claims[0]
        assert rx.stats()["poisoned"] == rx.stats()["claimed"] == 0
