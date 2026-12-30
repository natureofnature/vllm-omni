# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A single paired CPU endpoint per stage owns both payload and KV traffic."""

from contextlib import ExitStack

import pytest
import torch

from tests.diffusion import test_native_stage_payload as diffusion
from tests.distributed.omni_connectors import test_native_device_ports as ports
from tests.distributed.omni_connectors import test_native_kv_transfer as kv
from tests.distributed.omni_connectors import test_native_mooncake_transfer as mc
from vllm_omni.distributed.omni_connectors import native_kv
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData, KVPrefetchConsumeError
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
sdk = mc.sdk
stage = diffusion.stage


@pytest.fixture
def native(sdk, monkeypatch):
    monkeypatch.setenv(kv.ENV, "rust_full")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    return pytest.importorskip("_omni_shm")


def _edge():
    tx, rx = mc._ports()
    return {
        "type": mc.NAME,
        "host": mc.HOST,
        "zmq_port": tx - 100,
        "receiver_host": mc.HOST,
        "receiver_zmq_port": rx,
        "memory_pool_size": 65536,
        "protocol": "tcp",
        "control_timeout_ms": 500,
    }


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("packed", ["native", "legacy-bytes", "legacy-tensor"])
def test_owned_kv_frame_is_verified_and_consumed_once(native, monkeypatch, prefetch, packed):
    edge = _edge()
    source = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge, recv_timeout=3, enable_kv_async_prefetch=prefetch)
    advertised = ports._advertised(source, 0)
    with ExitStack() as stack:
        tx = native_kv.open_native_kv(source, None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(target, None)
        stack.callback(rx.close)
        assert advertised == {"host": mc.HOST, "zmq_port": edge["zmq_port"] + 100}
        assert tx.connector.get_connection_info()["zmq_port"] == advertised["zmq_port"]
        assert rx.connector.get_connection_info()["zmq_port"] == edge["receiver_zmq_port"]
        rx.update_sender_info({0: advertised}, sender_stage_id=0)
        if packed != "native":
            raw = KVCacheTransferData(
                "r", dict(key_cache=[kv._expected(), None], value_cache=[kv._expected(50), None]), [2, 0], {"offset": 7}
            ).to_bytes()
            tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
            assert tx.connector.put(0, 1, key, raw if packed == "legacy-bytes" else tensor)[0]
            tensor.zero_()
        for name in ("to_bytes", "to_gpu_tensor", "from_bytes_device", "from_bytes"):
            monkeypatch.setattr(KVCacheTransferData, name, kv._forbidden)
        for name in ("encode", "decode", "serialize", "deserialize"):
            monkeypatch.setattr(OmniSerde, name, kv._forbidden, raising=False)
        if packed == "native":
            assert kv._send(tx) == ["r"]
        stats = tx.connector.health()
        assert stats["puts"] == 1
        assert stats["bytes_transferred"] == stats["payload_bytes"] > 0
        if prefetch:
            rx.start_prefetch(dict(request_id="r", kv_sender_info=advertised), torch.device("cpu"))
            assert rx.wait_prefetch(timeout=4) and rx.stats()["prefetched"] == 1
        request = kv._req()
        assert rx.consume_and_distribute_kv_cache(request, torch.device("cpu"))
        assert rx.stats()["decoded"] == rx.stats()["claimed"] == 1
        assert rx.connector.health()["guards_verified"] == tx.connector.health()["writes"] == 1
        assert rx.connector.health()["receive_verify_ns"] > 0
        mc._wait(lambda: tx.connector.health()["source_verify_ns"] > 0)
        assert tx.connector.health()["sdk_write_ns"] > 0
        assert rx.connector.health()["held_entries"] == 0
    torch.testing.assert_close(request.past_key_values.key_cache[0], kv._expected())
    torch.testing.assert_close(request.past_key_values.value_cache[0], kv._expected(50))
    assert request.past_key_values.key_cache[1] is None


@pytest.mark.parametrize("with_kv", [False, True])
def test_diffusion_runner_publishes_a_pinned_generation(stage, native, with_kv):
    _generation(stage, with_kv)


def _generation(stage, with_kv):
    edge = _edge()
    options = dict(rank_mapping={"from_tp": 1, "to_tp": 1}, connector=edge, recv_timeout=3)
    tx = stage(0, need_send_cache=with_kv, **options)
    rx = stage(1, need_recv_cache=with_kv, **options)
    assert "stage_id" not in edge
    source = torch.arange(16).float().reshape(2, 2, 2, 2)
    value = diffusion.output(embedding=source)
    tx._maybe_send_stage_payload([diffusion.request()], [value])
    assert value.stage_payload_receipt is not None
    metadata = value.custom_output[diffusion.HANDLE]["metadata"]
    assert metadata["source_port"] == edge["zmq_port"] + 100 and metadata["generation"]
    if with_kv:
        assert kv._send(tx.kv_transfer_manager) == ["r"]
    request = diffusion.request(receipt=value.stage_payload_receipt, **value.custom_output)
    rx._maybe_recv_stage_payload(request)
    torch.testing.assert_close(request.prompt["additional_information"]["embedding"], source)
    if with_kv:
        assert rx.kv_transfer_manager.consume_and_distribute_kv_cache(request, torch.device("cpu"))
        torch.testing.assert_close(request.past_key_values.key_cache[0], kv._expected())
    assert tx.kv_transfer_manager.connector.health()["writes"] == 1 + int(with_kv)


def test_invalid_frame_after_write_cannot_be_retried(native):
    edge = _edge()
    with ExitStack() as stack:
        tx = native_kv.open_native_kv(kv._config("", 0, connector_config=edge), None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(kv._config("", 1, connector_config=edge, recv_timeout=2), None)
        stack.callback(rx.close)
        key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
        assert tx.connector.put(0, 1, key, b"invalid")[0]
        with pytest.raises(KVPrefetchConsumeError):
            rx.consume_and_distribute_kv_cache(kv._req(), torch.device("cpu"))
        assert tx.connector.health()["writes"] == rx.stats()["claimed"] == 1


@pytest.mark.parametrize("bad", ["replica", "tp", "peer", "collision"])
def test_invalid_projection_refused_before_open(sdk, native, bad):
    edge = _edge()
    if bad == "peer":
        edge["sender_host"] = "127.0.0.2"
    if bad == "collision":
        edge["receiver_zmq_port"] = edge["zmq_port"] + 100
    cfg = kv._config("", 0, connector_config=edge, tp=(1, 2 if bad == "tp" else 1))
    with pytest.raises(ValueError):
        ports._project(cfg, {}, replica=int(bad == "replica"))
    assert not sdk.engines


def test_session_rejects_a_paired_endpoint_for_another_edge(native):
    edge = _edge()
    cfg = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge)
    tx = native_kv.open_native_kv(cfg, None)
    try:
        with pytest.raises(ValueError, match="endpoint and stage route"):
            native.KVTransfer(target, tx.connector, {})
    finally:
        tx.close()


@pytest.mark.parametrize("source", ["source", "sender"])
def test_partial_or_conflicting_sender_alias_refused_before_discovery(sdk, source):
    with mc._pair() as (_, receiver):
        invalid = {f"{source}_host": "127.0.0.2"}
        with pytest.raises(mc.PermanentTransferError, match="unconfigured peer"):
            receiver.get(0, 1, "absent", invalid)


@pytest.mark.parametrize("reverse", [True, False])
def test_shared_declaration_projects_both_ways_before_first_open(native, reverse):
    from tests.worker.test_rust_store_routes import _paired
    from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_omni_kv_config_for_stage

    edge = _edge()
    name = edge.pop("type")
    edge["role"] = "auto"
    alternate = {**edge, "zmq_port": str(edge["zmq_port"]), "receiver_zmq_port": str(edge["receiver_zmq_port"])}
    graph = _paired(edge, alternate, reverse, name)
    with ExitStack() as stack:
        endpoints = []
        for i in range(2):
            connector, source, target = resolve_omni_kv_config_for_stage(graph, i)
            assert (source, target) == ("0", "1")
            manager = native_kv.open_native_kv(kv._config("", i, connector_config=connector, recv_timeout=3), None)
            stack.callback(manager.close)
            endpoints.append(manager)
        tx, rx = endpoints
        assert kv._send(tx) == ["r"]
        req = kv._req()
        assert rx.receive_multi_kv_cache(req)
        torch.testing.assert_close(req.past_key_values.key_cache[0], kv._expected())
    with pytest.raises(ValueError, match="conflicting"):
        _paired(edge, {**alternate, "receiver_zmq_port": 1}, reverse, name)


@pytest.mark.parametrize(
    ("stage_id", "source", "target", "engine_sources", "inputs", "outputs"),
    [
        (1, "1", "2", [0], ("embedding",), ("latents",)),
        (1, "1", "2", [0], ("embedding",), ()),
        (1, "0", "1", [0], (), ("latents",)),
        (1, "0", "1", [2], ("embedding",), ()),
        (1, "0", "1", [0, 2], ("embedding",), ()),
    ],
)
def test_unsupported_pair_fails_before_open(stage, sdk, stage_id, source, target, engine_sources, inputs, outputs):
    with pytest.raises(ValueError, match="paired diffusion"):
        stage(
            stage_id,
            connector=_edge(),
            omni_from_stage=source,
            omni_to_stage=target,
            engine_input_source=engine_sources,
            inputs=inputs,
            outputs=outputs,
        )
    assert not sdk.engines


def test_payload_binding_rechecks_the_live_paired_direction(native):
    edge = _edge()
    tx = native_kv.open_native_kv(kv._config("", 0, connector_config=edge), None)
    try:
        wrong = diffusion.config(0, "", inputs=("unexpected",), outputs=(), connector=edge, engine_input_source=[2])
        with pytest.raises(ValueError, match="paired diffusion"):
            tx.stage_transfer(wrong, {})
    finally:
        tx.close()


@pytest.fixture
def outer_stage_id(monkeypatch):
    original = diffusion.config
    shared = []

    def config(*args, **kwargs):
        raw = original(*args, **kwargs)
        del raw.omni_kv_config["stage_id"]
        shared.append(raw.omni_kv_config)
        return raw

    monkeypatch.setattr(diffusion, "config", config)
    yield
    assert all("stage_id" not in edge for edge in shared)


@pytest.mark.parametrize("cache", [False, True])
def test_stage_id_inherited_from_model_for_payload_and_cache(stage, outer_stage_id, cache):
    _generation(stage, cache)


@pytest.mark.parametrize(
    ("source", "inputs", "outputs", "send", "recv", "role"),
    [
        (1, (), (), True, True, None),
        (1, (), ("latents",), True, True, None),
        (0, ("embedding",), (), True, False, None),
        (0, ("embedding",), (), False, False, "sender"),
    ],
)
def test_inherited_stage_rejects_invalid_directions_before_open(
    stage,
    sdk,
    outer_stage_id,
    source,
    inputs,
    outputs,
    send,
    recv,
    role,
):
    edge = _edge()
    if role:
        edge["role"] = role
    with pytest.raises(ValueError):
        stage(
            1,
            connector=edge,
            omni_from_stage=str(source),
            omni_to_stage=str(source + 1),
            engine_input_source=[0],
            inputs=inputs,
            outputs=outputs,
            need_send_cache=send,
            need_recv_cache=recv,
            rank_mapping={"from_tp": 1, "to_tp": 1},
        )
    assert not sdk.engines


@pytest.mark.parametrize("local", [0, 1])
def test_conflicting_concrete_stage_ids_fail_before_cache_only_open(native, sdk, local):
    raw = diffusion.config(
        local,
        "",
        connector=_edge(),
        inputs=(),
        outputs=(),
        need_send_cache=bool(local),
        need_recv_cache=not local,
        rank_mapping={"from_tp": 1, "to_tp": 1},
    )
    raw.omni_kv_config["stage_id"] = 1 - local
    with pytest.raises(ValueError, match="stage and native endpoint disagree"):
        diffusion.OmniKVTransferManager.from_od_config(raw)
    assert not sdk.engines


@pytest.mark.parametrize("prefetch", [False, True])
def test_abort_while_preparing_receive_guards_never_pulls(native, monkeypatch, prefetch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    edge = _edge()
    source = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge, recv_timeout=3, enable_kv_async_prefetch=prefetch)
    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        tx = native_kv.open_native_kv(source, None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(target, None)
        stack.callback(rx.close)
        assert kv._send(tx) == ["r"]
        entered, resume = threading.Event(), threading.Event()
        fill = torch.Tensor.fill_

        def blocked(tensor, *args, **kwargs):
            result = fill(tensor, *args, **kwargs)
            entered.set()
            assert resume.wait(5)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "fill_", blocked)
            if prefetch:
                contact = ports._advertised(source, 0)
                rx.start_prefetch(dict(request_id="r", kv_sender_info=contact), torch.device("cpu"))
                assert rx.stats()["prefetched"] == 1
            else:
                op = pool.submit(rx.receive_kv_cache_for_request, "r")
            try:
                assert entered.wait(2)
                rx.abort_requests(["r"])
            finally:
                resume.set()
            if prefetch:
                assert rx.wait_prefetch(timeout=2)
            else:
                with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                    op.result(timeout=2)
        assert tx.connector.health()["writes"] == 0
        assert rx.connector.health()["held_entries"] == 0
        assert rx.receive_kv_cache_for_request("r")[0] is not None
        assert tx.connector.health()["writes"] == 1


def test_prefetch_displaced_during_paired_write_remains_adoptable(native, sdk):
    from concurrent.futures import ThreadPoolExecutor

    edge = _edge()
    source = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge, recv_timeout=4, enable_kv_async_prefetch=True)
    contact = ports._advertised(source, 0)
    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        tx = native_kv.open_native_kv(source, None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(target, None)
        stack.callback(rx.close)
        sender = next(iter(sdk.engines.values()))
        assert kv._send(tx, "a", 7) == ["a"]
        sender.resume.clear()
        request = kv._req("a")
        try:
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            assert sender.started.wait(2)
            rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
            consumer = pool.submit(rx.receive_kv_cache, request)
            mc._wait(lambda: rx.stats()["in_flight"] == 2)
        finally:
            sender.resume.set()
        assert consumer.result(timeout=3)
        assert rx.stats()["claimed"] == sender.calls == 1
        torch.testing.assert_close(request.past_key_values.key_cache[0], kv._expected(7))


def test_sender_lost_after_discovery_before_pull_is_not_a_claim(native, sdk, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    edge = {**_edge(), "control_timeout_ms": 150}
    source = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge, recv_timeout=5)
    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        tx = native_kv.open_native_kv(source, None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(target, None)
        stack.callback(rx.close)
        assert kv._send(tx, "a-sample0") == ["a-sample0"]
        entered, resume = threading.Event(), threading.Event()
        fill = torch.Tensor.fill_

        def block_after_discovery(tensor, *args, **kwargs):
            result = fill(tensor, *args, **kwargs)
            entered.set()
            assert resume.wait(5)
            return result

        monkeypatch.setattr(torch.Tensor, "fill_", block_after_discovery)
        request = kv._req("a", extra_args={"omni_per_sample_kv_count": 2})
        op = pool.submit(rx.receive_multi_kv_cache, request)
        try:
            assert entered.wait(2)
            sender = tx.connector
            tx.close()
            assert sender.drain(timeout=2)
            assert rx.connector.health()["held_entries"] == 1
        finally:
            resume.set()
        mc._wait(lambda: rx.connector.health()["held_entries"] == 0)
        rx.abort_requests(["a-sample1"])
        with pytest.raises(KVPrefetchConsumeError, match="cancel"):
            op.result(timeout=2)
        assert not any(engine.calls for engine in sdk.engines.values())
        assert rx.stats()["claimed"] == rx.stats()["poisoned"] == 0


def test_abort_after_paired_pull_keeps_possible_claim_fenced(native, sdk):
    from concurrent.futures import ThreadPoolExecutor

    edge = _edge()
    source = kv._config("", 0, connector_config=edge)
    target = kv._config("", 1, connector_config=edge, recv_timeout=5)
    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        tx = native_kv.open_native_kv(source, None)
        stack.callback(tx.close)
        rx = native_kv.open_native_kv(target, None)
        stack.callback(rx.close)
        sender = next(iter(sdk.engines.values()))
        assert kv._send(tx, "a-sample0") == ["a-sample0"]
        sender.resume.clear()
        request = kv._req("a", extra_args={"omni_per_sample_kv_count": 2})
        pending = pool.submit(rx.receive_multi_kv_cache, request)
        try:
            assert sender.started.wait(2)
            rx.abort_requests(["a-sample1"])
            assert rx.stats()["poisoned"] == 1
        finally:
            sender.resume.set()
        with pytest.raises(KVPrefetchConsumeError):
            pending.result(timeout=3)
        with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
            rx.receive_kv_cache_for_request("a", timeout=0)
        assert rx.stats()["poisoned"] == sender.calls == 1
