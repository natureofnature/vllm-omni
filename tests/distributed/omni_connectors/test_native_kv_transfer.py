# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native KV sessions through both public factories and real SHM claims."""

from __future__ import annotations

import inspect
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from queue import Queue
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.distributed.omni_connectors import native_kv
from vllm_omni.distributed.omni_connectors.factory import OmniConnectorFactory
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    KVPrefetchConsumeError,
    KVTransferBatchError,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ENV = "VLLM_OMNI_CONNECTOR_BACKEND"
BAGEL = "vllm_omni.model_executor.stage_input_processors.bagel.collect_cfg_kv_caches"
Manager = OmniKVTransferManager


@pytest.fixture(autouse=True)
def native(monkeypatch):
    extension = pytest.importorskip("_omni_shm")
    assert extension.KV_TRANSFER_API_VERSION == 1
    monkeypatch.setenv(ENV, "rust_full")
    return extension


def _config(scope, stage, atomic=False, tp=(1, 1), **options):
    config = dict(
        stage_id=stage,
        omni_from_stage="0",
        omni_to_stage="1",
        need_send_cache=stage == 0,
        need_recv_cache=stage == 1,
        recv_timeout=0.3,
        rank_mapping=dict(from_tp=tp[0], to_tp=tp[1]),
        connector_config=dict(type="SharedMemoryConnector", wakeup_scope=scope, atomic_chunk_shm=atomic),
    )
    return {**config, **options}


@pytest.fixture
def stage(monkeypatch):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:

        def open_stage(index, *, groups=None, collector=None, **options):
            cfg = _config(scope, index, **options)
            model = SimpleNamespace(omni_kv_config=cfg, cfg_kv_collect_func=collector)
            if groups is not None:
                monkeypatch.setattr(native_kv, "_groups", lambda: groups)
            manager = (
                Manager.from_vllm_config(SimpleNamespace(), model) if index == 0 else Manager.from_od_config(model)
            )
            stack.callback(manager.close)
            return manager

        yield open_stage


def _tensor(offset=0):
    return torch.arange(3 * 4 * 4 * 2).reshape(3, 4, 4, 2).float() + offset


def _send(tx, request="r", offset=0, **extra):
    tensor = _tensor(offset)
    done = {request: dict(seq_len=5, block_ids=[2, 0], custom_metadata={"offset": offset})}
    return tx.handle_finished_requests_kv_transfer(done, [(tensor, tensor + 50), None], 4, "auto", **extra)


def _expected(offset=0):
    return _tensor(offset)[[2, 0]].flatten(0, 1)[:5]


def _req(name="r", **values):
    return SimpleNamespace(request_id=name, sampling_params=SimpleNamespace(**values))


def _forbidden(*args, **kwargs):
    pytest.fail("legacy Python KV policy, provider, codec or resolver called")


@pytest.mark.parametrize("atomic", [False, True])
def test_session_never_calls_legacy_manager_or_serde(stage, native, monkeypatch, atomic):
    created = []
    factory = OmniConnectorFactory.create_connector

    def record(spec):
        endpoint = factory(spec)
        created.append(endpoint)
        return endpoint

    monkeypatch.setattr(OmniConnectorFactory, "create_connector", record)
    monkeypatch.setattr(Manager, "__init__", _forbidden)
    monkeypatch.setattr(Manager, "connector", property(_forbidden))
    monkeypatch.setattr(Manager, "_resolve_async_prefetch", _forbidden)
    for name in ("serialize", "serialize_into", "deserialize"):
        monkeypatch.setattr(OmniSerde, name, _forbidden)
    for name in ("put", "get", "get_with_deadline"):
        monkeypatch.setattr(native.NativeEndpoint, name, _forbidden)
    tx, rx = stage(0, atomic=atomic), stage(1, atomic=atomic)
    assert isinstance(tx, native.KVTransfer) and isinstance(rx, native.KVTransfer)
    assert created == [tx.connector, rx.connector]
    assert tx.get_connector is tx.connector
    assert tx.send_stages == rx.recv_stages == ("0", "1")
    assert _send(tx, request_id_sources=({"r": 0}, [dict(global_request_id=[b"global"])])) == ["r"]
    req = _req("global")
    assert rx.receive_multi_kv_cache_distributed(req, target_device=torch.device("cpu"))
    assert req.past_key_values is req.sampling_params.past_key_values
    assert req.kv_metadata["offset"] == 0
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())
    torch.testing.assert_close(req.past_key_values.value_cache[0], _expected() + 50)
    assert req.past_key_values.value_cache[1] is None
    assert tx.stats()["sent"] == rx.stats()["claimed"] == rx.stats()["decoded"] == 1
    rx.close()
    rx.close()
    assert rx.connector is None and rx.stats()["closed"]
    with pytest.raises(RuntimeError, match="closed"):
        rx.receive_kv_cache_for_request("global")


def test_factory_selection_and_disabled_kv(monkeypatch, native):
    class Custom(OmniKVTransferManager):
        pass

    with pytest.raises(ValueError, match="from_od_config"):
        Manager(OmniKVCacheConfig())
    with pytest.raises(ValueError, match="subclasses"):
        Custom.from_od_config(SimpleNamespace())
    for transfer in [
        Manager.from_od_config(SimpleNamespace()),
        Manager.from_vllm_config(SimpleNamespace(), SimpleNamespace()),
        Manager.from_model_config(SimpleNamespace(omni_kv_config={})),
    ]:
        assert isinstance(transfer, native.KVTransfer)
        assert transfer.connector is None
        assert not transfer.receive_kv_cache(_req())
        successful, failed = transfer.send_outcomes({"id": {}}, [], 0, "auto")
        assert not successful and "disabled" in failed["id"]
        transfer.close()
    monkeypatch.setenv(ENV, "python")
    legacy = Manager.from_od_config(SimpleNamespace(omni_kv_config=_config(uuid.uuid4().hex, 1)))
    assert type(legacy) is Manager
    legacy.close()
    cfg = _config(uuid.uuid4().hex, 1)
    cfg["connector_config"]["implementation"] = "rust"
    legacy = Manager.from_od_config(SimpleNamespace(omni_kv_config=cfg))
    assert type(legacy) is Manager and isinstance(legacy.connector, native.NativeEndpoint)
    legacy.close()


def test_public_session_contract(native):
    for name, method in vars(native_kv.KVTransfer).items():
        if name.startswith("_"):
            continue
        descriptor = inspect.getattr_static(native.KVTransfer, name)
        if isinstance(method, property):
            assert hasattr(descriptor, "__get__")
        else:
            expected = list(inspect.signature(method).parameters)
            actual = list(inspect.signature(descriptor).parameters)
            assert actual[: len(expected)] == expected


@pytest.mark.parametrize(
    "bad",
    [
        dict(rank_mapping=None),
        dict(rank_mapping={}),
        dict(rank_mapping=dict(from_tp=1, to_tp=2)),
        dict(stage_id=3),
        dict(omni_from_stage=None),
        dict(omni_to_stage=None),
        dict(engine_input_source=[8]),
        dict(recv_timeout=float("nan")),
        dict(recv_timeout=-1),
        dict(kv_prefetch_min_free_mem_ratio=1.1),
        dict(kv_payload_slicer=object()),
        dict(connector_config=None),
        dict(connector_config={}),
        dict(connector_config=dict(type="unknown")),
        dict(connector_config=dict(type="SharedMemoryConnector", implementation="python")),
    ],
)
def test_native_startup_fails_closed(stage, bad):
    with pytest.raises((ValueError, TypeError)):
        stage(1, **bad)


def test_failed_constructor_closes_endpoint(stage, monkeypatch):
    endpoints = []
    factory = OmniConnectorFactory.create_connector

    def capture(spec):
        ep = factory(spec)
        endpoints.append(ep)
        return ep

    monkeypatch.setattr(OmniConnectorFactory, "create_connector", capture)
    with pytest.raises(ValueError, match="collector"):
        stage(1, collector="unknown")
    assert len(endpoints) == 1
    with pytest.raises(RuntimeError, match="closed"):
        endpoints[0].get("0", "1", "r")


def test_ar_runner_hands_borrowed_sources_to_rust(stage, monkeypatch):
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

    tx, rx = stage(0), stage(1)
    runner = object.__new__(OmniARModelRunner)
    runner.model = SimpleNamespace(get_kv_transfer_metadata=lambda name: {"rope": [7, 5]})
    runner.kv_transfer_manager = tx
    runner.cache_config = SimpleNamespace(block_size=4, cache_dtype="auto")
    runner.req_states = SimpleNamespace(req_id_to_index={"local": 0})
    runner.model_state = SimpleNamespace(
        intermediate_buffer=SimpleNamespace(buffers=[dict(global_request_id=["wire"])])
    )
    runner.kv_caches = [(_tensor(), _tensor(50))]
    monkeypatch.setattr(runner, "_resolve_global_request_id", _forbidden)
    finished = {"local": dict(seq_len=5, block_ids=[2, 0])}
    runner._handle_kv_transfer_pre(SimpleNamespace(finished_requests_needing_kv_transfer=finished))
    assert runner._kv_extracted_req_ids == ["local"]
    data, size = rx.receive_kv_cache_for_request("wire")
    assert data["metadata"]["rope"] == [7, 5] and size > 0
    torch.testing.assert_close(data["layer_blocks"]["key_cache"][0], _expected())


@pytest.mark.parametrize("legacy_sender", [False, True])
def test_python_wire_interop(stage, native, legacy_sender):
    tx, rx = stage(0), stage(1)
    key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
    if legacy_sender:
        data = KVCacheTransferData("r", dict(key_cache=[_expected()], value_cache=[_expected(50)]), [2, 0], {})
        raw = data.to_bytes()
        assert tx.connector.put(0, 1, key, raw)[0]
        result, size = rx.receive_kv_cache_for_request("r")
        assert size > len(raw)
    else:
        _send(tx)
        raw, _ = rx.connector.get(0, 1, key)
        result = KVCacheTransferData.from_bytes(bytearray(raw))
    torch.testing.assert_close(result["layer_blocks"]["key_cache"][0], _expected())


def test_prefetch_consumes_once_and_stops_during_miss(stage):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True, recv_timeout=5)
    for _ in range(3):
        rx.start_prefetch(dict(request_id="r"), torch.device("cpu"))
    assert not rx.wait_prefetch(timeout=0.001)
    _send(tx)
    assert rx.wait_prefetch(timeout=1)
    assert rx.stats()["claimed"] == rx.stats()["prefetched"] == 1
    req = _req()
    assert rx.consume_and_distribute_kv_cache(req, torch.device("cpu"))
    assert rx.consume_prefetched_kv(req) == (None, 0)
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())
    rx.start_prefetch(dict(request_id="pending"))
    started = time.monotonic()
    rx.close()
    assert time.monotonic() - started < 1
    assert rx.stats()["pending"] == rx.stats()["in_flight"] == 0


@pytest.mark.parametrize("bad", [None, b"", b"bad", {}, "foreign"])
@pytest.mark.parametrize("prefetch", [False, True])
def test_claimed_failures_never_refetch(stage, native, bad, prefetch):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=prefetch)
    key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
    if bad == "foreign":
        bad = KVCacheTransferData(
            "wrong", dict(key_cache=[_expected()], value_cache=[_expected()]), [2, 0], {}
        ).to_bytes()
    assert tx.connector.put(0, 1, key, bad)[0]
    if prefetch:
        rx.start_prefetch(dict(request_id="r"))
        assert rx.wait_prefetch(timeout=1)
        _send(tx)
    req = _req()
    with pytest.raises(KVPrefetchConsumeError):
        rx.consume_and_distribute_kv_cache(req)
    assert rx.stats()["claimed"] == 1
    assert not getattr(req, "past_key_values", None)
    if prefetch:
        assert rx.connector.get("0", "1", key) is not None


def test_samples_and_cfg_prepared_before_application(stage):
    tx, rx = stage(0), stage(1, collector=BAGEL, enable_kv_async_prefetch=True)
    assert not rx.config.enable_kv_async_prefetch
    for n, name in enumerate(["r-sample0", "r-sample1", "text", "image"]):
        _send(tx, name, n)
    req = _req(extra_args={"omni_per_sample_kv_count": 2}, cfg_kv_request_ids={"cfg_img": "image", "cfg_text": "text"})
    assert rx.receive_multi_kv_cache_distributed(req, cfg_kv_collect_func=BAGEL)
    assert [m["offset"] for m in req.kv_metadata] == [0, 1]
    torch.testing.assert_close(req.past_key_values[1].key_cache[0], _expected(1))
    assert req.sampling_params.cfg_text_kv_metadata["offset"] == 2
    assert req.sampling_params.cfg_img_kv_metadata["offset"] == 3


def test_missing_set_one_absolute_deadline_partial_is_poisoned(stage):
    tx, rx = stage(0), stage(1, collector=BAGEL, recv_timeout=0.06)
    req = _req(extra_args={"omni_per_sample_kv_count": 5}, cfg_kv_request_ids={"cfg_text": "text"})
    started = time.monotonic()
    assert not rx.receive_multi_kv_cache(req)
    assert time.monotonic() - started < 0.2
    _send(tx, "r-sample4")
    _send(tx, "text")
    started = time.monotonic()
    with pytest.raises(KVPrefetchConsumeError, match="deadline"):
        rx.receive_multi_kv_cache(req)
    assert time.monotonic() - started < 0.2
    assert rx.stats()["claimed"] == 2
    assert getattr(req, "past_key_values", None) is None and not getattr(
        req.sampling_params, "cfg_text_past_key_values", None
    )


def test_dummy_nonexistent_and_ambiguous_sender(stage):
    rx = stage(1)
    assert rx.receive_kv_cache_for_request("dummy_req_id/worker") == (None, 0)
    assert not rx.receive_multi_kv_cache(SimpleNamespace())
    first = {"host": "host-a", "zmq_port": "7777"}
    others = {0: first, 1: {"host": "other", "zmq_port": 8888}}
    assert rx._resolve_sender_info(others, "0") == {"host": "host-a", "zmq_port": 7777}
    with pytest.raises(ValueError, match="ambiguous"):
        rx._resolve_sender_info(others, 2)
    with pytest.raises(ValueError, match="sender"):
        rx.update_sender_info(dict(host="broken", zmq_port=70000))


class _Group:
    """Raw tensor and control channels. No KV logic on the coordinator."""

    def __init__(self, rank, queues, corruption=None):
        self.rank_in_group = rank
        self.world_size = len(queues)
        self.queues = queues
        self.corruption = corruption
        self.packets = 0

    def send_object(self, value, dst):
        self.queues[self.rank_in_group][dst].put(value)

    def recv_object(self, src):
        return self.queues[src][self.rank_in_group].get(timeout=3)

    def broadcast_object(self, value, src):
        if self.rank_in_group != src:
            return self.recv_object(src)
        for dst in range(self.world_size):
            if dst != src:
                self.send_object(value, dst)
        return value

    def send_tensor_dict(self, data, dst):
        self.packets += 1
        if dst == self.corruption and data["status"] == 1:
            data = dict(data, packet0=torch.zeros(4, dtype=torch.uint8))
        self.send_object(data, dst)

    def recv_tensor_dict(self, src):
        return self.recv_object(src)

    def broadcast_tensor_dict(self, data, src):
        return self.broadcast_object(data, src)


def _groups(size, corruption=None):
    queues: list[list[Queue]] = [[Queue() for _ in range(size)] for _ in range(size)]
    return [_Group(rank, queues, corruption) for rank in range(size)]


def _distributed(receivers, requests, expect_error=False):
    with ThreadPoolExecutor(max_workers=len(receivers)) as pool:
        futures = [
            pool.submit(receiver.receive_multi_kv_cache_distributed, req)
            for receiver, req in zip(receivers, requests, strict=True)
        ]
        for fut in futures:
            if expect_error:
                with pytest.raises(KVPrefetchConsumeError):
                    fut.result(timeout=8)
            else:
                assert fut.result(timeout=8)


def _parallel(senders, call):
    with ThreadPoolExecutor(max_workers=len(senders)) as pool:
        futures = [pool.submit(call, rank, sender) for rank, sender in enumerate(senders)]
        return [f.result(timeout=6) for f in futures]


@pytest.mark.parametrize("active", [False, True])
def test_native_tp_consensus_prevents_partial_fallback(stage, active, native):
    tp = (2, 2)
    senders = [stage(0, tp=tp, groups=dict(tp=group)) for group in _groups(2)]
    receivers = [stage(1, tp=tp, groups=dict(tp=group), recv_timeout=0.1) for group in _groups(2)]
    requests = [_req(), _req()]
    if active:
        _parallel(senders, lambda rank, sender: _send(sender, offset=50 * (rank + 1)))
    else:
        # Transport-level fault after submission. Only one rank can claim.
        key = native.KVPlan(2, 2, 0).send_keys("r", "0", "1")[0]
        packet = KVCacheTransferData("r", dict(key_cache=[_expected()], value_cache=[_expected()]), [2, 0], {})
        assert senders[0].connector.put(0, 1, key, packet.to_bytes())[0]
    _distributed(receivers, requests, expect_error=not active)
    for rank, req in enumerate(requests):
        if active:
            torch.testing.assert_close(req.past_key_values.key_cache[0], _expected(50 * (rank + 1)))
        else:
            assert getattr(req, "past_key_values", None) is None


@pytest.mark.parametrize("tp", [(2, 1), (1, 2), (4, 2), (2, 4)])
def test_end_to_end_split_or_merge_real_shm(stage, tp):
    senders = [stage(0, tp=tp, groups=dict(tp=group)) for group in _groups(tp[0])]
    receivers = [stage(1, tp=tp, groups=dict(tp=group)) for group in _groups(tp[1])]
    _parallel(senders, lambda rank, sender: _send(sender, offset=100 * rank))
    whole = torch.cat([_expected(rank * 100) for rank in range(tp[0])], dim=1)
    for rank, rx in enumerate(receivers):
        req = _req()
        assert rx.receive_multi_kv_cache(req)
        torch.testing.assert_close(req.past_key_values.key_cache[0], whole.chunk(tp[1], dim=1)[rank])


@pytest.mark.parametrize("tp", [(1, 2), (2, 1)])
@pytest.mark.parametrize("atomic", [False, True])
def test_shm_kv_head_order_survives_source_reuse(stage, tp, atomic):
    senders = [stage(0, atomic=atomic, tp=tp, groups=dict(tp=g)) for g in _groups(tp[0])]
    receivers = [stage(1, atomic=atomic, tp=tp, groups=dict(tp=g)) for g in _groups(tp[1])]

    def send(rank, tx):
        # Each vector identifies its layer, K/V, physical token and global head.
        heads = 8 // tp[0]
        pages = torch.empty(2, 4, 2, 3, heads, 4, dtype=torch.bfloat16)
        pages[..., 0] = torch.arange(2).view(2, 1, 1, 1, 1)
        pages[..., 1] = torch.arange(2).view(2, 1, 1)
        pages[..., 2] = torch.arange(12).view(4, 1, 3, 1)
        pages[..., 3] = torch.arange(heads) + heads * rank
        layers = [(pages[0, :, 0], pages[0, :, 1]), pages[1]]
        done = {"r": dict(seq_len=7, block_ids=[3, 0, 2])}
        assert tx.handle_finished_requests_kv_transfer(done, layers, 3, "auto") == ["r"]
        pages.fill_(-1)

    _parallel(senders, send)
    requests = [_req() for _ in receivers]
    _distributed(receivers, requests)
    for rank, (rx, req) in enumerate(zip(receivers, requests, strict=True)):
        heads = range(8) if tp == (2, 1) else range(4 * rank, 4 * rank + 4)
        cache = req.past_key_values
        for kind, layers in enumerate((cache.key_cache, cache.value_cache)):
            assert len(layers) == 2
            for i, layer in enumerate(layers):
                expected = [[[i, kind, t, h] for h in heads] for t in (9, 10, 11, 0, 1, 2, 6)]
                torch.testing.assert_close(layer, torch.tensor(expected, dtype=torch.bfloat16), rtol=0, atol=0)
        assert rx.stats()["claimed"] == rx.stats()["decoded"] == tp[0]


@pytest.mark.parametrize("corruption", [None, 1, 2])
def test_cfg_uses_branch_packets_and_failure_reaches_every_rank(stage, corruption):
    tp = (2, 1)
    senders = [stage(0, tp=tp, groups=dict(tp=group)) for group in _groups(2)]
    groups = _groups(3, corruption)
    receivers = [stage(1, tp=tp, groups=dict(cfg=group), collector=BAGEL) for group in groups]
    for offset, request in enumerate(("r", "text", "image")):
        _parallel(senders, lambda _, sender, request=request, offset=offset: _send(sender, request, offset))
    requests = [_req(cfg_kv_request_ids={"cfg_img": "image", "cfg_text": "text"}) for _ in groups]
    _distributed(receivers, requests, expect_error=corruption is not None)
    assert groups[0].packets == 2
    assert [rx.stats()["claimed"] for rx in receivers] == [6, 0, 0]
    for rank, req in enumerate(requests):
        params = req.sampling_params
        if corruption is not None:
            assert getattr(req, "past_key_values", None) is None
            assert not getattr(params, "cfg_branch_past_key_values", None)
            continue
        assert req.past_key_values.key_cache[0].shape == (5, 8, 2)
        assert params.cfg_branch_roles == ["cfg_text", "cfg_img"]
        assert params.cfg_active_branch == (None, "cfg_text", "cfg_img")[rank]
        if rank:
            assert list(params.cfg_branch_past_key_values) == [params.cfg_active_branch]
            assert params.cfg_branch_kv_metadata[params.cfg_active_branch]["offset"] == rank


@pytest.mark.parametrize("malformed", [False, True])
def test_world_follower_never_claims_and_receives_terminal_verdict(stage, native, malformed):
    tx = stage(0)
    receivers = [stage(1, groups=dict(world=g), enable_kv_async_prefetch=True) for g in _groups(2)]
    requests = [_req(), _req()]
    receivers[1].start_prefetch(dict(request_id="r"))
    assert receivers[1].stats()["prefetched"] == 0
    if malformed:
        key = native.KVPlan(1, 1, 0).send_keys("r", "0", "1")[0]
        assert tx.connector.put(0, 1, key, b"bad")[0]
    else:
        _send(tx)
    _distributed(receivers, requests, expect_error=malformed)
    assert [rx.stats()["claimed"] for rx in receivers] == [1, 0]
    for req in requests:
        if malformed:
            assert getattr(req, "past_key_values", None) is None
        else:
            torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())


def test_prefetch_thread_denial_releases_slot(stage, monkeypatch):
    import threading

    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True)

    def fail(_):
        raise RuntimeError("no worker")

    with monkeypatch.context() as mp:
        mp.setattr(threading.Thread, "start", fail)
        with pytest.raises(RuntimeError, match="no worker"):
            rx.start_prefetch(dict(request_id="r"))
    assert rx.stats()["pending"] == 0
    _send(tx)
    assert rx.receive_multi_kv_cache(_req())


def test_rejected_put_and_disallowed_callback_do_not_report_extraction(stage):
    tx, rx = stage(0), stage(1)
    with pytest.raises(ValueError, match="request_id_resolver"):
        _send(tx, request_id_resolver=_forbidden)
    _send(tx)
    with pytest.raises(RuntimeError, match="rejected"):
        _send(tx, offset=10)
    req = _req()
    assert rx.receive_multi_kv_cache(req)
    torch.testing.assert_close(req.past_key_values.key_cache[0], _expected())


def test_prefetch_clean_miss_allows_later_sync_read(stage):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True, recv_timeout=0.08)
    rx.start_prefetch(dict(request_id="late"))
    assert rx.wait_prefetch(timeout=1)
    assert rx.stats()["misses"] == 1
    _send(tx, "late")
    assert rx.consume_and_distribute_kv_cache(_req("late"))
    assert rx.stats()["claimed"] == 1


@pytest.mark.parametrize("ready", [False, True])
def test_stale_or_aborted_prefetch_does_not_occupy_next_slot(stage, ready):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True, recv_timeout=3)
    if ready:
        _send(tx, "aborted", 1)
    rx.start_prefetch(dict(request_id="aborted"))
    if ready:
        assert rx.wait_prefetch(timeout=1)
    else:
        assert not rx.wait_prefetch(timeout=0.01)
    _send(tx, "current", 2)
    rx.start_prefetch(dict(request_id="current"))
    assert rx.wait_prefetch(timeout=1)
    current = _req("current")
    assert rx.consume_and_distribute_kv_cache(current)
    assert current.kv_metadata["offset"] == 2
    _send(tx, "next", 3)
    rx.start_prefetch(dict(request_id="next"))
    assert rx.wait_prefetch(timeout=1)
    result, size = rx.consume_prefetched_kv(_req("next"))
    assert result["metadata"]["offset"] == 3 and size > 0


def test_cfg_peer_with_another_role_id_cannot_apply_same_shape_payload(stage):
    tp = (2, 1)
    senders = [stage(0, tp=tp, groups=dict(tp=group)) for group in _groups(2)]
    receivers = [stage(1, tp=tp, groups=dict(cfg=group), collector=BAGEL) for group in _groups(2)]
    _parallel(senders, lambda _, sender: _send(sender, "r"))
    _parallel(senders, lambda _, sender: _send(sender, "cfg"))
    requests = [_req(cfg_kv_request_ids={"cfg_text": name}) for name in ("cfg", "stale")]
    _distributed(receivers, requests, expect_error=True)
    assert all(getattr(req, "past_key_values", None) is None for req in requests)


def test_rejected_lease_is_not_acknowledged(stage):
    tx = stage(0)
    with pytest.raises(KVTransferBatchError, match="layer layout"):
        tx.handle_finished_requests_kv_transfer(
            {"r": dict(block_ids=[0], seq_len=1)}, [(_tensor(), _tensor()), torch.ones(3)], 4, "auto"
        )
    assert tx.stats()["sent"] == 0


def test_ar_shutdown_retains_selected_ownership_after_startup(stage, monkeypatch):
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    tx = stage(0)
    runner = object.__new__(OmniARModelRunner)
    runner.kv_transfer_manager = tx
    drained = []
    monkeypatch.setattr(OmniGPUModelRunner, "shutdown", lambda self: drained.append(True))
    monkeypatch.delenv(ENV)
    runner.shutdown()
    assert tx.connector is None and drained == [True]


@pytest.mark.parametrize("phase", ["ready", "malformed", "during_get"])
def test_replacing_claimed_prefetch_keeps_terminal_state_until_abort(stage, native, monkeypatch, phase):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True)
    key = native.KVPlan(1, 1, 0).send_keys("a", "0", "1")[0]
    if phase == "malformed":
        assert tx.connector.put("0", "1", key, b"bad")[0]
    else:
        _send(tx, "a")
    entered, resume = threading.Event(), threading.Event()
    original = torch.empty

    def delay(*args, **kwargs):
        if threading.current_thread().name == "omni-kv-prefetch":
            entered.set()
            assert resume.wait(3)
        return original(*args, **kwargs)

    if phase == "during_get":
        monkeypatch.setattr(torch, "empty", delay)
    try:
        rx.start_prefetch(dict(request_id="a"))
        if phase == "during_get":
            assert entered.wait(1)
        else:
            assert rx.wait_prefetch(1)
        rx.start_prefetch(dict(request_id="b"))
    finally:
        resume.set()
    rx.abort_requests(["b"])
    assert rx.wait_prefetch(1)
    assert rx.stats()["poisoned"] == 1
    _send(tx, "a", 23)
    for _ in range(2):
        with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
            rx.receive_multi_kv_cache(_req("a"))
    assert rx.stats()["claimed"] == 1
    rx.abort_requests({"a"})
    req = _req("a")
    assert rx.receive_kv_cache(req) and req.kv_metadata["offset"] == 23


@pytest.mark.parametrize("direct", [True, False])
def test_prefetch_adopts_consumers_target_device(stage, direct):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True)
    _send(tx)
    rx.start_prefetch(dict(request_id="r"), torch.device("cpu"))
    assert rx.wait_prefetch(1)
    if direct:
        data, _ = rx.receive_kv_cache_for_request("r", torch.device("meta"))
        tensor = data["layer_blocks"]["key_cache"][0]
    else:
        req = _req()
        assert rx.consume_and_distribute_kv_cache(req, torch.device("meta"))
        tensor = req.past_key_values.key_cache[0]
    assert tensor.device.type == "meta" and rx.stats()["claimed"] == 1


@pytest.mark.parametrize("difference", ["tokens", "dtype", "absent", "meta", "head_width", "head_count"])
def test_tp_vote_checks_each_layer_before_applying(stage, difference):
    senders = [stage(0, tp=(2, 2), groups=dict(tp=g)) for g in _groups(2)]
    receivers = [stage(1, tp=(2, 2), groups=dict(tp=g)) for g in _groups(2)]
    tensor = _tensor()
    if difference == "dtype":
        tensor = tensor.bfloat16()
    elif difference == "head_width":
        tensor = tensor.narrow(-1, 0, 1)
    elif difference == "head_count":
        tensor = tensor.narrow(2, 0, 1)
    done = {"r": {"seq_len": 6 if difference == "tokens" else 5, "block_ids": [2, 0]}}
    if difference == "meta":
        done["r"]["custom_metadata"] = {"seq_len": 7}
    _parallel(
        senders,
        lambda rank, sender: _send(sender)
        if rank == 0
        else sender.handle_finished_requests_kv_transfer(
            done, [(tensor, tensor), (tensor, tensor) if difference == "absent" else None], 4, "auto"
        ),
    )
    requests = [_req(), _req()]
    _distributed(receivers, requests, expect_error=difference != "head_count")
    if difference == "head_count":
        assert [r.past_key_values.key_cache[0].shape[1] for r in requests] == [4, 1]
    else:
        assert all(set(vars(r)) == {"request_id", "sampling_params"} and not vars(r.sampling_params) for r in requests)


@pytest.mark.parametrize("cancel", ["close", "abort"])
def test_blocked_follower_invalidates_collective_before_apply(stage, cancel):
    tx = stage(0)
    groups = _groups(2)
    receivers = [stage(1, groups=dict(world=g)) for g in groups]
    _send(tx)
    entered, resume = threading.Event(), threading.Event()
    receive = groups[1].broadcast_tensor_dict

    def hold(data, src):
        result = receive(data, src)
        entered.set()
        assert resume.wait(3)
        return result

    groups[1].broadcast_tensor_dict = hold
    requests = [_req(), _req()]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_distributed, receivers, requests, True)
        try:
            assert entered.wait(1)
            if cancel == "close":
                receivers[1].close()
            else:
                receivers[1].abort_requests(["r"])
            assert receivers[1].stats()["in_flight"] == 1
        finally:
            resume.set()
        future.result(timeout=5)
    assert all(rx.stats()["in_flight"] == 0 for rx in receivers)
    assert all(set(vars(r)) == {"request_id", "sampling_params"} and not vars(r.sampling_params) for r in requests)


def test_zero_timeout_polls_shm_once_and_sample_count_is_bounded(stage):
    tx, rx = stage(0), stage(1)
    _send(tx)
    data, size = rx.receive_kv_cache_for_request("r", timeout=0)
    assert data["request_id"] == "r" and size > 0
    assert rx.receive_kv_cache_for_request("no", timeout=0) == (None, 0)
    with pytest.raises(KVPrefetchConsumeError, match="VLLM_MAX_N_SEQUENCES"):
        rx.receive_multi_kv_cache(_req("oversized", extra_args={"omni_per_sample_kv_count": 2**31}))


def test_per_request_send_outcomes_preserve_siblings_and_lease_status(stage):
    tx, rx = stage(0), stage(1)
    rows = {
        name: dict(seq_len=2, block_ids=blocks)
        for name, blocks in [("ok", [0]), ("bad", [4]), ("empty", []), ("ok2", [1])]
    }
    args = (rows, [(_tensor(), _tensor())], 4, "auto")
    with pytest.raises(KVTransferBatchError) as exc:
        tx.handle_finished_requests_kv_transfer(*args)
    assert exc.value.successful == ["ok", "ok2"]
    assert set(exc.value.failures) == {"bad", "empty"}
    for name in exc.value.successful:
        assert rx.receive_kv_cache(_req(name))
    rows = {"bad": dict(seq_len=2, block_ids=[1])}
    good, bad = tx.send_outcomes(rows, args[1], 4, "auto")
    assert not good and "fresh wire ID" in bad["bad"]


def test_all_colliding_wire_ids_fail_before_put(stage):
    tx, rx = stage(0), stage(1)
    done = {s: dict(seq_len=2, block_ids=[1]) for s in ["a", "b", "good"]}
    ids = {"a": 0, "b": 1}
    sources = [{"global_request_id": "same"}] * 2
    ok, bad = tx.send_outcomes(done, [(_tensor(), _tensor())], 4, "auto", request_id_sources=(ids, sources))
    assert ok == ["good"] and set(bad) == {"a", "b"} and tx.stats()["sent"] == 1
    assert rx.receive_kv_cache(_req("good"))


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("race", [False, True])
def test_rank_two_rejection_removes_only_our_publication(stage, native, atomic, race):
    tx = stage(0, atomic=atomic, tp=(1, 2))
    rx = stage(1, atomic=atomic, tp=(1, 2), groups=dict(tp=_groups(2)[0]))
    first, second = native.KVPlan(1, 2, 0).send_keys("r", "0", "1")
    assert rx.connector.put(0, 1, second, b"other owner")[0]
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(tx.send_outcomes, {"r": dict(seq_len=1, block_ids=[0])}, [(_tensor(), _tensor())], 4, "auto")
        if race:
            end = time.monotonic() + 2
            while time.monotonic() < end:
                if rx.connector.get(0, 1, first) is not None:
                    break
                time.sleep(0.001)
            else:
                pytest.fail("missed the first publication")
            assert rx.connector.put(0, 1, first, b"next generation")[0]
        good, bad = task.result(timeout=4)
    assert not good and "rejected" in bad["r"]
    assert rx.connector.get(0, 1, second)[0] == b"other owner"
    found = rx.connector.get(0, 1, first)
    if race:
        assert found[0] == b"next generation"
    else:
        assert found is None


def test_sender_tp_consensus_removes_only_the_peer_failed_row(stage, native):
    senders = [stage(0, tp=(2, 1), groups=dict(tp=g)) for g in _groups(2)]
    rx = stage(1, tp=(2, 1), groups={})

    def submit(rank, tx):
        rows = {"good": dict(seq_len=1, block_ids=[0]), "bad": dict(seq_len=1, block_ids=[9 if rank else 0])}
        return tx.send_outcomes(rows, [(_tensor(), _tensor())], 4, "auto")

    outcomes = _parallel(senders, submit)
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] == ["good"] and "outside" in outcomes[0][1]["bad"]
    assert rx.receive_kv_cache(_req("good"))
    for key, _ in native.KVPlan(2, 1, 0).recv_keys("bad", "0", "1"):
        assert rx.connector.get(0, 1, key) is None


def test_pp_restriction_only_for_enabled_kv(stage):
    groups = dict(pp=SimpleNamespace(world_size=2))
    with pytest.raises(ValueError, match="parallel size"):
        stage(0, groups=groups)
    assert not stage(1, groups=groups, need_recv_cache=False).config.need_recv_cache


def test_mrv2_idle_return_preserves_inactive_siblings_and_clears_outcomes(stage, monkeypatch):
    from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    tx, rx = stage(0), stage(1)
    runner = object.__new__(OmniARModelRunner)
    runner.model = SimpleNamespace()
    runner.kv_transfer_manager = tx
    runner.cache_config = SimpleNamespace(block_size=4, cache_dtype="auto")
    runner.req_states = SimpleNamespace(req_id_to_index={})
    runner.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[]))
    runner.kv_caches = [(_tensor(), _tensor())]
    runner.execute_model_state = None
    monkeypatch.setattr(OmniGPUModelRunner, "execute_model", lambda *a, **kw: EMPTY_MODEL_RUNNER_OUTPUT)
    monkeypatch.setattr(runner, "_apply_hybrid_checkpoint_ops", lambda *a, **kw: None)
    finished = {name: dict(seq_len=2, block_ids=[n]) for name, n in [("ok", 1), ("bad", 7), ("ok2", 2)]}
    step = SimpleNamespace(finished_requests_needing_kv_transfer=finished, total_num_scheduled_tokens=0)
    result = runner.execute_model(step)
    assert result.kv_extracted_req_ids == ["ok", "ok2"]
    assert "outside" in result.kv_failed_req_ids["bad"]
    assert runner._kv_extracted_req_ids is runner._kv_failed_req_ids is None
    step.finished_requests_needing_kv_transfer = {}
    assert runner.execute_model(step) is EMPTY_MODEL_RUNNER_OUTPUT
    for req in ("ok", "ok2"):
        assert rx.receive_multi_kv_cache(_req(req))


def test_ambiguous_vendor_completion_is_never_retried(stage, monkeypatch):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, MC

    sdk = _SDK()

    def uncertain(key, data, pin):
        sdk.writes.append(key)
        sdk.data[key] = data
        raise RuntimeError("completion lost")

    monkeypatch.setattr(sdk, "put", uncertain)
    sdk.install(monkeypatch, MC)
    tx = stage(0, connector_config={"type": MC})
    for _ in range(2):
        good, bad = tx.send_outcomes({"r": dict(seq_len=2, block_ids=[0])}, [(_tensor(), _tensor())], 4, "auto")
        assert not good and set(bad) == {"r"}
    assert len(sdk.writes) == len(sdk.data) == 1


def test_sender_fatal_fence_notifies_peer_before_raising(stage, native, monkeypatch):
    senders = [stage(0, tp=(2, 1), groups=dict(tp=g)) for g in _groups(2)]
    rx = stage(1, tp=(2, 1), groups={})

    def fail():
        raise RuntimeError("fence failed")

    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: SimpleNamespace(synchronize=fail))

    def run(rank, tx):
        caches: list[object] = (
            [(_tensor(), _tensor())] if rank == 0 else [SimpleNamespace(device=SimpleNamespace(type="cuda"))]
        )
        with pytest.raises(RuntimeError, match="fatal KV sender failure.*fence failed"):
            tx.send_outcomes({"r": dict(seq_len=1, block_ids=[0])}, caches, 4, "auto")

    _parallel(senders, run)
    for key, _ in native.KVPlan(2, 1, 0).recv_keys("r", "0", "1"):
        assert rx.connector.get(0, 1, key) is None


def test_ar_plane_and_kv_share_scope_without_sharing_endpoint_ownership(stage):
    from tests.worker.test_rust_full import _config as runner_config
    from tests.worker.test_rust_full import _plane

    tx, rx = stage(0, atomic=True), stage(1, atomic=True)
    scope = tx.connector.config["wakeup_scope"]
    with ExitStack() as stack:
        plane = _plane(runner_config(0, scope), stack)
        _send(tx)
        assert rx.receive_kv_cache(_req())
        assert plane.coverage()["endpoint"]["submitted"] == 0
    _send(tx, "next")
    assert rx.receive_kv_cache(_req("next"))


@pytest.mark.parametrize("separate_pipeline", [True, False])
def test_diffusion_worker_closes_native_owner(stage, separate_pipeline):
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    transfer = stage(1, enable_kv_async_prefetch=True, recv_timeout=5)
    transfer.start_prefetch(dict(request_id="pending"))
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = SimpleNamespace(
        kv_transfer_manager=None if separate_pipeline else transfer, _kv_transfer_manager=transfer
    )
    assert worker._shutdown_services(False) is None
    assert transfer.stats()["closed"] and not transfer.stats()["pending"]


def test_foreground_abort_stops_polling_before_wire_id_reuse(stage):
    tx, rx = stage(0), stage(1, recv_timeout=3)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(rx.receive_multi_kv_cache, _req())
        end = time.monotonic() + 1
        while time.monotonic() < end and not rx.stats()["in_flight"]:
            time.sleep(0.001)
        assert rx.stats()["in_flight"] == 1
        rx.abort_requests(["r"])
        with pytest.raises(KVPrefetchConsumeError, match="cancel"):
            waiting.result(timeout=1)
    assert not rx.stats()["poisoned"]
    _send(tx)
    assert rx.receive_kv_cache(_req())


@pytest.mark.parametrize("paused", [False, True])
def test_replacing_unclaimed_prefetch_allows_synchronous_receive(stage, monkeypatch, paused):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True, recv_timeout=1)
    entered, resume = threading.Event(), threading.Event()
    run = threading.Thread.run

    def hold(thread):
        if thread.name == "omni-kv-prefetch":
            entered.set()
            assert resume.wait(2)
        return run(thread)

    if paused:
        monkeypatch.setattr(threading.Thread, "run", hold)
    try:
        rx.start_prefetch(dict(request_id="a"))
        if paused:
            assert entered.wait(1)
        rx.start_prefetch(dict(request_id="b"))
    finally:
        resume.set()
    assert rx.wait_prefetch(2)
    assert rx.stats()["poisoned"] == rx.stats()["claimed"] == 0
    _send(tx, "a", 31)
    req = _req("a")
    assert rx.receive_kv_cache(req) and req.kv_metadata["offset"] == 31
    assert rx.stats()["claimed"] == 1


@pytest.mark.parametrize("consumer", ["direct", "wait"])
def test_cancelled_consumer_cannot_take_successor_slot(stage, monkeypatch, consumer):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True, recv_timeout=3)
    _send(tx, "b", 29)
    first, release, second, finish = (threading.Event() for _ in range(4))
    original = threading.Thread.run

    def interleave(thread):
        if thread.name != "omni-kv-prefetch":
            return original(thread)
        if first.is_set():
            second.set()
            assert finish.wait(3)
            return original(thread)
        first.set()
        assert release.wait(3)
        original(thread)
        # Submit B immediately after A's native task retires. The old
        # consumer can resume after this successor already owns the slot.
        rx.start_prefetch(dict(request_id="b"))

    monkeypatch.setattr(threading.Thread, "run", interleave)
    rx.start_prefetch(dict(request_id="a"))
    assert first.wait(1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            if consumer == "direct":
                future = pool.submit(rx.receive_kv_cache_for_request, "a", timeout=1)
            else:
                future = pool.submit(rx.consume_prefetched_kv, _req("a"))
            end = time.monotonic() + 1
            while rx.stats()["in_flight"] < 2 and time.monotonic() < end:
                time.sleep(0.001)
            assert rx.stats()["in_flight"] == 2
            rx.abort_requests(["a"])
            release.set()
            assert second.wait(1)
            with pytest.raises(KVPrefetchConsumeError):
                future.result(timeout=2)
            assert rx.stats()["pending"] == 1
        finally:
            release.set()
            finish.set()
    assert rx.wait_prefetch(1)
    assert rx.stats()["pending"] == rx.stats()["claimed"] == 1
    assert rx.stats()["poisoned"] == 0
    req = _req("b")
    assert rx.receive_kv_cache(req) and req.kv_metadata["offset"] == 29
    assert rx.consume_prefetched_kv(req) == (None, 0)
    assert rx.stats()["claimed"] == 1


def test_shutdown_of_claimed_prefetch_cannot_become_a_miss(stage):
    tx, rx = stage(0), stage(1, enable_kv_async_prefetch=True)
    _send(tx)
    rx.start_prefetch(dict(request_id="r"))
    assert rx.wait_prefetch(1)
    rx.shutdown_prefetch()
    with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
        rx.receive_kv_cache(_req())
    assert rx.stats()["claimed"] == rx.stats()["poisoned"] == 1


@pytest.mark.parametrize("bad", ["closed_root", "closed_peer", "dummy", "malformed"])
@pytest.mark.parametrize("world", [True, False])
def test_receive_admission_votes_before_claim(stage, bad, world):
    groups = _groups(2)
    tp = (1, 1) if world else (1, 2)
    tx = stage(0, tp=tp)
    receivers = [stage(1, tp=tp, groups={"world" if world else "tp": group}) for group in groups]
    _send(tx, "r")
    requests = [_req(), _req()]
    if bad.startswith("closed"):
        receivers[int(bad == "closed_peer")].close()
    elif bad == "dummy":
        requests[1] = _req("dummy_req_id/x")
    else:
        requests[1].request_id = object()
    _distributed(receivers, requests, expect_error=True)
    assert all(not getattr(req, "past_key_values", None) for req in requests)
    assert all(rx.stats()["claimed"] == rx.stats()["in_flight"] == 0 for rx in receivers)


@pytest.mark.parametrize("bad", ["empty_root", "empty_peer", "closed", "resolver"])
def test_sender_admission_votes_before_publication(stage, bad):
    senders = [stage(0, tp=(2, 1), groups=dict(tp=g)) for g in _groups(2)]
    rx = stage(1, tp=(2, 1), groups={})
    row = {"r": dict(seq_len=2, block_ids=[1])}

    def submit(rank, tx):
        empty = (bad == "empty_root" and rank == 0) or (bad == "empty_peer" and rank == 1)
        if bad == "closed" and rank:
            tx.close()
        with pytest.raises(RuntimeError, match="admission"):
            if bad == "resolver" and rank:
                return _send(tx, request_id_resolver=_forbidden)
            return tx.send_outcomes({} if empty else row, [(_tensor(), _tensor())], 4, "auto")
        assert tx.stats()["sent"] == 0

    assert _parallel(senders, lambda _, tx: tx.send_outcomes({}, [], 4, "auto")) == [([], {}), ([], {})]
    _parallel(senders, submit)
    if bad != "closed":
        assert _parallel(senders, lambda _, tx: _send(tx)) == [["r"], ["r"]]
        assert rx.receive_kv_cache(_req())


def test_release_discards_unpublished_failure_but_keeps_ambiguous_fence(stage):
    tx, rx = stage(0), stage(1)
    good = {"r": dict(seq_len=2, block_ids=[0])}
    bad = {"r": dict(seq_len=2, block_ids=[9])}
    args = ([(_tensor(), _tensor())], 4, "auto")
    assert "r" in tx.send_outcomes(bad, *args)[1]
    tx.abort_requests(["r"])
    assert tx.stats()["failed_sends"] == 0
    assert tx.send_outcomes(good, *args) == (["r"], {})
    assert "rejected" in tx.send_outcomes(good, *args)[1]["r"]
    assert rx.receive_kv_cache(_req())
    tx.abort_requests(["r"])
    assert "fresh wire" in tx.send_outcomes(good, *args)[1]["r"]


@pytest.mark.parametrize("together", [True, False])
def test_ar_metadata_error_is_row_local_and_released(stage, together):
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner

    def metadata(name):
        if name == "bad":
            raise ValueError("missing metadata")
        return {"rope": [7, 5]}

    tx, rx = stage(0), stage(1)
    runner = object.__new__(OmniARModelRunner)
    runner.model = SimpleNamespace(get_kv_transfer_metadata=metadata)
    runner.kv_transfer_manager = tx
    runner.cache_config = SimpleNamespace(block_size=4, cache_dtype="auto")
    runner.req_states = SimpleNamespace(req_id_to_index={"bad": 0})
    runner.model_state = SimpleNamespace(
        intermediate_buffer=SimpleNamespace(buffers=[dict(global_request_id=["wire"])])
    )
    runner.kv_caches = [(_tensor(), _tensor())]
    rows = {key: dict(seq_len=2, block_ids=[0]) for key in ("good", "bad")}
    runner._handle_kv_transfer_pre(
        SimpleNamespace(finished_requests_needing_kv_transfer=rows, finished_req_ids={"bad"} if together else set())
    )
    assert runner._kv_extracted_req_ids == ["good"]
    assert "missing metadata" in runner._kv_failed_req_ids["bad"]
    assert rx.receive_kv_cache(_req("good"))
    if not together:
        assert tx.stats()["failed_sends"] == 1
        runner._handle_kv_transfer_pre(SimpleNamespace(finished_req_ids={"bad"}))
    assert tx.stats()["failed_sends"] == 0


def test_cfg_primary_is_never_prefetched(stage):
    tx, rx = stage(0), stage(1, collector=BAGEL, enable_kv_async_prefetch=True)
    assert not rx.config.enable_kv_async_prefetch
    _send(tx, "r")
    _send(tx, "text")
    rx.start_prefetch(dict(request_id="r"))
    assert rx.stats()["prefetched"] == 0
    assert rx.receive_multi_kv_cache_distributed(_req(cfg_kv_request_ids={"cfg_text": "text"}))
    assert rx.stats()["claimed"] == 2


@pytest.mark.parametrize("provider", ["MooncakeStoreConnector", "YuanrongConnector"])
def test_store_worker_revocation_wakes_caller_before_sdk_admission(stage, monkeypatch, provider):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, _wait_retired

    sdk = _SDK()
    sdk.install(monkeypatch, provider)
    tx = stage(0, connector_config={"type": provider})
    rx = stage(1, connector_config={"type": provider}, recv_timeout=4)
    entered, resume = threading.Event(), threading.Event()
    run = threading.Thread.run

    def hold(thread):
        if thread.name == "omni-store-get":
            entered.set()
            assert resume.wait(5)
        return run(thread)

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(threading.Thread, "run", hold)
        pending = pool.submit(rx.receive_kv_cache_for_request, "r")
        try:
            assert entered.wait(2)
            rx.abort_requests(["r"])
            with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                pending.result(timeout=1)
            assert rx.connector.health()["abandoned_reads"] == 1
        finally:
            resume.set()
    _wait_retired(rx.connector)
    assert not sdk.reads
    assert _send(tx) == ["r"]
    assert rx.receive_kv_cache(_req())


def test_displacement_before_store_grant_allows_clean_foreground_retry(stage, monkeypatch):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, MC, _wait_retired

    sdk = _SDK()
    sdk.install(monkeypatch, MC)
    tx = stage(0, connector_config={"type": MC})
    rx = stage(1, connector_config={"type": MC}, recv_timeout=4, enable_kv_async_prefetch=True)
    contact = {"host": "127.0.0.1", "zmq_port": 12345}
    entered, resume = threading.Event(), threading.Event()
    run = threading.Thread.run

    def hold(thread):
        if thread.name == "omni-store-get" and not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return run(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "run", hold)
        try:
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
            assert entered.wait(3)
            rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
            assert rx.wait_prefetch(1)
        finally:
            resume.set()
    _wait_retired(rx.connector)
    assert not sdk.reads
    assert rx.stats()["poisoned"] == rx.stats()["claimed"] == 0
    assert _send(tx, "a", 42) == ["a"]
    request = _req("a")
    assert rx.receive_kv_cache(request)
    torch.testing.assert_close(request.past_key_values.key_cache[0], _expected(42))
    assert rx.stats()["claimed"] == len(sdk.reads) == 1


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("displace", [False, True])
def test_foreground_adopts_prefetch_after_shm_claim(stage, monkeypatch, atomic, displace):
    tx = stage(0, atomic=atomic)
    rx = stage(1, atomic=atomic, enable_kv_async_prefetch=True, recv_timeout=4)
    assert _send(tx, "a", 7) == ["a"]
    entered, resume = threading.Event(), threading.Event()
    allocate = torch.empty

    def hold(*args, **kwargs):
        if threading.current_thread().name == "omni-kv-prefetch":
            entered.set()
            assert resume.wait(5)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", hold)
    request = _req("a")
    with ThreadPoolExecutor(1) as pool:
        try:
            rx.start_prefetch(dict(request_id="a"))
            assert entered.wait(2)
            assert rx.stats()["claimed"] == 1
            if displace:
                rx.start_prefetch(dict(request_id="b"))
            consumer = pool.submit(rx.receive_kv_cache, request)
            end = time.monotonic() + 2
            while rx.stats()["in_flight"] != 2:
                assert time.monotonic() < end
                time.sleep(0.002)
        finally:
            resume.set()
        assert consumer.result(timeout=2)
    assert rx.stats()["claimed"] == rx.stats()["prefetched"] == 1
    assert rx.stats()["poisoned"] == 0
    torch.testing.assert_close(request.past_key_values.key_cache[0], _expected(7))


@pytest.mark.parametrize("provider", ["MooncakeStoreConnector", "YuanrongConnector"])
@pytest.mark.parametrize("action", ["displace", "abort_sample"])
def test_cancel_between_store_misses_does_not_poison_the_cache(stage, monkeypatch, provider, action):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, _wait_retired

    sdk = _SDK()
    sdk.install(monkeypatch, provider)
    tx = stage(0, connector_config={"type": provider})
    rx = stage(1, connector_config={"type": provider}, recv_timeout=5, enable_kv_async_prefetch=True)
    contact = {"host": "127.0.0.1", "zmq_port": 12345}
    with ThreadPoolExecutor(1) as pool:
        if action == "displace":
            rx.start_prefetch(dict(request_id="a", kv_sender_info=contact))
        else:
            req = _req("a", extra_args={"omni_per_sample_kv_count": 2})
            pending = pool.submit(rx.receive_multi_kv_cache, req)
        end = time.monotonic() + 4
        while not sdk.reads or rx.connector.health()["outstanding_reads"]:
            assert time.monotonic() < end
            time.sleep(0.0002)
        assert rx.stats()["claimed"] == 0
        if action == "displace":
            rx.start_prefetch(dict(request_id="b", kv_sender_info=contact))
            assert rx.wait_prefetch(1)
        else:
            rx.abort_requests(["a-sample1"])
            with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                pending.result(timeout=1)
    _wait_retired(rx.connector)
    assert not rx.stats()["poisoned"]
    if action == "displace":
        assert _send(tx, "a", 42) == ["a"]
        result = _req("a")
        assert rx.receive_kv_cache(result)
        torch.testing.assert_close(result.past_key_values.key_cache[0], _expected(42))
    else:
        for index in range(2):
            key = f"a-sample{index}"
            assert _send(tx, key, 7 + index) == [key]
        assert rx.receive_multi_kv_cache(req)
        assert [m["offset"] for m in req.kv_metadata] == [7, 8]


@pytest.mark.parametrize("provider", ["MooncakeStoreConnector", "YuanrongConnector"])
@pytest.mark.parametrize("published", [False, True])
def test_abort_during_store_probe_holds_fence_until_definite_miss(stage, monkeypatch, provider, published):
    from tests.distributed.omni_connectors.test_native_stores import _SDK, _wait_retired
    from vllm_omni.distributed.omni_connectors import kv_transfer_manager as manager

    sdk = _SDK()
    sdk.install(monkeypatch, provider)
    sdk.block_read = True
    rx = stage(1, connector_config={"type": provider}, recv_timeout=4)
    if published:
        tx = stage(0, connector_config={"type": provider})
        assert _send(tx, "a-sample0") == ["a-sample0"]
    with ThreadPoolExecutor(1) as pool:
        req = _req("a", extra_args={"omni_per_sample_kv_count": 2})
        pending = pool.submit(rx.receive_multi_kv_cache, req)
        try:
            assert sdk.entered.wait(2)
            rx.abort_requests(["a-sample1"])
            with pytest.raises(KVPrefetchConsumeError, match="cancel"):
                pending.result(timeout=1)
            assert rx.stats()["poisoned"] == 1

            def finish_store_read(message):
                # Settle between rejection of a retry and propagation of
                # the exception. Its cleanup must not reinsert the fence.
                sdk.resume.set()
                _wait_retired(rx.connector)
                assert rx.stats()["poisoned"] == int(published)
                return KVPrefetchConsumeError(message)

            with monkeypatch.context() as patch:
                patch.setattr(manager, "KVPrefetchConsumeError", finish_store_read)
                with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
                    rx.receive_kv_cache_for_request("a", timeout=0)
        finally:
            sdk.resume.set()
    _wait_retired(rx.connector)
    assert rx.stats()["poisoned"] == int(published)


@pytest.mark.parametrize("prefetched", ["r", "r-sample0"])
def test_prefetched_payload_cannot_be_lost_to_a_multisample_miss(stage, prefetched):
    tx = stage(0)
    rx = stage(1, recv_timeout=2, enable_kv_async_prefetch=True)
    assert _send(tx, prefetched) == [prefetched]
    rx.start_prefetch(dict(request_id=prefetched))
    assert rx.wait_prefetch(1) and rx.stats()["claimed"] == 1
    request = _req("r", extra_args={"omni_per_sample_kv_count": 2})
    with pytest.raises(KVPrefetchConsumeError, match="concurrent receive of the same KV stream"):
        rx.receive_multi_kv_cache(request)
    rx.abort_requests(["r-sample1"])
    assert rx.stats()["poisoned"] == 1
    with pytest.raises(KVPrefetchConsumeError, match="already claimed"):
        rx.receive_kv_cache_for_request("r", timeout=0)
    assert rx.stats()["claimed"] == 1
