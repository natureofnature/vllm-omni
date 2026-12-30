# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, one-rank AR cache graphs with real bindings and SDK doubles."""

import asyncio
import threading
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
import torch
import yaml

from tests.distributed.omni_connectors import test_native_stores as store
from tests.worker import test_rust_request_cache as cache
from vllm_omni.config.stage_config import resolve_deploy_yaml
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    KVPrefetchConsumeError,
    OmniKVTransferManager,
)
from vllm_omni.worker import rust_request
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = cache.native
MODELS = ("alpamayo2_edge", "alpamayo2_super", "bagel", "bagel_think")
LIMITS = dict(ttl_ms=30000, max_bytes=1 << 20, max_keys=12)


def _path(tmp_path, name, provider, extra):
    path = Path(__file__).resolve().parents[2] / "vllm_omni/deploy" / f"{name}.yaml"
    doc = resolve_deploy_yaml(path)
    doc["connectors"] = {"cache": {"name": provider, "extra": extra}}
    doc["stages"][0]["output_connectors"] = {"to_stage_1": "cache"}
    doc["stages"][1]["input_connectors"] = {"from_stage_0": "cache"}
    path = tmp_path / path.name
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def _deploy(tmp_path, native, monkeypatch, stack, name, provider, extra):
    d = cache._deploy(name, monkeypatch, stack, native, path=_path(tmp_path, name, provider, extra))
    original = d.clients[0].collective_rpc_async

    async def rpc(*, method, timeout, args, kwargs):
        if method == "authorize_native_cache_pair":
            return [OmniWorkerMixin.authorize_native_cache_pair(worker, *args) for worker in d.source]
        return await original(method=method, timeout=timeout, args=args, kwargs=kwargs)

    d.clients[0].collective_rpc_async = rpc
    return d


@pytest.fixture(params=[store.MC, store.YR])
def provider(request):
    return request.param


def _sdk(monkeypatch, provider, modern=True):
    sdk = store._SDK()
    sdk.install(monkeypatch, provider, modern=modern)
    for cls, names in [
        (KVCacheTransferData, ("to_bytes", "to_gpu_tensor", "from_bytes_device", "from_bytes")),
        (
            OmniKVTransferManager,
            (
                "__init__",
                "_resolve_async_prefetch",
                "receive_multi_kv_cache_distributed",
                "handle_finished_requests_kv_transfer",
            ),
        ),
    ]:
        for method in names:
            monkeypatch.setattr(cls, method, store._blocked)
    return sdk


@pytest.mark.asyncio
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(("provider", "modern"), [(store.MC, True), (store.YR, False), (store.YR, True)])
async def test_signed_store_request(tmp_path, native, monkeypatch, name, provider, multi, modern):
    sdk = _sdk(monkeypatch, provider, modern)
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, name, provider, dict(experimental_store_cache=LIMITS))
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        bagel = name.startswith("bagel")
        owners = await cache._admit(d, samples=3 if multi and not bagel else 1, cfg=multi and bagel)
        with monkeypatch.context() as mp:
            _block_codec(mp, native)
            for i, owner in enumerate(owners):
                cache._send(d, owner, i * 20, mp, include_unused_layer=False)
        msg = await cache._handoff(d, name)
        replay = deepcopy(msg)
        tx, rx = d.senders[0], d.receivers[0]
        # Sender release must not delete a publication still needed by the receiver.
        tx.release_cache_streams([q.external_req_id for q in owners])
        model = d.target.workers[0].model_runner
        with monkeypatch.context() as mp:
            _block_codec(mp, native)
            model._prepare_request_for_forward(msg, od_config=model.od_config)
        values = list(msg.past_key_values) if multi and not bagel else [msg.past_key_values]
        if bagel and multi:
            values += [msg.sampling_params.cfg_text_past_key_values, msg.sampling_params.cfg_img_past_key_values]
        for i, v in enumerate(values):
            torch.testing.assert_close(v.key_cache[0], cache.kv._expected(i * 20))
            torch.testing.assert_close(v.value_cache[0], cache.kv._expected(i * 20 + 50))
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(replay)
        count = 3 if multi else 1
        assert len(sdk.reads) == len(sdk.writes) == len(sdk.data) == count
        assert tx.stats()["store_published"] == rx.stats()["store_consumed"] == count
        assert tx.stats()["store_bytes"] == rx.stats()["store_bytes"] == sum(map(len, sdk.data.values()))
        assert tx.stats()["cache_leases"] == tx.stats()["store_active"] == rx.stats()["store_active"] == 0


def _block_codec(mp, native):
    for method in ("serialize", "serialize_into", "deserialize", "encode", "decode"):
        mp.setattr(store.OmniSerde, method, store._blocked, raising=False)
    for method in ("put", "get", "get_with_deadline"):
        mp.setattr(native.NativeEndpoint, method, store._blocked)


def _send(tx, stream, owner="r"):
    tensor = cache.kv._tensor()
    return tx.send_outcomes(
        {owner: dict(seq_len=5, block_ids=[2, 0], _native_kv_stream=stream)},
        [(tensor, tensor + 50)],
        4,
        "auto",
    )


async def _live(tmp_path, native, monkeypatch, stack, provider, name="bagel", **options):
    sdk = _sdk(monkeypatch, provider)
    d = _deploy(
        tmp_path, native, monkeypatch, stack, name, provider, dict(experimental_store_cache={**LIMITS, **options})
    )
    await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
    return d, sdk, d.senders[0], d.receivers[0]


def _assert_end(manager, count, charged=None):
    stats = manager.stats()
    phases = ("reserved", "active", "retry", "published", "consumed", "failed", "aborted")
    assert stats["store_fences"] == count == sum(stats["store_" + phase] for phase in phases)
    assert stats["store_active"] == stats["in_flight"] == stats["receive_owners"] == 0
    if charged is not None:
        assert stats["store_bytes"] == charged
    if not stats["closed"]:
        health = manager.connector.health()
        assert health["outstanding_reads"] == health["outstanding_writes"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["digest", "length", "key", "partial", "error"])
async def test_one_invalid_part_fences_the_entire_cfg_group(tmp_path, native, monkeypatch, provider, fault):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        owners = await cache._admit(d, cfg=True)
        for i, q in enumerate(owners):
            cache._send(d, q, i, monkeypatch)
        request = await cache._handoff(d, "bagel")
        first, second, last = sdk.data
        pristine = dict(sdk.data)
        if fault == "digest":
            value = sdk.data[second]
            sdk.data[second] = value[:-1] + bytes([value[-1] ^ 1])
        elif fault == "length":
            sdk.data[second] = sdk.data[second][:-1]
        elif fault == "key":
            sdk.data[second] = sdk.data[first]
        elif fault == "partial":
            del sdk.data[last]
        else:
            sdk.fail_reads = 1
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(request)
        assert not getattr(request, "past_key_values", None)
        assert not getattr(request.sampling_params, "cfg_text_past_key_values", None)
        if fault == "error":
            assert sum(read[0] == first or read[0] == [first] for read in sdk.reads) == 1
            assert rx.connector.health()["sdk_errors"] == 1
        assert rx.stats()["store_failed"] == 3
        reads = len(sdk.reads)
        sdk.data.update(pristine)
        rx.abort_requests(["r"])
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(request)
        assert len(sdk.reads) == reads and sdk.data == pristine
        _assert_end(tx, 3, sum(map(len, sdk.data.values())))
        _assert_end(rx, 3)


@pytest.mark.asyncio
async def test_missing_key_can_arrive_before_deadline(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        (q,) = await cache._admit(d)
        cache._send(d, q, 1, monkeypatch)
        request = await cache._handoff(d, "bagel")
        key, frame = sdk.data.popitem()

        async def arrive():
            for _ in range(120):
                if sdk.reads:
                    sdk.data[key] = frame
                    return
                await asyncio.sleep(0.001)
            pytest.fail("no SDK probe")

        arrived, live = await asyncio.gather(
            arrive(), asyncio.to_thread(rx.receive_multi_kv_cache_distributed, request)
        )
        assert live and arrived is None
        assert len(sdk.reads) > 1
        torch.testing.assert_close(request.past_key_values.key_cache[0], cache.kv._expected(1))
        assert sdk.data == {key: frame}
        _assert_end(tx, 1, len(frame))
        _assert_end(rx, 1, len(frame))


@pytest.mark.asyncio
async def test_duplicate_or_uncertain_put_does_not_reuse_a_key(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        _, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, max_keys=1)
        stream = uuid4().hex
        tx.register_cache_stream("r", stream)
        real = sdk.set

        def late_commit(*args, **kwargs):
            real(*args, **kwargs)
            raise RuntimeError("lost reply")

        sdk.set = late_commit
        for _ in range(2):
            sent, failed = _send(tx, stream)
            assert not sent and set(failed) == {"r"}
        assert tx.release_cache_streams([stream]) == 0
        for proposed in [stream, uuid4().hex]:
            with pytest.raises(RuntimeError, match="budget"):
                tx.register_cache_stream("r", proposed)
        assert len(sdk.data) == len(sdk.writes) == tx.stats()["store_failed"] == 1
        assert tx.stats()["sent"] == tx.stats()["cache_leases"] == 0
        _assert_end(tx, 1, len(sdk.writes[0][1]))
        _assert_end(rx, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["abort", "close", "expire"])
async def test_late_publication_retains_sdk_ownership_and_budget(tmp_path, native, monkeypatch, provider, action):
    with ExitStack() as stack:
        _, sdk, tx, _ = await _live(
            tmp_path, native, monkeypatch, stack, provider, ttl_ms=500 if action == "expire" else 30000
        )
        stream = uuid4().hex
        tx.register_cache_stream("r", stream)
        ep = tx.connector
        sdk.block_write = True
        task = asyncio.create_task(asyncio.to_thread(_send, tx, stream))
        try:
            assert await asyncio.to_thread(sdk.entered.wait, 3)
            size = len(sdk.writes[0][1])
            assert tx.stats()["store_bytes"] == size and tx.stats()["store_active"] == 1
            if action == "abort":
                tx.abort_requests(["r"])
            elif action == "close":
                tx.close()
            if action == "close":
                with pytest.raises(RuntimeError, match="session is closed"):
                    await asyncio.wait_for(task, 2)
            else:
                sent, errors = await asyncio.wait_for(task, 2)
                assert not sent and set(errors) == {"r"}
            assert not sdk.data
            assert tx.stats()["sent"] == 0
            if action == "close":
                assert not ep.health()["drained"]
            else:
                assert ep.health()["outstanding_writes"] == 1
                if action == "expire":
                    assert ep.health()["status"] == "unhealthy"
                tx.release_cache_streams([stream])
                tx.close()
            assert not ep.drain(timeout=0)
        finally:
            sdk.resume.set()
        assert ep.drain(timeout=4)
        assert len(sdk.data) == len(sdk.writes) == 1
        assert tx.stats()["store_published"] == 0
        assert tx.stats()["store_aborted"] + tx.stats()["store_failed"] == 1
        _assert_end(tx, 1, size)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["abort", "endpoint_close"])
async def test_revoke_before_dispatch_without_recycling_a_store_key(tmp_path, native, monkeypatch, provider, action):
    with ExitStack() as stack:
        _, sdk, tx, _ = await _live(tmp_path, native, monkeypatch, stack, provider)
        stream = uuid4().hex
        tx.register_cache_stream("r", stream)
        ep = tx.connector
        original = threading.Thread.run

        def delay(self):
            if self.name == "omni-store-cache-put":
                sdk.entered.set()
                assert sdk.resume.wait(5)
            return original(self)

        monkeypatch.setattr(threading.Thread, "run", delay)
        task = asyncio.create_task(asyncio.to_thread(_send, tx, stream))
        try:
            assert await asyncio.to_thread(sdk.entered.wait, 3)
            if action == "abort":
                tx.abort_requests(["r"])
            else:
                ep.close()
            sent, errors = await asyncio.wait_for(task, 2)
            assert not sent and set(errors) == {"r"}
            assert tx.stats()["store_bytes"] > 0
            assert not ep.drain(timeout=0)
        finally:
            sdk.resume.set()
        assert tx.release_cache_streams([stream]) == 0
        with pytest.raises(RuntimeError, match="budget"):
            tx.register_cache_stream("r", stream)
        tx.close()
        assert ep.drain(timeout=4)
        assert tx.stats()["store_published"] == 0 and not sdk.data and not sdk.writes
        _assert_end(tx, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["abort", "close", "adopt"])
async def test_blocked_read_never_admits_a_duplicate(tmp_path, native, monkeypatch, provider, action):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        (q,) = await cache._admit(d)
        cache._send(d, q, 2, monkeypatch)
        request = await cache._handoff(d, "bagel")
        duplicate = deepcopy(request)
        ep = rx.connector
        sdk.block_read = True
        task = asyncio.create_task(asyncio.to_thread(rx.receive_multi_kv_cache_distributed, request))
        try:
            assert await asyncio.to_thread(sdk.entered.wait, 3)
            second = asyncio.create_task(asyncio.to_thread(rx.receive_multi_kv_cache_distributed, duplicate))
            if action == "close":
                rx.close()
                assert not ep.drain(timeout=0)
            elif action == "abort":
                rx.abort_requests(["r"])
            else:
                sdk.resume.set()
            if action == "adopt":
                assert await task
                torch.testing.assert_close(request.past_key_values.key_cache[0], cache.kv._expected(2))
            else:
                with pytest.raises(KVPrefetchConsumeError):
                    await task
                assert not getattr(request, "past_key_values", None)
            with pytest.raises((RuntimeError, KVPrefetchConsumeError)):
                await second
            assert not getattr(duplicate, "past_key_values", None)
        finally:
            sdk.resume.set()
        rx.close()
        assert ep.drain(timeout=4)
        assert len(sdk.reads) == len(sdk.data) == 1
        assert rx.stats()["store_consumed"] == int(action == "adopt")
        assert rx.stats()["store_aborted"] == int(action != "adopt")
        _assert_end(rx, 1)
        _assert_end(tx, 1, len(sdk.writes[0][1]))


@pytest.mark.asyncio
async def test_expired_handoff_and_nonrenewable_source_budget(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, ttl_ms=350, max_keys=1)
        (q,) = await cache._admit(d)
        cache._send(d, q, 0, monkeypatch)
        request = await cache._handoff(d, "bagel")
        tx.release_cache_streams([q.external_req_id])
        await asyncio.sleep(0.4)
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(request)
        with pytest.raises(RuntimeError, match="budget"):
            tx.register_cache_stream("new", uuid4().hex)
        assert not sdk.reads and len(sdk.data) == 1
        assert not getattr(request, "past_key_values", None)
        _assert_end(rx, 0, 0)
        _assert_end(tx, 1, len(sdk.writes[0][1]))


@pytest.mark.asyncio
async def test_late_ticket_does_not_renew_the_source_frame(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, ttl_ms=350)
        (q,) = await cache._admit(d)
        cache._send(d, q, 0, monkeypatch)
        await asyncio.sleep(0.4)
        request = await cache._handoff(d, "bagel")
        for _ in range(2):
            with pytest.raises(KVPrefetchConsumeError):
                rx.receive_multi_kv_cache_distributed(request)
        assert len(sdk.reads) == len(sdk.data) == rx.stats()["store_failed"] == 1
        assert not getattr(request, "past_key_values", None)
        size = len(sdk.writes[0][1])
        _assert_end(rx, 1, size)
        _assert_end(tx, 1, size)


@pytest.mark.asyncio
async def test_byte_budget_rejects_before_put(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        _, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, max_bytes=36)
        stream = uuid4().hex
        tx.register_cache_stream("r", stream)
        sent, failures = _send(tx, stream)
        assert not sent and "byte budget" in failures["r"]
        tx.release_cache_streams([stream])
        assert not sdk.data and not sdk.writes and not sdk.reads
        _assert_end(tx, 1, 0)
        _assert_end(rx, 0, 0)


@pytest.mark.asyncio
async def test_same_scope_restart_refuses_old_incarnations(tmp_path, native, monkeypatch, provider):
    sdk = _sdk(monkeypatch, provider)
    options = dict(experimental_store_cache=LIMITS, wakeup_scope="same-scope")
    with ExitStack() as stack:
        old = _deploy(tmp_path, native, monkeypatch, stack, "bagel", provider, options)
        await verify_rust_full_stages(old.orch.stage_pools, local_stages=old.stages)
        (q,) = await cache._admit(old)
        cache._send(old, q, 0, monkeypatch)
        stale = await cache._handoff(old, "bagel")
        before = [m.request_report() for m in old.senders + old.receivers]
    with ExitStack() as stack:
        new = _deploy(tmp_path, native, monkeypatch, stack, "bagel", provider, options)
        await verify_rust_full_stages(new.orch.stage_pools, local_stages=new.stages)
        tx, rx = new.senders[0], new.receivers[0]
        for index, manager in enumerate((tx, rx)):
            report = manager.request_report()
            assert report["identity"] == before[index]["identity"]
            assert report["store"]["incarnation"] != before[index]["store"]["incarnation"]
            with pytest.raises(ValueError):
                manager.authorize_cache_pair([before[1 - index]])
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(stale)
        assert not sdk.reads and len(sdk.data) == 1
        tx.register_cache_stream("r", q.external_req_id)
        assert _send(tx, q.external_req_id) == (["r"], {})
        assert len(sdk.data) == 2
        _assert_end(rx, 0, 0)
        _assert_end(tx, 1, len(sdk.writes[-1][1]))


@pytest.mark.asyncio
async def test_confirmed_probe_miss_retries_only_the_original_ticket(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        (q,) = await cache._admit(d)
        cache._send(d, q, 4, monkeypatch)
        request = await cache._handoff(d, "bagel")
        key, frame = sdk.data.popitem()
        with pytest.raises(KVPrefetchConsumeError, match="required native KV prefix not received"):
            rx.receive_multi_kv_cache_distributed(request)
        assert rx.stats()["store_retry"] == 1
        _assert_end(rx, 1, 0)
        sdk.data[key] = frame
        assert rx.receive_multi_kv_cache_distributed(request)
        torch.testing.assert_close(request.past_key_values.key_cache[0], cache.kv._expected(4))
        assert rx.stats()["store_consumed"] == 1
        _assert_end(tx, 1, len(frame))
        _assert_end(rx, 1, len(frame))


@pytest.mark.asyncio
async def test_abort_between_confirmed_miss_and_publication(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        (q,) = await cache._admit(d)
        cache._send(d, q, 4, monkeypatch)
        request = await cache._handoff(d, "bagel")
        key, frame = sdk.data.popitem()
        with pytest.raises(KVPrefetchConsumeError, match="required native KV prefix not received"):
            rx.receive_multi_kv_cache_distributed(request)
        reads = len(sdk.reads)
        assert reads and not rx.stats()["claimed"]
        rx.abort_requests(["r"])
        sdk.data[key] = frame
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(request)
        assert len(sdk.reads) == reads and not getattr(request, "past_key_values", None)
        assert rx.stats()["store_aborted"] == 1
        _assert_end(tx, 1, len(frame))
        _assert_end(rx, 1, 0)


@pytest.mark.asyncio
async def test_cumulative_byte_cap_survives_sender_release(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        _, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, max_bytes=1024)
        first, second = uuid4().hex, uuid4().hex
        tx.register_cache_stream("r", first)
        assert _send(tx, first) == (["r"], {})
        assert tx.release_cache_streams([first]) == 0
        tx.register_cache_stream("r", second)
        sent, failures = _send(tx, second)
        assert not sent and "byte budget" in failures["r"]
        tx.release_cache_streams([second])
        assert len(sdk.writes) == len(sdk.data) == 1
        size = len(sdk.writes[0][1])
        assert size <= 1024 < size * 2
        _assert_end(tx, 2, size)
        _assert_end(rx, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [0, 1])
async def test_project_both_store_declarations_before_any_grant(tmp_path, native, monkeypatch, provider, stage):
    sdk = _sdk(monkeypatch, provider)
    with ExitStack() as stack:
        d = _deploy(tmp_path, native, monkeypatch, stack, "bagel", provider, dict(experimental_store_cache=LIMITS))
        tx, rx = d.senders[0], d.receivers[0]
        config = d.stages[stage].connector_config
        saved = config.omni_kv_config
        modified = deepcopy(saved)
        modified["connector_config"]["experimental_store_cache"]["max_bytes"] += 1
        config.omni_kv_config = modified
        with monkeypatch.context() as mp:
            mp.setattr(rust_request, "authorize_cache_pairs", store._blocked)
            with pytest.raises(RuntimeError):
                await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        stream = uuid4().hex
        with pytest.raises(ValueError):
            tx.register_cache_stream("r", stream)
        _assert_end(tx, 0, 0)
        _assert_end(rx, 0, 0)
        config.omni_kv_config = saved
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        tx.register_cache_stream("r", stream)
        assert tx.stats()["store_reserved"] == 1
        _assert_end(tx, 1, 0)
        assert tx.release_cache_streams([stream]) == 0
        _assert_end(tx, 1, 0)
        assert not sdk.reads and not sdk.writes


@pytest.mark.asyncio
async def test_stale_callback_cannot_change_service_or_owner(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        for bad in ("incarnation", "profile", "ttl_ms"):
            peer = rx.request_report()
            peer["store"][bad] = {"incarnation": "1" * 32, "profile": "0" * 64, "ttl_ms": 1}[bad]
            with pytest.raises(ValueError):
                tx.authorize_cache_pair([peer])
        config = d.stages[1].connector_config
        changed = deepcopy(config.omni_kv_config)
        changed["connector_config"]["experimental_store_cache"]["max_keys"] = 7
        config.omni_kv_config = changed
        with pytest.raises(RuntimeError):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        _assert_end(tx, 0, 0)
        _assert_end(rx, 0, 0)
        assert not sdk.reads and not sdk.writes


@pytest.mark.parametrize(
    "limits", [None, {}, dict(LIMITS, ttl_ms=0), dict(LIMITS, max_keys=True), dict(LIMITS, max_bytes=-1)]
)
def test_invalid_store_cache_never_opens_sdk(tmp_path, native, monkeypatch, provider, limits):
    sdk = _sdk(monkeypatch, provider)
    options = {} if limits is None else dict(experimental_store_cache=limits)
    with ExitStack() as stack, pytest.raises(ValueError):
        _deploy(tmp_path, native, monkeypatch, stack, "bagel", provider, options)
    assert not sdk.setups and not sdk.data


@pytest.mark.parametrize(
    ("provider", "options"),
    [
        (store.MC, {"host": "192.0.2.1"}),
        (store.MC, {"proto": "rdma"}),
        (store.MC, {"rdma": "mlx5_0"}),
        (store.MC, {"master": "0.0.0.0:50051"}),
        (store.MC, {"metadata_server": "http://127.0.0.1:8080@other.example/metadata"}),
        (store.YR, {"host": "auto"}),
    ],
)
def test_nonlocal_profile_never_opens_sdk(tmp_path, native, monkeypatch, provider, options):
    sdk = _sdk(monkeypatch, provider)
    with ExitStack() as stack, pytest.raises(ValueError):
        _deploy(tmp_path, native, monkeypatch, stack, "bagel", provider, dict(options, experimental_store_cache=LIMITS))
    assert not sdk.setups and not sdk.reads and not sdk.writes


@pytest.mark.asyncio
async def test_aborted_store_write_retains_the_only_slot_until_return(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        _, sdk, tx, _ = await _live(tmp_path, native, monkeypatch, stack, provider)
        one, two, three = (uuid4().hex for _ in range(3))
        for owner, stream in zip("abc", (one, two, three), strict=True):
            tx.register_cache_stream(owner, stream)
        sdk.block_write = True
        task = asyncio.create_task(asyncio.to_thread(_send, tx, one, "a"))
        try:
            assert await asyncio.to_thread(sdk.entered.wait, 3)
            tx.abort_requests(["a"])
            sent, failed = await asyncio.wait_for(task, 2)
            assert not sent and set(failed) == {"a"}
            size = len(sdk.writes[0][1])
            sent, failed = _send(tx, two, "b")
            assert not sent and "write slot unavailable" in failed["b"]
            assert tx.stats()["store_bytes"] == 2 * size
            assert tx.connector.health()["outstanding_writes"] == 1
            assert len(sdk.writes) == 1 and not sdk.data
            tx.release_cache_streams([one, two])
            with pytest.raises(RuntimeError, match="budget"):
                tx.register_cache_stream("b", two)
        finally:
            sdk.resume.set()
        await _settled(tx, "outstanding_writes")
        assert _send(tx, three, "c") == (["c"], {})
        assert tx.release_cache_streams([three]) == 0
        assert len(sdk.writes) == len(sdk.data) == 2
        stats = tx.stats()
        assert stats["store_aborted"] == stats["store_failed"] == stats["store_published"] == 1
        _assert_end(tx, 3, 3 * size)


async def _settled(manager, metric):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 4
    while manager.connector.health()[metric]:
        assert loop.time() < deadline
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_unsettled_probe_and_subsequent_sdk_error_both_fence_retry(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider)
        (q,) = await cache._admit(d)
        cache._send(d, q, 2, monkeypatch)
        request = await cache._handoff(d, "bagel")

        def error_after_deadline(*args):
            sdk.reads.append(args)
            sdk.entered.set()
            assert sdk.resume.wait(5)
            raise RuntimeError("lost response")

        with monkeypatch.context() as mp:
            mp.setattr(sdk, "_read", error_after_deadline)
            task = asyncio.create_task(asyncio.to_thread(rx.receive_multi_kv_cache_distributed, request))
            try:
                assert await asyncio.to_thread(sdk.entered.wait, 3)
                with pytest.raises(KVPrefetchConsumeError):
                    await asyncio.wait_for(task, 2)
                assert rx.connector.health()["outstanding_reads"] == 1
                assert rx.stats()["store_failed"] == 1 and rx.stats()["store_retry"] == 0
                with pytest.raises(KVPrefetchConsumeError):
                    rx.receive_multi_kv_cache_distributed(request)
            finally:
                sdk.resume.set()
            await _settled(rx, "outstanding_reads")
        assert rx.connector.health()["sdk_errors"] == 1
        with pytest.raises(KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(request)
        assert len(sdk.data) == len(sdk.reads) == 1
        assert not getattr(request, "past_key_values", None)
        _assert_end(tx, 1, len(sdk.writes[0][1]))
        _assert_end(rx, 1, 0)


@pytest.mark.asyncio
async def test_expiry_during_final_validation_rolls_back_entire_group(tmp_path, native, monkeypatch, provider):
    with ExitStack() as stack:
        d, sdk, tx, rx = await _live(tmp_path, native, monkeypatch, stack, provider, ttl_ms=500)
        owners = await cache._admit(d, cfg=True)
        for i, q in enumerate(owners):
            cache._send(d, q, i, monkeypatch)
        request = await cache._handoff(d, "bagel")
        params = request.sampling_params
        delayed = False

        def stall(obj, name):
            nonlocal delayed
            if obj is request and name == "prompt" and sdk.reads and not delayed:
                delayed = True
                time.sleep(0.6)
            return object.__getattribute__(obj, name)

        with monkeypatch.context() as mp:
            mp.setattr(type(request), "__getattribute__", stall)
            with pytest.raises(KVPrefetchConsumeError, match="Store cache expired before commit"):
                rx.receive_multi_kv_cache_distributed(request)
        assert delayed
        assert not getattr(request, "past_key_values", None)
        assert not getattr(params, "cfg_text_past_key_values", None)
        assert not getattr(params, "cfg_img_past_key_values", None)
        assert len(sdk.data) == len(sdk.reads) == rx.stats()["store_failed"] == 3
        assert rx.stats()["store_consumed"] == 0
        size = sum(len(value) for value in sdk.data.values())
        _assert_end(tx, 3, size)
        _assert_end(rx, 3, size)
