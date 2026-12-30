# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request generation and cache authority across the native AR and diffusion workers."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import yaml

from tests.distributed.omni_connectors import test_native_kv_transfer as kv
from tests.worker import test_rust_mixed_diffusion as mixed
from tests.worker import test_rust_request_handoff as bridge
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.worker.rust_full import verify_rust_full_stages

native = bridge.native
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _deploy(name, monkeypatch, stack, native, *, atomic=False, path=None, prefetch=False):
    mixed._require_provider(native, name, path)
    stages, transfer = bridge._pipeline(name, path=path)
    port = None
    sdk = None
    if any(provider.name == "NixlConnector" for provider in transfer.connectors.values()):
        sdk = mixed.device._sdk(monkeypatch)
        port = mixed.get_open_port()
        while port >= 65536 - 16 * len(stages):
            port = mixed.get_open_port()
    for provider in transfer.connectors.values():
        if port:
            provider.extra.update(host=mixed.device.HOST, zmq_port=port - 100, metadata_query_timeout_ms=500)
        elif provider.name == "SharedMemoryConnector":
            provider.extra.update(atomic_chunk_shm=atomic)
    specs = []
    for i, stage in enumerate(stages):
        specs.append(bridge.get_stage_connector_spec(transfer, i, False, stage_config=stage, local_stages=stages))
        cfg, source, target = mixed.resolve_omni_kv_config_for_stage(transfer, i)
        mixed.inject_omni_kv_config(stage, cfg, source, target)
        mixed.inject_kv_stage_info(stage, i, stages)
        stage.connector_config.omni_kv_config["recv_timeout"] = 1.0 if port else 0.3
        if i:
            stage.connector_config.omni_kv_config["enable_kv_async_prefetch"] = prefetch
    deployed = bridge._deploy(name, monkeypatch, stack, cache=(stages, specs))
    if port:
        deployed.clients[0].get_kv_sender_info = lambda: {"host": mixed.device.HOST, "zmq_port": port}
    deployed.sdk = sdk
    deployed.senders = [w.model_runner.kv_transfer_manager for w in deployed.source]
    deployed.receivers = [w.model_runner.kv_transfer_manager for w in deployed.target.workers]
    return deployed


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bagel", "bagel_think", "alpamayo2_edge", "alpamayo2_super"])
async def test_resolved_request_cache_owners(native, monkeypatch, name):
    with ExitStack() as stack:
        d = _deploy(name, monkeypatch, stack, native)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        src, dest = d.orch.stage_pools
        assert src._native_request_cache
        binding = dest._native_diffusion_binding
        assert binding.cache_identity
        assert d.executor.scheduler._native_request_cache
        assert all(m.request_report()["identity"] == binding.cache_identity for m in d.senders + d.receivers)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_id", [0, 1])
async def test_cache_binding_rejects_an_extra_live_replica(native, monkeypatch, stage_id):
    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native)
        pools = d.orch.stage_pools
        monkeypatch.setattr(pools[stage_id], "live_replica_ids", lambda: [0, 1])
        with pytest.raises(ValueError, match=f"Expected one local replica for diffusion graph stage {stage_id}"):
            await verify_rust_full_stages(pools, local_stages=d.stages)
        assert not d.senders[0].stats()["sent"] and not d.receivers[0].stats()["claimed"]


async def _admit(d, *, samples=1, cfg=False):
    from uuid import uuid4

    from tests.engine import test_rust_worker_stream as admissions

    roles = {role: f"r__{role}" for role in ("cfg_text", "cfg_img")} if cfg else {}
    tag = uuid4().hex if roles else None
    msg = admissions._add(1, n=samples, companion=roles, admission=tag)
    msg.prompt.additional_information = None
    msg.sampling_params_list[1] = OmniDiffusionSamplingParams()
    start = len(d.clients[0].add_request_calls)
    await d.orch._handle_add_request(msg)
    for role, branch in roles.items():
        await d.orch._handle_add_companion(
            admissions.AddCompanionRequestMessage(
                companion_id=branch,
                parent_id="r",
                role=role,
                cfg_admission=tag,
                prompt=admissions.FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
                companion_prompt_text=None,
                sampling_params_list=[admissions.SamplingParams(max_tokens=8)],
            )
        )
        d.orch._cfg_tracker.set_companion_output(branch, SimpleNamespace(request_id=branch))
        d.orch._cfg_tracker.on_companion_completed(branch)
    admitted = [item[0] for item in d.clients[0].add_request_calls[start:]]
    assert len(admitted) == samples + len(roles), d.orch.output_async_queue.get_nowait()
    return admitted


def _send(d, request, offset, monkeypatch, *, include_unused_layer=True):
    scheduler = d.executor.scheduler
    scheduler.requests = {request.request_id: request}
    scheduler.requests_needing_kv_transfer = {}
    scheduler.active_kv_transfers = set()
    scheduler.cache_config = SimpleNamespace(block_size=4)
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.get_block_ids.return_value = ([2, 0],)
    scheduler._should_transfer_kv_for_request = lambda _id: True
    scheduler._mark_request_for_kv_transfer(request.request_id, 5)
    data = scheduler.get_finished_requests_needing_kv_transfer()
    assert data[request.request_id]["_native_kv_stream"] == request.external_req_id
    schedule = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=request.request_id, external_req_id=request.external_req_id)],
        finished_req_ids=set(),
        finished_requests_needing_kv_transfer=data,
    )
    monkeypatch.setattr(bridge.runner.OmniGPUModelRunner, "add_requests", lambda self, scheduled: None)

    def send(rank, worker):
        ar = worker.model_runner
        ar.model = SimpleNamespace()
        ar.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[{"global_request_id": "wrong"}]))
        ar.req_states = SimpleNamespace(req_id_to_index={request.request_id: 0})
        ar.cache_config = SimpleNamespace(block_size=4, cache_dtype="auto")
        blocks = kv._tensor(offset + rank)
        ar.kv_caches = [(blocks, blocks + 50)]
        if include_unused_layer:
            ar.kv_caches.append(None)
        ar.add_requests(schedule)
        ar._handle_kv_transfer_pre(schedule)
        assert ar._kv_extracted_req_ids == [request.request_id], ar._kv_failed_req_ids

    kv._parallel(d.source, send)


async def _handoff(d, name):
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder

    data: list[bytes] = []
    client = object.__new__(StageDiffusionClient)
    client._set_stage_metadata(d.orch.stage_metadata[1])
    client._engine_dead = False
    client._send_request = data.append
    client._encoder = OmniMsgpackEncoder()
    d.clients[1].add_request_async = client.add_request_async
    state = d.orch.request_states["r"]
    await d.orch._forward_to_next_stage_unguarded("r", 0, bridge._output(name), state, src_replica_id=0)
    (wire,) = data
    payload = OmniMsgpackDecoder().decode(wire)
    assert payload.pop("type") == "add_request"
    payload["sampling_params"] = OmniDiffusionSamplingParams.from_dict(payload["sampling_params"])
    return OmniDiffusionRequest._from_stage_message(**payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bagel", "bagel_think", "alpamayo2_edge", "alpamayo2_super"])
async def test_internal_cache_handoff(native, monkeypatch, name):
    with ExitStack() as stack:
        d = _deploy(name, monkeypatch, stack, native)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        bagel = name.startswith("bagel")
        admissions = await _admit(d, samples=1 if bagel else 3, cfg=bagel)
        for i, req in enumerate(admissions):
            _send(d, req, i, monkeypatch)
        req = await _handoff(d, name)
        rx = d.receivers[0]
        model = d.target.workers[0].model_runner
        model._prepare_request_for_forward(req, od_config=model.od_config)
        assert rx.stats()["claimed"] == 3
        if bagel:
            torch.testing.assert_close(req.past_key_values.key_cache[0], kv._expected(0))
            torch.testing.assert_close(req.sampling_params.cfg_text_past_key_values.key_cache[0], kv._expected(1))
            torch.testing.assert_close(req.sampling_params.cfg_img_past_key_values.key_cache[0], kv._expected(2))
        else:
            for i, row in enumerate(req.past_key_values):
                torch.testing.assert_close(row.key_cache[0], kv._expected(i))


HY = "hunyuan_image_3_moe"


def _overlay(tmp_path, width, provider):
    # The stock pair uses unqualified RDMA. Specify each test's
    # transport explicitly and preserve the stage metadata.
    doc = yaml.safe_load((Path(bridge.__file__).resolve().parents[2] / "vllm_omni/deploy" / (HY + ".yaml")).read_text())
    doc.pop("platforms", None)
    doc["connectors"] = {"kv": {"name": provider}}
    if provider == "NixlConnector":
        doc["connectors"]["kv"]["extra"] = {"host": "auto", "zmq_port": 50071, "backends": ["UCX"]}
    src, tgt = doc["stages"]
    src["output_connectors"] = {"to_stage_1": "kv"}
    tgt["input_connectors"] = {"from_stage_0": "kv"}
    src["tensor_parallel_size"] = tgt["parallel_config"]["tensor_parallel_size"] = width
    src["devices"] = ",".join(map(str, range(width)))
    tgt["devices"] = ",".join(map(str, range(width, 2 * width)))
    path = tmp_path / (HY + ".yaml")
    path.write_text(yaml.safe_dump(doc))
    return str(path)


def test_stock_hunyuan_does_not_downgrade_to_an_unrelated_provider(native):
    with pytest.raises(ValueError, match="provider"):
        bridge._pipeline(HY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "width,provider", [(2, "SharedMemoryConnector"), (4, "SharedMemoryConnector"), (2, "NixlConnector")]
)
async def test_hunyuan_explicit_cache_overlay(native, monkeypatch, tmp_path, width, provider):
    with ExitStack() as stack:
        d = _deploy(HY, monkeypatch, stack, native, path=_overlay(tmp_path, width, provider))
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert len(d.senders) == len(d.receivers) == width
        assert all(m.request_report()["provider"] == provider for m in d.senders + d.receivers)
        (admitted,) = await _admit(d)
        _send(d, admitted, 8, monkeypatch)
        sample = await _handoff(d, HY)
        requests = [deepcopy(sample) for _ in d.receivers]
        kv._distributed(d.receivers, requests)
        for rank, req in enumerate(requests):
            torch.testing.assert_close(req.past_key_values.key_cache[0], kv._expected(8 + rank))
            assert d.receivers[rank].stats()["claimed"] == 1


def _wire(native, manager, row):
    from hashlib import sha256

    info = manager.request_report()
    stream = row.external_req_id
    material = (
        b"omni-kv-admission-1"
        + info["edge"].encode()
        + info["identity"].encode()
        + bytes([len(stream)])
        + stream.encode()
        + row.request_id.encode()
    )
    return native.KVPlan(1, 1, 0).send_keys(sha256(material).hexdigest(), "0", "1")[0]


async def _abort(d):
    import asyncio

    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc

    released = []

    def run(method, args):
        released.extend(args[0])
        return [method(w, *args) for w in d.source]

    proc = object.__new__(StageEngineCoreProc)
    proc.scheduler = d.executor.scheduler
    proc.model_executor = SimpleNamespace(collective_rpc=run)

    async def call(op, names):
        assert op == "omni_release_request_resources"
        proc.omni_release_request_resources(names)

    d.clients[0].call_utility_async = call
    await d.orch._handle_abort(AbortRequestMessage(request_ids=["r"]))
    await asyncio.gather(*d.orch.stage_pools[0]._release_flushers.values())
    return released


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_bound_cache_abort_reclaims_only_the_finished_generation(native, monkeypatch, atomic):
    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native, atomic=atomic)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        tx, rx = d.senders[0], d.receivers[0]
        first = await _admit(d, cfg=True)
        for i, row in enumerate(first):
            _send(d, row, i, monkeypatch)
        old = await _handoff(d, "bagel")
        assert tx.stats()["cache_leases"] == 3
        # A CFG branch may leave the scheduler before the parent needs it.
        assert not tx.release_cache_streams([first[1].external_req_id])
        assert tx.stats()["cache_leases"] == 3
        released = await _abort(d)
        assert first[0].external_req_id in released
        assert tx.stats()["cache_leases"] == 0
        assert all(rx.connector.get(0, 1, _wire(native, tx, row)) is None for row in first)
        second = await _admit(d, cfg=True)
        for i, row in enumerate(second):
            assert _wire(native, tx, row) != _wire(native, tx, first[i])
            _send(d, row, 10 + i, monkeypatch)
        fresh = await _handoff(d, "bagel")
        tx.release_cache_streams(released)
        with pytest.raises(kv.KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(old)
        assert rx.stats()["claimed"] == 0
        assert rx.receive_multi_kv_cache_distributed(fresh)
        torch.testing.assert_close(fresh.past_key_values.key_cache[0], kv._expected(10))
        torch.testing.assert_close(fresh.sampling_params.cfg_img_past_key_values.key_cache[0], kv._expected(12))
        assert rx.stats()["claimed"] == 3
        rx.abort_requests(["r"])
        assert rx.stats()["receive_owners"] == 0
        await _abort(d)
        assert tx.stats()["cache_leases"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["raw", "drop", "replace", "owner", "role", "branch", "samples", "sender"])
async def test_bad_cache_admission_does_not_claim_any_payload(native, monkeypatch, problem):
    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        for i, row in enumerate(await _admit(d, cfg=True)):
            _send(d, row, i, monkeypatch)
        rx = d.receivers[0]
        good = await _handoff(d, "bagel")
        bad = deepcopy(good)
        if problem == "raw":
            bad._stage_payload_tag = None
        elif problem == "drop":
            bad.stage_payload_receipt = None
        elif problem == "replace":
            bad.stage_payload_receipt = b"other"
        elif problem == "owner":
            bad.request_id = "not-r"
        elif problem == "role":
            del bad.sampling_params.cfg_kv_request_ids["cfg_img"]
        elif problem == "branch":
            bad.sampling_params.cfg_kv_request_ids["cfg_text"] = "other"
        elif problem == "samples":
            bad.sampling_params.extra_args["omni_per_sample_kv_count"] = 3
        else:
            bad.kv_sender_info = {"0": {"host": "127.0.0.1", "zmq_port": 8080}}
        with pytest.raises(kv.KVPrefetchConsumeError):
            rx.receive_multi_kv_cache_distributed(bad)
        assert rx.stats()["claimed"] == 0
        assert rx.receive_multi_kv_cache_distributed(good)
        assert rx.stats()["claimed"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["authority", "sender", "rank", "scope", "identity", "missing"])
async def test_deployment_checks_sender_and_receiver_contact(native, monkeypatch, problem):
    with ExitStack() as stack:
        d = _deploy("alpamayo2_edge", monkeypatch, stack, native)
        client = d.clients[0 if problem in {"authority", "sender"} else 1]
        rpc = client.collective_rpc_async

        async def report(**kwargs):
            result = await rpc(**kwargs)
            row = result[0] if client is d.clients[0] else result[0]["worker_reports"][0]
            if problem == "missing":
                row.pop("cache")
            elif problem == "authority":
                row["cache"].pop("contact")
            elif problem == "sender":
                row["cache"]["contact"]["zmq_port"] += 1
            else:
                row["cache"][problem] = {"rank": 1, "scope": "wrong", "identity": "0" * 64}[problem]
            return result

        client.collective_rpc_async = report
        with pytest.raises(RuntimeError, match="KV|cache"):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)


@pytest.mark.asyncio
async def test_bound_send_requires_live_matching_owner_through_publication(native, monkeypatch):
    import asyncio
    import threading
    from uuid import uuid4

    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        (request,) = await _admit(d)
        tx, rx = d.senders[0], d.receivers[0]
        stream = request.external_req_id
        caches = kv._tensor()

        def send(req_id, **fields):
            return tx.send_outcomes(
                {req_id: dict(seq_len=5, block_ids=[2, 0], **fields)}, [(caches, caches), None], 4, "auto"
            )

        tx.register_cache_stream("r", stream)
        for name, fields in [
            ("r", {}),
            ("other", {"_native_kv_stream": stream}),
            ("r", {"_native_kv_stream": uuid4().hex}),
        ]:
            done, failures = send(name, **fields)
            assert not done and set(failures) == {name}
        assert tx.stats()["sent"] == 0
        entered, release = threading.Event(), threading.Event()
        old = torch.Tensor.__getitem__

        def pause(self, key):
            if self is caches:
                entered.set()
                assert release.wait(6)
            return old(self, key)

        monkeypatch.setattr(torch.Tensor, "__getitem__", pause)
        work = asyncio.create_task(asyncio.to_thread(send, "r", _native_kv_stream=stream))
        try:
            assert await asyncio.to_thread(entered.wait, 4)
            await _abort(d)
        finally:
            release.set()
        done, failures = await work
        assert not done and set(failures) == {"r"}
        assert tx.stats()["sent"] == tx.stats()["cache_leases"] == 0
        assert rx.connector.get(0, 1, _wire(native, tx, request)) is None


def _next_job(next_req):
    from tests.diffusion import test_diffusion_scheduler as scheduling

    scheduler = scheduling.RequestScheduler()
    scheduler.initialize(
        scheduling._scheduler_config(request_batch_max_wait_ms=0.0, omni_kv_config={"enable_kv_async_prefetch": True})
    )
    scheduler.add_request(scheduling._make_request("other"))
    scheduler.add_request(next_req)
    return scheduler.schedule().kv_prefetch_job


@pytest.mark.asyncio
async def test_bound_tp_prefetch_uses_the_scheduler_job_and_rejects_divergent_rank(native, monkeypatch, tmp_path):
    with ExitStack() as stack:
        d = _deploy(HY, monkeypatch, stack, native, path=_overlay(tmp_path, 2, "NixlConnector"), prefetch=True)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        (row,) = await _admit(d)
        _send(d, row, 3, monkeypatch)
        next_req = await _handoff(d, HY)
        job = _next_job(next_req)
        assert job and job["stage_payload_receipt"] == next_req.stage_payload_receipt
        wrong = {**job, "_stage_payload_tag": "wrong"}

        def mismatch(rank, manager):
            with pytest.raises((RuntimeError, ValueError), match="admission"):
                manager.start_prefetch(wrong if rank else job)

        kv._parallel(d.receivers, mismatch)
        assert all(not m.stats()["prefetched"] and not m.stats()["claimed"] for m in d.receivers)
        kv._parallel(d.receivers, lambda _, m: m.start_prefetch(job))
        for rx in d.receivers:
            assert rx.wait_prefetch(timeout=3)
            assert rx.stats()["claimed"] == rx.stats()["prefetched"] == 1
        requests = [deepcopy(next_req) for _ in d.receivers]
        kv._parallel(
            d.receivers, lambda rank, m: m.consume_and_distribute_kv_cache(requests[rank], torch.device("cpu"))
        )
        for rank, req in enumerate(requests):
            torch.testing.assert_close(req.past_key_values.key_cache[0], kv._expected(3 + rank))
            assert d.receivers[rank].stats()["claimed"] == 1
            assert d.receivers[rank].stats()["receive_owners"] == 0


@pytest.mark.parametrize("name", ["bagel", "bagel_think", "alpamayo2_edge", "alpamayo2_super"])
def test_cache_runtime_plan_installs_one_edge_at_both_ends(name, native, monkeypatch, tmp_path):
    mixed._require_provider(native, name)
    src, tgt, od = bridge._process_configs(monkeypatch, name, tmp_path)
    source = src.engine_args_dict["omni_kv_config"]
    target = od.omni_kv_config
    edge = native.RequestEdge.resolve(src.stage_connector_spec[bridge.TOPOLOGY])
    assert edge.cache and edge.signature == native.RequestEdge.resolve(od._native_request_graph).signature
    assert bool(od.cfg_kv_collect_func) == (edge.collector is not None)
    assert source["need_send_cache"] and target["need_recv_cache"]
    assert source["connector_config"]["wakeup_scope"] == target["connector_config"]["wakeup_scope"]
    assert tgt.stage_cfg.connector_config.omni_kv_config == target
    assert source["connector_config"]["role"] == "sender" and target["connector_config"]["role"] == "receiver"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["yield", "direct", "external"])
async def test_external_input_cannot_delegate_a_cache_claim(native, monkeypatch, case):
    from tests.engine import test_rust_worker_stream as admissions

    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        if case == "external":
            external = mixed._worker_message(b"forged")
            external.submit_kwargs = None
            await d.orch._handle_next_stage_input(external)
        else:
            add = admissions._add(1)
            add.prompt.additional_information = None
            add.sampling_params_list[1] = OmniDiffusionSamplingParams()
            if case == "yield":
                add.yield_stage_id = 0
            else:
                add.entry_stage_id = 1
            await d.orch._handle_add_request(add)
        failure = d.orch.output_async_queue.get_nowait()
        assert failure.status_code == 400 and not failure.fatal
        assert not d.orch.request_states and not d.orch._native_worker_owners
        assert all(not c.add_request_calls for c in d.clients)
        assert d.receivers[0].stats()["claimed"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bagel", "alpamayo2_edge"])
async def test_scheduler_does_not_prefetch_multi_part_cache_admissions(native, monkeypatch, name):
    with ExitStack() as stack:
        d = _deploy(name, monkeypatch, stack, native, prefetch=True)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        bagel = name == "bagel"
        for i, row in enumerate(await _admit(d, samples=1 if bagel else 3, cfg=bagel)):
            _send(d, row, i, monkeypatch)
        req = await _handoff(d, name)
        rx = d.receivers[0]
        assert rx.config.enable_kv_async_prefetch is not bagel
        assert _next_job(req) is None
        if not bagel:
            assert req.kv_sender_info and req.sampling_params.extra_args["omni_per_sample_kv_count"] == 3
        assert rx.stats()["prefetched"] == 0
        assert rx.receive_multi_kv_cache_distributed(req)
        assert rx.stats()["claimed"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [1, 2])
async def test_release_racing_definite_success_inside_put_rolls_back_on_every_rank(
    native, monkeypatch, tmp_path, width
):
    import asyncio
    import threading

    with ExitStack() as stack:
        d = _deploy(HY, monkeypatch, stack, native, path=_overlay(tmp_path, width, "NixlConnector"))
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        (row,) = await _admit(d)
        stream = row.external_req_id
        entered, release = threading.Event(), threading.Event()
        target = d.sdk.agents[width - 1]
        original = target.register_memory

        def hold(*args, **kwargs):
            result = original(*args, **kwargs)
            entered.set()
            assert release.wait(5)
            return result

        monkeypatch.setattr(target, "register_memory", hold)
        retiring, resume = threading.Event(), threading.Event()
        deregister = target.deregister_memory

        def hold_deregister(descs):
            retiring.set()
            assert resume.wait(5)
            return deregister(descs)

        monkeypatch.setattr(target, "deregister_memory", hold_deregister)

        def outstanding(tx):
            state = tx.connector.health()
            # This test has no reader. Cleanup removes publication and
            # claim state immediately, even if SDK deregistration stalls.
            assert state["pending_requests"] == state["claims"] == 0
            assert state["quarantined"] == 0 and not state["sender_fault"]
            return state["held_entries"], state["held_bytes"]

        def send(rank, tx):
            tx.register_cache_stream("r", stream)
            data = {"r": dict(seq_len=5, block_ids=[2, 0], _native_kv_stream=stream)}
            tensor = kv._tensor(rank)
            return tx.send_outcomes(data, [(tensor, tensor), None], 4, "auto")

        work = asyncio.create_task(asyncio.to_thread(kv._parallel, d.senders, send))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            (submitted,) = target.registered
            size = sum(length for _, length, _ in submitted)
            assert size > 0
            if width > 1:
                await asyncio.to_thread(mixed.device._wait, lambda: d.senders[0].stats()["sent"] == 1)
            assert d.senders[-1].stats()["sent"] == 0
            await _abort(d)
            release.set()
            outcomes = await work
            for tx, (sent, failures) in zip(d.senders, outcomes, strict=True):
                assert not sent and set(failures) == {"r"}
                assert tx.stats()["cache_leases"] == 0 and tx.stats()["sent"] == 1
                outstanding(tx)
            assert await asyncio.to_thread(retiring.wait, 3)
            assert target.registered == [submitted]
            assert outstanding(d.senders[-1]) == (1, size)
        finally:
            release.set()
            resume.set()

        def released():
            charges = [outstanding(tx) for tx in d.senders]
            return all(charge == (0, 0) for charge in charges) and all(not agent.registered for agent in d.sdk.agents)

        await asyncio.to_thread(mixed.device._wait, released)


def test_real_kernel_warmup_before_cache_registration(native, monkeypatch):
    """Use vLLM's actual compile driver and schedule generation through AR registration."""
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker import gpu_worker

    from vllm_omni.worker.mixins import OmniWorkerMixin

    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native)
        # Build a fresh, unbound runner under the same verified config.
        ar = bridge.OmniARModelRunner()
        assert ar._native_request_edge.cache and ar.kv_transfer_manager is None
        assert ar._native_request_edge.signature == d.senders[0].request_report()["edge"]
        ar.vllm_config.is_mm_encoder_only = False
        ar.vllm_config.num_scheduled_spec_tokens = ar.vllm_config.num_lookahead_tokens = 0
        ar.vllm_config.kernel_config = SimpleNamespace(enable_jit_warmup=True)
        ar.vllm_config.compilation_config = SimpleNamespace(
            mode=gpu_worker.CompilationMode.NONE, compilation_time=0, encoder_compilation_time=0
        )
        ar.vllm_config.parallel_config.decode_context_parallel_size = 1
        ar.scheduler_config = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8)
        ar.model_config.get_vocab_size = lambda: 32
        ar.model_config.enforce_eager = True
        ar.model_config.seed = 1
        ar.decode_query_len = 1
        ar.model = SimpleNamespace()
        ar.model_state = SimpleNamespace()
        ar.kv_cache_config = SimpleNamespace(block_pool_ids=[], num_blocks=8, kv_cache_groups=[])
        ar.eplb = ar.kv_connector = MagicMock()
        ar.maybe_remove_all_loras = MagicMock()
        ar.lora_config = ar.kv_block_zeroer = ar.speculator = ar.speculative_config = ar.adaptive_verification = None
        ar.rejection_sampler = ar.sampler = None
        ar.block_tables = ar.req_states = MagicMock()
        ar.num_speculative_steps = 0
        monkeypatch.setattr(torch.accelerator, "synchronize", MagicMock())
        ar.is_encoder_decoder = ar.is_pooling_model = False
        ar.is_last_pp_rank = True
        ar.max_model_len = ar.max_num_tokens = 32
        ar._dummy_run = MagicMock(return_value=(None, torch.zeros(1)))
        ar._dummy_sampler_run = MagicMock()
        ar._ensure_kv_transfer_manager = mixed.stages._blocked
        monkeypatch.setattr(bridge.runner.GPUModelRunner, "add_requests", lambda *args: None)
        for name in (
            "kernel_warmup",
            "set_random_seed",
            "freeze_gc_heap",
            "maybe_attach_gc_debug_callback",
            "enable_gpu_sync_check",
            "gc",
        ):
            monkeypatch.setattr(gpu_worker, name, MagicMock())
        monkeypatch.setattr(gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
        schedules = []

        class CPU:
            compile_or_warm_up_model = gpu_worker.Worker.compile_or_warm_up_model
            _compile_or_warm_up_model = gpu_worker.Worker._compile_or_warm_up_model
            _maybe_activate_jit_monitor = MagicMock()
            sample_tokens = MagicMock()

            def execute_model(self, schedule):
                assert ar._native_cache_warmup
                ar._handle_kv_transfer_pre(schedule)
                ar.add_requests(schedule)
                schedules.append(schedule)

        class Driver(OmniWorkerMixin, CPU):
            pass

        driver = object.__new__(Driver)
        driver.model_runner = ar
        driver.cache_config = SimpleNamespace(enable_extensible_kv_cache=False, kv_cache_memory_bytes=0)
        driver.vllm_config = ar.vllm_config
        driver.compilation_config = ar.vllm_config.compilation_config
        driver.scheduler_config = ar.scheduler_config
        driver.model_config = ar.model_config
        driver.parallel_config = SimpleNamespace(data_parallel_index=0)
        driver.compile_or_warm_up_model()
        assert len(schedules) == 3 and schedules[0].scheduled_new_reqs[0].req_id == "_warmup_0_"
        assert not ar._native_cache_warmup and ar.kv_transfer_manager is None
        with pytest.raises(RuntimeError, match="missing native KV sender"):
            ar.add_requests(schedules[0])
        # Even if startup fails, the warmup exception must not survive it.
        invalid = SchedulerOutput.make_empty()
        invalid.finished_req_ids = {"real"}
        monkeypatch.setattr(driver, "execute_model", lambda _: ar._handle_kv_transfer_pre(invalid))
        with pytest.raises(RuntimeError, match="before scheduler binding"):
            driver.compile_or_warm_up_model()
        assert not ar._native_cache_warmup


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_cache_session_close_reclaims_outstanding_keys(native, monkeypatch, atomic):
    with ExitStack() as stack:
        d = _deploy("bagel", monkeypatch, stack, native, atomic=atomic)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        (row,) = await _admit(d)
        _send(d, row, 14, monkeypatch)
        tx, rx = d.senders[0], d.receivers[0]
        key = _wire(native, tx, row)
        assert tx.stats()["sent"] == tx.stats()["cache_leases"] == 1
        tx.close()
        assert rx.connector.get(0, 1, key) is None
        assert tx.stats()["cache_leases"] == 0
