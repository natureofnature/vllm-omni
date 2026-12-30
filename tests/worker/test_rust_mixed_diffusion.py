# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolved H3/Wan deployments with real native sessions and in-process process groups."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import msgspec
import pytest
import torch

from tests.diffusion import test_native_stage_payload as stages
from tests.distributed.omni_connectors import test_native_nixl as device
from tests.engine.test_rust_worker_stream import _stages
from tests.helpers.runtime import get_open_port
from tests.worker import test_rust_sender as sender
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.worker import diffusion_worker
from vllm_omni.distributed.omni_connectors.utils.initialization import resolve_omni_kv_config_for_stage
from vllm_omni.engine.stage_init_utils import (
    extract_stage_metadata_from_omni_stage_config,
    get_stage_connector_spec,
    inject_kv_stage_info,
    load_omni_transfer_config_for_model,
)
from vllm_omni.entrypoints.utils import inject_omni_kv_config
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = stages.native
stage = stages.stage
H3 = "minimax_h3_disaggregated"
WAN = "wan2_2_egd"


def _ipc(value):
    # Remote RPC converts tuples to lists.
    return msgspec.msgpack.decode(msgspec.msgpack.encode(value))


class _DiffusionRanks:
    def __init__(self, stage, monkeypatch, stack, *, request_graph=None):
        self.monkeypatch = monkeypatch
        self.workers = []
        self.groups = stages._groups(stage.parallel_config.world_size)
        self.last = None
        pipeline = stage.stage_pipeline_config
        for rank, group in enumerate(self.groups):
            group.rank = rank
            group.ranks = list(range(group.world_size))
            cfg = SimpleNamespace(
                stage_id=stage.stage_id,
                model_stage=stage.model_stage,
                num_gpus=group.world_size,
                parallel_config=stage.parallel_config,
                stage_input_payload_keys=pipeline.stage_input_payload_keys,
                stage_input_optional_payload_keys=pipeline.stage_input_optional_payload_keys,
                stage_output_payload_keys=pipeline.stage_output_payload_keys,
                omni_kv_config=stage.connector_config.omni_kv_config,
                cfg_kv_collect_func=stage.cfg_kv_collect_func if request_graph else None,
                kv_transfer_config=None,
            )
            if request_graph is not None:
                cfg._native_request_graph = request_graph
            model = object.__new__(stages.DiffusionModelRunner)
            model.pipeline = None
            model.od_config = cfg
            model.device = torch.device("cpu")
            model._local_rank = rank
            with monkeypatch.context() as mp:
                groups = dict(world=group, tp=group) if request_graph else dict(world=group, sp=group)
                mp.setattr(stages.native_kv, "_groups", lambda groups=groups: groups)
                manager = stages.OmniKVTransferManager.from_od_config(cfg)
                stack.callback(manager.close)
                model.kv_transfer_manager = manager
                model.init_omni_connectors(cfg, manager, synchronous=True)
            worker = object.__new__(diffusion_worker.DiffusionWorker)
            worker.rank, worker.od_config, worker.model_runner = rank, cfg, model
            self.workers.append(worker)

    async def rpc(self, *, method, timeout, args, kwargs):
        assert not kwargs and timeout > 0
        local = threading.local()
        fence = threading.Barrier(len(self.workers), timeout=4)
        values = [None] * len(self.workers)

        def gather(value):
            values[local.rank] = value
            fence.wait()
            result = list(values)
            fence.wait()
            return result

        def run(worker):
            local.rank = worker.rank
            return getattr(worker, method)(*_ipc(args))

        with self.monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
            mp.setattr(parallel_state, "get_world_group", lambda: self.groups[local.rank])
            mp.setattr(diffusion_worker, "_all_gather_rank_values", gather)
            replies = list(pool.map(run, self.workers))
        assert all(reply == replies[0] for reply in replies)
        self.last = _ipc(replies[0])
        return [self.last]


def _require_provider(native, name, path=None):
    # Projection already checks compiled providers. Gate only fixtures that
    # select NIXL, including explicit overlays of a different stock provider.
    if getattr(native, "NATIVE_NIXL_ORDERED_API_VERSION", None) != 1:
        deploy = load_deploy_config(path or Path(__file__).resolve().parents[2] / "vllm_omni/deploy" / f"{name}.yaml")
        connectors = deploy.connectors or {}
        if any(
            connectors[key]["name"] == "NixlConnector"
            for stage in deploy.stages
            for side in (stage.input_connectors, stage.output_connectors)
            for key in (side or {}).values()
        ):
            pytest.skip("requires --features control-zmq")


def _deploy(name, monkeypatch, stack, native):
    _require_provider(native, name)
    key = name.removesuffix("_nixl").removesuffix("_turbo").replace("_16card_agkv2", "_decode")
    path = str(Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy" / f"{name}.yaml")
    pipeline = resolve_pipeline_config(key)
    cfg = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=path, cli_overrides={"async_chunk": False})
    local = [cfg.stage_by_id(i) for i in range(len(pipeline.stages))]
    transfer = load_omni_transfer_config_for_model(key, path, uuid4().hex, local_stages=local)
    if name.endswith("_nixl"):
        device._sdk(monkeypatch)
        for spec in transfer.connectors.values():
            # Ordered H3 needs a nonzero forwarding port. Direct Wan
            # receipts advertise the bound port, even with two senders.
            spec.extra["zmq_port"] = get_open_port() if name.startswith(H3) else 0
            spec.extra["metadata_query_timeout_ms"] = 500
    orch, clients = _stages(*(s.stage_type for s in local))
    groups = {}
    source = []
    for idx, stage in enumerate(local):
        spec = get_stage_connector_spec(transfer, idx, False, stage_config=stage, local_stages=local)
        kv, frm, to = resolve_omni_kv_config_for_stage(transfer, idx)
        if kv:
            inject_omni_kv_config(stage, kv, frm, to)
        inject_kv_stage_info(stage, idx, local)
        meta = extract_stage_metadata_from_omni_stage_config(stage)
        orch.stage_metadata[idx] = meta
        client = clients[idx]
        for field in ("model_stage", "custom_process_input_func", "engine_input_source", "requires_multimodal_data"):
            setattr(client, field, getattr(meta, field))
        pool = orch.stage_pools[idx]
        if stage.stage_type == "diffusion":
            groups[idx] = _DiffusionRanks(stage, monkeypatch, stack)
            client.collective_rpc_async = groups[idx].rpc
            continue
        runner_cfg = sender.sender_config(stage.parallel_config.tensor_parallel_size)
        runner_cfg.model_config.stage_connector_config = spec
        pool._stage_vllm_config = runner_cfg
        executor, source = sender.workers(stack, monkeypatch, runner_cfg)
        sender.start(executor)

        async def reports(*, method, timeout, args, kwargs):
            assert not args and not kwargs and method == "get_omni_connector_coverage"
            return _ipc([r._omni_data_plane.coverage() for r in source])

        client.collective_rpc_async = reports
    return SimpleNamespace(orch=orch, clients=clients, stages=local, ranks=groups, source=source)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        H3,
        H3 + "_decode",
        H3 + "_nixl",
        H3 + "_turbo",
        H3 + "_turbo_nixl",
        H3 + "_16card_agkv2",
        "wan2_2_eg",
        WAN,
        "wan2_2_eg_nixl",
        WAN + "_nixl",
    ],
)
async def test_resolved_deployment_seals_every_rank(name, monkeypatch, native):
    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack, native)
        pools = deployed.orch.stage_pools
        await verify_rust_full_stages(pools, local_stages=deployed.stages)
        for idx, group in deployed.ranks.items():
            binding = pools[idx]._native_diffusion_binding
            assert binding.stage == idx
            assert bool(binding.worker_origin) == (idx == 1 and bool(deployed.source))
            assert len(group.last["worker_reports"]) == len(group.workers)
            assert pools[idx].takes_full_payload_input is bool(binding.worker_origin)


def _state(deployed, yielded=False):
    from vllm import SamplingParams

    from vllm_omni.engine.orchestrator import OrchestratorRequestState
    from vllm_omni.engine.worker_stream import admit_samples
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    state = OrchestratorRequestState(
        request_id="r",
        prompt={"prompt": "daylight"},
        final_stage_id=len(deployed.stages) - 1,
        yield_stage_id=0 if yielded else None,
        sampling_params_list=[
            SamplingParams(max_tokens=8) if s.stage_type == "llm" else OmniDiffusionSamplingParams()
            for s in deployed.stages
        ],
        shm_stream_ids=admit_samples("r"),
    )
    deployed.orch.request_states["r"] = state
    return state


def _capture(client):
    from unittest.mock import AsyncMock

    client.add_request_async = AsyncMock()
    return client.add_request_async


async def _frame(deployed, state):
    from vllm.v1.engine import EngineCoreOutputs, FinishReason

    from tests.core.sched.test_omni_scheduler_mixin_shared import _Scheduler

    leader = deployed.source[0]._omni_data_plane
    req = sender._request()
    req.external_req_id = state.shm_stream_ids[0].wire
    req.additional_information = {"omni_return_stage_payload": state.yield_stage_id == 0}
    leader.register_request(req)
    expected = sender._full_encoder_output()
    output = sender._output([sender._runner_payload(expected)], tokens=[[77]], full_payload_token_ranges={"r": (0, 4)})
    leader.reserve_output(output)
    leader.publish_output(output)
    leader.request_terminal({"r"})
    signals = leader.get_omni_connector_output()
    assert not signals.permanent_send_failures
    if state.yield_stage_id == 0:
        pool = deployed.orch.stage_pools[0]
        pool.bind_request_to_replica(req.req_id, 0)
        scheduler = _Scheduler()
        scheduler._outputs_awaiting_stage_payload = {}
        scheduler.finished_req_ids_dict = {}
        held = SimpleNamespace(
            request_id=req.req_id,
            client_index=req.client_index,
            trace_headers=None,
            take_events=lambda: [],
            additional_information=req.additional_information,
        )
        scheduler._append_request_output({}, held, new_token_ids=[77], finish_reason=FinishReason.STOP)
        assert set(scheduler._outputs_awaiting_stage_payload) == {"r"}
        scheduler._latest_omni_connector_output = signals
        scheduler._consume_pending_connector_output("ar")
        grouped: dict[int, EngineCoreOutputs] = {}
        scheduler._attach_finished_request_sets(grouped, synthesize_abort_outputs=True)
        assert not scheduler._outputs_awaiting_stage_payload
        raw = grouped[req.client_index]
        await pool.process_llm_raw_outputs(0, raw)
        assert pool.returned_stage_payload(req.req_id) == signals.stage_payloads["r"]
        assert pool.returned_stage_payload(req.external_req_id) is None
        deployed.raw = raw
    return expected["hidden_states"]["output"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [H3, H3 + "_nixl"])
@pytest.mark.parametrize("inline,yielded", [(True, False), (False, False), (False, True)])
async def test_h3_controller_to_all_receivers(monkeypatch, native, name, inline, yielded):
    import asyncio

    from tests.model_executor.stage_input_processors.test_minimax_h3 import _source_output

    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack, native)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        state = _state(deployed, yielded)
        capture = _capture(deployed.clients[1])
        expected = await _frame(deployed, state)
        monkeypatch.setattr(orch, "_build_payload_sender_info", stages._blocked)
        monkeypatch.setattr(orch, "_build_kv_sender_info", stages._blocked)
        await orch._forward_to_next_stage_unguarded("r", 0, _source_output(None), state, src_replica_id=0)
        if yielded:
            msg = orch.output_async_queue.get_nowait()
            assert orch.stage_pools[0].returned_stage_payload("r") is None
            assert set(msg.submit_kwargs) == {"payload_sender_info"}
            assert isinstance(msg.submit_kwargs["payload_sender_info"], bytes)
            assert stages.MARKER not in msg.requests[0]
            msg.request_id = "new"
            await orch._handle_next_stage_input(msg)
            assert stages.MARKER not in msg.requests[0]
        capture.assert_awaited_once()
        args, kwargs = capture.call_args
        assert set(kwargs) == (
            {"stage_payload_receipt", "payload_sender_info"} if yielded else {"stage_payload_receipt"}
        )
        workers = deployed.ranks[1].workers
        requests = [
            await asyncio.to_thread(stages._stage_message, args[1], inline, False, name=args[0], **kwargs)
            for _ in workers
        ]
        stages._parallel(workers, lambda rank, worker: worker.model_runner._maybe_recv_stage_payload(requests[rank]))
        for req in requests:
            result = req.prompt["additional_information"]["encoder_output"]["hidden_states"]["output"]
            torch.testing.assert_close(result, expected)
            assert req.stage_payload_receipt is None and stages.MARKER not in req.prompt
        assert workers[0].model_runner._native_stage_transfer.stats()["claimed"] == int(not yielded)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [WAN, WAN + "_nixl"])
@pytest.mark.parametrize("yielded", [False, True])
async def test_wan_two_verified_edges_and_public_run(monkeypatch, native, name, yielded):
    import asyncio

    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack, native)
        orch = deployed.orch
        pools = orch.stage_pools
        await verify_rust_full_stages(pools, local_stages=deployed.stages)
        state = _state(deployed, yielded)
        calls = [_capture(c) for c in deployed.clients]
        await pools[0].submit_initial("r", state, state.prompt)
        monkeypatch.setattr(orch, "_build_payload_sender_info", stages._blocked)
        monkeypatch.setattr(orch, "_build_kv_sender_info", stages._blocked)
        for index, field in enumerate(("prompt_embeds", "latents")):
            source = deployed.ranks[index].workers[0].model_runner
            target = deployed.ranks[index + 1].workers[0].model_runner
            if index == 0:
                args, kwargs = calls[0].call_args
                request = await asyncio.to_thread(
                    stages._stage_message, args[1], False, False, name=args[0], target=0, **kwargs
                )
            assert request.return_stage_payload is yielded
            expected = torch.arange(8) + index
            value = stages.output(**{field: expected})
            source._maybe_send_stage_payload([request], [value])
            assert (stages.HANDLE in value.custom_output) is not yielded
            if index:
                state.native_kv_transfer_id = "prior-cache-handoff"
            await orch._forward_to_next_stage_unguarded(state.request_id, index, value, state, src_replica_id=0)
            if yielded:
                msg = orch.output_async_queue.get_nowait()
                assert msg.submit_kwargs == {}
                assert stages.MARKER not in msg.requests[0] and stages.HANDLE not in msg.requests[0]
                torch.testing.assert_close(msg.requests[0][field], expected)
                msg.request_id = f"next-{index}"
                await orch._handle_next_stage_input(msg)
                state = orch.request_states[msg.request_id]
            calls[index + 1].assert_awaited_once()
            args, kwargs = calls[index + 1].call_args
            assert kwargs.get("stage_payload_receipt")
            request = await asyncio.to_thread(
                stages._stage_message, args[1], bool(index), False, name=args[0], target=index + 1, **kwargs
            )
            target._maybe_recv_stage_payload(request)
            assert request.stage_payload_receipt is None and stages.MARKER not in request.prompt
            actual = request.prompt.get(field, request.prompt.get("additional_information", {}).get(field))
            torch.testing.assert_close(actual, expected)
            assert target._native_stage_transfer.stats()["claimed"] == int(not yielded)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "abi", "identity", "origin", "endpoint", "stage", "errors", "validator"]
)
async def test_seal_fails_closed_without_enabling_ingress(monkeypatch, native, problem):
    with ExitStack() as stack:
        deployed = _deploy(H3, monkeypatch, stack, native)
        pools = deployed.orch.stage_pools
        real = deployed.clients[1].collective_rpc_async

        async def corrupt(**kw):
            result = await real(**kw)
            rows = result[0]["worker_reports"]
            if problem == "origin":
                if kw["method"] == "authorize_ordered_stage_source":
                    rows[1]["origin"] = b"other"
            elif problem == "missing":
                rows.pop()
            elif problem == "duplicate":
                rows[1]["rank"] = 0
            elif problem == "abi":
                rows[1]["policy_abi"] = -1
            elif problem == "identity":
                rows[0]["deployment"]["inbound_identity"] = "0" * 64
            elif problem == "endpoint":
                rows[1]["deployment"]["endpoint"] = True
            elif problem == "errors":
                rows[1]["stats"]["errors"] = 1
            elif problem == "stage":
                rows[1]["stage"] = 0
            return result

        deployed.clients[1].collective_rpc_async = corrupt
        expected = {
            "missing": "Incomplete diffusion rank reports",
            "duplicate": "duplicate diffusion rank",
            "identity": "provider identity",
            "origin": "Conflicting native source binding",
            "validator": "Missing native diffusion worker frame validation",
        }.get(problem, "Invalid native diffusion stage")
        with monkeypatch.context() as context, pytest.raises((RuntimeError, ValueError), match=expected):
            if problem == "validator":
                context.setattr(native.StageTransfer, "_prepare_worker_frame", None)
            await verify_rust_full_stages(pools, local_stages=deployed.stages)
        initial = pools[1]._native_diffusion_binding
        assert initial is None
        deployed.clients[1].collective_rpc_async = real
        await verify_rust_full_stages(pools, local_stages=deployed.stages)
        assert pools[1]._native_diffusion_binding.worker_origin


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [H3, H3 + "_nixl"])
async def test_external_receipt_and_nested_descriptors_cannot_authorize_a_claim(monkeypatch, native, name):
    from tests.model_executor.stage_input_processors.test_minimax_h3 import _source_output
    from vllm_omni.engine.messages import NextStageInputMessage

    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack, native)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        state = _state(deployed)
        await _frame(deployed, state)
        worker = deployed.ranks[1].workers[0]
        capture = _capture(deployed.clients[1])
        binding = orch.stage_pools[1]._native_diffusion_binding
        prompt, submit = binding.forward(orch.stage_pools[0], 0, "r", state, None, {})
        valid = native.encode_payload({"encoder_output": sender._full_encoder_output(), "meta": {"finished": True}})
        bad_frame = native.encode_payload({"encoder_output": {}, "meta": {"finished": True}})
        partial = native.encode_payload({"encoder_output": sender._full_encoder_output(), "meta": {"finished": False}})
        nested = {"additional_information": {"x": [{"key": "opaque", "metadata": {}}]}}
        for i, (row, kwargs, original) in enumerate(
            [
                (prompt, submit, {}),
                ({}, {"payload_sender_info": {"host": "localhost", "zmq_port": 9}}, {}),
                ({}, {"payload_sender_info": bad_frame}, {}),
                ({}, {"payload_sender_info": partial}, {}),
                ({}, {"payload_sender_info": b"broken"}, {}),
                (nested, {"payload_sender_info": valid}, {}),
                ({}, {"payload_sender_info": valid}, nested),
                ({"input": {"nested": {stages.HANDLE: {"key": "opaque"}}}}, {"payload_sender_info": valid}, {}),
                ({}, {"return_stage_payload": True}, {}),
            ]
        ):
            msg = NextStageInputMessage(
                request_id=f"invalid-{i}",
                source_stage_id=0,
                receiver_stage_id=1,
                requests=[row],
                submit_kwargs=kwargs,
                stage_output=None,
                prompt=original,
                sampling_params_list=state.sampling_params_list,
            )
            await orch._handle_next_stage_input(msg)
            error = orch.output_async_queue.get_nowait()
            assert error.request_id == msg.request_id and error.status_code == 400
            assert set(orch.request_states) == {"r"}
            capture.assert_not_awaited()
            assert worker.model_runner._native_stage_transfer.stats()["claimed"] == 0
        await orch._forward_to_next_stage_unguarded("r", 0, _source_output(None), state, src_replica_id=0)
        capture.assert_awaited_once()
        assert capture.call_args.kwargs == submit


@pytest.mark.asyncio
async def test_wan_receipt_loss_cannot_probe_implicit_key(monkeypatch, native):
    from vllm_omni.engine.errors import NativeKVHandoffError

    with ExitStack() as stack:
        deployed = _deploy(WAN, monkeypatch, stack, native)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        state = _state(deployed)
        capture = _capture(deployed.clients[1])
        with pytest.raises(NativeKVHandoffError, match="lost"):
            await orch._forward_to_next_stage_unguarded("r", 0, stages.output(prompt_embeds=torch.ones(4)), state)
        with pytest.raises(NativeKVHandoffError, match="missing admission"):
            await orch.stage_pools[1].submit_initial("r", state, {"prompt_embeds": torch.ones(4)})
        capture.assert_not_awaited()
        rx = deployed.ranks[1].workers[0].model_runner._native_stage_transfer
        assert rx.stats()["claimed"] == 0


@pytest.mark.asyncio
async def test_wan_requires_matching_live_stores(monkeypatch, native):
    with ExitStack() as stack:
        deployed = _deploy(WAN, monkeypatch, stack, native)
        pools = deployed.orch.stage_pools
        real = deployed.clients[1].collective_rpc_async

        async def corrupt(**kw):
            result = await real(**kw)
            result[0]["worker_reports"][0]["deployment"]["outbound_identity"] = "0" * 64
            return result

        deployed.clients[1].collective_rpc_async = corrupt
        with pytest.raises(ValueError, match="Conflicting diffusion providers"):
            await verify_rust_full_stages(pools, local_stages=deployed.stages)
        assert all(p._native_diffusion_binding is None for p in pools)


def test_yield_disagreement_rejected_before_publication(stage):
    senders = stages._grid(stage, 0)
    requests = [stages.request() for _ in senders]
    requests[2].return_stage_payload = True
    outputs = [stages.output(embedding=torch.arange(5)) for _ in senders]
    stages._parallel(senders, lambda i, tx: tx._maybe_send_stage_payload([requests[i]], [outputs[i]]), failure=True)
    assert all(stages.HANDLE not in row.custom_output for row in outputs)
    assert not senders[0]._native_stage_transfer.stats()["committed"]


@pytest.mark.parametrize("mixed", [False, True])
def test_all_ranks_keep_only_yielded_rows_inline(stage, mixed):
    workers = stages._grid(stage, 0)
    receiver = stage(1)
    requests = []
    outputs = []
    for i, _ in enumerate(workers):
        req = stages.request(name="return", wire="returned")
        req.return_stage_payload = True
        requests.append([req])
        outputs.append([stages.output(embedding=torch.tensor([i]))])
        if mixed:
            requests[-1].append(stages.request(name="send", wire="sent"))
            outputs[-1].append(stages.output(embedding=torch.tensor([99])))
    stages._parallel(workers, lambda i, m: m._maybe_send_stage_payload(requests[i], outputs[i]))
    for i, (model, rows) in enumerate(zip(workers, outputs, strict=True)):
        assert set(rows[0].custom_output) == {"embedding"}
        assert rows[0].custom_output["embedding"].item() == i
        assert getattr(rows[0], "stage_payload_receipt", None) is None
        assert model._native_stage_transfer.stats()["committed"] == int(mixed)
        if mixed:
            assert stages.HANDLE in rows[1].custom_output and "embedding" not in rows[1].custom_output
            assert rows[1].stage_payload_receipt == outputs[0][1].stage_payload_receipt
    if mixed:
        value = outputs[0][1]
        request = stages.request("send", wire="sent", receipt=value.stage_payload_receipt, **value.custom_output)
        receiver._maybe_recv_stage_payload(request)
        assert request.prompt["additional_information"]["embedding"].item() == 99


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [True, False])
async def test_returned_worker_frame_cleanup_on_abort_and_failed_forward(monkeypatch, native, abort):
    from tests.model_executor.stage_input_processors.test_minimax_h3 import _source_output
    from vllm_omni.engine.messages import AbortRequestMessage

    with ExitStack() as stack:
        deployed = _deploy(H3, monkeypatch, stack, native)
        orch = deployed.orch
        source = orch.stage_pools[0]
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        state = _state(deployed, True)
        await _frame(deployed, state)
        if abort:
            await orch._handle_abort(AbortRequestMessage(request_ids=["r"]))
        else:
            await orch._forward_to_next_stage("r", 0, _source_output(None), state, src_replica_id=1)
            assert "unexpected native diffusion source" in orch.output_async_queue.get_nowait().error
        assert source.returned_stage_payload("r") is None
        assert "r" not in orch.request_states
        await source.process_llm_raw_outputs(0, deployed.raw)
        assert source.returned_stage_payload("r") is None


@pytest.mark.parametrize("name", [H3, WAN])
def test_python_deployment_does_not_import_native_extension(monkeypatch, name):
    import sys

    monkeypatch.delenv(stages.ENV, raising=False)
    monkeypatch.setitem(sys.modules, "_omni_shm", None)
    path = str(Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy" / f"{name}.yaml")
    pipeline = resolve_pipeline_config(name)
    cfg = VllmOmniConfig.from_pipeline_config(pipeline, deploy_config_path=path, cli_overrides={"async_chunk": False})
    local = [cfg.stage_by_id(i) for i in range(len(pipeline.stages))]
    transfer = load_omni_transfer_config_for_model(name, path, uuid4().hex, local_stages=local)
    assert transfer and transfer.connectors
    for i, stage in enumerate(local):
        spec = get_stage_connector_spec(transfer, i, False, stage_config=stage, local_stages=local)
        assert spec["name"] == "SharedMemoryConnector" and "runtime_links" not in spec["extra"]
        metadata = extract_stage_metadata_from_omni_stage_config(stage)
        if i:
            assert metadata.custom_process_input_func.__module__.startswith(
                "vllm_omni.model_executor.stage_input_processors."
            )


@pytest.mark.parametrize("name", ["wan2_2_eg", WAN])
@pytest.mark.parametrize("backend", ["rust_full", "python"])
def test_deployed_paired_mooncake_is_not_an_ordered_link(monkeypatch, name, tmp_path, backend):
    import yaml

    from tests.distributed.omni_connectors.test_mooncake_kv import _edge

    monkeypatch.setenv(stages.ENV, backend)
    original = Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy" / f"{name}.yaml"
    data = yaml.safe_load(original.read_text())
    for connector in data["connectors"].values():
        edge = _edge()
        connector.update(name=edge.pop("type"), extra=edge)
    path = tmp_path / original.name
    path.write_text(yaml.safe_dump(data))
    pipeline = resolve_pipeline_config(name)
    cfg = VllmOmniConfig.from_pipeline_config(
        pipeline, deploy_config_path=str(path), cli_overrides={"async_chunk": False}
    )
    local = [cfg.stage_by_id(i) for i in range(len(pipeline.stages))]
    if backend == "rust_full":
        module = pytest.importorskip("_omni_shm")
        if getattr(module, "NATIVE_MOONCAKE_ORDERED_API_VERSION", None) != 1:
            # The default build rejects this provider during overlay validation.
            with pytest.raises(ValueError, match="invalid or conflicting provider settings"):
                load_omni_transfer_config_for_model(name, str(path), uuid4().hex, local_stages=local)
            return
    transfer = load_omni_transfer_config_for_model(name, str(path), uuid4().hex, local_stages=local)
    if backend == "python":
        spec = get_stage_connector_spec(transfer, 0, False, stage_config=local[0], local_stages=local)
        assert spec["name"] == "MooncakeTransferEngineConnector"
        assert "runtime_links" not in spec["extra"]
        return
    with pytest.raises(ValueError, match="Unsupported rust_full provider"):
        get_stage_connector_spec(transfer, 0, False, stage_config=local[0], local_stages=local)


@pytest.mark.asyncio
async def test_controller_rejects_unverified_pair_even_with_matching_reports(native, monkeypatch):
    from tests.distributed.omni_connectors.test_mooncake_kv import _edge

    with ExitStack() as stack:
        deployed = _deploy("wan2_2_eg", monkeypatch, stack, native)
        pools = deployed.orch.stage_pools
        for i, item in enumerate(deployed.stages):
            spec = item.connector_config.omni_kv_config["connector_config"]
            spec.update(_edge(), zmq_port=51901 + i, receiver_zmq_port=52010 + i)
            client = deployed.clients[i]
            real = client.collective_rpc_async

            async def forged(real=real, **kw):
                rows = await real(**kw)
                data = rows[0]["worker_reports"][0]["deployment"]
                data.update(provider="MooncakeTransferEngineConnector", inbound_identity=None, outbound_identity=None)
                return rows

            client.collective_rpc_async = forged
        with pytest.raises(ValueError, match="Unverified native diffusion provider"):
            await verify_rust_full_stages(pools, local_stages=deployed.stages)
        assert all(p._native_diffusion_binding is None for p in pools)


@pytest.mark.asyncio
async def test_paired_worker_next_to_unresolved_diffusion_requires_complete_admission(native):
    from vllm_omni.distributed.omni_connectors.utils.config import ConnectorSpec, OmniTransferConfig
    from vllm_omni.distributed.omni_connectors.utils.topology import worker_transfer

    pair = ConnectorSpec(name="MooncakeTransferEngineConnector", extra={})
    graph = [SimpleNamespace(stage_id=i, stage_type=kind) for i, kind in enumerate(["llm", "llm", "diffusion"])]
    transfer = OmniTransferConfig(connectors={("0", "1"): pair})
    # This declaration concerns only LLM workers. The unresolved graph
    # still has to pass the controller's independent startup check.
    assert worker_transfer(transfer, graph) is None
    with pytest.raises(ValueError, match="verified diffusion stage bindings"):
        await verify_rust_full_stages(graph, local_stages=graph)
    transfer.connectors[("1", "2")] = pair
    with pytest.raises(ValueError, match="Unsupported rust_full provider"):
        worker_transfer(transfer, graph)


def _worker_message(raw, request_id="r"):
    from vllm import SamplingParams

    from vllm_omni.engine.messages import NextStageInputMessage
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    return NextStageInputMessage(
        request_id=request_id,
        source_stage_id=0,
        receiver_stage_id=1,
        requests=[{}],
        submit_kwargs={"payload_sender_info": raw},
        prompt={},
        stage_output=None,
        sampling_params_list=[SamplingParams(max_tokens=8), OmniDiffusionSamplingParams()],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event", ["abort", "shutdown", "cancel", "shared", "binding", "frame", "prompt", "id", "successor"]
)
async def test_external_frame_admission_fences_inflight_validation(monkeypatch, native, event):
    import asyncio

    from tests.engine.test_rust_worker_stream import _add
    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue
    from vllm_omni.worker import rust_diffusion

    with ExitStack() as stack:
        deployed = _deploy(H3, monkeypatch, stack, native)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        capture = _capture(deployed.clients[1])
        raw = native.encode_payload({"encoder_output": sender._full_encoder_output(), "meta": {"finished": True}})
        msg = _worker_message(raw)
        entered, release = threading.Event(), threading.Event()
        loop_thread = threading.get_ident()
        prepare = rust_diffusion._prepare_frame
        count = 0

        def blocked(frame):
            nonlocal count
            assert type(frame) is bytes and frame is raw and threading.get_ident() != loop_thread
            count += 1
            entered.set()
            assert release.wait(10)
            if count == 1 and event == "successor":
                raise ValueError("late unsuccessful decode")
            return prepare(frame)

        monkeypatch.setattr(rust_diffusion, "_prepare_frame", blocked)
        if event == "shared":
            orch._shared_requests = SharedRequestQueue(SimpleNamespace(state="READY"))
            orch._shared_requests.active = "r"
        task = asyncio.create_task(orch._handle_next_stage_input(msg))
        successor = None
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not orch.request_states
            await orch._handle_next_stage_input(msg)
            await orch._handle_add_request(_add())
            assert [orch.output_async_queue.get_nowait().status_code for _ in range(2)] == [409, 409]
            assert count == 1
            capture.assert_not_awaited()
            if event in {"abort", "successor"}:
                await orch._handle_abort(AbortRequestMessage(request_ids=["r"]))
                if event == "successor":
                    successor = asyncio.create_task(orch._handle_next_stage_input(_worker_message(raw)))
                    await asyncio.sleep(0)
                    assert count == 1 and "r" in orch._preparing_worker_frames
            elif event == "shutdown":
                orch._shutdown_event.set()
            elif event == "cancel":
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
            elif event == "binding":
                orch.stage_pools[1]._native_diffusion_binding = None
            elif event == "shared":
                assert not orch._shared_requests._idle.is_set()
                orch._shared_requests.finish(["r"], aborted=True)
            elif event == "id":
                msg.request_id = "other"
            elif event == "frame":
                msg.submit_kwargs["payload_sender_info"] = memoryview(raw).tobytes()
            else:
                msg.prompt = {"source_host": "forged"}
        finally:
            release.set()
        if event == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        if successor:
            await successor
            assert count == 2 and set(orch.request_states) == {"r"}
            capture.assert_awaited_once()
        else:
            assert not orch.request_states
            capture.assert_not_awaited()
        if event in {"prompt", "id", "frame", "binding"}:
            error = orch.output_async_queue.get_nowait()
            assert error.request_id == "r" and error.status_code == 400
        if event == "shared":
            assert orch._shared_requests._idle.is_set()
        assert orch.output_async_queue.empty()
        assert not orch._preparing_worker_frames


@pytest.mark.parametrize("rows", [0, 256])
def test_only_external_large_worker_tensors_copy_from_read_only_storage(native, monkeypatch, rows):
    from hashlib import sha256

    import numpy as np

    from tests.model_executor.stage_input_processors.test_minimax_h3 import _encoder_output

    payload = _encoder_output()
    tensor = torch.randn((rows, 5120), dtype=torch.bfloat16)
    payload["hidden_states"]["output"] = tensor
    payload["meta"]["token_role_ids"] = torch.zeros(rows, dtype=torch.int64)
    expected = tensor.view(torch.uint8).numpy().tobytes()
    frame = {"meta": {"finished": True, "padding": ""}, "encoder_output": payload}
    raw = native.encode_payload(frame)
    if rows and raw.index(expected[:64]) % 2 == 0:
        frame["meta"]["padding"] = "x"
        raw = native.encode_payload(frame)
    digest = sha256(raw).digest()
    captured = []
    copyto = np.copyto

    def copy(dst, src):
        assert src.base is raw and not src.flags.writeable
        assert src.ctypes.data % 2 == 1
        assert dst.flags.writeable and not np.shares_memory(dst, src)
        copyto(dst, src)
        captured.append(dst)

    monkeypatch.setattr(np, "copyto", copy)
    decoded = native.decode_payload(raw)
    hidden = decoded["encoder_output"]["hidden_states"]["output"]
    torch.testing.assert_close(hidden, tensor)
    assert not captured
    prepared = native.StageTransfer._prepare_worker_frame(raw)
    assert prepared.data is raw
    with pytest.raises(ValueError, match="missing required external stage field missing"):
        native.StageTransfer._external_input({"missing": 1}, "r", 1, ["missing"], [], prepared)
    native.StageTransfer._external_input({}, "r", 1, ["encoder_output", "missing"], ["missing"], prepared)
    if rows:
        (storage,) = captured
        assert storage.tobytes() == expected
        storage.fill(0)
    else:
        assert not captured
    hidden.zero_()
    assert sha256(raw).digest() == digest


def test_validation_rejects_mutable_corrupt_and_nonterminal_frames(native):
    class CustomBytes(bytes):
        pass

    payload = sender._full_encoder_output()
    frame = {"encoder_output": payload, "meta": {"finished": True}}
    prepare = native.StageTransfer._prepare_worker_frame
    raw = native.encode_payload(frame)
    for bad in (CustomBytes(raw), bytearray(raw), memoryview(raw)):
        with pytest.raises(TypeError):
            prepare(bad)
    for broken in (raw[:-1], raw + b"\x00"):
        with pytest.raises(ValueError):
            prepare(broken)
    with pytest.raises(ValueError, match="terminal full payload"):
        prepare(native.encode_payload({**frame, "meta": {"finished": False}}))
    payload["meta"]["token_role_ids"][0] = 2
    with pytest.raises(RuntimeError, match="token_tags"):
        prepare(native.encode_payload(frame))
    payload["meta"]["token_role_ids"][0] = 1
    payload["hidden_states"]["output"] = torch.zeros((4, 5119), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="hidden_states"):
        prepare(native.encode_payload(frame))


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [True, False], ids=["abort", "invalid-frame"])
async def test_shared_queue_drains_after_frame_validation_before_next_admission(native, monkeypatch, abort):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue
    from vllm_omni.worker import rust_diffusion

    with ExitStack() as stack:
        deployed = _deploy(H3, monkeypatch, stack, native)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        capture = _capture(deployed.clients[1])
        raw = native.encode_payload({"encoder_output": sender._full_encoder_output(), "meta": {"finished": True}})
        prepare = rust_diffusion._prepare_frame
        timeline = []
        entered, release = threading.Event(), threading.Event()
        submitted = asyncio.Event()
        stop = orch._shutdown_event

        def blocked(frame):
            if not entered.is_set():
                timeline.append("start A")
                entered.set()
                assert release.wait(10)
                try:
                    return prepare(frame)
                finally:
                    timeline.append("exit A")
            timeline.append("start B")
            return prepare(frame)

        async def drain():
            assert timeline == ["start A", "exit A"], timeline
            timeline.append("drain")

        async def submit(request, *args, **kwargs):
            timeline.append("submit " + request)
            submitted.set()

        monkeypatch.setattr(rust_diffusion, "_prepare_frame", blocked)
        capture.side_effect = submit
        group = Mock(state="READY", drain_requests=AsyncMock(side_effect=drain))
        orch.weight_sharing = group
        gate = orch._shared_requests = SharedRequestQueue(group)
        handler = asyncio.create_task(orch._request_handler())
        worker = asyncio.create_task(gate.run(orch._dispatch_message, stop))
        try:
            await orch.request_async_queue.put(_worker_message(raw if abort else b"broken", "A"))
            await orch.request_async_queue.put(_worker_message(raw, "B"))
            assert await asyncio.to_thread(entered.wait, 5)
            assert gate.active == "A" and "B" in gate.pending
            assert not orch.request_states and not gate._idle.is_set()
            if abort:
                await orch.request_async_queue.put(AbortRequestMessage(request_ids=["A"], rpc_id="cancel-A"))
                assert (await asyncio.wait_for(orch.rpc_async_queue.get(), 3)).success
                assert gate._finished.is_set() and "A" not in orch._preparing_worker_frames
            assert timeline == ["start A"] and not gate._idle.is_set()
            capture.assert_not_awaited()
            group.drain_requests.assert_not_awaited()
            release.set()
            await asyncio.wait_for(submitted.wait(), 5)
            if not abort:
                error = orch.output_async_queue.get_nowait()
                assert error.request_id == "A" and error.status_code == 400
            assert orch.output_async_queue.empty()
            assert set(orch.request_states) == {"B"} and gate.active == "B"
            assert not orch._preparing_worker_frames
            assert timeline == ["start A", "exit A", "drain", "start B", "submit B"], timeline
            capture.assert_awaited_once()
            group.drain_requests.assert_awaited_once()
            assert not handler.done() and not worker.done()

        finally:
            release.set()
            stop.set()
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)
            await asyncio.wait_for(worker, 5)
