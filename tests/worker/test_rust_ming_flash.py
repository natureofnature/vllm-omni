# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ming Flash runs the completed text prompt in the engine, with no worker link."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from tests.engine import test_rust_worker_stream as admissions
from tests.worker import test_rust_full as full
from tests.worker import test_rust_ming_audio as ming
from tests.worker import test_rust_mixed_diffusion as mixed
from tests.worker import test_rust_request_handoff as bridge
from tests.worker.test_rust_stage_topology import _project, _stages
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.model_executor.stage_input_processors import ming_flash_omni as flash
from vllm_omni.worker import rust_full
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner

native = ming.native
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
PATH = flash.__name__ + ".thinker2talker_token_only"


def _deploy(native, monkeypatch, stack):
    local, transfer = _stages("ming_flash_omni")
    configs = _project(local, transfer)
    orch, clients = admissions._stages("llm", "llm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr(bridge.runner.RustFullDataPlane, "__init__", ming._forbidden)
    monkeypatch.setattr(bridge.runner.OmniRunnerDataPlane, "__init__", ming._forbidden)
    for key in ("Endpoint", "Producer", "encode_payload", "decode_payload"):
        monkeypatch.setattr(native, key, ming._forbidden)

    def init(runner, config):
        full._init_cpu_runner(runner, config)
        runner.device = torch.device("cpu")
        runner.dtype = torch.float32

    monkeypatch.setattr(bridge.runner.GPUModelRunner, "__init__", init)
    workers = []
    executors = []
    for index, (stage, cfg, pool, client) in enumerate(zip(local, configs, orch.stage_pools, clients, strict=True)):
        width = stage.parallel_config.tensor_parallel_size
        cfg.parallel_config.tensor_parallel_size = width
        cfg.kv_transfer_config = None
        cfg.cache_config = stage.cache_config
        cfg.parallel_config.prefill_context_parallel_size = 1
        cfg.model_config.max_model_len = 4096
        metadata = bridge.extract_stage_metadata_from_omni_stage_config(stage)
        orch.stage_metadata[index] = metadata
        for key in ("engine_input_source", "custom_process_input_func", "requires_multimodal_data", "model_stage"):
            setattr(client, key, getattr(metadata, key))
        pool._stage_vllm_config = cfg
        cls = OmniGenerationModelRunner if index else bridge.OmniARModelRunner
        local_workers = [SimpleNamespace(model_runner=cls(cfg)) for _ in range(width)]
        for worker in local_workers:
            stack.callback(worker.model_runner._remove_connector_probe)
            assert worker.model_runner._omni_data_plane is None
        workers.append(local_workers)
        executor = MagicMock(spec=MultiprocExecutor if width > 1 else UniProcExecutor)
        executor.world_size = executor.local_world_size = width
        executor.parallel_config = cfg.parallel_config
        executor.output_rank = MultiprocExecutor._get_output_rank(executor) if width > 1 else 0
        executor.vllm_config = cfg

        def run(method, timeout, peers=local_workers):
            replies = []
            for rank, worker in enumerate(peers):
                group = SimpleNamespace(
                    rank=rank, rank_in_group=rank, world_size=len(peers), ranks=list(range(len(peers)))
                )
                with monkeypatch.context() as mp:
                    mp.setattr("vllm.distributed.get_tp_group", lambda group=group: group)
                    replies.append(method(worker))
            return replies

        executor.collective_rpc.side_effect = run
        executors.append(executor)
        scheduler = SimpleNamespace(_native_data_plane=False, input_coordinator=None)
        assert mixed.sender._bind_native_data_plane_ready_sink(executor, scheduler) is False

        async def report(*, method, timeout, args, kwargs, owner=executor):
            assert method == "get_omni_connector_coverage" and not args and not kwargs
            return mixed._ipc(owner.collective_rpc(OmniWorkerMixin.get_omni_connector_coverage, timeout=timeout))

        client.collective_rpc_async = report
    return SimpleNamespace(
        orch=orch, local=local, workers=workers, clients=clients, configs=configs, executors=executors
    )


@pytest.mark.asyncio
async def test_shipped_text_prompt_rank_ownership_and_single_handoff(native, monkeypatch):
    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        assert list(map(len, d.workers)) == [4, 1]
        await rust_full.verify_rust_full_stages(d.orch.stage_pools, local_stages=d.local)
        assert d.clients[1].custom_process_input_func.path == PATH
        for peers, executor in zip(d.workers, d.executors, strict=True):
            reports = executor.collective_rpc(OmniWorkerMixin.get_omni_connector_coverage, timeout=2)
            assert [r["rank"] for r in reports] == list(range(len(peers)))
            for report in reports:
                assert report["endpoint"] is None and not report["pumps"]
                assert report["carrier"] == "engine" and report["output_rank"] == 0
                assert report["snapshot"] == ("rust" if report["rank"] == report["stage"] == 0 else "none")
                assert report["tripwires"]["enabled"] and not any(report["tripwires"]["counts"].values())
        msg = admissions._add(1)
        msg.prompt.additional_information = None
        await d.orch._handle_add_request(msg)
        output = ming._text("English\tHello")
        output.finished = True
        output.request_id = "r"
        before = native.engine_edge_counts()[PATH]
        await d.orch._forward_to_next_stage_unguarded("r", 0, output, d.orch.request_states["r"], src_replica_id=0)
        assert native.engine_edge_counts()[PATH]["succeeded"] == before["succeeded"] + 1
        assert len(d.clients[1].add_request_calls) == 1
        assert d.clients[1].add_request_calls[0][0].prompt_token_ids == [0]


@pytest.mark.parametrize("single", [False, True])
def test_text_route_forwards_only_nested_controls(native, monkeypatch, single):
    stages, _ = _stages("ming_flash_omni")
    metadata = bridge.extract_stage_metadata_from_omni_stage_config(stages[1])
    assert metadata.custom_process_input_func.path == PATH
    rows = [ming._text("English\tFirst"), ming._text("中文"), ming._text("last")]
    first = {"voice_name": "  灵小柔  ", "prompt_text": "message", "prompt": "kept"}
    other = {"spk_emb": [torch.ones(1, 192)], "voice_mode": "reference"}
    nested = {"prompt": "thinker", "additional_information": first}
    controls = nested if single else [nested, SimpleNamespace(additional_information=other)]
    expected = flash.thinker2talker_token_only(rows, controls)
    monkeypatch.setattr(flash, "thinker2talker_token_only", ming._forbidden)
    monkeypatch.setattr(flash, "build_ming_talker_inputs", ming._forbidden)
    actual = StageEngineCoreClientBase.process_engine_inputs(metadata, None, rows, controls)
    ming._equal(actual, expected)
    assert len(actual) == 3
    assert actual[0]["additional_information"] != actual[-1]["additional_information"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "digest",
        "width",
        "mode",
        "consumer",
        "legacy",
        "endpoint",
        "image",
        "source",
        "replica",
        "output",
    ],
)
async def test_text_handoff_rejects_incomplete_or_conflicting_worker_evidence(native, monkeypatch, fault):
    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        if fault == "image":
            d.clients[1].custom_process_input_func = rust_full.resolve_input_processor(
                flash.__name__ + ".thinker2imagegen"
            )
        elif fault == "source":
            d.configs[0].model_config.supports_native_mrv2_data_plane = True
        else:
            client = d.clients[1 if fault == "consumer" else 0]
            rpc = client.collective_rpc_async

            async def alter(**kwargs):
                reports = await rpc(**kwargs)
                row = reports[-1]
                if fault == "missing":
                    reports.pop()
                elif fault == "duplicate":
                    row["rank"] = 0
                elif fault == "digest":
                    row["extension_sha256"] = "f" * 64
                elif fault == "width":
                    row["size"] = 2
                elif fault == "mode":
                    row["runtime"][1] = "python"
                elif fault == "consumer":
                    row["processor"] = None
                elif fault == "legacy":
                    row["tripwires"]["counts"]["python_codec"] = 1
                elif fault == "endpoint":
                    row["endpoint"] = {"sent": 0}
                elif fault == "replica":
                    row["replica_id"] = 1
                elif fault == "output":
                    row["output_rank"] = 1
                return reports

            client.collective_rpc_async = alter
        message = {
            "image": "stage bindings do not match the resolved local graph",
            "source": "invalid engine-only text stage",
            "missing": "incomplete text prompt rank reports",
            "duplicate": "invalid or duplicate text prompt rank",
        }.get(fault, "conflicting text prompt rank report")
        with pytest.raises((ValueError, RuntimeError), match=message):
            await rust_full.verify_rust_full_stages(d.orch.stage_pools, local_stages=d.local)
        assert not d.clients[1].add_request_calls


@pytest.mark.asyncio
async def test_abort_prevents_queued_prompt_from_being_submitted(native, monkeypatch):
    from vllm_omni.engine.messages import AbortRequestMessage

    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        await rust_full.verify_rust_full_stages(d.orch.stage_pools, local_stages=d.local)
        msg = admissions._add(1)
        msg.prompt.additional_information = None
        await d.orch._handle_add_request(msg)
        await d.orch._handle_abort(AbortRequestMessage(request_ids=["r"]))
        stale = ming._text("English\tcompleted after abort")
        stale.request_id, stale.finished = "r", True
        await d.orch._handle_processed_outputs(0, 0, [stale])
        assert not d.orch.request_states and not d.clients[1].add_request_calls
        assert all(not worker.model_runner._omni_data_plane for peers in d.workers for worker in peers)


two_request_ar_runner = bridge.two_request_ar_runner


@pytest.mark.parametrize("rank", [0, 3])
def test_thinker_executes_and_aborts_without_connector(two_request_ar_runner, native, monkeypatch, rank):
    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        worker = d.workers[0][rank].model_runner
        ar = two_request_ar_runner
        ar._native_output_role = worker._native_output_role
        # Undo the CPU step's snapshot stubs before the worker probe closes.
        step = stack.enter_context(monkeypatch.context())
        staged, scheduled, _ = bridge._execute_two_rows(ar, step, worker)
        if rank == 0:
            result = staged.get_output()
            assert result.omni_connector_output is None
            assert result.sampled_token_ids == [[1], [2]]
        else:
            assert staged is None
        ar.postprocess_sampled.assert_called_once()
        scheduled.num_scheduled_tokens = {}
        scheduled.finished_req_ids = {"a", "b"}
        scheduled.discarded_req_ids = {"b"}
        scheduled.total_num_scheduled_tokens = 0
        assert ar.execute_model(scheduled) is None
        assert ar.model_state.remove_request.call_count == 2
        assert not any(worker._omni_connector_probe.snapshot()["counts"].values())


def _scheduler(cfg, scheduler_type=None):
    from vllm.config import CacheConfig, ObservabilityConfig, SchedulerConfig
    from vllm.config.ec_manager_config import EncoderCacheManagerConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler

    cfg.scheduler_config = SchedulerConfig(
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        is_encoder_decoder=False,
        async_scheduling=False,
    )
    cfg.cache_config = CacheConfig(enable_prefix_caching=False)
    cfg.cache_config.num_gpu_blocks = 8
    cfg.observability_config = ObservabilityConfig()
    cfg.ec_manager_config = EncoderCacheManagerConfig()
    cfg.parallel_config.data_parallel_index = 0
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.model_config.uses_mrope = cfg.model_config.is_encoder_decoder = cfg.model_config.is_diffusion = False
    cfg.model_config.supports_multimodal_inputs = cfg.model_config.return_sampling_mask = False
    cfg.model_config.runner_type = "generate"
    cfg.aux_output_config = SimpleNamespace(enabled=False)
    cfg.ec_transfer_config = cfg.lora_config = cfg.kv_events_config = cfg.ec_events_config = None
    cfg.speculative_config = cfg.kv_transfer_config = None
    cfg.num_scheduled_spec_tokens = cfg.num_lookahead_tokens = cfg.num_prefill_lookahead_tokens = 0
    cfg.num_hash_lookahead_tokens = 0
    cfg.max_in_flight_tokens = 4096
    cfg.is_mm_encoder_only = False
    cfg.profiler_config = SimpleNamespace(profiler=None)
    return (scheduler_type or OmniGenerationScheduler)(cfg, KVCacheConfig(8, [], []), None, block_size=16)


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [False, True])
async def test_generation_scheduler_and_model_step(native, monkeypatch, abort):
    from vllm_omni.request import OmniRequest

    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        await rust_full.verify_rust_full_stages(d.orch.stage_pools, local_stages=d.local)
        scheduler = _scheduler(d.configs[1])
        assert scheduler._supports_pending_generation
        assert scheduler.input_coordinator is None and not scheduler._native_data_plane
        msg = admissions._add(1)
        msg.prompt.additional_information = None
        await d.orch._handle_add_request(msg)
        output = ming._text("English\tHello")
        output.finished = True
        output.request_id = "r"
        await d.orch._forward_to_next_stage_unguarded("r", 0, output, d.orch.request_states["r"], src_replica_id=0)
        sent = d.clients[1].add_request_calls[0][0]
        req = OmniRequest.from_engine_core_request(sent, block_hasher=None)
        scheduler.add_request(req)
        scheduled = scheduler.schedule()
        assert scheduled.num_scheduled_tokens == {req.request_id: 1}
        (new,) = scheduled.scheduled_new_reqs
        assert new.prompt_token_ids == [0] and new.additional_information is not None

        from vllm.v1.request import RequestStatus

        runner = d.workers[1][0].model_runner
        _cpu_generation(runner, req.request_id)
        assert runner.execute_model(scheduled) is None
        assert runner.model_state.intermediate_buffer.req_id_to_index == {req.request_id: 0}
        controls = runner.model.call_args.kwargs["model_intermediate_buffer"][0]
        assert controls["req_id"] == req.request_id
        assert controls["text"] == "Hello"
        first = runner.sample_tokens()
        assert first.pending_generation_req_ids == {req.request_id} and first.omni_connector_output is None
        scheduler.update_from_output(scheduled, first)
        assert scheduler._generation_pending_inputs == {req.request_id}
        again = scheduler.schedule()
        assert again.num_scheduled_tokens == {req.request_id: 1}
        assert runner.execute_model(again) is None
        if abort:
            scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
        late = runner.sample_tokens()
        assert not late.pending_generation_req_ids and late.omni_connector_output is None
        results = scheduler.update_from_output(again, late)
        if abort:
            assert all(not result.outputs for result in results.values())
        else:
            (done,) = results[req.client_index].outputs
            assert done.request_id == req.request_id and done.finish_reason == bridge.sched.FinishReason.STOP
            assert done.multimodal_output["model_outputs"].tolist() == [1.0, 2.0]
        assert not scheduler._generation_pending_inputs and not scheduler.requests
        retired = scheduler.schedule()
        assert retired.finished_req_ids == {req.request_id} and not retired.total_num_scheduled_tokens
        assert runner.execute_model(retired) is None
        assert not runner.req_states.req_id_to_index
        assert not runner.model_state.intermediate_buffer.req_id_to_index
        assert not any(runner._omni_connector_probe.snapshot()["counts"].values())


def _cpu_generation(runner, rid):
    from contextlib import nullcontext

    import numpy as np

    from tests.worker import test_omni_generation_model_runner as generation
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

    slots: dict[str, int] = {}
    states = generation._make_runner(None, prompt_len=1).req_states
    states.req_id_to_index = slots
    states.add_request.side_effect = lambda **kw: slots.update({kw["req_id"]: 0})
    states.remove_request.side_effect = lambda req_id: slots.pop(req_id, None)
    states.num_computed_tokens_np = states.num_computed_tokens.np
    states.prefill_len = states.prompt_len
    states.num_computed_prefill_tokens = np.zeros(1, dtype=np.int32)
    runner.req_states = states
    buffer = OmniIntermediateBuffer(1)
    runner.model_state = SimpleNamespace(
        intermediate_buffer=buffer,
        add_request=buffer.add_request,
        remove_request=lambda slot: buffer.remove_request(slot) if isinstance(slot, int) else None,
        get_mrope_position_delta=lambda _: None,
        prepare_inputs=lambda batch, _: {"model_intermediate_buffer": buffer.gather(batch)},
        apply_staged_writes=MagicMock(),
    )
    runner.model = MagicMock(
        return_value=generation.OmniOutput(
            text_hidden_states=None, multimodal_outputs={"model_outputs": [torch.tensor([1.0, 2.0])]}
        )
    )
    runner.model.get_pending_generation_request_ids.side_effect = [{rid}, set()]
    runner.model.apply_text_input_update = None
    runner.draft_tokens_handler = MagicMock()
    runner.lora_state = MagicMock()
    runner.sampler = MagicMock()
    runner.prompt_logprobs_worker = MagicMock()
    runner._mm_rng_state = runner.encoder_cache = runner.speculator = runner.pp_handler = None
    runner.pooling_runner = runner.adaptive_verification = None
    runner.is_last_pp_rank = True
    runner.kv_connector.post_forward.return_value = None
    runner.kv_connector.no_forward.return_value = None
    runner._merge_ec_connector_no_forward = lambda step, out: out
    runner._forward_context = lambda *args, **kwargs: nullcontext()
    runner.gather_batch_req_state = lambda *_: (object(), 1)
    runner._adjust_dispatch_token_count = lambda batch, n, length: (n, length)
    runner._dispatch_batch_descriptor = lambda **_: (
        SimpleNamespace(num_tokens=1, num_active_loras=0, cg_mode=bridge.runner.CUDAGraphMode.NONE),
        None,
    )
    runner.prepare_inputs = lambda *_: SimpleNamespace(
        req_ids=[rid],
        num_reqs=1,
        num_tokens=1,
        num_tokens_after_padding=1,
        positions=torch.zeros(1),
        is_padding=False,
        idx_mapping_np=[0],
    )
    runner._prepare_mm_inputs = lambda *args, **kwargs: (torch.tensor([0]), None, None)


def test_wrong_executor_output_rank_fails_before_binding(native, monkeypatch):
    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        executor = d.executors[0]
        assert executor.output_rank == 0
        executor.collective_rpc.reset_mock()
        executor.output_rank = 2
        scheduler = SimpleNamespace(_native_data_plane=False, input_coordinator=None)
        with pytest.raises(RuntimeError, match="output rank zero"):
            mixed.sender._bind_native_data_plane_ready_sink(executor, scheduler)
        executor.collective_rpc.assert_not_called()


def test_generation_constructor_failure_restores_tripwires(native, monkeypatch):
    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        config = d.configs[1]
    builder = flash.thinker2talker_token_only
    monkeypatch.setattr(torch, "zeros", MagicMock(side_effect=RuntimeError("dummy generation buffer")))
    with pytest.raises(RuntimeError, match="dummy generation buffer"):
        OmniGenerationModelRunner(config)
    assert flash.thinker2talker_token_only is builder


def test_prompt_cache_guard_only_applies_to_multi_rank_sources(native, monkeypatch):
    from vllm_omni.worker.rust_request import request_edge
    from vllm_omni.worker.rust_sender import bind_output_role

    with ExitStack() as stack:
        d = _deploy(native, monkeypatch, stack)
        source, target = d.configs
        assert source.cache_config.enable_prefix_caching is False
        source.cache_config.enable_prefix_caching = True
        with pytest.raises(ValueError, match="TP source output"):
            request_edge(source)
        source.parallel_config.tensor_parallel_size = 1
        for config in (source, target):
            config.cache_config.enable_prefix_caching = True
            assert request_edge(config).width == 1
            role = bind_output_role(SimpleNamespace(vllm_config=config), 0)
            assert role.rank == 0 and not role.follower
