# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real deployment plans, native prompts, runner startup and controller ownership."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import torch
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from tests.core.sched import test_omni_ar_scheduler_logprobs as sched
from tests.model_executor.stage_input_processors.test_rust_request_prompts import _ming_row
from tests.worker import test_omni_ar_model_runner as steps
from tests.worker import test_rust_mixed_diffusion as mixed
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY, attach_worker_graph
from vllm_omni.engine.stage_init_utils import (
    extract_stage_metadata_from_omni_stage_config,
    get_stage_connector_spec,
    inject_kv_stage_info,
    load_omni_transfer_config_for_model,
)
from vllm_omni.worker import omni_model_runner as runner
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _snapshot_backend
from vllm_omni.worker.rust_full import verify_rust_full_stages
from vllm_omni.worker.rust_request import check_request_ranks, request_edge

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = mixed.native
two_request_ar_runner = steps.two_request_ar_runner
PROMPTS = ("auk", "glm_image", "mammoth_moda2", "ming_flash_omni_image", "ming_image")


def _pipeline(name, *, path=None):
    path = path or str(Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy" / f"{name}.yaml")
    cfg = VllmOmniConfig.from_pipeline_config(
        resolve_pipeline_config(name), deploy_config_path=path, cli_overrides={"async_chunk": False}
    )
    stages = [cfg.stage_by_id(i) for i in range(2)]
    transfer = load_omni_transfer_config_for_model(name, path, uuid4().hex, local_stages=stages)
    return stages, transfer


def _resolved(name):
    stages, transfer = _pipeline(name)
    specs = [
        get_stage_connector_spec(transfer, i, False, stage_config=stage, local_stages=stages)
        for i, stage in enumerate(stages)
    ]
    for i, stage in enumerate(stages):
        inject_kv_stage_info(stage, i, stages)
    return stages, specs


def _source(stage, spec, monkeypatch, *, groups=None):
    width = stage.parallel_config.tensor_parallel_size
    config = {"name": "SharedMemoryConnector", "extra": {**spec["extra"], "stage_id": 0}}
    attach_worker_graph(spec, config)
    model = SimpleNamespace(
        stage_id=0,
        model_stage=stage.model_stage,
        worker_type=stage.worker_type,
        stage_connector_config=config,
        omni_kv_config=stage.connector_config.omni_kv_config,
        async_chunk=stage.connector_config.async_chunk,
        custom_process_next_stage_input_func=stage.custom_process_next_stage_input_func,
        session_mode=stage.model_config.session_mode,
        has_downstream_stages=stage.model_config.has_downstream_stages,
        requires_full_payload_input=stage.model_config.requires_full_payload_input,
        supports_native_mrv2_data_plane=stage.model_config.supports_native_mrv2_data_plane,
        engine_output_type=stage.engine_output_type,
    )
    cfg = SimpleNamespace(
        model_config=model,
        parallel_config=stage.parallel_config,
        kv_transfer_config=None,
        scheduler_config=stage.scheduler_config,
        cache_config=stage.cache_config,
    )

    def init(self):
        self.vllm_config = cfg
        self.model_config = model
        if spec[TOPOLOGY][1]["input"] and ".glm_image." in spec[TOPOLOGY][1]["input"]:
            from vllm_omni.model_executor.models.glm_image.glm_image_ar import GlmImageForConditionalGeneration

            self.model = object.__new__(GlmImageForConditionalGeneration)
            torch.nn.Module.__init__(self.model)
            self.model._prior_token_cache = None
            self.get_model = lambda: self.model

    monkeypatch.setattr(runner.GPUModelRunner, "__init__", init)
    monkeypatch.setattr(runner.RustFullDataPlane, "__init__", mixed.stages._blocked)
    monkeypatch.setattr(runner.OmniRunnerDataPlane, "__init__", mixed.stages._blocked)
    workers = [SimpleNamespace(model_runner=OmniARModelRunner()) for _ in range(width)]
    executor = MagicMock(spec=MultiprocExecutor if width > 1 else UniProcExecutor)
    executor.world_size = executor.local_world_size = width
    executor.output_rank = 0
    executor.vllm_config = cfg

    def rpc(method, timeout):
        result = []
        for rank, worker in enumerate(workers):
            group = SimpleNamespace(world_size=width, ranks=list(range(width)), rank=rank, rank_in_group=rank)
            with monkeypatch.context() as mp:
                mp.setattr("vllm.distributed.get_tp_group", lambda group=group: group)
                if groups is not None:
                    mp.setattr(mixed.stages.native_kv, "_groups", lambda rank=rank: dict(tp=groups[rank]))
                result.append(method(worker))
        return result

    executor.collective_rpc.side_effect = rpc
    scheduler = object.__new__(sched.OmniARScheduler)
    scheduler.vllm_config = cfg
    scheduler._init_omni_io_scheduling_state()
    assert scheduler.input_coordinator is None and scheduler._native_data_plane is False
    assert mixed.sender._bind_native_data_plane_ready_sink(executor, scheduler) is False
    executor.scheduler = scheduler
    return cfg, workers, executor


def _deploy(name, monkeypatch, stack, *, cache=None):
    local, specs = _resolved(name) if cache is None else cache
    orch, clients = mixed._stages("llm", "diffusion")
    for idx, stage in enumerate(local):
        meta = extract_stage_metadata_from_omni_stage_config(stage)
        orch.stage_metadata[idx] = meta
        for field in ("model_stage", "custom_process_input_func", "engine_input_source", "requires_multimodal_data"):
            setattr(clients[idx], field, getattr(meta, field))
    groups = mixed.stages._groups(local[0].parallel_config.tensor_parallel_size) if cache else None
    cfg, workers, executor = _source(local[0], specs[0], monkeypatch, groups=groups)
    if cache:
        for worker in workers:
            stack.callback(worker.model_runner.kv_transfer_manager.close)
    orch.stage_pools[0]._stage_vllm_config = cfg

    async def reports(*, method, timeout, args, kwargs):
        assert not args and not kwargs and method == "get_omni_connector_coverage"
        return mixed._ipc(executor.collective_rpc(OmniWorkerMixin.get_omni_connector_coverage, timeout=timeout))

    clients[0].collective_rpc_async = reports
    ranks = mixed._DiffusionRanks(local[1], monkeypatch, stack, request_graph=specs[1][TOPOLOGY] if cache else None)
    for worker in ranks.workers:
        worker.od_config._native_request_graph = specs[1][TOPOLOGY]
        worker.od_config.max_num_seqs = local[1].scheduler_config.max_num_seqs
        worker.od_config.enable_prefix_caching = local[1].cache_config.enable_prefix_caching
    clients[1].collective_rpc_async = ranks.rpc
    return SimpleNamespace(
        orch=orch, clients=clients, stages=local, source=workers, target=ranks, cfg=cfg, executor=executor
    )


def _output(name):
    mm = {}
    tokens = [5, 6, 7]
    if name.startswith("ming"):
        row = _ming_row()
    else:
        if name == "auk":
            mm["text_cond"] = torch.ones(2, 3)
        elif name == "glm_image":
            from vllm_omni.model_executor.models.glm_image.prompt import grid_token_layout

            grid = grid_token_layout(1024, 1024)
            tokens = list(range(grid.small_tokens + grid.large_tokens)) + [16385]
        elif name == "mammoth_moda2":
            mm["latent"] = torch.randn(4, 2)
        row = SimpleNamespace(
            request_id="r",
            outputs=[SimpleNamespace(multimodal_output=mm, cumulative_token_ids=tokens)],
            prompt_token_ids=[3, 4],
        )
    row.finished = True
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("name", PROMPTS)
async def test_native_prompt_without_a_transport(name, native, monkeypatch):
    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        for worker in deployed.source:
            assert worker.model_runner._omni_data_plane is None
            assert _snapshot_backend(worker.model_runner) is native
        state = mixed._state(deployed)
        capture = mixed._capture(deployed.clients[1])
        await orch._forward_to_next_stage_unguarded("r", 0, _output(name), state, src_replica_id=0)
        capture.assert_awaited_once()
        args, kwargs = capture.call_args
        assert isinstance(args[1], dict)
        path = {
            "glm_image": ("extra", "prior_token_ids"),
            "auk": ("prompt_embeds",),
            "mammoth_moda2": ("additional_information", "full_hidden_states"),
            "ming_image": ("extra", "query_hidden_states"),
            "ming_flash_omni_image": ("extra", "thinker_hidden_states"),
        }[name]
        result = args[1]
        for key in path:
            result = result[key]
        assert isinstance(result, torch.Tensor) and result.numel() > 0
        assert not kwargs.get("stage_payload_receipt")
        assert not kwargs.get("kv_sender_info")


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "old_edge", "stale_build", "manager", "paired", "pump", "phantom", "nonce"]
)
def test_every_tp_rank_has_one_prompt_owner(native, monkeypatch, problem):
    stages, specs = _resolved("ming_flash_omni_image")
    cfg, workers, executor = _source(stages[0], specs[0], monkeypatch)
    edge = request_edge(cfg)
    assert edge.source_tp == 4
    if problem in {"manager", "phantom"}:
        runner = workers[3].model_runner
        if problem == "manager":
            runner.kv_transfer_manager = object()
        else:
            runner._omni_data_plane = SimpleNamespace(backend="rust_full")
        with pytest.raises(RuntimeError, match="request ownership"):
            mixed.sender.start(executor)
        return
    reports = mixed._ipc(executor.collective_rpc(OmniWorkerMixin.get_omni_connector_coverage, timeout=15))
    if problem == "missing":
        reports.pop()
    elif problem == "duplicate":
        reports[2] = reports[0]
    elif problem == "nonce":
        cfg.model_config.stage_connector_config["extra"]["wakeup_scope"] = "untrusted"
    else:
        field = {"old_edge": "edge", "stale_build": "extension_sha256", "paired": "endpoint", "pump": "pumps"}[problem]
        reports[3][field] = 1 if problem == "pump" else "wrong"
    with pytest.raises((RuntimeError, ValueError), match="request"):
        check_request_ranks(edge, cfg, reports)


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing", "cross", "extra", "metadata", "cache"])
async def test_target_must_match_declared_request(native, monkeypatch, problem):
    with ExitStack() as stack:
        d = _deploy("glm_image", monkeypatch, stack)
        cfg = d.target.workers[0].od_config
        if problem == "missing":
            del cfg._native_request_graph
        elif problem == "cross":
            cfg._native_request_graph = _resolved("mammoth_moda2")[1][1][TOPOLOGY]
        elif problem == "extra":
            cfg._native_request_graph[0]["payload"] = True
        elif problem == "metadata":
            d.clients[1].requires_multimodal_data = True
        else:
            cfg._native_request_graph[1]["receive"] = True
        with pytest.raises(
            (RuntimeError, ValueError), match="request|Mismatched diffusion graph|Missing native diffusion worker RPC"
        ):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        assert getattr(d.orch.stage_pools[1], "_native_diffusion_binding", None) is None


def _process_configs(monkeypatch, name, tmp_path, *, target_width=None):
    from vllm_omni.engine import stage_init_utils, stage_runtime

    stages, transfer = _pipeline(name)
    if target_width is not None:
        stages[1].scheduler_config.max_num_seqs = target_width
    runtime = object.__new__(stage_runtime.StageRuntime)
    runtime._stage_configs = stages
    runtime._async_chunk = False
    runtime._model = str(tmp_path)
    runtime._tokenizer = None
    runtime._client_count = 1
    runtime._api_process_rank = 0
    runtime._watermark_config = None
    monkeypatch.setattr(stage_runtime, "build_vllm_config", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(stage_init_utils, "_resolve_model_tokenizer_paths", lambda model, args: model)

    def resolve_path(model, args):
        args.pop("model_path_resolver", None)
        return model

    monkeypatch.setattr(stage_init_utils, "_resolve_model_path", resolve_path)
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda args: None)
    monkeypatch.setattr(stage_init_utils.current_omni_platform, "get_device_count", lambda: 8)
    plans = runtime._build_logical_stage_init_plans(transfer, [1, 1], {})
    src, tgt = (p.replicas[0] for p in plans)

    # Local launch installs the concrete receive endpoint after plan creation.
    # Exercise those exact arguments, stopping at process creation.
    def launch(*, model, stage_config, metadata, **kwargs):
        return stage_init_utils.build_diffusion_config(model, stage_config, metadata), None

    runtime._num_stages = len(stages)
    runtime._spawn_device_lock = None
    monkeypatch.setattr(stage_runtime, "launch_diffusion_stage_replica", launch)
    monkeypatch.setattr(runtime, "_resolve_replica_physical_devices", lambda *_: None)
    od = runtime._initialize_local_diffusion_replica(tgt, stage_init_timeout=30)
    return src, tgt, od


@pytest.mark.parametrize("name", (*PROMPTS, mixed.H3))
def test_resolved_replica_passes_the_same_edge_to_both_processes(native, monkeypatch, name, tmp_path):
    src, tgt, od = _process_configs(monkeypatch, name, tmp_path)
    if name == mixed.H3:
        assert tgt.metadata.native_request_graph is None and not hasattr(od, "_native_request_graph")
        assert TOPOLOGY not in src.stage_connector_spec
        return
    assert not src.omni_kv_connector[0] and not tgt.omni_kv_connector[0]
    assert not (src.engine_args_dict.get("omni_kv_config") or {}).get("connector_config")
    edge = native.RequestEdge.resolve(src.stage_connector_spec[TOPOLOGY])
    assert native.RequestEdge.resolve(mixed._ipc(od._native_request_graph)).signature == edge.signature
    if name == "glm_image":
        assert od.max_num_seqs == 1 and od.enable_prefix_caching is False


@pytest.mark.parametrize("width", [1, 2])
def test_glm_replica_checks_the_installed_diffusion_config(native, monkeypatch, tmp_path, width):
    from vllm_omni.worker.rust_diffusion import rank_coverage

    _, _, od = _process_configs(monkeypatch, "glm_image", tmp_path, target_width=width)
    assert od.max_num_seqs == width and od.enable_prefix_caching is False
    with ExitStack() as stack:
        deployed = _deploy("glm_image", monkeypatch, stack)
        worker = deployed.target.workers[0]
        worker.od_config = worker.model_runner.od_config = od
        if width == 1:
            assert rank_coverage(worker)["edge"] == native.RequestEdge.resolve(od._native_request_graph).signature
        else:
            with pytest.raises(RuntimeError, match="deployment mismatch"):
                rank_coverage(worker)


@pytest.mark.parametrize("key", ["_native_data_plane", "input_coordinator"])
def test_prompt_edges_reject_an_active_scheduler_transport(key, monkeypatch, native):
    stages, specs = _resolved("auk")
    _, _, executor = _source(stages[0], specs[0], monkeypatch)
    with pytest.raises(RuntimeError, match="scheduler data plane"):
        mixed.sender._bind_native_data_plane_ready_sink(executor, SimpleNamespace(**{key: True}))


def _runner_step(ar, monkeypatch, worker):
    """Use a CPU model step and the real AR executor, materializer and stopping path."""
    from functools import partial

    import numpy as np

    scheduled = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(),
        num_scheduled_tokens={"a": 4, "b": 4},
        scheduled_spec_decode_tokens={},
        total_num_scheduled_tokens=8,
        preempted_req_ids=set(),
        finished_req_ids=set(),
        skip_drafts=True,
        num_invalid_spec_tokens=0,
    )
    state = ar.execute_model_state
    batch = state.input_batch
    batch.query_start_loc_np = np.array([0, 4, 8], dtype=np.int32)
    batch.num_scheduled_tokens = np.array([4, 4], dtype=np.int32)
    batch.num_computed_tokens_np = np.array([0, 0], dtype=np.int32)
    batch.num_tokens = batch.num_tokens_after_padding = 8
    batch.positions = torch.arange(8)
    ar.execute_model_state = None
    ar.model_config = worker.model_config
    ar.vllm_config = worker.vllm_config
    ar._native_request_edge = worker._native_request_edge
    ar._omni_data_plane = worker._omni_data_plane
    ar._staged_writes = worker._staged_writes
    ar._mm_rng_state = ar.lora_config = ar.kv_cache_config = ar.attn_groups = None
    ar.is_encoder_decoder = False
    ar._kstep_frames = 0
    ar.block_tables = MagicMock()
    ar._hidden_state_req_ids = set()
    ar.sampler = object()
    ar.req_states.req_id_to_index = {"a": 1, "b": 0}
    ar._async_mm_snapshot_slots = [{}]
    ar._async_mm_snapshot_events = [None]
    ar._async_mm_snapshot_pending = [False]
    ar._async_mm_snapshot_cursor = 0
    ar.kv_connector.pre_forward = MagicMock()
    ar.kv_connector.post_forward.return_value = None
    ar.kv_connector.no_forward = lambda output: None
    ar._uses_scheduler_speculative_payload = lambda: False
    ar._merge_ec_connector_no_forward = lambda step, out: out
    ar._dispatch_batch_descriptor = MagicMock(
        return_value=(SimpleNamespace(num_tokens=8, cg_mode=runner.CUDAGraphMode.FULL), None)
    )
    ar.gather_batch_req_state = MagicMock(return_value=(batch, 0))
    ar._adjust_dispatch_token_count = lambda batch, n, length: (n, length)
    ar.prepare_inputs = MagicMock(return_value=batch)
    ar.prepare_attn = MagicMock(return_value=([], []))
    ar._prepare_mm_inputs = MagicMock(return_value=(torch.zeros(8), None, None))
    ar.model_state.prepare_inputs = MagicMock(return_value={})
    ar._add_legacy_forward_inputs = MagicMock()
    ar.cudagraph_manager = object()
    ar.model_state.remove_request = MagicMock()
    for name in ("run_preprocess", "preprocess_state", "run_postprocess", "prepare_attn"):
        setattr(ar.model_state, name, MagicMock())
    for name in (
        "_prefix_cache_step_begin",
        "add_requests",
        "update_requests",
        "free_states",
        "_apply_encoder_input_updates",
    ):
        setattr(ar, name, MagicMock())
    del ar._finalize_native_data_plane_output, ar._reserve_native_data_plane_outputs
    monkeypatch.setattr(runner.GPUModelRunner, "finish_requests", lambda self, step: None)
    monkeypatch.setattr(runner, "build_slot_mappings_by_layer", lambda *args: None)
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda stream: None)
    monkeypatch.setattr(
        steps.omni_ar_model_runner, "OmniAsyncOutput", partial(steps.OmniAsyncOutput, copy_event=steps._FakeEvent())
    )
    for name in (
        "_async_copy_mm",
        "_slice_pooler_value",
        "_iter_pooler_payloads",
        "partition_flat_payload",
        "snapshot_mm_payload",
    ):
        monkeypatch.setattr(steps.omni_ar_model_runner, name, mixed.stages._blocked)
    return scheduled, state


def _execute_two_rows(ar, monkeypatch, worker):
    scheduled, state = _runner_step(ar, monkeypatch, worker)
    source = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    key = "text_cond" if ar.model_config.model_stage == "encoder" else "final_hidden_states"
    ar._full_graph_step_output = lambda *a, **kw: SimpleNamespace(
        text_hidden_states=state.hidden_states, multimodal_outputs={key: source}
    )
    ar.model_state.postprocess_model_output = lambda output, *args: (
        output.text_hidden_states,
        output.multimodal_outputs,
    )
    sampler = steps.SamplerOutput(torch.tensor([[1], [2]]), None, None, torch.ones(2, dtype=torch.long), torch.zeros(2))
    ar.sample.return_value = (sampler, sampler.num_sampled, sampler.num_rejected)
    assert ar.execute_model(scheduled) is None
    staged = ar.sample_tokens(None)
    source.fill_(-1)
    return staged, scheduled, key


@pytest.mark.parametrize("name,rank", [("auk", 0), ("ming_flash_omni_image", 3)])
def test_prompt_native_step_and_abort_without_a_plane(two_request_ar_runner, native, monkeypatch, name, rank):
    from tests.engine.test_wire_multimodal_output import _roundtrip

    stages, specs = _resolved(name)
    cfg, workers, _ = _source(stages[0], specs[0], monkeypatch)
    ar = two_request_ar_runner
    staged, scheduled, key = _execute_two_rows(ar, monkeypatch, workers[rank].model_runner)
    assert staged._native_snapshots is native
    result = staged.get_output()
    assert result.omni_connector_output is None
    assert result.multimodal_outputs[1][key].tolist() == [[8, 9], [10, 11], [12, 13], [14, 15]]

    # Abort b between launch and scheduling the materialized rows. Only a
    # reaches the engine, then the zero-token turn releases both worker slots.
    request = sched._Request("a")
    request.sampling_params.num_logprobs = None
    request.resumable = False
    scheduler = sched._make_scheduler_stub([request])
    scheduler.vllm_config = cfg
    scheduler._init_omni_connector_output_inbox = lambda: sched.OmniSchedulerMixin._init_omni_connector_output_inbox(
        scheduler
    )
    sched.OmniSchedulerMixin._init_omni_io_scheduling_state(scheduler)

    def stop(req, tokens):
        req.status = sched.RequestStatus.FINISHED_STOPPED
        return tokens, True

    sched._bind_request_lifecycle(scheduler, update_request=stop)
    outputs = sched.OmniARScheduler.update_from_output(scheduler, scheduled, result)
    (decoded,) = _roundtrip(outputs[0]).outputs
    assert decoded.request_id == "a" and decoded.finish_reason is sched.FinishReason.STOP
    assert decoded.multimodal_output[key].tolist() == [[0, 1], [2, 3], [4, 5], [6, 7]]
    scheduled.num_scheduled_tokens = {}
    scheduled.finished_req_ids = {"a", "b"}
    scheduled.discarded_req_ids = {"b"}
    scheduled.total_num_scheduled_tokens = 0
    assert ar.execute_model(scheduled) is None
    assert ar.model_state.remove_request.call_count == 2


@pytest.mark.asyncio
async def test_live_request_binding_cannot_change_pipelines(native, monkeypatch):
    with ExitStack() as stack:
        stages = [_deploy(name, monkeypatch, stack) for name in ("glm_image", "mammoth_moda2")]
        a, b = stages
        await verify_rust_full_stages(a.orch.stage_pools, local_stages=a.stages)
        binding = a.orch.stage_pools[1]._native_diffusion_binding
        assert binding.request_signature == request_edge(a.cfg).signature
        b.orch.stage_pools[1]._native_diffusion_binding = binding
        with pytest.raises(RuntimeError, match="Cannot change a live"):
            await verify_rust_full_stages(b.orch.stage_pools, local_stages=b.stages)


async def _submit_media(native, name, monkeypatch, media, *, producer=None, yielded=False, edit=None, options=None):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    with ExitStack() as stack:
        deployed = _deploy(name, monkeypatch, stack)
        orch = deployed.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=deployed.stages)
        state = mixed._state(deployed)
        state.prompt["multi_modal_data"] = media
        if options:
            state.prompt.update(options)
            state.sampling_params_list[1].guidance_scale = options["guidance_scale"]
        if yielded:
            state.yield_stage_id = 0
        output = _output(name)
        if name == "glm_image":
            state.prompt.update(height=256, width=256, modalities=["img2img"])
            output.outputs[0].cumulative_token_ids = [*range(64), 16385]
            output.multimodal_output = (producer or _produce)(
                native, deployed.source[0].model_runner, state.shm_stream_ids[0].wire
            )
        sent: list[bytes] = []
        client = object.__new__(StageDiffusionClient)
        client._set_stage_metadata(orch.stage_metadata[1])
        client._engine_dead = False
        client._send_request = sent.append
        client._encoder = OmniMsgpackEncoder()
        deployed.clients[1].add_request_async = client.add_request_async
        await orch._forward_to_next_stage_unguarded("r", 0, output, state, src_replica_id=0)
        if yielded:
            msg = orch.output_async_queue.get_nowait()
            msg.request_id = "resumed"
            if edit is not None:
                edit(msg)
            await orch._handle_next_stage_input(msg)
            if not sent:
                return orch.output_async_queue.get_nowait()
        (encoded,) = sent
        wire = OmniMsgpackDecoder().decode(encoded)
        assert wire.pop("type") == "add_request"
        wire["sampling_params"] = OmniDiffusionSamplingParams.from_dict(wire["sampling_params"])
        return OmniDiffusionRequest._from_stage_message(**wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["image", "images", "img2img"])
async def test_glm_edit_reaches_the_actual_image_preprocessor(native, monkeypatch, tmp_path, alias):
    from PIL import Image

    from vllm_omni.diffusion.models.glm_image.pipeline_glm_image import GlmImagePipeline, get_glm_image_pre_process_func
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

    image = Image.new("RGB", (256, 256), "red")
    media = {alias: [image] if alias == "images" else image, "unrelated": "discard"}
    req = await _submit_media(native, "glm_image", monkeypatch, media)
    assert set(req.prompt["multi_modal_data"]) == {"image"}
    assert "pil_image" not in req.prompt
    assert len(req.prompt["extra"]["prior_token_image_ids"]) == 1
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae/config.json").write_text("{}")
    config = SimpleNamespace(model=str(tmp_path), _native_request_graph=_resolved("glm_image")[1][1][TOPOLOGY])
    preprocess = get_glm_image_pre_process_func(config)
    consumed = preprocess(req)
    info = consumed.prompt["additional_information"]
    assert info["prompt_image"][0].tobytes() == image.tobytes()
    assert info["preprocessed_image"][0].shape == (1, 3, 128, 128)
    assert info["preprocessed_image"][0][0, :, 0, 0].tolist() == [1.0, -1.0, -1.0]

    # Exercise the actual mode switch and both image inputs up to the
    # model-weight boundary, without running VAE or transformer kernels.
    class EditConditionReachedError(Exception):
        pass

    model = object.__new__(GlmImagePipeline)
    torch.nn.Module.__init__(model)
    model.od_config = config
    model.vae_scale_factor, model._patch_size = 8, 2
    model.device = torch.device("cpu")
    model.transformer = SimpleNamespace(dtype=torch.float32)
    model.encode_prompt = MagicMock(return_value=(torch.ones(1), None))
    model._prepare_condition_image_kv_cache = MagicMock(side_effect=EditConditionReachedError)
    with pytest.raises(EditConditionReachedError):
        model.forward(DiffusionRequestBatch([consumed]))
    condition = model._prepare_condition_image_kv_cache.call_args.kwargs
    torch.testing.assert_close(condition["condition_images"][0], info["preprocessed_image"][0][0])
    expected = torch.arange(16).reshape(4, 4).repeat_interleave(2, 0).repeat_interleave(2, 1)
    torch.testing.assert_close(condition["prior_token_image_ids"][0], expected.reshape(1, 64))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["auk", "ming_image", "ming_flash_omni_image"])
async def test_prompt_media_survives_the_diffusion_wire(native, monkeypatch, name):
    from PIL import Image

    if name == "auk":
        audio = torch.zeros(1024)
        req = await _submit_media(native, name, monkeypatch, {"audio": audio})
        torch.testing.assert_close(req.prompt["multi_modal_data"]["audio"], audio)
        assert req.prompt["additional_information"]["auk"]["has_audio"]
    else:
        image = Image.new("RGB", (128, 128), "blue")
        req = await _submit_media(native, name, monkeypatch, {"image": [image]})
        assert req.prompt["extra"]["reference_image"].tobytes() == image.tobytes()


def _encode(ar, grids, cache):
    from transformers import BatchFeature
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalFieldConfig,
        MultiModalKwargsItems,
        PlaceholderRange,
    )
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    cache = EncoderCache() if cache is None else cache
    encoder = object.__new__(EncoderRunner)
    encoder.encoder_cache = cache
    encoder.device = torch.device("cpu")
    encoder.model = ar.get_model()
    encoder.cudagraph_manager = None
    encoder.timed_encoder_operation = lambda request_ids: ExitStack()
    encoder.model.model = SimpleNamespace(
        get_image_features=lambda images, grid: images,
        get_image_tokens=lambda images, grid: images.reshape(-1).long(),
        language_model=SimpleNamespace(embed_input_ids=lambda values: values.reshape(-1, 1).float()),
    )
    sizes = torch.tensor([h * w for _, h, w, _ in grids])
    hf = BatchFeature(
        {
            "image_grid_thw": torch.tensor([(1, h, w) for _, h, w, _ in grids]),
            "pixel_values": torch.cat([(torch.arange(h * w) + base).reshape(-1, 1) for _, h, w, base in grids]),
        }
    )
    rows = MultiModalKwargsItems.from_hf_inputs(
        hf,
        {
            "image_grid_thw": MultiModalFieldConfig.batched("image"),
            "pixel_values": MultiModalFieldConfig.flat_from_sizes("image", sizes),
        },
    )["image"]
    features = []
    offset = 1
    for (key, h, w, _), data in zip(grids, rows, strict=True):
        features.append(
            MultiModalFeatureSpec(
                data=data, modality="image", identifier=key, mm_position=PlaceholderRange(offset=offset, length=h * w)
            )
        )
        offset += h * w
    cache.add_request("r", features)
    ModelState.execute_mm_encoder(
        SimpleNamespace(encoder_cache=cache, encoder_runner=encoder), {"r": list(range(len(features)))}
    )
    return cache, offset


def _produce(native, ar, stream, *, grids=(("a", 4, 4, 0),), cache=None):
    from tests.engine.test_wire_multimodal_output import _roundtrip
    from vllm_omni.data_entry_keys import unflatten_payload
    from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs

    image_rows = ar._native_glm_images
    step = SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=stream)])
    image_rows.step(step)
    cache, offset = _encode(ar, grids, cache)
    batch = SimpleNamespace(req_ids=["r"], num_scheduled_tokens=[offset], num_computed_tokens_np=[0])
    raw = image_rows.collect(cache, batch, {})
    inter, _ = native.partition_output(
        raw, [0, offset], [offset], 1, offset, offset, ["r"], "token_ids", async_chunk=False
    )
    (row,) = native.client_output(inter)
    wire = _roundtrip(
        OmniEngineCoreOutputs(
            outputs=[OmniEngineCoreOutput(request_id="r", new_token_ids=[], finish_reason=None, multimodal_output=row)]
        )
    )
    return unflatten_payload(wire.outputs[0].multimodal_output)


@pytest.mark.parametrize("restart", [None, 0, 1, 3])
def test_glm_image_runner_prefill_decode_and_abort(two_request_ar_runner, native, monkeypatch, restart):
    from functools import partial

    import numpy as np

    from vllm_omni.data_entry_keys import unflatten_payload
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    stages, specs = _resolved("glm_image")
    _, workers, _ = _source(stages[0], specs[0], monkeypatch)
    worker = workers[0].model_runner
    ar = two_request_ar_runner
    scheduled, state = _runner_step(ar, monkeypatch, worker)
    ar.encoder_cache, _ = _encode(worker, (("a", 2, 2, 0), ("b", 2, 2, 10)), None)
    ar.model = worker.get_model()
    ar._native_glm_images = worker._native_glm_images
    assert ar.model._prior_token_cache is None
    # Use the installed wrapper's actual forward, OmniOutput creation and
    # unwrapping. Only the language model kernel and sampler are synthetic.
    ar.model.model = MagicMock(side_effect=lambda **kwargs: (torch.zeros(len(kwargs["positions"]), 2), None))
    ar.model_state.model = ar.model
    ar.model_state.have_multimodal_outputs = True
    ar.model_state.postprocess_model_output = partial(OmniModelState.postprocess_model_output, ar.model_state)
    ar._forward_context = lambda *args, **kwargs: ExitStack()
    ar.use_aux_hidden_state_outputs = False
    ar.req_states.req_id_to_index = {"r": 0}
    batch = state.input_batch
    batch.req_ids, batch.num_reqs = ["r"], 1
    batch.idx_mapping = torch.tensor([0])
    batch.is_padding = False
    wire = uuid4().hex

    def step(start, count):
        scheduled.scheduled_new_reqs = [] if start else [SimpleNamespace(req_id="r", external_req_id=wire)]
        scheduled.num_scheduled_tokens = {"r": count}
        scheduled.total_num_scheduled_tokens = count
        batch.num_tokens = batch.num_tokens_after_padding = count
        batch.positions = torch.arange(start, start + count)
        batch.seq_lens = torch.tensor([start + count])
        batch.query_start_loc = torch.tensor([0, count])
        batch.query_start_loc_np = np.array([0, count], dtype=np.int32)
        batch.num_scheduled_tokens = np.array([count], dtype=np.int32)
        batch.num_computed_tokens_np = np.array([start], dtype=np.int32)
        ar._dispatch_batch_descriptor.return_value = (
            SimpleNamespace(num_tokens=count, cg_mode=runner.CUDAGraphMode.NONE, num_active_loras=0),
            None,
        )
        ar._prepare_mm_inputs.return_value = (torch.zeros(count), None, None)
        sampler = steps.SamplerOutput(torch.tensor([[1]]), None, None, torch.ones(1, dtype=torch.long), torch.zeros(1))
        ar.sample.return_value = (sampler, sampler.num_sampled, sampler.num_rejected)
        assert ar.execute_model(scheduled) is None
        output = ar.sample_tokens(None).get_output()
        assert output.omni_connector_output is None
        return output.multimodal_outputs

    first = unflatten_payload(step(0, 5)[0])["ids"]
    if restart is not None:
        scheduled.scheduled_new_reqs = []
        scheduled.num_scheduled_tokens = {}
        scheduled.total_num_scheduled_tokens = 0
        scheduled.preempted_req_ids = {"r"}
        assert ar.execute_model(scheduled) is None
        scheduled.preempted_req_ids = set()
        repeated = step(restart, 5 - restart)
        if restart <= 1:
            # Replay the first prior even when the scheduler discarded
            # the original output while it was in flight.
            replay = unflatten_payload(repeated[0])["ids"]
            for field in ("prior_image", "prior_frames"):
                torch.testing.assert_close(replay[field], first[field])
        else:
            assert not repeated or not repeated[0]
    second = unflatten_payload(step(5, 4)[0])["ids"]
    for position, fields in enumerate((first, second)):
        assert fields["prior_frames"].shape == (1, 51)
        assert fields["prior_frames"][0, 0] == position
        assert fields["prior_frames"][0, 3:19].tolist() == list(bytes.fromhex(wire))
        assert fields["prior_image"].numel() == 16
        assert fields["prior_image"][0] == 10 * position
    decoded = step(9, 1)
    assert not decoded or not decoded[0]
    assert ar.model.model.call_count == (3 if restart is None else 4)
    scheduled.num_scheduled_tokens = {}
    scheduled.total_num_scheduled_tokens = 0
    scheduled.discarded_req_ids = scheduled.finished_req_ids = {"r"}
    assert ar.execute_model(scheduled) is None
    ar.model_state.remove_request.assert_called_with(0)
    assert "prior_image" not in ar._native_glm_images.collect(ar.encoder_cache, batch, {})["ids"]
