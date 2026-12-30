# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise the resolved TP source graphs with a CPU model and rank-local test doubles."""

from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from tests.worker import test_rust_full as full
from tests.worker import test_rust_ming_audio as ming
from tests.worker import test_rust_request_handoff as bridge
from tests.worker import test_rust_sender as sender
from tests.worker import test_rust_sender_output as copies
from tests.worker import test_rust_stage_topology as graph
from tests.worker import test_rust_token_routes as tokens
from vllm_omni.core.sched.output import OmniChunkRecvHandle, OmniNewRequestData
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.request import OmniRequest
from vllm_omni.worker.rust_full import RustFullDataPlane, verify_rust_full_stages

native = sender.native
two_request_ar_runner = bridge.two_request_ar_runner
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PROFILES = {
    "ming3_audio_flash": "bailing_moe_v3_audio",
    "step_audio_2": "step_audio_2",
    "step_audio_2_async_chunk": "step_audio_2",
    "step_audio_2_base": "step_audio_2",
    "step_audio_2_think": "step_audio_2_think",
    "minicpmo_4_5_8x4090": "minicpmo_4_5",
    "minicpmo_5_5_audio": "minicpmo_5_5_audio",
}


def _configs(profile, asynchronous, *, atomic=False):
    local, transfer = graph._stages(PROFILES[profile], file=profile + ".yaml")
    for provider in transfer.connectors.values():
        provider.extra["atomic_chunk_shm"] = atomic
    configs = graph._project(local, transfer)
    for cfg, stage in zip(configs, local, strict=True):
        cfg.kv_transfer_config = None
        cfg.cache_config = stage.cache_config
        cfg.model_config.engine_output_type = stage.engine_output_type
        cfg.parallel_config.tensor_parallel_size = stage.parallel_config.tensor_parallel_size
        cfg.parallel_config.data_parallel_size = 1
        cfg.parallel_config.prefill_context_parallel_size = 1
        cfg.scheduler_config.async_scheduling = asynchronous
    return local, configs


def _simulate(monkeypatch, stack, cfg):
    width = cfg.parallel_config.tensor_parallel_size
    workers = []
    executor = MagicMock(spec=MultiprocExecutor)
    executor.vllm_config = cfg
    executor.parallel_config = cfg.parallel_config
    executor.world_size = executor.local_world_size = width
    executor.output_rank = MultiprocExecutor._get_output_rank(executor)

    def rank_context(mp, rank):
        group = SimpleNamespace(rank=rank, rank_in_group=rank, world_size=width, ranks=list(range(width)))
        mp.setattr("vllm.distributed.get_tp_group", lambda: group)

    monkeypatch.setattr(bridge.runner.GPUModelRunner, "__init__", full._init_cpu_runner)
    for rank in range(width):
        with monkeypatch.context() as mp:
            rank_context(mp, rank)
            runner = bridge.OmniARModelRunner(cfg)
        stack.callback(runner._omni_data_plane.close)
        workers.append(SimpleNamespace(model_runner=runner))

    def dispatch(method, timeout):
        reports = []
        for rank, worker in enumerate(workers):
            with monkeypatch.context() as mp:
                rank_context(mp, rank)
                reports.append(method(worker))
        return reports

    executor.collective_rpc.side_effect = dispatch
    return executor, workers


def _deployment(profile, asynchronous, stack, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: ming.ref._Tokenizer())
    local, configs = _configs(profile, asynchronous, atomic=asynchronous)
    executor, workers = _simulate(monkeypatch, stack, configs[0])
    sender.start(executor)
    reports = executor.collective_rpc(bridge.OmniWorkerMixin.get_omni_connector_coverage, timeout=2)
    source = SimpleNamespace(
        stage_type="llm",
        stage_client=graph.init.extract_stage_metadata_from_omni_stage_config(local[0]),
        stage_vllm_config=configs[0],
        live_replica_ids=lambda: [0],
        collective_rpc=AsyncMock(return_value=reports),
    )
    peers, pools = graph._open(local[1:], configs[1:], stack)
    return local, workers, peers, [source, *pools]


def _admission(rid, stream, resumable):
    if resumable:
        from tests.worker.test_rust_minicpm_language import _duplex_admission

        return _duplex_admission(rid, stream, 1)
    prompt = {"prompt_token_ids": [1, 2, 3, 4]}
    wire = build_engine_core_request_from_tokens(rid, prompt, SamplingParams(max_tokens=8))
    wire.external_req_id = stream
    req = OmniRequest.from_engine_core_request(wire, block_hasher=None)
    return OmniNewRequestData.from_request(req, (), [1, 2, 3, 4])


def _step(ar, monkeypatch, worker, streams):
    cfg = worker.model_config
    ar._native_output_role = worker._native_output_role
    rank = ar._native_output_role.rank
    step, _ = bridge._runner_step(ar, monkeypatch, worker)
    ar.device = None
    ar.model_state.intermediate_buffer = SimpleNamespace(buffers=[{}, {}])
    source = torch.arange(16, dtype=torch.float32).reshape(8, 2) + rank * 1000
    payload = {
        "latent": source,
        "latent_input_ids": torch.arange(8)[:, None],
        "latent_positions": torch.arange(8)[:, None],
    }
    ar._full_graph_step_output = lambda *args, **kwargs: SimpleNamespace(
        text_hidden_states=source, multimodal_outputs=payload
    )
    ar.model_state.postprocess_model_output = lambda output, *args: (
        output.text_hidden_states,
        output.multimodal_outputs,
    )
    base = ord("A") if cfg.model_stage == "thinker" else tokens.AUDIO + 3
    sampled = torch.tensor([[base], [base + 1]])
    sampler = bridge.steps.SamplerOutput(sampled, None, None, torch.ones(2, dtype=torch.long), torch.zeros(2))
    ar.sample.return_value = sampler, sampler.num_sampled, sampler.num_rejected
    for rid, stream in streams.items():
        step.scheduled_new_reqs.append(_admission(rid, stream, cfg.session_mode == "duplex"))
    if rank:
        for name in ("_retain_multimodal_outputs", "_materialize_native_output", "_reserve_native_data_plane_outputs"):
            setattr(ar, name, ming._forbidden)
        monkeypatch.setattr(bridge.steps.omni_ar_model_runner, "OmniAsyncOutput", ming._forbidden)
    assert ar.execute_model(step) is None
    staged = ar.sample_tokens(None)
    source.fill_(-9)
    ar.postprocess_sampled.assert_called_once()
    return staged, sampled.tolist()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_shipped_tp_output_paths(native, monkeypatch, two_request_ar_runner, profile, asynchronous):
    with ExitStack() as stack:
        local, workers, peers, pools = _deployment(profile, asynchronous, stack, monkeypatch)
        await verify_rust_full_stages(pools, local_stages=local)
        source = workers[0].model_runner._omni_data_plane
        receiver = peers[0]
        streams = {rid: uuid4().hex for rid in ("a", "b")}
        signals: list = []
        if source._transport:
            receiver.set_omni_connector_output_sink(signals.append)
            receiver.register_receivers([OmniChunkRecvHandle(rid, stream) for rid, stream in streams.items()])
        for rank, worker in enumerate(workers):
            runner = worker.model_runner
            plane = runner._omni_data_plane
            with monkeypatch.context() as mp:
                staged, ids = _step(deepcopy(two_request_ar_runner), mp, runner, streams)
            if rank:
                assert staged is None
                assert not hasattr(plane, "_producer") and not hasattr(plane, "_endpoint")
                assert not plane.pumps_alive() and plane.coverage()["execution"] is None
            else:
                assert isinstance(staged, copies.SenderOutput)
                result = copies._worker_result(staged, asynchronous)
                assert result.sampled_token_ids == ids and result.inter_stage_outputs is None
                if not source._transport:
                    assert not hasattr(plane, "_producer") and not plane.pumps_alive()
                    assert result.pooler_output[0]["latent"].tolist() == [[0, 1], [2, 3], [4, 5], [6, 7]]
            runner._prepare_native_data_plane(
                SimpleNamespace(finished_req_ids=set(streams), data_plane_terminal_req_ids={"a"})
            )
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        if source._transport:
            full._until(lambda: bool(signals))
            assert signals[0].chunk_finished_req_ids == {"a"}
            assert not signals[0].permanent_recv_failures
            packet = receiver.pop_local_stage_payload("a")
            if profile == "ming3_audio_flash":
                assert packet["additional_information"]["ming_text_fragments"] == ["A."]
            else:
                assert packet["codes"]["audio"].flatten().tolist() == [3]
            assert source.coverage()["endpoint"]["sent"] == 1
            assert receiver.coverage()["endpoint"]["received"] == 1
            receiver.abort_requests(set(streams))
        else:
            assert not source.coverage()["providers"]
        assert all(not any(peer.coverage()["tripwires"]["counts"].values()) for peer in peers)


@pytest.mark.parametrize("name", ["step_audio_2_async_chunk", "minicpmo_4_5_8x4090"])
@pytest.mark.parametrize("fault", ["width", "pp", "dp", "receiver", "undeclared", "provider", "rank", "active"])
def test_tp_config_fails_before_any_endpoint(native, monkeypatch, name, fault):
    _, configs = _configs(name, False)
    cfg = configs[1 if fault == "receiver" else 0]
    spec = cfg.model_config.stage_connector_config
    pc = cfg.parallel_config
    group = SimpleNamespace(
        world_size=pc.tensor_parallel_size, ranks=list(range(pc.tensor_parallel_size)), rank=0, rank_in_group=0
    )
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: group)
    monkeypatch.setattr(native, "Endpoint", ming._forbidden)
    if fault == "width":
        pc.tensor_parallel_size = 3
    elif fault == "pp":
        pc.pipeline_parallel_size = 2
    elif fault == "dp":
        pc.data_parallel_size = 2
    elif fault == "receiver":
        pc.tensor_parallel_size = 2
    elif fault == "undeclared":
        del spec[graph.TOPOLOGY]
    elif fault == "provider":
        spec["name"] = "NixlConnector"
    elif fault == "rank":
        group.rank = group.rank_in_group = False
    elif fault == "active":
        with ExitStack() as stack:
            plane = RustFullDataPlane(cfg, cfg.model_config)
            stack.callback(plane.close)
            with pytest.raises(RuntimeError, match="bind the executor"):
                plane.start()
            assert not plane.pumps_alive()
        return
    with pytest.raises(ValueError):
        RustFullDataPlane(cfg, cfg.model_config)


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["ming3_audio_flash", "minicpmo_4_5_8x4090"])
async def test_check_reports_for_every_source_rank_before_acceptance(native, monkeypatch, profile):
    with ExitStack() as stack:
        local, workers, _, pools = _deployment(profile, False, stack, monkeypatch)
        call = pools[0].collective_rpc
        reports = call.return_value
        assert len(reports) == len(workers)
        assert [r["output_rank"] for r in reports] == [0] * len(reports)
        assert all(r["tripwires"]["enabled"] for r in reports)
        for key, bad in (
            ("rank", 0),
            ("rank", True),
            ("rank", len(reports)),
            ("tp_size", 1),
            ("output_rank", 1),
            ("extension_sha256", "0" * 64),
            ("topology", {}),
            ("pumps", 1),
            ("replica", (0, 0, "a", "b", [1, 1])),
            ("producer", {}),
            ("endpoint", {}),
            ("tripwires", {"enabled": False, "counts": {}}),
            ("owners", reports[0]["owners"]),
        ):
            call.return_value = [*reports[:-1], {**reports[-1], key: bad}]
            with pytest.raises(RuntimeError, match="sender rank|native sender configuration"):
                await verify_rust_full_stages(pools, local_stages=local)
        call.return_value = reports[:-1]
        with pytest.raises(RuntimeError, match="sender rank reports"):
            await verify_rust_full_stages(pools, local_stages=local)
        call.return_value = reports[::-1]
        await verify_rust_full_stages(pools, local_stages=local)


@pytest.mark.parametrize("profile", ["step_audio_2_async_chunk", "ming3_audio_flash"])
@pytest.mark.parametrize("boundary", ["before", "event", "publish"])
def test_aborted_tp_row_is_fenced_during_worker_copy(native, monkeypatch, two_request_ar_runner, profile, boundary):
    """The worker output thread may finish materializing rows after the next scheduling step."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    with ExitStack() as stack:
        _, workers, peers, _ = _deployment(profile, True, stack, monkeypatch)
        runner = workers[0].model_runner
        source = runner._omni_data_plane
        receiver = peers[0]
        streams = {rid: uuid4().hex for rid in ("a", "b")}
        signals: list = []
        receiver.set_omni_connector_output_sink(signals.append)
        receiver.register_receivers([OmniChunkRecvHandle(rid, stream) for rid, stream in streams.items()])
        with monkeypatch.context() as mp:
            staged, _ = _step(two_request_ar_runner, mp, runner, streams)
        entered, proceed = Event(), Event()

        def pause():
            entered.set()
            assert proceed.wait(5)

        if boundary == "publish":
            get_output = staged._output.get_output

            def ready():
                output = get_output()
                pause()
                return output

            staged._output.get_output = ready
        elif boundary == "event":
            staged._output.copy_event.synchronize = pause

        def abort():
            runner._prepare_native_data_plane(SimpleNamespace(finished_req_ids={"b"}, discarded_req_ids={"b"}))

        with ThreadPoolExecutor(max_workers=1) as pool:
            if boundary == "before":
                abort()
            completed = pool.submit(staged.get_output)
            try:
                if boundary != "before":
                    assert entered.wait(5)
                    abort()
            finally:
                proceed.set()
            completed.result(timeout=5)
        source.request_terminal({"a"})
        full._until(lambda: bool(signals))
        assert signals[0].chunk_finished_req_ids == {"a"}
        assert source.coverage()["endpoint"]["sent"] == 1
        assert receiver.pop_local_stage_payload("a") is not None
        assert receiver.pop_local_stage_payload("b") is None
        receiver.abort_requests(set(streams))


@pytest.mark.parametrize("profile", PROFILES)
def test_tp_owner_uses_deployed_cache_settings(native, monkeypatch, profile):
    stages, configs = _configs(profile, False)
    assert configs[0].cache_config.enable_prefix_caching is False
    with ExitStack() as stack:
        monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: ming.ref._Tokenizer())
        executor, workers = _simulate(monkeypatch, stack, configs[0])
        sender.start(executor)
        assert len(workers) == stages[0].parallel_config.tensor_parallel_size
    cfg = configs[0]
    cfg.cache_config.enable_prefix_caching = True
    monkeypatch.setattr(native, "Endpoint", ming._forbidden)
    with pytest.raises(ValueError, match="TP source output"):
        RustFullDataPlane(cfg, cfg.model_config)


def test_mixed_tp4_without_verified_duplex_placement_rejected_at_startup(native, monkeypatch):
    from tests.engine.test_rust_replicas import _plans
    from vllm_omni.worker.rust_replicas import REPLICAS, prepare_replicas

    stages, plans, widths = _plans("minicpmo_4_5", "minicpmo_4_5_8x4090_stage1_replicas.yaml")
    assert stages[0].parallel_config.tensor_parallel_size == 4 and widths[1] > 1
    for plan in plans:
        assert plan.stage_vllm_config is not None
        plan.stage_vllm_config.parallel_config.tensor_parallel_size = stages[
            plan.stage_id
        ].parallel_config.tensor_parallel_size
    monkeypatch.setattr(native, "Endpoint", ming._forbidden)
    with pytest.raises(ValueError, match="TP=PP=DP=1"):
        prepare_replicas(plans, widths)
    assert all(REPLICAS not in plan.stage_vllm_config.model_config.stage_connector_config for plan in plans)


@pytest.mark.parametrize("profile", ["step_audio_2_async_chunk", "ming3_audio_flash"])
@pytest.mark.parametrize("atomic", [False, True])
def test_last_shm_publication_failure_reaches_idle_scheduler(
    native, monkeypatch, two_request_ar_runner, profile, atomic
):
    from vllm.v1.engine import FinishReason

    from tests.worker.test_rust_ming_flash import _scheduler
    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    with ExitStack() as stack:
        _, workers, _, _ = _deployment(profile, atomic, stack, monkeypatch)
        runner = workers[0].model_runner
        plane = runner._omni_data_plane
        cfg = runner.vllm_config
        streams = {k: uuid4().hex for k in ("a", "b")}
        blocker = native.ShmBackend(plane.coverage()["runtime"][2], 0, atomic)
        stack.callback(blocker.close)
        assert blocker.publish(1, f"{streams['a']}_0_0", b"prior")[0] == "published"
        ar = two_request_ar_runner
        with monkeypatch.context() as mp:
            staged, _ = _step(ar, mp, runner, streams)
            result = staged.get_output()
            assert not result.omni_connector_output.permanent_send_failures
            idle = SimpleNamespace(
                total_num_scheduled_tokens=0,
                preempted_req_ids=set(),
                scheduled_new_reqs=[],
                num_scheduled_tokens={},
                finished_req_ids={"a", "b"},
                discarded_req_ids={"b"},
                data_plane_terminal_req_ids={"a"},
            )
            final = ar.execute_model(idle)
            assert set(final.omni_connector_output.permanent_send_failures) == {"a"}
            assert not plane.get_omni_connector_output().permanent_send_failures
        cfg.model_config.max_model_len = 4096
        cfg.use_v2_model_runner = True
        scheduler = _scheduler(cfg, OmniARScheduler)
        scheduler._latest_omni_connector_output = final.omni_connector_output
        scheduler._process_pending_omni_inputs("ar")
        assert set(scheduler._pending_input_timeout_outputs) == {"a"}
        assert scheduler._pending_input_timeout_outputs["a"][1].finish_reason == FinishReason.ERROR
