# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real plan, RPC, EngineCore wire and local SHM ownership boundaries."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from uuid import uuid4

import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from tests.engine.test_orchestrator import FakeStageClient, _build_stage_pools
from tests.worker.test_rust_full import _plane
from tests.worker.test_rust_stage_topology import DEPLOY, _project
from vllm_omni.distributed.omni_connectors.utils.topology import REPLICAS
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine import stage_init_utils as init
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc
from vllm_omni.engine.worker_stream import WorkerStream, admit_samples
from vllm_omni.worker.rust_full import verify_rust_full_stages
from vllm_omni.worker.rust_replicas import check_launch, prepare_replicas

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ACE = ("ace_music_v1_flash", "ace_music_flash_2gpu_2s1.yaml")


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _plans(key=ACE[0], file=ACE[1]):
    from vllm_omni.config import stage_config
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config

    profile = resolve_pipeline_config(key)
    deploy = stage_config._apply_platform_overrides(stage_config.load_deploy_config(DEPLOY / file), "cuda")
    config = VllmOmniConfig.from_pipeline_config(profile, user_deploy_config=deploy)
    stages = [config.stage_by_id(stage.stage_id) for stage in profile.stages]
    transfer = init.load_omni_transfer_config_for_model(key, str(DEPLOY / file), local_stages=stages)
    configs = _project(stages, transfer)
    widths = tuple(stage.runtime_config.num_replicas for stage in stages)
    plans = []
    for stage, cfg, width in zip(stages, configs, widths, strict=True):
        metadata = init.extract_stage_metadata_from_omni_stage_config(stage)
        replicas = [
            init.ReplicaInitPlan(
                i,
                width,
                "local",
                stage,
                metadata,
                {},
                (None, None, None),
                stage_vllm_config=cfg,
                executor_class=UniProcExecutor,
            )
            for i in range(width)
        ]
        plans.append(init.LogicalStageInitPlan(stage.stage_id, stage.stage_id, replicas, metadata, cfg))
    return stages, plans, widths


class _Client(FakeStageClient):
    def __init__(self, cfg, metadata, replica, stack):
        super().__init__()
        self.stage_id = metadata.stage_id
        self.replica_id = replica
        self.custom_process_input_func = metadata.custom_process_input_func
        self.engine_input_source = metadata.engine_input_source
        self.requires_multimodal_data = metadata.requires_multimodal_data
        self.async_chunk_prewarm_payload_func = metadata.async_chunk_prewarm_payload_func
        check_launch(cfg.model_config, self.stage_id, replica)
        self.cfg = cfg
        self.worker = _plane(cfg, stack)
        self.worker.set_omni_connector_output_sink(lambda _: None)
        self.report = self.worker.coverage()

    async def collective_rpc_async(self, method, **kwargs):
        if method == "get_omni_connector_coverage":
            return [self.report]
        return [None]


def _core(peer, monkeypatch, *, window=None, model_instance=None):
    from vllm_omni.engine import stage_engine_core_proc as module

    worker = peer.worker
    config = peer.cfg
    model = config.model_config
    model.architectures = ["fake"]
    model.registry = SimpleNamespace(resolve_model_cls=lambda *_: (SimpleNamespace(), None))
    executor = UniProcExecutor.__new__(UniProcExecutor)
    executor.vllm_config = config
    runner = SimpleNamespace(
        _omni_data_plane=worker, model=SimpleNamespace() if model_instance is None else model_instance
    )
    executor.driver_worker = SimpleNamespace(worker=SimpleNamespace(model_runner=runner))

    def runner_init(self):
        self.vllm_config = config
        self.mm_receiver_cache = self.request_block_hasher = self.prefix_hash_config = None
        config.lora_config = config.watermark_config = None
        config.aux_output_config = SimpleNamespace(object_key_prefix=None)
        self.model_executor = executor
        self.scheduler = SimpleNamespace(enqueue_omni_connector_output=lambda _: None, _window_policy=window)
        self.input_queue = self.output_queue = None

    monkeypatch.setattr(EngineCoreProc, "__init__", runner_init)
    monkeypatch.setattr(module.current_omni_platform, "prepare_stage_engine", lambda: None)
    engine = module.StageEngineCoreProc()
    assert engine._replica_owner is worker._replica_owner
    return engine


def _open(stack, key=ACE[0], file=ACE[1], *, duplex_layout=None):
    stages, plans, widths = _plans(key, file)
    originals = [p.stage_vllm_config for p in plans]
    prepare_replicas(plans, widths, duplex_layout=duplex_layout)
    clients = []
    for plan, base in zip(plans, originals, strict=True):
        assert REPLICAS not in base.model_config.stage_connector_config
        clients.append([_Client(p.stage_vllm_config, p.metadata, p.replica_id, stack) for p in plan.replicas])
    return stages, _build_stage_pools(clients, stage_vllm_configs=[p.stage_vllm_config for p in plans])


def _input(key="r"):
    sample = SamplingParams(max_tokens=4)
    request = build_engine_core_request_from_tokens(request_id=key, prompt={"prompt_token_ids": [5]}, params=sample)
    state = SimpleNamespace(sampling_params_list=[sample] * 3, shm_stream_ids=admit_samples(key), trace=None)
    return state, request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,file",
    [
        ACE,
        ("cosyvoice3", "cosyvoice3_full_response_high_concurrency.yaml"),
        ("moss_tts_local", "moss_tts_local_3npu.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_turn.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_live.yaml"),
        ("minicpmo_5_5_turn", "minicpmo_5_5.yaml"),
        ("cosyvoice3", "cosyvoice3_full_response_high_concurrency_standard.yaml"),
        ("realtime_venus_omni", "realtime_venus_omni_turn.yaml"),
        ("sage_interaction", "sage_interaction_turn.yaml"),
    ],
)
async def test_real_slot_reports_and_shipped_layouts(native, key, file, monkeypatch):
    if key == "minicpmo_5_5_turn":
        monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "turn")
    with ExitStack() as stack:
        stages, pools = _open(stack, key, file)
        await verify_rust_full_stages(pools, local_stages=stages)
        for pool in pools:
            group = pool._replica_group
            assert [o.report() for o in group.owners] == [c.report["replica"] for c in pool.clients]
            assert len(group.owners) == stages[pool.stage_id].runtime_config.num_replicas


@pytest.mark.asyncio
async def test_only_verified_worker_accepts_the_engine_core_request(native, monkeypatch):
    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        pool = pools[1]
        state, request = _input()
        original = request.external_req_id
        assert await pool.submit_initial("r", state, request, pinned_replica_id=1) == 1
        peer = pool.clients[1]
        wire = peer.add_request_calls[0][0]
        assert request.external_req_id == original and request._native_replica is None
        assert wire.request_id == wire.external_req_id == state.shm_stream_ids[0].wire
        packed = _with_packed_prompt(wire)
        msg = MsgpackDecoder(OmniEngineCoreRequest).decode(MsgpackEncoder().encode(packed))
        assert msg._native_replica == wire._native_replica
        assert OmniEngineCoreRequest.from_request(msg)._native_replica is None

        def admit(self, request):
            return SimpleNamespace(), 0

        monkeypatch.setattr(EngineCoreProc, "preprocess_add_request", admit)
        proc = object.__new__(StageEngineCoreProc)
        for wrong in (pools[0].clients[0], pool.clients[0]):
            proc._replica_owner = wrong.worker._replica_owner
            with pytest.raises(ValueError, match="misrouted"):
                proc.preprocess_add_request(msg)
        proc._replica_owner = peer.worker._replica_owner
        scheduler, _ = proc.preprocess_add_request(msg)
        assert scheduler.external_req_id == wire.external_req_id
        assert not hasattr(scheduler, "_native_replica")
        msg.request_id = "r"
        with pytest.raises(ValueError, match="misrouted"):
            proc.preprocess_add_request(msg)
        msg.request_id = wire.request_id
        for bad in (None, (msg.external_req_id, 1, 1, uuid4().hex), (uuid4().hex, *wire._native_replica[1:])):
            msg._native_replica = bad
            with pytest.raises(ValueError, match="misrouted"):
                proc.preprocess_add_request(msg)

        def no_selection(*args, **kwargs):
            pytest.fail("updated a replica route by selecting a new worker")

        monkeypatch.setattr(pool, "select_replica_id", no_selection)
        assert await pool.submit_update("r", state, request) == 1
        assert peer.add_request_calls[1][0]._native_replica == wire._native_replica
        with pytest.raises(ValueError, match="redirect"):
            await pool.submit_update("r", state, request, pinned_replica_id=0)
        clone, _ = _input()
        clone.shm_stream_ids = (WorkerStream("r", state.shm_stream_ids[0].nonce),)
        with pytest.raises(ValueError, match="stale"):
            await pool.submit_update("r", clone, request)
        await pool.abort_requests(["r"])
        assert peer.abort_calls == [[wire.request_id]] and not pool.clients[0].abort_calls
        with pytest.raises(ValueError, match="retired"):
            await pool.submit_update("r", state, request)
        pool.release_binding("r")
        with pytest.raises(ValueError, match="reassign"):
            await pool.submit_initial("r", state, request)


@pytest.mark.parametrize(
    "case", ["width", "tp", "pp", "dp", "distributed", "remote", "provider", "mode", "executor", "cfg", "expand"]
)
def test_unsupported_layout_fails_before_workers_start(native, case):
    stages, plans, widths = _plans()
    config = plans[1].stage_vllm_config
    if case == "width":
        widths = (1, 3)
    elif case in {"tp", "pp", "dp"}:
        axis = {"tp": "tensor", "pp": "pipeline", "dp": "data"}[case]
        setattr(config.parallel_config, axis + "_parallel_size", 2)
    elif case == "executor":
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        plans[1].replicas[1].executor_class = MultiprocExecutor
    elif case == "cfg":
        config.model_config.sampling_extra_args_keys = ("cfg_role",)
    elif case == "expand":
        plans[1].metadata.prompt_expand_func = lambda: None
    elif case == "remote":
        plans[1].replicas[0].launch_mode = "remote"
    elif case == "provider":
        config.model_config.stage_connector_config["extra"]["runtime_links"] = {}
    elif case == "mode":
        config.model_config.stage_connector_config["_rust_full_topology"][0]["async_chunk"] = False
    with pytest.raises(ValueError):
        prepare_replicas(plans, widths, distributed=case == "distributed")
    assert REPLICAS not in config.model_config.stage_connector_config


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "replay", "rank", "stage", "member", "partial", "width", "provider"])
async def test_reports_must_cover_the_exact_physical_layout(native, case):
    with ExitStack() as stack:
        stages, pools = _open(stack)
        first, second = pools[1].clients
        if case == "missing":
            second.report.pop("replica")
        elif case == "replay":
            second.report = first.report
        elif case == "rank":
            second.report["rank"] = 1
        elif case == "stage":
            second.report["replica"] = (0, *second.report["replica"][1:])
        elif case == "member":
            pools[1].clients[1] = None
        elif case == "partial":
            for pool in pools:
                del pool.stage_vllm_config.model_config.stage_connector_config[REPLICAS]
        elif case == "provider":
            second.report["providers"] = {}
        with pytest.raises((ValueError, RuntimeError)):
            await verify_rust_full_stages(pools, local_stages=() if case == "width" else stages)
        assert all(pool._replica_group is None for pool in pools)


def test_private_projection_cannot_be_selected_by_env_or_caller(native, monkeypatch):
    from vllm_omni.distributed.omni_connectors.utils.topology import validate_declarations

    declarations: list[dict[str, object]] = [{REPLICAS: {}}, {"extra": {REPLICAS: {}}}]
    for declaration in declarations:
        with pytest.raises(ValueError, match="topology"):
            validate_declarations({"forged": declaration}, [])
    _, plans, widths = _plans()
    prepare_replicas(plans, widths)
    model = plans[1].replicas[1].stage_vllm_config.model_config
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "0")
    check_launch(model, 1, 1)
    with pytest.raises(ValueError, match="slot"):
        check_launch(model, 1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cancel", "error", "replace"])
async def test_ambiguous_submission_is_fenced_before_reuse(native, failure):
    import asyncio

    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        pool = pools[1]
        state, request = _input()
        started, release = asyncio.Event(), asyncio.Event()

        async def hold(wire):
            started.set()
            await release.wait()
            raise RuntimeError("late rejection")

        pool.clients[1].add_request_async = hold
        first = asyncio.create_task(pool.submit_initial("r", state, request, pinned_replica_id=1))
        await asyncio.wait_for(started.wait(), 5)
        assert pool.get_bound_replica_id("r") == 1
        with pytest.raises(ValueError, match="reassign"):
            await pool.submit_initial("r", state, request, pinned_replica_id=0)
        if failure == "cancel":
            first.cancel()
        if failure == "replace":
            await pool.abort_requests(["r"])
            pool.release_binding("r")
            fresh, _ = _input()
            await pool.submit_initial("r", fresh, request, pinned_replica_id=0)
        release.set()
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else RuntimeError):
            await first
        assert pool.clients[1].abort_calls == [[state.shm_stream_ids[0].wire]] * (2 if failure == "replace" else 1)
        assert not pool.clients[0].abort_calls
        assert pool.get_bound_replica_id("r") == (0 if failure == "replace" else None)
        with pytest.raises(ValueError, match="reassign"):
            await pool.submit_initial("r", state, request, pinned_replica_id=0)


@pytest.mark.asyncio
async def test_restarted_worker_at_same_index_cannot_receive_an_old_update_or_abort(native):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        pool = pools[1]
        state, request = _input()
        await pool.submit_initial("r", state, request, pinned_replica_id=1)
        pool.evict_replica(1)
        with pytest.raises(StageUnavailableError):
            await pool.submit_update("r", state, request)
        restarted = FakeStageClient()
        pool.clients[1] = restarted
        with pytest.raises(StageUnavailableError):
            await pool.submit_update("r", state, request)
        await pool.abort_requests(["r"])
        assert not restarted.add_request_calls and not restarted.abort_calls
        assert not pool.clients[0].add_request_calls and not pool.clients[0].abort_calls


@pytest.mark.asyncio
async def test_replica_loss_closes_one_whole_route_and_prevents_late_prewarm(native):
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.engine.test_orchestrator_error_handling import _build_bare_orchestrator
    from vllm_omni.engine.orchestrator import OrchestratorRequestState

    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        engine, queues = _build_bare_orchestrator(pools)
        for queue in queues:
            stack.callback(queue.close)
        states = {}
        for idx, key in enumerate(["lost", "live", "later"]):
            row, request = _input(key)
            state = OrchestratorRequestState(
                request_id=key,
                shm_stream_ids=row.shm_stream_ids,
                sampling_params_list=row.sampling_params_list,
                final_stage_id=1,
            )
            engine.request_states[key] = states[key] = state
            for pool in pools[: 1 if key == "later" else 2]:
                state.stage_submit_ts[pool.stage_id] = 1
                await pool.submit_initial(key, state, request, pinned_replica_id=idx if pool.stage_id else 0)
        await engine._handle_dead_replica(1, 0, EngineDeadError("lost process"))
        assert queues[1].async_q.get_nowait().request_id == "lost"
        assert set(engine.request_states) == {"live", "later"}
        assert pools[0].clients[0].abort_calls == [[states["lost"].shm_stream_ids[0].wire]]
        assert pools[1].live_replica_ids() == [1]
        assert pools[1].get_bound_replica_id("live") == 1
        await engine._cleanup_request_ids(["later"], abort=True)
        _, request = _input("later")
        with pytest.raises(ValueError, match="retired"):
            await pools[1].submit_initial("later", states["later"], request)
        await engine._cleanup_request_ids(["live"], abort=True)
        assert all(not pool._replica_group.active for pool in pools)


@pytest.mark.asyncio
async def test_duplicate_live_wire_cannot_be_admitted_under_another_request(native):
    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        pool = pools[1]
        state, request = _input()
        await pool.submit_initial("r", state, request, pinned_replica_id=0)
        other, late = _input("other")
        other.shm_stream_ids = (WorkerStream("other", state.shm_stream_ids[0].nonce),)
        with pytest.raises(ValueError, match="reassign"):
            await pool.submit_initial("other", other, late, pinned_replica_id=1)
        assert not pool.clients[1].add_request_calls


@pytest.mark.asyncio
async def test_ace_publishes_before_downstream_selection_and_reuses_ids_on_different_replicas(native, monkeypatch):
    from tests.worker.test_rust_full import _output, _until
    from tests.worker.test_rust_token_routes import MUSIC, _request
    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.engine.serialization import serialize_additional_information

    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        source, target = pools
        tx = source.clients[0].worker
        packets: list[list] = [[], []]
        for slot, peer in enumerate(target.clients):
            peer.worker.set_omni_connector_output_sink(packets[slot].append)
        previous = None
        info = serialize_additional_information({"ace_condition_json": ["{}"]})
        for index, slot in enumerate((1, 0)):
            state, request = _input()
            await source.submit_initial("r", state, request)
            wire = source.clients[0].add_request_calls[-1][0]
            stream = wire.external_req_id
            assert previous != stream
            previous = stream
            tx._replica_owner.check(stream, wire._native_replica)
            source_req = _request(stream, information=info)
            source_req.req_id = wire.request_id
            tx.register_request(source_req)
            out = _output(0)
            out.req_ids = [stream]
            out.sampled_token_ids = [[MUSIC + 3 + index]]
            out.pooler_output = out.inter_stage_outputs = None
            tx.reserve_output(out)
            tx.publish_output(out)
            tx.drain_outputs()
            tx.request_terminal({stream})
            tx.drain_outputs()
            assert tx.coverage()["endpoint"]["sent"] == index + 1

            assert await target.submit_initial("r", state, request, pinned_replica_id=slot) == slot
            peer = target.clients[slot]
            received = peer.add_request_calls[-1][0]
            assert received.external_req_id == stream
            rx = peer.worker
            proc = _core(peer, monkeypatch)
            msg = MsgpackDecoder(OmniEngineCoreRequest).decode(MsgpackEncoder().encode(_with_packed_prompt(received)))
            req, _ = proc.preprocess_add_request(msg)
            scheduler = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
            scheduler.process_pending_chunks([req], [], set(), set())
            [handle] = scheduler.pending_chunk_registrations
            assert handle.request_id == handle.external_req_id == stream
            rx.set_omni_connector_output_sink(packets[slot].append)
            rx.register_receivers(scheduler.pending_chunk_registrations)
            _until(lambda: packets[slot])
            assert packets[slot][0].chunk_finished_req_ids == {stream}
            assert rx.pop_local_stage_payload(stream)["codes"]["audio"].flatten().tolist() == [3 + index]
            assert len(packets[1 - slot]) == index
            rx.abort_requests({stream})
            _until(lambda: all(c.worker.coverage()["quiescent"] for pool in pools for c in pool.clients))
            tx.release_shm_resources([stream])
            for pool in pools:
                pool.release_binding("r")
        assert all(peer.worker.coverage()["endpoint"]["received"] == 1 for peer in target.clients)


@pytest.mark.parametrize("backend,external", [("rust_full", False), ("rust_full", True), ("python", False)])
def test_stage_runtime_enrolls_only_verified_local_deployments(native, monkeypatch, backend, external):
    from vllm_omni.engine import stage_runtime

    stages, plans, widths = _plans()
    runtime = object.__new__(stage_runtime.StageRuntime)
    runtime._stage_configs = stages
    runtime._model = ACE[0]
    runtime._config_path = str(DEPLOY / ACE[1])
    runtime._external_stage_addresses = {} if external else None
    monkeypatch.setattr(stage_runtime, "prepare_engine_environment", lambda: None)
    monkeypatch.setattr(runtime, "_build_logical_stage_init_plans", lambda *_: plans)
    monkeypatch.setattr(runtime, "_validate_mps_topology", lambda *_: None)
    monkeypatch.setattr(runtime, "_validate_native_kv_topology", lambda *_: None)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    if external:
        with pytest.raises(ValueError, match="local"):
            runtime._prepare_stage_plans()
        return
    for plan in runtime._prepare_stage_plans():
        for worker in plan.replicas:
            projection = worker.stage_vllm_config.model_config.stage_connector_config.get(REPLICAS)
            if backend == "rust_full":
                assert tuple(projection["widths"]) == widths
                assert projection["replica"] == worker.replica_id
            else:
                assert projection is None


@pytest.mark.asyncio
async def test_private_stamp_and_reverification_cannot_steal_a_live_binding(native, monkeypatch):
    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        state, request = _input()
        pool = pools[1]
        request._native_replica = (state.shm_stream_ids[0].wire, 1, 0, uuid4().hex)
        with pytest.raises(ValueError, match="reserved"):
            await pool.submit_initial("r", state, request)
        assert not pool._replica_group.active
        request._native_replica = None
        assert await pool.submit_initial("r", state, request, pinned_replica_id=1) == 1
        with pytest.raises(RuntimeError, match="membership"):
            await verify_rust_full_stages(pools, local_stages=stages)
        assert await pool.submit_update("r", state, request) == 1
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
        with pytest.raises(RuntimeError, match="change connector"):
            await pool.submit_update("r", state, request)
        assert len(pool.clients[1].add_request_calls) == 2


@pytest.mark.asyncio
async def test_each_sample_has_a_distinct_wire_on_the_same_replica(native):
    with ExitStack() as stack:
        stages, pools = _open(stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        pool = pools[1]
        state, request = _input()
        state.shm_stream_ids = admit_samples("r", 2)
        request.external_req_id = "r"
        request.sampling_params = state.sampling_params_list[1] = SamplingParams(max_tokens=4, n=2)
        assert await pool.submit_initial("r", state, request, pinned_replica_id=1) == 1
        wires = [wire for wire, *_ in pool.clients[1].add_request_calls]
        assert [wire.external_req_id for wire in wires] == [stream.wire for stream in state.shm_stream_ids]
        assert wires[0].external_req_id != wires[1].external_req_id
        for wire in wires:
            pool.clients[1].worker._replica_owner.check(wire.external_req_id, wire._native_replica)
        assert not pool.clients[0].add_request_calls
        await pool.abort_requests(["r"])
        assert pool._replica_group.active["r"].closing
        assert pool.clients[1].abort_calls == [[wire.request_id for wire in wires]]


@pytest.mark.parametrize(
    "key,file",
    [
        ("minicpmo_4_5", "minicpmo_4_5.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_3gpu_stage1_replicas.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_4gpu_stage1_replicas.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_8x4090_stage1_replicas.yaml"),
        ("minicpmo_4_5", "minicpmo_4_5_duplex_h200.yaml"),
        ("realtime_venus_omni", "realtime_venus_omni.yaml"),
        ("sage_interaction", "sage_interaction.yaml"),
    ],
)
def test_unsupported_sessions_rejected_before_worker_launch(native, key, file):
    _, plans, widths = _plans(key, file)
    with pytest.raises(ValueError, match="duplex replica placement|TP=PP=DP=1|unsupported rust_full replica layout"):
        prepare_replicas(plans, widths)
    assert all(REPLICAS not in p.stage_vllm_config.model_config.stage_connector_config for p in plans)
