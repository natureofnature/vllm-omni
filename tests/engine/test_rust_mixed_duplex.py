# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""One MiniCPM language TP group and four pinned, single-rank Talkers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from tests.engine import test_rust_replica_duplex as sessions
from tests.engine.test_rust_replicas import _plans
from vllm_omni.worker.rust_replicas import REPLICAS, prepare_replicas

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
PROFILE = ("minicpmo_4_5", "minicpmo_4_5_8x4090_stage1_replicas.yaml")


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _project(path):
    stages, plans, widths = _plans(PROFILE[0], path)
    assert widths == (1, 4, 1)
    assert tuple(s.parallel_config.tensor_parallel_size for s in stages) == (4, 1, 1)
    for i, plan in enumerate(plans):
        cfg = plan.stage_vllm_config
        cfg.kv_transfer_config = None
        cfg.cache_config = stages[i].cache_config
        cfg.model_config.engine_output_type = stages[i].engine_output_type
        cfg.parallel_config.tensor_parallel_size = stages[i].parallel_config.tensor_parallel_size
        cfg.parallel_config.prefill_context_parallel_size = 1
        cfg.scheduler_config.async_scheduling = stages[i].scheduler_config.async_scheduling
        if i == 0:
            assert cfg.scheduler_config.async_scheduling is False
    plans[0].replicas[0].executor_class = MultiprocExecutor
    return stages, plans, widths


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "turn",
        "source=1",
        "source=2",
        "middle=2",
        "uni",
        "mp_peer",
        "async",
        "connector",
        "prefix",
        "device",
        "store",
    ],
)
def test_only_verified_four_rank_source_projects_before_any_launch(tmp_path, monkeypatch, change):
    engine, path = sessions._deploy(tmp_path, monkeypatch, *PROFILE)
    _, plans, widths = _project(path)
    cfg = plans[0].stage_vllm_config
    if change.startswith("source="):
        cfg.parallel_config.tensor_parallel_size = int(change[-1])
    if change == "middle=2":
        plans[1].stage_vllm_config.parallel_config.tensor_parallel_size = 2
    if change == "uni":
        plans[0].replicas[0].executor_class = UniProcExecutor
    if change == "mp_peer":
        plans[1].replicas[0].executor_class = MultiprocExecutor
    if change == "async":
        cfg.scheduler_config.async_scheduling = True
    if change == "connector":
        cfg.model_config.stage_connector_config["name"] = "SharedMemoryConnector"
    if change == "device":
        plans[1].stage_vllm_config.model_config.stage_connector_config["name"] = "XgmiConnector"
    if change == "store":
        plans[2].stage_vllm_config.model_config.stage_connector_config["extra"]["runtime_links"] = {}
    if change == "prefix":
        from types import SimpleNamespace

        cfg.cache_config = SimpleNamespace(enable_prefix_caching=True)
    if change == "none":
        prepare_replicas(plans, widths, duplex_layout=engine._native_duplex_layout)
        assert all(REPLICAS in p.stage_vllm_config.model_config.stage_connector_config for p in plans)
    else:
        with pytest.raises(ValueError):
            prepare_replicas(plans, widths, duplex_layout=None if change == "turn" else engine._native_duplex_layout)
        assert all(REPLICAS not in p.stage_vllm_config.model_config.stage_connector_config for p in plans)


def _language_owner(native):
    from uuid import uuid4

    return native.ReplicaOwner(0, 0, uuid4().hex, uuid4().hex, [1, 4, 1], duplex=True)


def _frame(seq=1):
    from uuid import uuid4

    from vllm_omni.core.sched.output import OmniNewRequestData, OmniSchedulerOutput
    from vllm_omni.core.sched.window_policy import WindowOperation
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id

    frame = OmniSchedulerOutput.make_empty()
    for name in ("a", "b", None):
        wire = uuid4().hex
        suffix = duplex_resource_request_id(DuplexFence(name, seq), "stage0") if name else "turn"
        key = f"{wire}.{suffix}"
        new = OmniNewRequestData(
            prompt_token_ids=[3],
            prefill_token_ids=[3],
            mm_features=[],
            block_ids=([3],),
            num_computed_tokens=0,
            sampling_params=None,
            pooling_params=None,
            lora_request=None,
            req_id=key,
            external_req_id=wire,
            resumable=name is not None,
            model_intermediate_buffer={
                "duplex": {
                    "session_id": name,
                    "epoch": seq,
                    "seq": seq,
                    "runtime_config": {},
                    "data_plane": True,
                    "payload": {"type": "text", "text_token_ids": [4]},
                }
            }
            if name
            else None,
        )
        frame.scheduled_new_reqs.append(new)
        frame.num_scheduled_tokens[key] = 1
        if name:
            frame.duplex_carry_ops.append(WindowOperation("hand", name, key))
    frame.total_num_scheduled_tokens = len(frame.scheduled_new_reqs)
    return frame


@pytest.mark.parametrize("field", ["turn", "payload", "nonce", "terminal", "op", "cache", "source", "missing", "slots"])
def test_partial_frame_validation_never_commits(_native, field):
    from copy import deepcopy

    owner = _language_owner(_native)
    reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    assert not hasattr(reader, "stamp") and not hasattr(reader, "ticket")
    frame = _frame()
    ticket = owner.ticket(frame)
    row = frame.scheduled_new_reqs[0]
    assert reader.resource(row.req_id).session_id == "a"
    assert reader.resource(frame.scheduled_new_reqs[-1].req_id) is None
    bad = deepcopy(frame)
    if field == "turn":
        bad.scheduled_new_reqs[0].req_id = row.external_req_id + ".turn"
    elif field == "payload":
        bad.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["epoch"] = 2
    elif field == "nonce":
        reader = _native.ReplicaOwner.frame_reader(*_language_owner(_native).report()[2:4])
    elif field == "terminal":
        bad.data_plane_terminal_req_ids.add(row.req_id)
    elif field == "op":
        bad.duplex_carry_ops[0] = bad.duplex_carry_ops[0]._replace(session_id="b")
    elif field == "cache":
        bad.scheduled_cached_reqs.req_ids.append("not-a-native-key")
    elif field == "source":
        bad.scheduled_new_reqs[0].external_req_id = bad.scheduled_new_reqs[1].external_req_id
    elif field == "slots":
        bad.num_scheduled_tokens[row.req_id] = 2
    with pytest.raises((TypeError, ValueError)):
        reader.read(bad, None if field == "missing" else ticket)
    if field == "nonce":
        reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    assert reader.read(frame, ticket) == ticket[1] and len(ticket[1]) == 32
    reader.commit(ticket[0])
    with pytest.raises(ValueError):
        reader.read(frame, ticket)
    from vllm_omni.core.sched.output import OmniSchedulerOutput

    empty = OmniSchedulerOutput.make_empty()
    next_ticket = owner.ticket(empty)
    assert next_ticket[0] == ticket[0] + 1 and reader.read(empty, next_ticket) == next_ticket[1]


def test_worker_authority_cannot_be_issued_in_engine(_native):
    import os

    reader = _native.ReplicaOwner.frame_reader(*_language_owner(_native).report()[2:4])
    with pytest.raises(RuntimeError, match="worker"):
        reader.watch(None, 0, os.getppid(), os.getpid(), 300)


@pytest.mark.parametrize(
    "fault", ["ok", "missing", "validator", "peer_error", "diverge", "collective", "execute", "sample", "idle"]
)
def test_one_vote_before_any_mutation(_native, monkeypatch, fault):
    from types import SimpleNamespace

    import torch

    from vllm_omni.worker.rust_mixed import _Commands

    calls: list[object] = []

    def arm():
        calls.append("arm")
        return 3

    class Trap(BaseException):
        pass

    owner = _language_owner(_native)
    reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    timer = SimpleNamespace(
        arm=arm,
        success=lambda n: calls.append(("success", n)),
        fail=lambda: calls.append("fail"),
    )
    frame = _frame()
    if fault == "idle":
        from vllm_omni.core.sched.output import OmniSchedulerOutput

        frame = OmniSchedulerOutput.make_empty()
    if fault != "missing":
        frame._mixed_ticket = owner.ticket(frame)
    if fault == "validator":
        frame.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["epoch"] += 1

    def execute(private):
        calls.append("execute")
        if fault == "execute":
            raise Trap()
        if fault != "idle":
            assert private is not frame
            assert private.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["epoch"] == 1
            assert not private.finished_req_ids
        return "done"

    def sample(grammar):
        calls.append("sample")
        if fault == "sample":
            raise Trap()
        return grammar

    group = object()

    def vote(value, op, **kw):
        calls.append("vote")
        assert kw["group"] is group and op == torch.distributed.ReduceOp.MAX
        assert value.shape == (65,) and value.dtype == torch.int32 and value.device.type == "cpu"
        assert value[0].item() == int(fault in ("missing", "validator"))
        if fault == "collective":
            raise RuntimeError("Gloo")
        if fault == "peer_error":
            value[0] = 1
        if fault == "diverge":
            value[1:] = 255
        if fault == "ok":
            frame.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["epoch"] = 7
            frame.finished_req_ids.add("stale")

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    guard = _Commands(reader, timer, group, 0, execute, sample)
    if fault in ("ok", "idle", "sample"):
        assert guard.execute_model(frame) == "done"
        assert calls == ["arm", "vote", "execute", ("success", 3)]
        if fault == "sample":
            with pytest.raises(SystemExit) as exc:
                guard.sample_tokens(None)
            assert exc.value.code and calls[-3:] == ["arm", "sample", "fail"]
        else:
            assert guard.sample_tokens(1) == 1
            assert calls[-3:] == ["arm", "sample", ("success", 3)]
    else:
        with pytest.raises(SystemExit) as exc:
            guard.execute_model(frame)
        assert exc.value.code
        assert calls == ["arm", "vote"] + (["execute"] if fault == "execute" else []) + ["fail"]
        if fault != "execute":
            # No ordinal advance on a rejected vote, including a missing ticket.
            valid = _frame()
            fresh = _native.ReplicaOwner(*owner.report(), duplex=True)
            reader.read(valid, fresh.ticket(valid))


def _simulate_mp(stack, monkeypatch, cfg):
    from types import SimpleNamespace

    import torch.distributed as dist

    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win
    from tests.worker import test_rust_tp_sources as tp
    from vllm_omni.engine.stage_engine_core_proc import _bind_native_data_plane_ready_sink
    from vllm_omni.worker import rust_mixed as mixed
    from vllm_omni.worker.rust_full import _extension

    executor, workers = tp._simulate(monkeypatch, stack, cfg)
    executor.monitor_workers = True
    executor.workers = [SimpleNamespace(rank=i, proc=SimpleNamespace(pid=2100 + i)) for i in range(4)]
    wrappers = [
        SimpleNamespace(worker=w, execute_model=lambda step: step, sample_tokens=lambda arg: arg) for w in workers
    ]
    dispatch = executor.collective_rpc.side_effect
    current = -1

    def startup(method, timeout):
        def invoke(worker):
            nonlocal current
            current = next(i for i, w in enumerate(workers) if w is worker)
            try:
                return method(wrappers[current])
            finally:
                current = -1

        return dispatch(invoke, timeout)

    executor.collective_rpc.side_effect = startup
    starts = []
    native = _extension()
    cls = type(native.ReplicaOwner.frame_reader(*_language_owner(native).report()[2:4]))

    def watch(reader, worker, rank, parent, pid, timeout):
        assert worker is wrappers[rank] and pid == 2100 + rank
        starts.append(rank)
        return SimpleNamespace(arm=lambda: 1, success=lambda n: None, fail=lambda: None)

    with monkeypatch.context() as mp:
        mp.setattr(cls, "watch", watch)
        mp.setattr(dist, "get_rank", lambda: current)
        mp.setattr(dist, "get_world_size", lambda: 4)
        mp.setattr(dist, "new_group", lambda **kw: object())
        mp.setattr(mixed, "os", SimpleNamespace(getpid=lambda: 2100 + current))
        scheduler = win._scheduler()
        assert not _bind_native_data_plane_ready_sink(executor, scheduler)
    assert starts == [0, 1, 2, 3]
    assert all(w.worker.model_runner.model._omni_replica_owner is w.execute_model.__self__.reader for w in wrappers)
    return scheduler, wrappers


def test_verified_rank_reports_and_scheduler_binding(tmp_path, monkeypatch):
    from contextlib import ExitStack

    from vllm_omni.worker.rust_mixed import check_bindings

    engine, path = sessions._deploy(tmp_path, monkeypatch, *PROFILE)
    _, plans, widths = _project(path)
    prepare_replicas(plans, widths, duplex_layout=engine._native_duplex_layout)
    with ExitStack() as stack:
        scheduler, workers = _simulate_mp(stack, monkeypatch, plans[0].replicas[0].stage_vllm_config)
        owner = scheduler._native_mixed_owner
        reports = [w.worker.model_runner._omni_data_plane.coverage() for w in workers]
        assert reports[0]["replica"] == owner.report()
        assert [r["replica"] for r in reports[1:]] == [None] * 3
        check_bindings(reports, owner.report())
        for field in ("missing_owner", "stale", "pid", "extra_owner"):
            bad = [r.copy() for r in reports]
            if field == "missing_owner":
                bad[1].pop("replica")
            if field == "stale":
                bad[2]["mixed"] = (*bad[2]["mixed"][:3], "stale")
            if field == "pid":
                bad[3]["mixed"] = (3, *bad[0]["mixed"][1:])
            if field == "extra_owner":
                bad[1]["replica"] = owner.report()
            with pytest.raises(RuntimeError):
                check_bindings(bad, owner.report())


@asynccontextmanager
async def _mixed_layout(tmp_path, monkeypatch):
    import asyncio
    from contextlib import ExitStack

    from tests.engine import test_rust_replicas as replicas
    from tests.helpers.stage_metadata import stage_metadata_for_client
    from vllm_omni.worker.rust_full import verify_rust_full_stages

    engine, path = sessions._deploy(tmp_path, monkeypatch, *PROFILE, cap=4)
    local, plans, widths = _project(path)
    for p in plans:
        p.stage_vllm_config.model_config.max_model_len = 4096
    prepare_replicas(plans, widths, duplex_layout=engine._native_duplex_layout)
    with ExitStack() as stack:
        source = plans[0].replicas[0]
        sched, workers = _simulate_mp(stack, monkeypatch, source.stage_vllm_config)
        reports = [w.worker.model_runner._omni_data_plane.coverage() for w in workers]
        leader = workers[0].worker.model_runner._omni_data_plane

        class Language(replicas._Client):
            async def collective_rpc_async(self, method, **kwargs):
                if method == "get_omni_connector_coverage":
                    return reports
                return [None] * 4

        with monkeypatch.context() as mp:
            mp.setattr(replicas, "_plane", lambda cfg, stack: leader)
            mp.setattr(leader, "set_omni_connector_output_sink", lambda *_: None)
            client = Language(source.stage_vllm_config, source.metadata, 0, stack)
        peers = [[client]] + [
            [replicas._Client(rep.stage_vllm_config, rep.metadata, rep.replica_id, stack) for rep in plan.replicas]
            for plan in plans[1:]
        ]
        pools = replicas._build_stage_pools(peers, stage_vllm_configs=[p.stage_vllm_config for p in plans])
        pools[0].output_processor.tokenizer = sessions._tokenizer("ABC")
        engine.stage_pools = pools
        await verify_rust_full_stages(pools, local_stages=local)
        rpc: asyncio.Queue = asyncio.Queue()
        actor = engine._create_orchestrator(
            request_async_queue=asyncio.Queue(),
            output_async_queue=asyncio.Queue(),
            rpc_async_queue=rpc,
            stage_pools=pools,
            async_chunk=True,
            stage_metadata=[stage_metadata_for_client(i, p.stage_client) for i, p in enumerate(pools)],
        )
        try:
            yield actor, rpc, pools, client, sched._native_mixed_owner, workers
        finally:
            await actor.session_manager.shutdown()


@pytest.mark.asyncio
async def test_all_four_talkers_stay_pinned_across_appends_and_release(tmp_path, monkeypatch):
    from vllm_omni.core.sched.output import OmniNewRequestData, OmniSchedulerOutput
    from vllm_omni.request import OmniRequest

    async with _mixed_layout(tmp_path, monkeypatch) as (actor, rpc, pools, client, owner, workers):
        sids = ("first", "next", "third", "last")
        bindings: dict[str, int] = {}
        for sid in sids:
            assert (await sessions._session(actor, rpc, session_id=sid)).ok
        for seq in (1, 2):
            frame = OmniSchedulerOutput.make_empty()
            for sid in sids:
                sub = await sessions._append(actor, sid, seq)
                rid = await sessions._speak(actor, sub, seq)
                slot = pools[1].get_bound_replica_id(rid)
                assert bindings.setdefault(sid, slot) == slot
                packet = client.add_request_calls[-1][0]
                owner.check(packet.external_req_id, packet._native_replica)
                req = OmniRequest.from_engine_core_request(packet, block_hasher=None)
                row = OmniNewRequestData.from_request(req, (), [5])
                frame.scheduled_new_reqs.append(row)
                frame.num_scheduled_tokens[row.req_id] = 1
            frame.total_num_scheduled_tokens = 4
            frame._mixed_ticket = owner.ticket(frame)
            _register(workers, frame)
        assert set(bindings.values()) == set(range(4))
        for sid in reversed(sids):
            await sessions._close(actor, rpc, sid)
        assert not actor.request_states and not actor.replica_placement.snapshot()["sessions"]
        assert all(not pool._replica_group.active for pool in pools)


def _language_core(client, owner):
    from types import SimpleNamespace

    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc

    proc = object.__new__(StageEngineCoreProc)
    proc.scheduler = _real_command_scheduler(owner)
    proc._replica_owner = owner
    proc.vllm_config = client.cfg
    proc.vllm_config.lora_config = proc.vllm_config.watermark_config = None
    proc.vllm_config.aux_output_config = SimpleNamespace(object_key_prefix=None)
    proc.mm_receiver_cache = proc.request_block_hasher = proc.prefix_hash_config = None
    return proc


def _register(workers, output):
    from vllm_omni.worker.rust_mixed import _snapshot

    for wrapper in workers:
        reader = wrapper.execute_model.__self__.reader
        private = _snapshot(output)
        reader.read(private, private._mixed_ticket)
        reader.commit(private._mixed_ticket[0])
        # Execute the runner's actual plane registration on every CPU fixture.
        runner = wrapper.worker.model_runner
        assert not runner._omni_data_plane.awaiting_start
        runner._prepare_native_data_plane(private)


@pytest.mark.asyncio
async def test_mixed_preflight_protects_active_sibling_and_scheduler(tmp_path, monkeypatch):
    from copy import copy

    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from tests.engine.test_rust_replica_egress import _message
    from tests.engine.test_rust_replicas import _input
    from vllm_omni.data_entry_keys import ASYNC_CHUNK_PREWARM_NS, RETURN_STAGE_PAYLOAD_KEY
    from vllm_omni.engine import OmniEngineCoreRequest
    from vllm_omni.engine.async_engine_utils import upgrade_to_omni_request
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

    async with _mixed_layout(tmp_path, monkeypatch) as (actor, _, pools, client, owner, workers):
        pool = pools[0]
        proc = _language_core(client, owner)
        scheduler = proc.scheduler
        prefetched: list[object] = []
        proc._early_input_prefetch = prefetched.append
        state, req = _input("good")
        envelope = {"request_id": "good", "global_request_id": ["good"]}
        raw = {
            "model_intermediate_buffer": envelope,
            "additional_information": {"media": {"ref_audio_sr": 24000}, RETURN_STAGE_PAYLOAD_KEY: False},
        }
        valid = upgrade_to_omni_request(req, raw)
        valid.sampling_params.max_tokens = 1
        await pool.submit_initial("good", state, valid, pinned_replica_id=0)
        packet = client.add_request_calls[-1][0]
        decoded = MsgpackDecoder(OmniEngineCoreRequest).decode(MsgpackEncoder().encode(packet))
        admitted, _ = proc.preprocess_add_request(decoded)
        scheduler.add_request(admitted)
        assert prefetched == [envelope]
        for bad in (
            {"model_intermediate_buffer": {"extra": 1}},
            {"model_intermediate_buffer": {"codes": {"audio": [7]}}},
            {"additional_information": {RETURN_STAGE_PAYLOAD_KEY: True}},
            {"additional_information": {ASYNC_CHUNK_PREWARM_NS: {"ref_audio": [7]}}},
            {"additional_information": {ASYNC_CHUNK_PREWARM_NS + ".ref_audio": [7]}},
            {"additional_information": {"_stage_payload_transfer": {"key": "x"}}},
            {"additional_information": {"_stage_payload_transfer.key": "x"}},
        ):
            message = _message()
            message.prompt = upgrade_to_omni_request(message.prompt, bad)
            await actor._handle_add_request(message)
            rejection = actor.output_async_queue.get_nowait()
            assert rejection.request_id == "r" and rejection.status_code == 400 and not rejection.fatal
            assert "worker payloads" in rejection.error
            assert "r" not in actor.request_states and "r" not in pool._replica_group.active
            update = upgrade_to_omni_request(req, bad)
            with pytest.raises(ValueError, match="worker payloads"):
                await pool.submit_update("good", state, update)
            assert client.add_request_calls[-1][0] is packet and not client.abort_calls
            forged = copy(decoded)
            forged.model_intermediate_buffer = update.model_intermediate_buffer
            forged.additional_information = update.additional_information
            with pytest.raises(ValueError, match="worker payloads"):
                proc.preprocess_add_request(forged)
        assert prefetched == [envelope]
        output = scheduler.schedule()
        assert output._mixed_ticket[0] == 0
        assert [row.req_id for row in output.scheduled_new_reqs] == [admitted.request_id]
        _register(workers, output)
        ib = OmniIntermediateBuffer(1)
        ib.add_request(0, output.scheduled_new_reqs[0])
        assert ib.buffers[0]["media"] == {"ref_audio_sr": 24000}
        assert ib.buffers[0]["global_request_id"] == ["good"]
        scheduler.update_from_output(output, ModelRunnerOutput(req_ids=[admitted.request_id], sampled_token_ids=[[7]]))
        assert scheduler.schedule().finished_req_ids == {admitted.request_id}
        assert not scheduler.requests
        pool.release_binding("good")
        assert not pool._replica_group.active


@pytest.mark.asyncio
async def test_mixed_duplex_append_fails_before_replacing_a_live_turn(tmp_path, monkeypatch):
    from copy import copy

    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from vllm_omni.engine import OmniEngineCoreRequest
    from vllm_omni.engine.duplex import intermediate
    from vllm_omni.errors import OmniClientError

    async with _mixed_layout(tmp_path, monkeypatch) as (actor, rpc, _, client, owner, workers):
        assert (await sessions._session(actor, rpc, session_id="a")).ok
        builder = intermediate.build_duplex_append_prompt
        audio = {"type": "audio", "audio": "AAAAAA==", "format": "pcm_f32le", "sample_rate_hz": 16000}

        def nested(depth: int) -> Any:
            # Root at 0, duplex at 1, runtime_config at 2, extra at 3.
            value: Any = "leaf"
            for _ in range(depth - 3):
                value = [value]
            return value

        def with_audio(**kw):
            return builder(**{**kw, "payload": audio, "runtime_config": {"extra": extra}})

        extra = nested(48)
        monkeypatch.setattr(intermediate, "build_duplex_append_prompt", with_audio)
        await sessions._append(actor, "a", 1)
        old = client.add_request_calls[-1][0]
        wire = MsgpackDecoder(OmniEngineCoreRequest).decode(MsgpackEncoder().encode(old))
        proc = _language_core(client, owner)
        admitted, _ = proc.preprocess_add_request(wire)
        proc.scheduler.add_request(admitted)
        for extra in (nested(49), nested(50), object(), {object(): 1}):
            with pytest.raises(OmniClientError, match="mixed control") as rejected:
                await sessions._append(actor, "a", 2)
            assert rejected.value.status_code == 400
            assert client.add_request_calls[-1][0] is old and not client.abort_calls
            forged = copy(wire)
            forged.model_intermediate_buffer = {
                **wire.model_intermediate_buffer,
                "duplex": {**wire.model_intermediate_buffer["duplex"], "runtime_config": {"extra": extra}},
            }
            with pytest.raises(ValueError, match="mixed control"):
                proc.preprocess_add_request(forged)
        frame = proc.scheduler.schedule()
        assert frame._mixed_ticket[0] == 0
        assert frame.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["payload"] == audio
        _register(workers, frame)
        extra = nested(48)
        await sessions._append(actor, "a", 2)
        assert client.add_request_calls[-1][0].request_id == old.request_id
        await sessions._close(actor, rpc, "a")
        assert not actor.request_states


def test_mixed_input_limits_and_shared_media(_native):
    from array import array

    import numpy as np
    import torch
    from PIL import Image
    from vllm.v1.token_buffer import TokenBuffer

    from vllm_omni.worker.rust_mixed import _snapshot

    owner = _language_owner(_native)
    loop: dict[str, Any] = {}
    loop["back"] = [loop]
    shared: list[Any] = [1]
    for _ in range(20):
        shared = [shared, shared]
    for invalid in (loop, {"x": shared}, {"x": [bytes(1 << 20)] * 1025}):
        with pytest.raises(ValueError, match="mixed control"):
            owner.validate_mixed_input(invalid)
    # Siblings may share media. No tensor data can be read on meta, even
    # though this payload's nominal tensor storage exceeds the byte budget.
    video = torch.empty(1 << 30, device="meta")
    clip = [video, np.zeros(1, dtype=np.uint8), Image.new("RGB", (2, 2))]
    payload = {"clips": [clip, clip], "tag": (3, b"ok"), "prefix": TokenBuffer([8]), "ids": array("i", [4])}
    frame = _frame()
    envelope = frame.scheduled_new_reqs[0].model_intermediate_buffer
    envelope["duplex"]["payload"] = payload
    owner.validate_mixed_input(envelope)
    frame._mixed_ticket = owner.ticket(frame)
    private = _snapshot(frame)
    copied = private.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["payload"]
    assert all(a is b for a, b in zip(clip, copied["clips"][0], strict=True))
    assert frame._mixed_ticket[0] == 0
    reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    assert reader.read(private, frame._mixed_ticket) == frame._mixed_ticket[1]


def test_sigterm_after_disarming_keeps_original_exit(_native):
    from types import SimpleNamespace

    from vllm_omni.worker.rust_mixed import _Commands

    calls = []

    def disarm(n):
        calls.append(n)
        if len(calls) == 1:
            raise SystemExit()
        raise RuntimeError("already disarmed")

    guard = _Commands(None, SimpleNamespace(arm=lambda: 3, success=disarm), None, 0, None, lambda _: None)
    with pytest.raises(SystemExit) as stop:
        guard.sample_tokens(None)
    assert stop.value.code is None


@pytest.mark.parametrize(
    "field",
    [
        "computed",
        "output",
        "blocks",
        "new_blocks",
        "num",
        "prefill",
        "replay",
        "owned",
        "closed",
        "window",
        "secondary",
        "cached_metadata",
        "flag",
        "coalesce",
        "discard",
    ],
)
def test_vote_includes_private_position_and_nested_window_state(_native, field):
    import torch

    from vllm_omni.worker.rust_mixed import _snapshot

    owner = _language_owner(_native)
    reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    frame = _frame()
    row = frame.scheduled_new_reqs.pop(0)
    cached = frame.scheduled_cached_reqs
    cached.req_ids = [row.req_id]
    cached.new_block_ids = [([4],)]
    cached.num_computed_tokens = [5]
    cached.num_output_tokens = [3]
    cached.additional_information = {}
    frame.new_block_ids_to_zero = [9]
    new = frame.scheduled_new_reqs[0]
    signal = torch.empty(1, device="meta")
    info = new.model_intermediate_buffer["duplex"]
    info.update(payload={"audio": signal}, stage0_window={"tail_rollback": {"previous_token_ids": [8]}})
    ticket = owner.ticket(frame)
    private = _snapshot(frame)
    assert private.scheduled_new_reqs[0].model_intermediate_buffer["duplex"]["payload"]["audio"] is signal
    if field == "computed":
        cached.num_computed_tokens[0] = 6
    if field == "output":
        cached.num_output_tokens[0] = 4
    if field == "blocks":
        cached.new_block_ids[0][0][0] = 5
    if field == "new_blocks":
        new.block_ids[0][0] = 17
    if field == "num":
        new.num_computed_tokens += 1
    if field == "prefill":
        new.prefill_token_ids[0] += 4
    if field == "replay":
        info["session_window_replay"] = False
    if field == "owned":
        info["session_window_owned"] = False
    if field == "closed":
        info["interruption_turn_closed"] = True
    if field == "window":
        info["stage0_window"]["tail_rollback"]["previous_token_ids"][0] = 99
    if field == "secondary":
        new.additional_information = {"duplex.data_plane": True}
    if field == "cached_metadata":
        cached.additional_information[row.req_id] = {"duplex": {"epoch": 2}}
    if field == "flag":
        frame.skip_drafts = not frame.skip_drafts
    if field == "coalesce":
        frame.new_block_ids_to_zero[0] = 48
    if field == "discard":
        frame.discarded_req_ids.add(row.req_id)
    with pytest.raises((TypeError, ValueError)):
        reader.read(frame, ticket)
    assert reader.read(private, ticket) == ticket[1]


def _real_command_scheduler(owner):
    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win

    scheduler = win._real_scheduler()
    scheduler._window_policy.bind_resource_owner(owner)
    scheduler._native_mixed_owner = owner
    return scheduler


def _production_frames(owner):
    """Generate through the real allocator and scheduler, replacing only model responses."""
    import time

    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win

    sched = _real_command_scheduler(owner)
    session, _, turn = _frame().scheduled_new_reqs
    win._carry(sched).windows["a"] = {
        "units": [dict(unit) for unit in win.CARRIED],
        "previous": [],
        "time": time.monotonic(),
    }

    def add(row):
        request = win.Request(
            request_id=row.req_id,
            prompt_token_ids=[1] * 8,
            sampling_params=win.SamplingParams(max_tokens=4),
            pooling_params=None,
            arrival_time=0.0,
            block_hasher=None,
        )
        request.model_intermediate_buffer = row.model_intermediate_buffer
        request.external_req_id = row.external_req_id
        sched.add_request(request)
        return request

    old = add(session)
    ordinary = add(turn)
    initial = sched.schedule()
    assert [op.kind for op in initial.duplex_carry_ops] == ["hand"]
    assert {r.req_id for r in initial.scheduled_new_reqs} == {old.request_id, ordinary.request_id}
    yield initial
    ids = list(initial.num_scheduled_tokens)
    sched.update_from_output(initial, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[7] for _ in ids]))
    cached = sched.schedule()
    assert set(cached.scheduled_cached_reqs.req_ids) == set(ids)
    yield cached
    sched.finish_requests(ids, RequestStatus.FINISHED_ABORTED)
    terminal = sched.schedule()
    assert terminal.finished_req_ids == set(ids)
    yield terminal
    empty = sched.schedule()
    assert not empty.total_num_scheduled_tokens
    yield empty


def test_real_scheduler_dispatches_once_even_for_no_token_steps(_native):
    from vllm_omni.worker.rust_mixed import _snapshot

    owner = _language_owner(_native)
    reader = _native.ReplicaOwner.frame_reader(*owner.report()[2:4])
    dispatched = []
    for frame in _production_frames(owner):
        serial, proof = frame._mixed_ticket
        assert reader.read(_snapshot(frame), frame._mixed_ticket) == proof
        reader.commit(serial)
        dispatched.append(serial)
    assert dispatched == list(range(4))
