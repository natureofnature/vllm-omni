# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pinned language resources, ordinary turns and independently owned transfer UUIDs."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack

import pytest

from tests.engine.test_duplex_orchestrator import _encode_audio
from tests.engine.test_duplex_orchestrator import _open as _session
from tests.engine.test_rust_replica_egress import _raw
from tests.engine.test_rust_replicas import _open, _plans
from tests.helpers.stage_metadata import stage_metadata_for_client
from tests.worker.test_rust_minicpm_language import _tokenizer, _unit
from tests.worker.test_rust_stage_topology import DEPLOY
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
from vllm_omni.engine.omni_engine_base import OmniEngineBase
from vllm_omni.worker.rust_full import verify_rust_full_stages
from vllm_omni.worker.rust_replicas import Admission

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.asyncio]

PROFILES = [
    ("minicpmo_4_5", "minicpmo_4_5.yaml"),
    ("minicpmo_4_5", "minicpmo_4_5_3gpu_stage1_replicas.yaml"),
    ("minicpmo_4_5", "minicpmo_4_5_4gpu_stage1_replicas.yaml"),
    ("minicpmo_4_5", "minicpmo_4_5_duplex_h200.yaml"),
    ("realtime_venus_omni", "realtime_venus_omni.yaml"),
    ("sage_interaction", "sage_interaction.yaml"),
]


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _deploy(tmp_path, monkeypatch, key, file, *, policy="least_sessions", clients=1, cap=2):
    path = DEPLOY / file
    if policy is not None:
        path = tmp_path / file
        path.write_text(
            f"base_config: {DEPLOY / file}\nduplex_session:\n  max_sessions: 16\n  replica_policy: {policy}\n  max_sessions_per_replica: {cap}\n"
        )
    engine = object.__new__(DuplexOmniEngine)
    engine.pipeline_config = resolve_pipeline_config(key)
    engine.deploy_config = load_deploy_config(path)
    engine._audio_encoder = _encode_audio
    engine._client_config = {"client_count": clients}
    engine.single_stage_mode = False
    engine._single_stage_id_filter = None
    engine.async_chunk = True
    engine.model = key
    engine._validate_deployment()
    engine.stage_configs, _, widths = _plans(key, path)
    launched = []
    monkeypatch.setattr(OmniEngineBase, "_initialize_stages", lambda *args: launched.append(True))
    engine._initialize_stages(60)
    assert launched == [True] and engine._native_duplex_layout == widths
    return engine, path


async def _layout(stack, tmp_path, monkeypatch, key=PROFILES[0][0], file=PROFILES[0][1]):
    engine, path = _deploy(tmp_path, monkeypatch, key, file)
    stages, pools = _open(stack, key, path, duplex_layout=engine._native_duplex_layout)
    for pool in pools:
        pool.stage_vllm_config.model_config.max_model_len = 4096
    pools[0].output_processor.tokenizer = _tokenizer("ABC")
    engine.stage_pools = pools
    await verify_rust_full_stages(pools, local_stages=stages)
    rpc: asyncio.Queue = asyncio.Queue()
    actor = engine._create_orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=rpc,
        stage_pools=pools,
        async_chunk=True,
        stage_metadata=[stage_metadata_for_client(i, p.stage_client) for i, p in enumerate(pools)],
    )
    return actor, rpc


async def _append(actor, sid, seq):
    from vllm_omni.engine.duplex.contracts import DuplexStageSubmission
    from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt

    manager = actor.session_manager
    session = manager.runners[sid].session
    context = manager.ensure_stage_request(session, stage_id=0)
    rid = context.request_id
    prompt = build_duplex_append_prompt(
        request_id=rid,
        fence=context.fence,
        seq=seq,
        turn_seq=1,
        payload={"type": "text", "text_token_ids": [5]},
        final=False,
        session_config={},
        runtime_config={},
        prompt_token_ids=[5],
        model_fields={},
    )
    submission = DuplexStageSubmission(context, prompt, already_submitted=seq > 1)
    await actor.submit(submission)
    session.bind_stage_request(0, rid, fence=context.fence)
    return submission


async def _speak(actor, submission, seq=1):
    rid = submission.context.request_id
    state = actor.request_states[rid]
    prefix = [n for i in range(1, seq) for n in [9304, 64 + i, 9308]]
    ids = [9304, 64 + seq, 9308]
    await actor._forward_to_next_stage_unguarded(
        rid,
        0,
        _unit(ids, prefix=prefix, ledger=prefix + ids, request=rid),
        state,
        is_streaming_session=True,
    )
    return rid


@pytest.mark.parametrize("key,file", PROFILES)
async def test_pinned_residents(tmp_path, monkeypatch, key, file):
    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch, key, file)
        try:
            for sid in ("a", "b"):
                result = await _session(actor, rpc, session_id=sid)
                assert result.ok, result
            owners: dict[tuple[str, int], Admission] = {}
            for seq in range(1, 4):
                for sid in ("a", "b"):
                    submission = await _append(actor, sid, seq)
                    rid = await _speak(actor, submission, seq)
                    for i, pool in enumerate(actor.stage_pools):
                        assert pool.get_bound_replica_id(rid) == actor.replica_placement.route(sid, i)
                        entry = pool._replica_group.active[rid]
                        wire = actor.request_states[rid].shm_stream_ids[0].wire
                        key = wire if i else f"{wire}.{rid}"
                        assert entry.processors == {key: rid}
                        assert owners.setdefault((sid, i), entry) is entry
                        assert owners[sid, i].streams[0] is owners[sid, 0].streams[0]
                        raw = _raw(key)
                        poll = pool._replica_group.accept(pool, entry.owner.replica, raw)
                        assert raw.outputs[0].request_id == rid and raw.finished_requests == {rid}
                        assert poll.hold(raw.outputs[0]).request_id == key
                    session = actor.session_manager.runners[sid].session
                    session.complete_model_turn(session.turn_id)
            for sid in ("a", "b"):
                await _close(actor, rpc, sid)
        finally:
            await actor.session_manager.shutdown()
        assert not actor.request_states
        for pool in actor.stage_pools:
            assert not pool._replica_group.active
            assert not pool._replica_group.by_wire


@pytest.mark.parametrize(
    "policy,clients,reason",
    [(None, 1, "least_sessions"), ("legacy", 1, "least_sessions"), ("least_sessions", 2, "same frontend")],
)
async def test_explicit_placement_before_launch(tmp_path, monkeypatch, policy, clients, reason):
    with pytest.raises(ValueError, match=reason):
        _deploy(tmp_path, monkeypatch, *PROFILES[0], policy=policy, clients=clients)


@pytest.mark.parametrize("auxiliary", [True, False])
async def test_preflight_rejects_nonresident_request_contract(tmp_path, monkeypatch, auxiliary):
    from types import SimpleNamespace

    engine, _ = _deploy(tmp_path, monkeypatch, *PROFILES[0])
    if auxiliary:
        monkeypatch.setattr(engine.plugin, "supports_auxiliary_requests", True)
    else:
        monkeypatch.setattr(
            engine.plugin,
            "deployment_capabilities",
            lambda **kw: SimpleNamespace(supports_core_resumable_request=False),
        )
    with pytest.raises(ValueError, match="resumable"):
        engine._initialize_stages(60)


async def test_verified_language_core_distinguishes_sessions_and_ordinary_turns(tmp_path, monkeypatch):
    from copy import copy
    from uuid import uuid4

    from vllm.v1.engine.core_client import _with_packed_prompt
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from tests.engine.test_rust_replicas import _core, _input
    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win
    from vllm_omni.engine import OmniEngineCoreRequest
    from vllm_omni.engine.duplex.contracts import parse_duplex_resource_request_id
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import duplex_stage0_session_id

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        pool = actor.stage_pools[0]
        peer = pool.clients[0]
        sched = win._scheduler()
        proc = _core(peer, monkeypatch, window=sched._window_policy)
        owner = proc._replica_owner
        assert owner.resource_ids
        try:
            assert (await _session(actor, rpc, session_id="a")).ok
            assert (await _session(actor, rpc, session_id="b")).ok
            submission = await _append(actor, "a", 1)
            rid = submission.context.request_id
            wire = peer.add_request_calls[-1][0]
            assert wire.request_id == f"{wire.external_req_id}.{rid}"
            assert parse_duplex_resource_request_id(wire.request_id) is None
            assert duplex_stage0_session_id(wire.request_id) is None
            assert duplex_stage0_session_id(rid) == "a"
            assert duplex_stage0_session_id(wire.request_id, owner) == "a"
            assert owner.resource(wire.request_id).epoch == submission.context.fence.epoch

            def packed(request):
                return MsgpackDecoder(OmniEngineCoreRequest).decode(
                    MsgpackEncoder().encode(_with_packed_prompt(request))
                )

            scheduled, _ = proc.preprocess_add_request(packed(wire))
            assert (scheduled.request_id, scheduled.external_req_id) == (wire.request_id, wire.external_req_id)
            assert scheduled.model_intermediate_buffer["duplex"]["session_id"] == "a"
            before = actor.replica_placement.snapshot()
            for public in ("client.turn", win._stage0_id("unreserved", 10), wire.request_id):
                state, request = _input(public)
                await pool.submit_initial(public, state, request, pinned_replica_id=0)
                turn = peer.add_request_calls[-1][0]
                assert turn.request_id == f"{state.shm_stream_ids[0].wire}.turn"
                assert owner.resource(turn.request_id) is None
                admitted, _ = proc.preprocess_add_request(packed(turn))
                assert admitted.request_id == turn.request_id
                for source, target in ((wire, turn), (turn, wire)):
                    swapped = copy(source)
                    swapped.request_id = source.external_req_id + "." + target.request_id.partition(".")[2]
                    with pytest.raises(ValueError, match="misrouted"):
                        proc.preprocess_add_request(swapped)
                    swapped._native_replica = owner.stamp(swapped.request_id)
                    with pytest.raises(ValueError, match="duplex append"):
                        proc.preprocess_add_request(swapped)
                await pool.abort_requests([public])
                assert peer.abort_calls[-1] == [turn.request_id]
                pool.release_binding(public)
            assert actor.replica_placement.snapshot() == before
            key = wire.external_req_id
            bad = [
                key,
                rid,
                key.upper() + "." + rid,
                "0" * 32 + "." + rid,
                key + ".turn.x",
                key + ".Turn",
                key + ".",
                key + "." + rid.replace(".stage0", ".stage1"),
                key + "." + rid.replace(".e.", ".e.0"),
                key + ".duplex-s..e.0.r.stage0",
            ]
            for malformed in bad:
                with pytest.raises(ValueError):
                    owner.stamp(malformed)
                with pytest.raises(ValueError):
                    duplex_stage0_session_id(malformed, owner)
                packet = copy(wire)
                packet.request_id = malformed
                packet._native_replica = (malformed, *wire._native_replica[1:])
                with pytest.raises(ValueError):
                    proc.preprocess_add_request(packet)
            packet = copy(wire)
            packet.external_req_id = uuid4().hex
            with pytest.raises(ValueError, match="misrouted"):
                proc.preprocess_add_request(packet)
            packet = copy(wire)
            packet.request_id = key + "." + win._stage0_id("b", submission.context.fence.epoch)
            packet._native_replica = owner.stamp(packet.request_id)
            with pytest.raises(ValueError, match="append does not match"):
                proc.preprocess_add_request(packet)
        finally:
            await actor.session_manager.shutdown()


async def test_keep_hand_restore_and_abort_turns_share_no_window(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from uuid import uuid4

    from tests.engine.test_rust_replicas import _core
    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win

    with ExitStack() as stack:
        actor, _ = await _layout(stack, tmp_path, monkeypatch)
        peer = actor.stage_pools[0].clients[0]
        sched = win._scheduler()
        policy = sched._window_policy
        import torch

        from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
            MiniCPMO45OmniForConditionalGeneration,
        )

        cls = MiniCPMO45OmniForConditionalGeneration
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.thinker = model.model = torch.nn.Linear(1, 1)
        model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(model=None))
        core = _core(peer, monkeypatch, window=policy, model_instance=model)
        helper = model._duplex_data_plane_helper()
        assert helper.stage_model is model
        assert core._replica_owner is model._omni_replica_owner

        def resource(sid, epoch):
            return uuid4().hex + "." + win._stage0_id(sid, epoch)

        old = win._new_request(resource("a", 9))
        old._minicpmo45_window_units = [dict(unit) for unit in win.CARRIED]
        sched.requests[old.request_id] = old
        assert [op.kind for op in win._finish(sched, [old.request_id])] == ["keep"]
        kept = win._kept(sched)["a"]
        for abort, started in ((True, False), (True, True), (False, True)):
            turn = win._new_request(uuid4().hex + ".turn")
            turn._minicpmo45_started = started
            sched.requests[turn.request_id] = turn
            assert policy.prepare_admission(turn, 4096) is None
            policy.snapshot_window(turn)
            if started:
                win._start(sched, turn)
            assert not win._finish(sched, [turn.request_id], aborted=abort)
            assert win._kept(sched) == {"a": kept}
            assert not policy.carry.unstarted and not policy.carry.snapshot_ids and not policy.carry.pending
        nxt = win._new_request(resource("a", 10))
        other = win._new_request(resource("b", 10))
        sched.requests.update({req.request_id: req for req in [nxt, other]})
        ops = policy.on_schedule(
            sched.requests,
            SimpleNamespace(
                finished_req_ids=set(), scheduled_new_reqs=[SimpleNamespace(req_id=r.request_id) for r in (other, nxt)]
            ),
        )
        assert [(op.kind, op.request_id) for op in ops] == [("hand", nxt.request_id)]
        assert nxt._minicpmo45_carried_window is kept
        assert getattr(other, "_minicpmo45_carried_window", None) is None
        source = win._new_request(resource("b", 9))
        win._first_input(source)
        policy.prepare_admission(source, 4096)
        win._start(sched, source)
        source.num_in_flight_tokens = 3
        policy.observe_progress(source)
        policy.before_finish(sched.requests, [source.request_id], aborted=True)
        win._first_input(other)
        policy.prepare_admission(other, 4096)
        ops = policy.on_schedule(
            sched.requests, SimpleNamespace(finished_req_ids={source.request_id}, scheduled_new_reqs=[])
        )
        assert [op.kind for op in ops] == ["keep", "restore"]
        assert (ops[1].source_request_id, ops[1].request_id) == (source.request_id, other.request_id)
        helper._replay_windows = {nxt.request_id: object(), other.request_id: object()}
        model._minicpmo45_duplex_request_sessions = {nxt.request_id: "a"}
        helper._handed_window_units["a"] = (nxt.request_id, object())
        model.on_requests_finished({nxt.request_id})
        assert not helper._handed_window_units and not model._minicpmo45_duplex_request_sessions
        helper._replay_windows[nxt.request_id] = object()
        model.release_session_window("a")
        assert set(helper._replay_windows) == {other.request_id}
        helper.release_session_window("b")
        assert not helper._replay_windows
        for sid in ("a", "b"):
            policy.release_session(sid)
        assert not win._kept(sched)


async def _close(actor, rpc, sid):
    from vllm_omni.engine.duplex.messages import CloseDuplexSessionMessage

    await actor.session_manager.close(CloseDuplexSessionMessage(control_id="stop", session_id=sid, reason="test"))
    assert (await asyncio.wait_for(rpc.get(), 3)).ok


def _delayed(worker_id):
    import torch
    from vllm.v1.engine import FinishReason

    from vllm_omni.engine.orchestrator import FIRST_AUDIO_KEY

    raw = _raw(worker_id, stage_payload=b"old", is_coalesced=True)
    raw.outputs.extend(
        [
            _raw(worker_id, finish_reason=FinishReason.STOP).outputs[0],
            _raw(worker_id, finish_reason=FinishReason.ERROR).outputs[0],
            _raw(worker_id, kv_transfer_params={"kv_error": "old error", "kv_ready": True}).outputs[0],
            _raw(worker_id, multimodal_output={FIRST_AUDIO_KEY: True, "model_outputs": torch.ones(1)}).outputs[0],
        ]
    )
    return raw


@pytest.mark.parametrize("key,file", PROFILES)
async def test_same_logical_resource_after_close_fences_every_channel(tmp_path, monkeypatch, key, file):
    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch, key, file)
        sid = "ℳ.🎧"
        try:
            assert (await _session(actor, rpc, session_id=sid)).ok
            first = await _append(actor, sid, 1)
            rid = await _speak(actor, first)
            old = actor.request_states[rid].shm_stream_ids[0]
            entries = [p._replica_group.active[rid] for p in actor.stage_pools]
            await _close(actor, rpc, sid)
            assert old.admission.closed and rid not in actor.request_states
            with pytest.raises(ValueError, match="live"):
                actor.ensure_request(first.context)
            assert (await _session(actor, rpc, session_id=sid)).ok
            assert await _speak(actor, await _append(actor, sid, 1)) == rid
            live = actor.request_states[rid]
            assert live.shm_stream_ids[0].wire != old.wire
            with pytest.raises(ValueError, match="stale"):
                await actor.submit(first)
            for stage, (pool, entry) in enumerate(zip(actor.stage_pools, entries, strict=True)):
                slot = entry.owner.replica
                worker_id = next(iter(entry.processors))
                assert pool.clients[slot].abort_calls == [[worker_id]]
                assert not old.admission.session.owns(stage, slot)
                successor = pool._replica_group.active[rid]
                for raw_slot in {slot, successor.owner.replica}:
                    raw = _delayed(worker_id)
                    terminal: set[str] = set()
                    assert await actor._process_llm_stage_outputs(stage, raw_slot, raw, terminal) == []
                    assert not raw.outputs and not raw.finished_requests and not terminal
                    assert actor.request_states[rid] is live and not live.finished_stage_ids
                    assert not live.pending_upstream_first_audio and not live.pending_first_audio_outputs
                    assert pool._replica_group.live(pool, successor)
        finally:
            await actor.session_manager.shutdown()


@pytest.mark.parametrize("epoch", [0, 1])
async def test_ordinary_resource_name_survives_rejected_session_open(tmp_path, monkeypatch, epoch):
    from tests.engine.test_rust_replica_egress import _message
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        name = duplex_resource_request_id(DuplexFence("a", epoch), "stage0")
        pool = actor.stage_pools[0]
        msg = _message()
        msg.request_id = msg.prompt.request_id = msg.prompt.external_req_id = name
        await actor._handle_add_request(msg)
        entry = pool._replica_group.active[name]
        assert next(iter(entry.processors)).endswith(".turn")
        try:
            assert not (await _session(actor, rpc, session_id="a")).ok
            assert pool._replica_group.live(pool, entry)
            assert name in actor.request_states
        finally:
            await actor._cleanup_request_ids([name], abort=True)
            await actor.session_manager.shutdown()


async def test_closed_actor_context_cannot_re_register_against_reopened_id(tmp_path, monkeypatch):
    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        try:
            assert (await _session(actor, rpc, session_id="a")).ok
            old = await _append(actor, "a", 1)
            await _close(actor, rpc, "a")
            assert (await _session(actor, rpc, session_id="a")).ok
            from vllm_omni.engine.worker_stream import WorkerStream

            with pytest.raises(ValueError, match="stale"):
                actor.ensure_request(old.context)
            with pytest.raises(ValueError, match="stale"):
                WorkerStream.for_session(old.context, actor.replica_placement)
        finally:
            await actor.session_manager.shutdown()


@pytest.mark.parametrize("key,file", PROFILES)
async def test_barge_in_session_lifetime_and_epoch_advance(tmp_path, monkeypatch, mocker, key, file):
    from tests.engine.test_duplex_orchestrator import _append_audio, _enable_managed_windows, _submit
    from vllm_omni.engine.duplex import commands

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch, key, file)
        sid = "resident"
        pool = _enable_managed_windows(actor, mocker)
        peer = pool.clients[0]
        try:
            assert (await _session(actor, rpc, session_id=sid)).ok
            session = actor.session_manager.get(sid)
            pin = actor.replica_placement.reservation(sid)
            await _submit(actor, _append_audio(), session_id=sid)
            first = peer.add_request_calls[-1][0]
            epoch = session.epoch
            await _submit(actor, commands.BargeIn(), session_id=sid)
            if key == "minicpmo_4_5":
                assert session.epoch == epoch
                assert len(peer.add_request_calls) == 2 and not peer.abort_calls
                second = peer.add_request_calls[-1][0]
                assert second.request_id == first.request_id
                assert second.model_intermediate_buffer["duplex"]["payload"]["duplex_interruption"]
                await _submit(actor, commands.CancelInput(), session_id=sid)
            assert session.epoch > epoch
            assert peer.abort_calls == [[first.request_id]]
            await _submit(actor, _append_audio(), session_id=sid)
            last = peer.add_request_calls[-1][0]
            assert first.external_req_id != last.external_req_id
            assert f".e.{session.epoch}.r.stage0" in last.request_id
            assert actor.replica_placement.reservation(sid) is pin
            await _close(actor, rpc, sid)
            assert not actor._window_replicas
            assert not actor.request_states
        finally:
            await actor.session_manager.shutdown()


@pytest.mark.parametrize("epoch", [0, 1])
async def test_preparing_names_and_external_control_are_symmetric(tmp_path, monkeypatch, epoch):
    from tests.engine.test_rust_replica_egress import _message
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id
    from vllm_omni.engine.messages import AbortRequestMessage

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        rid = duplex_resource_request_id(DuplexFence("x", epoch), "stage0")
        actor._preparing_worker_frames[rid] = incumbent = object()
        before = actor.replica_placement.snapshot()
        assert not (await _session(actor, rpc, session_id="x")).ok
        assert actor._preparing_worker_frames.pop(rid) is incumbent
        assert before == actor.replica_placement.snapshot()
        pending, release = asyncio.Event(), asyncio.Event()
        prepare = actor.plugin.prepare_runtime_config

        async def wait(*args, **kwargs):
            pending.set()
            await release.wait()
            return await prepare(*args, **kwargs)

        monkeypatch.setattr(actor.plugin, "prepare_runtime_config", wait)
        opening = asyncio.create_task(_session(actor, rpc, session_id="x"))
        try:
            await asyncio.wait_for(pending.wait(), 1)
            for phase in ("pending", "live"):
                msg = _message()
                msg.request_id = msg.prompt.request_id = msg.prompt.external_req_id = rid
                await actor._handle_add_request(msg)
                assert actor.output_async_queue.get_nowait().status_code == 409
                await actor._handle_abort(AbortRequestMessage(request_ids=[rid]))
                if phase == "pending":
                    assert actor._reserved_worker_name(rid)
                    release.set()
                    assert (await opening).ok
                else:
                    assert actor._reserved_worker_name(rid)
                    assert (rid in actor.request_states) is (epoch == 0)
            await _close(actor, rpc, "x")
            assert before == actor.replica_placement.snapshot()
        finally:
            release.set()
            await asyncio.gather(opening, return_exceptions=True)
            await actor.session_manager.shutdown()


@pytest.mark.parametrize("barrier", ["rollback", "cleanup"])
async def test_cancelled_open_rollback_keeps_its_pin_until_settlement(tmp_path, monkeypatch, barrier):
    from tests.engine.test_duplex_orchestrator import _open_message

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        manager = actor.session_manager
        before = actor.replica_placement.snapshot()
        pending, release = asyncio.Event(), asyncio.Event()
        captured = []
        result = manager._put_result
        original_cleanup = actor.cleanup

        async def cleanup(*args, **kwargs):
            if barrier == "cleanup":
                pending.set()
                await release.wait()
            return await original_cleanup(*args, **kwargs)

        async def fail(*args, **kwargs):
            if kwargs.get("ok") is True:
                runner = manager.runners["x"]
                session = runner.session
                captured.append((session, runner, session._stage_reservation))
                shutdown = runner.shutdown

                async def stop():
                    await shutdown()
                    if barrier == "rollback":
                        pending.set()
                        await release.wait()

                monkeypatch.setattr(runner, "shutdown", stop)
                raise ValueError("failed open")
            await result(*args, **kwargs)

        monkeypatch.setattr(actor, "cleanup", cleanup)
        monkeypatch.setattr(manager, "_put_result", fail)
        task = asyncio.create_task(manager.open(_open_message(session_id="x")))
        try:
            await asyncio.wait_for(pending.wait(), 3)
            session, runner, pin = captured[0]
            assert actor.owns_session("x", pin)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            monkeypatch.setattr(manager, "_put_result", result)
            assert not (await _session(actor, rpc, session_id="x")).ok
            release.set()
            await manager.reap_expired()
            assert actor.replica_placement.snapshot() == before and not actor.request_states
            assert not manager._closing and not manager._pending_request_cleanups
            assert (await _session(actor, rpc, session_id="x")).ok
            new = await _append(actor, "x", 1)
            owner = new.context.reservation
            assert owner is not pin and actor.owns_session("x", owner)
            await manager._rollback_open("x", session=session, runner=runner, release_reservation=True, reservation=pin)
            for token in (pin, None):
                with pytest.raises(ValueError, match="reservation|stale"):
                    await actor.cleanup([new.context.request_id], abort=True, reservation=token)
                with pytest.raises(ValueError, match="stale"):
                    actor.release_session("x", reservation=token)
            assert new.context.request_id in actor.request_states
            assert actor.owns_session("x", owner)
            await _close(actor, rpc, "x")
            assert actor.replica_placement.snapshot() == before
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await manager.shutdown()


async def test_partial_abort_keeps_reservation_until_reaper_finishes(tmp_path, monkeypatch):
    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        manager = actor.session_manager
        try:
            assert (await _session(actor, rpc, session_id="x")).ok
            first = await _append(actor, "x", 1)
            rid = await _speak(actor, first)
            pin = first.context.reservation
            peers = [p.clients[pin.replicas[p.stage_id]] for p in actor.stage_pools]
            keys = [next(iter(p._replica_group.active[rid].processors)) for p in actor.stage_pools]
            stop = peers[-1].abort_requests_async
            calls = []

            async def reject(ids):
                calls.append(ids)
                if len(calls) == 1:
                    raise OSError("abort failed")
                await stop(ids)

            monkeypatch.setattr(peers[-1], "abort_requests_async", reject)
            await _close(actor, rpc, "x")
            assert actor.owns_session("x", pin) and manager._closing["x"].reservation is pin
            assert calls == [[keys[-1]]]
            assert not (await _session(actor, rpc, session_id="x")).ok
            assert await manager.reap_expired() == 1
            assert not actor.owns_session("x", pin)
            assert calls == [[keys[-1]]] * 2
            assert [p.abort_calls for p in peers] == [[[k]] for k in keys]
            assert not manager._closing and not actor.request_states
            assert (await _session(actor, rpc, session_id="x")).ok
            await _close(actor, rpc, "x")
        finally:
            await manager.shutdown()


@pytest.mark.parametrize("phase", ["idle", "reserved", "sent"])
async def test_replica_loss_retires_only_its_pins(tmp_path, monkeypatch, phase):
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.engine.test_duplex_orchestrator import _settle

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        manager = actor.session_manager
        try:
            for sid in ("x", "y"):
                assert (await _session(actor, rpc, session_id=sid)).ok
                if phase != "idle":
                    first = await _append(actor, sid, 1)
                    if phase == "sent":
                        await _speak(actor, first)
            pin = actor.replica_placement.reservation("x")
            survivor = actor.replica_placement.reservation("y")
            dead = pin.replicas[2]
            assert dead != survivor.replicas[2]
            await actor._handle_dead_replica(2, dead, EngineDeadError("lost"))
            await _settle(actor, session_id="x")
            assert not actor.owns_session("x", pin) and actor.owns_session("y", survivor)
            assert set(manager.runners) == {"y"}
            assert {s.session_id for s in actor.request_states.values()} == {"y"}
            await _append(actor, "y", 1 if phase == "idle" else 2)
            await _close(actor, rpc, "y")
            assert not actor.request_states
            for pool in actor.stage_pools:
                assert not pool._replica_group.active and not pool._replica_group.by_wire
        finally:
            await manager.shutdown()


async def test_shutdown_while_open_waits_for_plugin(tmp_path, monkeypatch):
    from tests.engine.test_duplex_orchestrator import _open_message

    with ExitStack() as stack:
        actor, _ = await _layout(stack, tmp_path, monkeypatch)
        manager = actor.session_manager
        pending = asyncio.Event()

        async def block(*args, **kwargs):
            pending.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(actor.plugin, "prepare_runtime_config", block)
        await actor._dispatch_message(_open_message(session_id="x"))
        await asyncio.wait_for(pending.wait(), 2)
        await asyncio.wait_for(manager.shutdown(), 3)
        assert not actor._preparing_worker_frames
        assert not actor.replica_placement.snapshot()["sessions"]


@pytest.mark.parametrize("outcome", ["late_ok", "dead", "replaced", "closing"])
async def test_suspended_submit_retires_only_the_captured_client(tmp_path, monkeypatch, outcome):
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.engine.test_duplex_orchestrator import _settle

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        manager = actor.session_manager
        source = actor.stage_pools[0]
        peer = source.clients[0]
        first_add = peer.add_request_async
        hold, release = asyncio.Event(), asyncio.Event()
        old_id = []

        async def wait(request):
            old_id.append(request.request_id)
            hold.set()
            await release.wait()
            await first_add(request)
            if outcome != "late_ok":
                raise EngineDeadError("old")

        monkeypatch.setattr(peer, "add_request_async", wait)
        assert (await _session(actor, rpc, session_id="y")).ok
        assert (await _session(actor, rpc, session_id="x")).ok
        task = asyncio.create_task(_append(actor, "x", 1))
        try:
            await asyncio.wait_for(hold.wait(), 2)
            if outcome == "closing":
                stopped, resume = asyncio.Event(), asyncio.Event()
                cleanup = actor.cleanup
                owner = actor.replica_placement.reservation("x")

                async def pause(*args, **kwargs):
                    if kwargs.get("reservation") is owner:
                        stopped.set()
                        await resume.wait()
                    await cleanup(*args, **kwargs)

                monkeypatch.setattr(actor, "cleanup", pause)
                closing = asyncio.create_task(_close(actor, rpc, "x"))
                try:
                    await asyncio.wait_for(stopped.wait(), 2)
                    assert actor.owns_session("x", owner)
                    release.set()
                    with pytest.raises(EngineDeadError):
                        await asyncio.wait_for(task, 3)
                    await _settle(actor, session_id="y")
                    assert not source.is_replica_available(0) and manager.get("y") is None
                finally:
                    resume.set()
                    await asyncio.wait_for(closing, 3)
                return
            await _close(actor, rpc, "x")
            monkeypatch.setattr(peer, "add_request_async", first_add)
            assert (await _session(actor, rpc, session_id="x")).ok
            new = await _append(actor, "x", 1)
            live = source._replica_group.active[new.context.request_id]
            if outcome == "replaced":
                source.clients[0] = object()
            release.set()
            with pytest.raises((ValueError, EngineDeadError)):
                await asyncio.wait_for(task, 3)
            assert old_id in peer.abort_calls and len(old_id) == 1
            if outcome == "dead":
                await _settle(actor, session_id="y")
                assert not manager.runners and not source.is_replica_available(0)
                return
            assert source.is_replica_available(0) and manager.get("y") is not None
            source.clients[0] = peer
            assert source._replica_group.live(source, live)
            assert actor.owns_session("x", new.context.reservation)
            assert manager.get("x") is not None
            await _close(actor, rpc, "x")
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await manager.shutdown()


async def test_reused_explicit_group_issues_a_fresh_reservation():
    from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement

    placement = DuplexReplicaPlacement(
        stage_replica_counts=(1, 1, 2),
        max_sessions_per_replica=2,
        replica_groups=[{0: 0, 1: 0, 2: i} for i in range(2)],
    )
    first = placement.reserve("session")
    placement.release("session")
    placement.reserve("sibling")
    again = placement.reserve("session")
    assert first == again and first is not again
    assert placement.owns("session", again) and not placement.owns("session", first)


async def test_future_epoch_name_is_reserved_across_cancel_and_reopen(tmp_path, monkeypatch):
    from tests.engine.test_duplex_orchestrator import _append_audio, _submit
    from tests.engine.test_rust_replica_egress import _message
    from vllm_omni.engine.duplex import commands
    from vllm_omni.engine.duplex.contracts import DuplexFence, duplex_resource_request_id

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        name = duplex_resource_request_id(DuplexFence("a", 1), "stage0")

        def ordinary():
            msg = _message()
            msg.request_id = msg.prompt.request_id = msg.prompt.external_req_id = name
            return msg

        try:
            assert (await _session(actor, rpc, session_id="a")).ok
            await _submit(actor, _append_audio(), session_id="a")
            await actor._handle_add_request(ordinary())
            assert not actor.output_async_queue.empty() and actor.output_async_queue.get_nowait().status_code == 409
            await _submit(actor, commands.CancelInput(), session_id="a")
            await actor._handle_add_request(ordinary())
            assert not actor.output_async_queue.empty() and actor.output_async_queue.get_nowait().status_code == 409
            await _submit(actor, _append_audio(), session_id="a")
            assert actor.request_states[name].session_owned
            await _close(actor, rpc, "a")
            await actor._handle_add_request(ordinary())
            assert not actor.request_states[name].session_owned
            assert not (await _session(actor, rpc, session_id="a")).ok
            assert actor.request_states[name].shm_stream_ids[0].admission.session is None
            await actor._cleanup_request_ids([name], abort=True)
        finally:
            await actor.session_manager.shutdown()


@pytest.mark.parametrize("kind", ["nested", "flat", "wire", "tuple"])
async def test_only_admitted_append_can_supply_duplex_metadata(tmp_path, monkeypatch, kind):
    from copy import copy
    from types import SimpleNamespace

    from tests.engine.test_rust_replicas import _core, _input
    from tests.model_executor.models.minicpmo_4_5.duplex import test_barge_in_window_carry as win
    from vllm_omni.core.sched.output import OmniNewRequestData
    from vllm_omni.engine.serialization import serialize_additional_information
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    with ExitStack() as stack:
        actor, rpc = await _layout(stack, tmp_path, monkeypatch)
        pool = actor.stage_pools[0]
        peer = pool.clients[0]
        proc = _core(peer, monkeypatch, window=win._scheduler()._window_policy)
        try:
            assert (await _session(actor, rpc, session_id="a")).ok
            await _append(actor, "a", 1)
            resident = peer.add_request_calls[-1][0]
            extra = {"data_plane": True, "session_id": "a", "epoch": 0, "payload": {"type": "text"}}
            shadow = {
                "nested": {"duplex": extra},
                "flat": {f"duplex.{k}": v for k, v in extra.items()},
                "wire": serialize_additional_information({"duplex": extra}),
                "tuple": {("duplex", "session_id"): "a"},
            }[kind]
            state, request = _input("shadow")
            request.additional_information = shadow
            with pytest.raises(ValueError, match="reserved duplex"):
                await pool.submit_initial("shadow", state, request, pinned_replica_id=0)
            assert peer.add_request_calls[-1][0] is resident and not peer.abort_calls
            assert "shadow" not in pool._replica_group.active
            state, request = _input("ordinary")
            media = serialize_additional_information(
                {"media": {"ref_audio_sr": 24000}, "duplex_extra": {"enabled": True}, "meta": {"duplex": 42}}
            )
            request.additional_information = media
            await pool.submit_initial("ordinary", state, request, pinned_replica_id=0)
            ordinary = peer.add_request_calls[-1][0]
            update = copy(request)
            update.additional_information = shadow
            with pytest.raises(ValueError, match="reserved duplex"):
                await pool.submit_update("ordinary", state, update)
            assert peer.add_request_calls[-1][0] is ordinary and not peer.abort_calls
            prefetch: list[object] = []
            proc._early_input_prefetch = prefetch.append
            for extra_input in (
                {"request_id": "wrong"},
                {"duplex.session_id": "a"},
                {"duplex": dict(resident.model_intermediate_buffer["duplex"], epoch=7)},
            ):
                invalid = copy(resident)
                invalid.model_intermediate_buffer = {**resident.model_intermediate_buffer, **extra_input}
                with pytest.raises(ValueError, match="duplex"):
                    proc.preprocess_add_request(invalid)
            duplicate = copy(resident)
            duplicate.additional_information = {"duplex": resident.model_intermediate_buffer["duplex"]}
            with pytest.raises(ValueError, match="reserved duplex"):
                proc.preprocess_add_request(duplicate)
            assert not prefetch
            ib = OmniIntermediateBuffer(1)
            for good in (resident, ordinary):
                before = len(prefetch)
                bad = copy(good)
                bad.additional_information = shadow
                with pytest.raises(ValueError, match="reserved duplex"):
                    proc.preprocess_add_request(bad)
                assert len(prefetch) == before
                good = copy(good)
                good.additional_information = media
                req, _ = proc.preprocess_add_request(good)
                row = OmniNewRequestData.from_request(req, (), [5])
                peer.worker.register_request(row)
                ib.add_request(0, row)
                assert ib.buffers[0]["media"] == {"ref_audio_sr": 24000}
                assert ib.buffers[0]["meta"] == {"duplex": 42}
                assert ib.buffers[0]["duplex_extra"] == {"enabled": True}
                assert ("duplex" in ib.buffers[0]) == (good.request_id == resident.request_id)
                row.additional_information = shadow
                with pytest.raises(ValueError, match="reserved duplex"):
                    peer.worker.register_request(row)
                # A cached update bypasses register_request. The guard precedes
                # GPU state mutation and nested/tuple-key metadata merging.
                runner = object.__new__(OmniGPUModelRunner)
                runner._omni_data_plane = peer.worker
                cached = SimpleNamespace(additional_information={req.request_id: shadow})
                with pytest.raises(ValueError, match="reserved duplex"):
                    runner.update_requests(SimpleNamespace(scheduled_cached_reqs=cached))
                ib.remove_request(0)
                assert not ib.buffers[0] and not ib.req_id_to_index
            assert resident.model_intermediate_buffer in prefetch
            await pool.abort_requests(["ordinary"])
            pool.release_binding("ordinary")
            await _close(actor, rpc, "a")
        finally:
            await actor.session_manager.shutdown()
