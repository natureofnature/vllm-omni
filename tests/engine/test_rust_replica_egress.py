# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A replica output belongs to one admission even after a coroutine yields."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine.test_orchestrator_error_handling import _build_bare_orchestrator
from tests.engine.test_rust_replicas import _input, _open
from vllm_omni.engine.messages import StageSubmissionMessage
from vllm_omni.engine.orchestrator import OrchestratorRequestState
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]


@pytest.fixture
def layout(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    pytest.importorskip("_omni_shm")
    with ExitStack() as stack:
        stages, pools = _open(stack)
        engine, queues = _build_bare_orchestrator(pools)
        for queue in queues:
            stack.callback(queue.close)
        yield stages, pools, engine, queues[1].async_q


async def _admit(layout, key="r", slot=0, *, source=True):
    _, pools, engine, _ = layout
    row, request = _input(key)
    state = OrchestratorRequestState(
        request_id=key,
        shm_stream_ids=row.shm_stream_ids,
        sampling_params_list=row.sampling_params_list,
        final_stage_id=1,
    )
    engine.request_states[key] = state
    for pool in pools[0 if source else 1 :]:
        state.stage_submit_ts[pool.stage_id] = 1
        await pool.submit_initial(key, state, request, pinned_replica_id=slot if pool.stage_id else 0)
    return state


async def _start(layout):
    stages, pools, _, _ = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    return await _admit(layout)


def _message():
    row, request = _input()
    return StageSubmissionMessage(
        type="add_request",
        request_id="r",
        prompt=request,
        original_prompt={"prompt": "new"},
        output_prompt_text=None,
        sampling_params_list=row.sampling_params_list,
        final_stage_id=0,
        preprocess_ms=0.0,
        request_timestamp=0.0,
        enqueue_ts=0.0,
    )


async def test_coalesced_cleanup_retains_admission_across_worker_death_and_reentry(layout):
    _, pools, engine, queue = layout
    state = await _start(layout)
    hold, go = asyncio.Event(), asyncio.Event()
    source = pools[0].clients[0]
    original = source.abort_requests_async

    async def paused(keys):
        await original(keys)
        assert await engine._cleanup_request_ids(["r"], abort=True) == []
        hold.set()
        await go.wait()

    source.abort_requests_async = paused
    first = asyncio.create_task(engine._handle_dead_replica(1, 0, EngineDeadError("lost")))
    await asyncio.wait_for(hold.wait(), 5)
    assert queue.get_nowait().request_id == "r"
    second = asyncio.create_task(engine._cleanup_request_ids(["r"], abort=True))
    waiter = asyncio.create_task(engine._cleanup_request_ids(["r"]))
    await asyncio.sleep(0)
    assert not second.done() and not waiter.done()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await engine._handle_add_request(_message())
    assert queue.get_nowait().status_code == 409
    assert engine.request_states["r"] is state
    assert pools[0]._replica_group.active["r"].closing
    go.set()
    await asyncio.wait_for(asyncio.gather(first, second), 5)
    assert source.abort_calls == [[state.shm_stream_ids[0].wire]]
    assert "r" not in engine.request_states
    await engine._handle_add_request(_message())
    assert engine.request_states["r"] is not state
    assert source.add_request_calls[-1][0].request_id != state.shm_stream_ids[0].wire


async def test_failed_cleanup_retries_only_failed_worker_even_after_leading_waiter_cancel(layout):
    _, pools, engine, _ = layout
    state = await _start(layout)
    first, second = (pool.clients[0] for pool in pools)
    hold, go = asyncio.Event(), asyncio.Event()
    original = second.abort_requests_async
    fail = True

    async def rejected(keys):
        nonlocal fail
        await original(keys)
        if fail:
            hold.set()
            await go.wait()
            fail = False
            raise RuntimeError("abort failed")

    second.abort_requests_async = rejected
    first_waiter = asyncio.create_task(engine._cleanup_request_ids(["r"], abort=True))
    await asyncio.wait_for(hold.wait(), 5)
    second_waiter = asyncio.create_task(engine._cleanup_request_ids(["r"], abort=True))
    await asyncio.sleep(0)
    first_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_waiter
    go.set()
    with pytest.raises(RuntimeError, match="abort failed"):
        await second_waiter
    assert engine.request_states["r"] is state
    assert all(pool._replica_group.active["r"].closing for pool in pools)
    await engine._cleanup_request_ids(["r"])
    assert engine.request_states["r"] is state
    await engine._cleanup_request_ids(["r"], abort=True)
    assert "r" not in engine.request_states
    assert all(not pool._replica_group.active for pool in pools)
    assert len(first.abort_calls) == 1 and len(second.abort_calls) == 2


@pytest.mark.parametrize("late", ["success", "rejection"])
@pytest.mark.parametrize("update", [False, True])
async def test_late_submit_completion_does_not_fail_replacement(layout, late, update):
    stages, pools, engine, queue = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    pool = pools[1]
    row, request = _input()
    engine.request_states["r"] = row
    if update:
        await pool.submit_initial("r", row, request, pinned_replica_id=1)
    method = pool.submit_update if update else pool.submit_initial
    old = row.shm_stream_ids[0].wire
    hold, go = asyncio.Event(), asyncio.Event()
    order = []

    async def abort(ids):
        order.append(("abort", ids))

    pool.clients[1].abort_requests_async = abort

    async def paused(wire):
        hold.set()
        await go.wait()
        order.append(("add", [wire.request_id]))
        if late == "rejection":
            raise EngineDeadError("old")

    pool.clients[1].add_request_async = paused
    initial = asyncio.create_task(
        engine._dispatch_or_fail_request(
            lambda: method("r", row, request, pinned_replica_id=1),
            req_id="r",
            stage_id=1,
            operation="probe",
        )
    )
    await asyncio.wait_for(hold.wait(), 5)
    await pool.abort_requests(["r"])
    pool.release_binding("r")
    new = await _admit(layout)
    go.set()
    assert not await asyncio.wait_for(initial, 5)
    assert queue.empty() and engine.request_states["r"] is new
    assert order == [("abort", [old]), ("add", [old]), ("abort", [old])]
    assert pool.get_bound_replica_id("r") == 0 and not pool.clients[0].abort_calls


async def test_late_abort_cannot_commit_new_processor_state(layout):
    from unittest.mock import Mock

    _, pools, _, _ = layout
    await _start(layout)
    pool = pools[1]
    hold, go = asyncio.Event(), asyncio.Event()

    async def paused(keys):
        hold.set()
        await go.wait()

    pool.clients[0].abort_requests_async = paused
    processor = pool.output_processor
    commit = processor.commit_aborted_request_state = Mock()
    pending = asyncio.create_task(pool.abort_requests(["r"]))
    await asyncio.wait_for(hold.wait(), 5)
    pool.release_binding("r")
    await _admit(layout, slot=1, source=False)
    go.set()
    assert await pending == []
    commit.assert_not_called()
    assert pool.get_bound_replica_id("r") == 1


async def test_per_stage_retirement_does_not_close_another_stage(layout):
    from vllm_omni.engine.messages import TextInputUpdate

    stages, pools, _, _ = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    state, request = _input()
    source, target = pools
    await source.submit_initial("r", state, request)
    source.release_binding("r")
    await target.submit_initial("r", state, request, pinned_replica_id=1)
    assert await target.submit_update("r", state, request) == 1
    with pytest.raises(ValueError, match="reassign"):
        await source.submit_initial("r", state, request)
    received = []

    async def append(update):
        received.append(update)

    target.clients[1].append_text_async = append
    command = TextInputUpdate(request_id="r", token_ids=[3])
    await target.append_text(command)
    assert received[0].request_id == state.shm_stream_ids[0].wire
    assert command.request_id == "r"


async def test_real_engine_core_discovers_verified_runner_owner(layout, monkeypatch):
    from tests.engine.test_rust_replicas import _core

    _, pools, _, _ = layout
    await _start(layout)
    pool = pools[1]
    engine = _core(pool.clients[0], monkeypatch)
    wire = pool.clients[0].add_request_calls[0][0]
    assert engine.preprocess_add_request(wire)[0].request_id == wire.request_id


def _raw(wire, **fields):
    from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs

    item = OmniEngineCoreOutput(request_id=wire, new_token_ids=[8], **fields)
    return OmniEngineCoreOutputs(outputs=[item], finished_requests={wire})


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("event_driven", [False, True])
async def test_old_packets_waiting_in_ready_queue_cannot_mutate_successor(layout, slot, event_driven):
    from unittest.mock import AsyncMock, Mock

    import torch
    from vllm.v1.engine import FinishReason

    from vllm_omni.engine.orchestrator import FIRST_AUDIO_KEY

    _, pools, engine, queue = layout
    first = await _start(layout)
    pool = pools[1]
    old = first.shm_stream_ids[0].wire
    raw = _raw(old, stage_payload=b"old", is_coalesced=True)
    raw.outputs.extend(
        [
            _raw(old, finish_reason=FinishReason.STOP).outputs[0],
            _raw(old, finish_reason=FinishReason.ERROR).outputs[0],
            _raw(old, kv_transfer_params={"kv_error": "old error", "kv_ready": True}).outputs[0],
            _raw(old, multimodal_output={FIRST_AUDIO_KEY: True, "model_outputs": torch.ones(1)}).outputs[0],
            _raw("r", stage_payload=b"untrusted", finish_reason=FinishReason.STOP).outputs[0],
        ]
    )
    raw.scheduler_stats = object()
    old_client = pool.clients[0]
    old_client.get_output_async = AsyncMock(return_value=raw)
    if event_driven:
        parked = await pool.read_llm_raw_output(old_client)
    else:
        parked = await pool.poll_llm_raw_output(0, timeout_s=1)
    assert parked is raw
    await engine._cleanup_request_ids(["r"], abort=True)
    live = await _admit(layout, slot=slot)
    processor = pool.output_processor
    processor.process_outputs = Mock(side_effect=AssertionError("stale output"))
    processor.update_scheduler_stats = Mock()
    terminal: set[str] = set()
    assert await engine._process_llm_stage_outputs(1, 0, parked, terminal) == []
    assert not terminal and not raw.outputs and not raw.finished_requests
    processor.update_scheduler_stats.assert_called_once()
    assert queue.empty() and engine.request_states["r"] is live
    assert not live.finished_stage_ids and not live.pending_upstream_first_audio
    assert "r" not in pool._stage_payloads
    assert pool._replica_group.dropped_outputs == 6


async def test_wrong_replica_cannot_feed_current_uuid_to_shared_processor(layout):
    _, pools, _, _ = layout
    state = await _start(layout)
    pool = pools[1]
    raw = _raw(state.shm_stream_ids[0].wire, stage_payload=b"foreign")
    assert await pool.process_llm_raw_outputs(1, raw) == []
    assert not raw.outputs and not raw.finished_requests
    assert pool._replica_group.misrouted_outputs == 1
    assert "r" not in pool._stage_payloads


async def test_first_audio_reentry_and_held_codec_preserve_their_wire(layout):
    from unittest.mock import Mock

    import torch

    from vllm_omni.engine.orchestrator import FIRST_AUDIO_KEY, FIRST_AUDIO_REQUIRED_KEY

    _, pools, engine, queue = layout
    state = await _start(layout)
    source, target = pools
    source.stage_client.final_output = False
    target.stage_client.final_output = True
    wire = state.shm_stream_ids[0].wire
    first_audio = _raw(wire, multimodal_output={FIRST_AUDIO_KEY: True, "model_outputs": torch.ones(2)})
    later_audio = _raw(wire, multimodal_output={FIRST_AUDIO_REQUIRED_KEY: True, "model_outputs": torch.ones(1)})
    processor = target.output_processor
    processor.process_outputs = Mock(wraps=processor.process_outputs)
    await engine._process_llm_stage_outputs(1, 0, later_audio, set())
    assert state.pending_first_audio_outputs[0][2].request_id == wire
    processor.request_states["r"] = object()
    await engine._process_llm_stage_outputs(0, 0, first_audio, set())
    assert state.upstream_first_audio
    assert not state.pending_first_audio_outputs and not state.pending_upstream_first_audio
    rows = [call.args[0][0] for call in processor.process_outputs.call_args_list]
    assert [row.request_id for row in rows] == ["r", "r"]
    assert [row.multimodal_output["model_outputs"].numel() for row in rows] == [2, 1]
    assert queue.empty()


async def test_live_kv_ids_rehydrate_pooling_and_abort_use_only_wire_at_the_engine_boundary(layout):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.engine.serialization import serialize_additional_information

    _, pools, engine, _ = layout
    state = await _start(layout)
    pool = pools[1]
    processor = pool.output_processor
    wire = state.shm_stream_ids[0].wire
    processor.process_outputs = Mock(return_value=SimpleNamespace(request_outputs=[], reqs_to_abort=["r"]))
    raw = _raw(
        wire,
        is_coalesced=True,
        stage_payload=b"new",
        pooling_output_payload=serialize_additional_information({"meta": {"clock": 4}}),
        kv_transfer_params={"request_id": wire, "remote_request_id": wire, "global_request_id": "shared"},
    )
    await engine._process_llm_stage_outputs(1, 0, raw, set())
    assert raw.finished_requests == {"r"}
    row = processor.process_outputs.call_args.args[0][0]
    assert row.request_id == "r" and row.pooling_output == {"meta.clock": 4}
    assert row.is_coalesced and row.kv_transfer_params == {
        "request_id": "r",
        "remote_request_id": "r",
        "global_request_id": "shared",
    }
    assert pool._stage_payloads == {"r": b"new"}
    assert pool.clients[0].abort_calls == [[wire]]


@pytest.mark.parametrize("step", ["first", "kv", "watermark", "processor_abort"])
async def test_replacement_during_await_fences_each_post_await_mutation(layout, monkeypatch, step):
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm.v1.engine import FinishReason

    from vllm_omni.engine import stage_pool

    _, pools, engine, queue = layout
    state = await _start(layout)
    pool = pools[1]
    wire = state.shm_stream_ids[0].wire
    hold, go = asyncio.Event(), asyncio.Event()
    worker_done = threading.Event()

    async def paused(*_, **__):
        hold.set()
        await go.wait()

    if step == "first":
        monkeypatch.setattr(engine, "_route_upstream_first_audio", paused)
    elif step == "kv":
        monkeypatch.setattr(engine, "_handle_kv_ready_raw_outputs", paused)
    elif step == "watermark":
        loop = asyncio.get_running_loop()

        def watermark(outputs, _):
            assert [o.request_id for o in outputs] == [wire]
            loop.call_soon_threadsafe(hold.set)
            assert worker_done.wait(5)
            return {wire}

        monkeypatch.setattr(stage_pool, "watermark_outputs", watermark)
        pool._watermarkers = {"test": Mock()}
        pool._request_watermarking["r"] = True
        pool._strict_watermarking = True
    else:
        pool.clients[0].abort_requests_async = paused
    processor = pool.output_processor
    processor.process_outputs = Mock(
        return_value=SimpleNamespace(request_outputs=[SimpleNamespace(request_id="r")], reqs_to_abort=["r"])
    )
    terminal: set[str] = set()
    raw = _raw(wire, finish_reason=FinishReason.STOP, stage_payload=b"old")
    task = asyncio.create_task(engine._process_llm_stage_outputs(1, 0, raw, terminal))
    await asyncio.wait_for(hold.wait(), 5)
    pool.release_binding("r")
    newer = await _admit(layout, source=False)
    go.set()
    worker_done.set()
    assert not await asyncio.wait_for(task, 5)
    await engine._finish_raw_terminal_requests(1, 0, terminal)
    assert queue.empty()
    assert engine.request_states["r"] is newer
    assert not newer.finished_stage_ids
    assert "r" not in pool._stage_payloads
    if step != "processor_abort":
        processor.process_outputs.assert_not_called()


@pytest.mark.parametrize("error", ["sample", "kv", "partial"])
async def test_children_have_independent_egress_and_retire_together(layout, error):
    from unittest.mock import Mock

    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import FinishReason

    from vllm_omni.engine.worker_stream import admit_samples

    stages, pools, engine, queue = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    state = OrchestratorRequestState(
        request_id="r",
        final_stage_id=1,
        shm_stream_ids=admit_samples("r", 2),
        sampling_params_list=[SamplingParams(max_tokens=3, n=2)] * 2,
    )
    state.stage_submit_ts[1] = 1
    engine.request_states["r"] = state
    _, request = _input()
    request.external_req_id = "r"
    request.sampling_params = state.sampling_params_list[1]
    pool = pools[1]
    client = pool.clients[0]
    processor = pool.output_processor
    releases = [Mock(), Mock()]
    for p, cb in zip(pools, releases, strict=True):
        p.schedule_release_request_resources = cb
    first, second = [s.wire for s in state.shm_stream_ids]
    if error == "partial":
        original = client.add_request_async

        async def partial(wire):
            if wire.request_id == second:
                raise RuntimeError("did not settle")
            await original(wire)

        client.add_request_async = partial
        with pytest.raises(RuntimeError, match="settle"):
            await pool.submit_initial("r", state, request, pinned_replica_id=0)
        assert len(client.add_request_calls) == 1
        await engine._cleanup_request_ids(["r"], abort=True)
    else:
        await pool.submit_initial("r", state, request, pinned_replica_id=0)
        processor.process_outputs = Mock(wraps=processor.process_outputs)
        raw = _raw(second)
        raw.outputs += _raw(first).outputs
        await engine._process_llm_stage_outputs(1, 0, raw, set())
        rows = processor.process_outputs.call_args.args[0]
        registered = [call[1]["request"].request_id for call in processor.add_request_calls]
        assert [out.request_id for out in rows] == registered[::-1]
        bad = (
            _raw(first, finish_reason=FinishReason.ERROR)
            if error == "sample"
            else _raw(second, kv_transfer_params={"kv_error": "bad lease"})
        )
        await engine._process_llm_stage_outputs(1, 0, bad, set())
        assert queue.get_nowait().request_id == "r"
    assert client.abort_calls == [[first, second]]
    for cb in releases:
        cb.assert_called_once_with([first, second])
    assert not pool._replica_group.by_wire
    fresh = await _admit(layout)
    await engine._process_llm_stage_outputs(1, 0, _raw(second, finish_reason=FinishReason.ERROR), set())
    assert engine.request_states["r"] is fresh and queue.empty()


async def test_unsupported_submission_has_no_side_effect(layout):
    stages, pools, engine, queue = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    with pytest.raises(ValueError, match="duplex"):
        pools[1].bind_worker_request_id("r", "r.g.1")
    msg = _message()
    msg.cfg_companion_ids = {"uncond": "r__cfg_uncond"}
    await engine._handle_add_request(msg)
    assert queue.get_nowait().status_code == 400
    assert not engine.request_states and not pools[0].clients[0].add_request_calls


@pytest.mark.parametrize("via_message", [True, False])
async def test_worker_death_cannot_clean_readmitted_sibling_while_first_abort_waits(layout, via_message):
    stages, pools, engine, _ = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    first = await _admit(layout, "a")
    old = await _admit(layout, "r")
    hold, go = asyncio.Event(), asyncio.Event()
    tx = pools[0].clients[0]
    original = tx.abort_requests_async

    async def pause_first(ids):
        await original(ids)
        if ids == [first.shm_stream_ids[0].wire]:
            hold.set()
            await go.wait()

    tx.abort_requests_async = pause_first
    death = asyncio.create_task(engine._handle_dead_replica(1, 0, EngineDeadError("lost")))
    await asyncio.wait_for(hold.wait(), 5)
    await engine._cleanup_request_ids(["r"], abort=True)
    if via_message:
        await engine._handle_add_request(_message())
    else:
        await _admit(layout, "r", slot=1)
    new = engine.request_states["r"]
    assert new is not old and new.shm_stream_ids != old.shm_stream_ids
    go.set()
    await asyncio.wait_for(death, 5)
    assert engine.request_states.get("r") is new
    assert pools[0]._replica_group.active["r"].streams == new.shm_stream_ids
    assert tx.abort_calls == [[first.shm_stream_ids[0].wire], [old.shm_stream_ids[0].wire]]
    assert not pools[1].clients[1].abort_calls


async def test_explicit_abort_retry_recovers_sibling_prefixes_and_drops_each_watermark_once(layout):
    from unittest.mock import Mock

    from vllm_omni.engine.messages import AbortRequestMessage

    _, pools, engine, _ = layout
    old = await _start(layout)
    peer = await _admit(layout, "s", slot=1)
    a, b = old.shm_stream_ids[0].wire, peer.shm_stream_ids[0].wire
    target = pools[1]
    target.stage_client.final_output = True
    discard = Mock()
    target._watermarkers = {"audio": discard}
    mark = discard.discard_request_state
    commit = target.output_processor.commit_aborted_request_state = Mock()
    second = target.clients[1]
    original = second.abort_requests_async

    async def fail_once(ids):
        await original(ids)
        second.abort_requests_async = original
        raise RuntimeError("transient")

    second.abort_requests_async = fail_once
    await engine._handle_abort(AbortRequestMessage(request_ids=["r", "s"], rpc_id="first"))
    failed = engine.rpc_async_queue.get_nowait()
    assert not failed.success and "transient" in failed.error
    assert set(engine.request_states) == {"r", "s"}
    assert all(v.closing for v in target._replica_group.active.values())
    mark.assert_called_once_with(a)
    commit.assert_called_once_with(["r"], internal=False)
    await engine._handle_abort(AbortRequestMessage(request_ids=["r", "s"], rpc_id="again"))
    complete = engine.rpc_async_queue.get_nowait()
    assert complete.success
    assert [out.request_id for out in complete.abort_outputs] == ["r", "s"]
    assert all(out.finished for out in complete.abort_outputs)
    assert [c.args[0] for c in mark.call_args_list] == [a, b]
    assert [c.args[0] for c in commit.call_args_list] == [["r"], ["s"]]
    assert target.clients[0].abort_calls == [[a]]
    assert second.abort_calls == [[b], [b]]
    assert not engine.request_states and not target._replica_group.active


async def test_handler_cancellation_during_stale_add_withdrawal_stops_reader(layout):
    stages, pools, engine, _ = layout
    await verify_rust_full_stages(pools, local_stages=stages)
    client = pools[0].clients[0]
    sent, release, withdraw = asyncio.Event(), asyncio.Event(), asyncio.Event()
    aborted = []

    async def add(_):
        sent.set()
        await release.wait()

    async def abort(ids):
        aborted.append(ids)
        if len(aborted) == 2:
            withdraw.set()
            await asyncio.Future()

    client.add_request_async = add
    client.abort_requests_async = abort
    reader = asyncio.create_task(engine._request_handler())
    try:
        await engine.request_async_queue.put(_message())
        await asyncio.wait_for(sent.wait(), 5)
        wire = engine.request_states["r"].shm_stream_ids[0].wire
        await engine._cleanup_request_ids(["r"], abort=True)
        release.set()
        await asyncio.wait_for(withdraw.wait(), 5)
        reader.cancel()
        done, _ = await asyncio.wait([reader], timeout=1)
        assert reader in done and reader.cancelled()
        assert aborted == [[wire], [wire]]
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
