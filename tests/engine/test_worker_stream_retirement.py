# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Admission and retirement races across the controller's two dispatch loops."""

import asyncio
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine import test_rust_worker_stream as admissions
from tests.worker import test_rust_default_input as handoff
from vllm_omni.engine.messages import AbortRequestMessage
from vllm_omni.engine.shared_request_queue import SharedRequestQueue

native = handoff.native
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def _flush(orch):
    await asyncio.gather(*(f for pool in orch.stage_pools for f in pool._release_flushers.values()))


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("before_send", [False, True])
async def test_error_abort_and_finish_share_one_worker_retirement(native, monkeypatch, backend, atomic, before_send):
    with ExitStack() as stack:
        local, _, planes, orch, clients = handoff._open(stack, atomic)
        if backend == "rust_full":
            await handoff.verify_rust_full_stages(orch.stage_pools, local_stages=local)
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        state = await handoff._admit(orch)
        client = clients[0]
        first = client.add_request_calls[0][0]
        assert first.request_id == "r" and first.external_req_id
        reached, resume = asyncio.Event(), asyncio.Event()
        send = client.abort_requests_async
        calls = []
        commits = []
        released = []

        def commit(ids, *, internal):
            assert not internal
            commits.append((ids, orch.request_states.get("r") is state))

        monkeypatch.setattr(orch.stage_pools[0].output_processor, "commit_aborted_request_state", commit, raising=False)

        async def pause_once(ids):
            calls.append(ids)
            if before_send and len(calls) == 1:
                reached.set()
                await resume.wait()
            await send(ids)
            if not before_send and len(calls) == 1:
                reached.set()
                await resume.wait()

        monkeypatch.setattr(client, "abort_requests_async", pause_once)
        for c, p in zip(clients, planes, strict=True):

            async def utility(method, ids, plane=p):
                assert method == "omni_release_request_resources"
                released.append((tuple(ids), plane.release_shm_resources(ids)))

            monkeypatch.setattr(c, "call_utility_async", utility, raising=False)
        if backend == "rust_full":
            handoff._publish(planes[1], state, [11])
            bad = handoff._source("r", [11])
            bad.outputs.clear()
            failure = orch._forward_to_next_stage("r", 1, bad, state, src_replica_id=0)
        else:
            failure = orch._fail_request_client_error("r", 2, "bad", status_code=502, release_owners=True)
        output_task = asyncio.create_task(failure)
        try:
            await asyncio.wait_for(reached.wait(), 2)
            assert orch.output_async_queue.get_nowait().status_code == 502
            abort = asyncio.create_task(orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="abort")))
            finish = asyncio.create_task(orch._cleanup_request_ids(["r"]))
            await asyncio.sleep(0)
            assert not abort.done() and not finish.done()
            assert orch.request_states.get("r") is state
            assert calls == [["r"]] and not commits and not released
            await orch._handle_add_request(admissions._add(2))
            assert orch.output_async_queue.get_nowait().status_code == 409
            assert len(client.add_request_calls) == 1
        finally:
            resume.set()
        await asyncio.wait_for(asyncio.gather(output_task, abort, finish), 2)
        assert orch.rpc_async_queue.get_nowait().success
        await _flush(orch)
        assert not orch.request_states and client.abort_calls == [["r"]]
        assert commits == [(["r"], True)] and len(released) == 3
        assert all(ids == (first.external_req_id,) for ids, _ in released)
        fresh = await handoff._admit(orch)
        next_request = client.add_request_calls[-1][0]
        assert next_request.request_id == "r" and next_request.external_req_id != first.external_req_id
        if backend == "rust_full":
            assert sum(n for _, n in released) == 1
            wire = handoff._publish(planes[1], fresh, [17])
            reader = native.ShmBackend(planes[1].coverage()["runtime"][2], 2, atomic)
            stack.callback(reader.close)
            assert Path("/dev/shm", reader.name(f"{wire}_1_0")).exists()
            await orch._forward_to_next_stage("r", 1, handoff._source("r", [17]), fresh)
            assert clients[2].add_request_calls[-1][0].external_req_id == wire
        assert orch.request_states.get("r") is fresh and orch.output_async_queue.empty()


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_abandon_worker_or_finish_sharing(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    await orch._handle_add_request(admissions._add())
    state = orch.request_states["r"]
    shared = orch._shared_requests = SharedRequestQueue(SimpleNamespace())
    shared.active = "r"
    reached, resume = asyncio.Event(), asyncio.Event()

    async def pause(ids):
        reached.set()
        await resume.wait()

    monkeypatch.setattr(clients[0], "abort_requests_async", pause)
    original = asyncio.create_task(orch._cleanup_request_ids(["r"], abort=True))
    await asyncio.wait_for(reached.wait(), 2)
    original.cancel()
    with pytest.raises(asyncio.CancelledError):
        await original
    finish = asyncio.create_task(orch._cleanup_request_ids(["r"]))
    await asyncio.sleep(0)
    assert not finish.done() and orch.request_states["r"] is state and not shared._finished.is_set()
    resume.set()
    await asyncio.wait_for(finish, 2)
    assert not orch.request_states and shared._finished.is_set() and shared._aborted


@pytest.mark.asyncio
async def test_failed_worker_abort_requires_explicit_retry(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    await orch._handle_add_request(admissions._add())
    state = orch.request_states["r"]

    async def fail(ids):
        raise RuntimeError("retry abort")

    with monkeypatch.context() as blocked:
        blocked.setattr(clients[0], "abort_requests_async", fail)
        with pytest.raises(RuntimeError, match="retry abort"):
            await orch._cleanup_request_ids(["r"], abort=True)
    await orch._cleanup_request_ids(["r"])
    assert orch.request_states["r"] is state
    await orch._handle_add_request(admissions._add())
    assert orch.output_async_queue.get_nowait().status_code == 409
    await orch._handle_streaming_update(admissions._add())
    assert len(clients[0].add_request_calls) == 1
    await orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="retry"))
    result = orch.rpc_async_queue.get_nowait()
    assert result.success and len(result.abort_outputs) == 1 and result.abort_outputs[0].finished
    assert "r" not in orch.request_states
    await orch._handle_add_request(admissions._add())
    assert orch.request_states["r"] is not state


@pytest.mark.asyncio
async def test_overlapping_cfg_aborts_capture_companions_before_first_await(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    branch = "r__cfg_uncond"
    admission = uuid4().hex
    await orch._handle_add_request(admissions._add(companion={"uncond": branch}, admission=admission))
    await orch._handle_add_companion(
        admissions.AddCompanionRequestMessage(
            companion_id=branch,
            parent_id="r",
            role="uncond",
            cfg_admission=admission,
            prompt=admissions.FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
            companion_prompt_text=None,
            sampling_params_list=[admissions.SamplingParams(max_tokens=8)],
        )
    )
    assert set(orch.request_states) == {"r", branch}
    reached, resume = asyncio.Event(), asyncio.Event()
    send = orch.output_async_queue.put

    async def paused(error):
        reached.set()
        await resume.wait()
        await send(error)

    monkeypatch.setattr(orch.output_async_queue, "put", paused)
    old = asyncio.create_task(orch._cleanup_request_ids([branch], abort=True))
    await asyncio.wait_for(reached.wait(), 2)
    assert orch._cfg_tracker.get_parent_id(branch) == "r"
    repeat = asyncio.create_task(orch._cleanup_request_ids(["r"], abort=True))
    await asyncio.sleep(0)
    assert not repeat.done() and not clients[0].abort_calls
    resume.set()
    original, other = await asyncio.wait_for(asyncio.gather(old, repeat), 2)
    assert len(original) == 2 and not other
    assert clients[0].abort_calls == [[branch, "r"]]
    assert not orch.request_states and not orch._cfg_tracker.has_companions("r")
    assert orch.output_async_queue.qsize() == 1


@pytest.mark.asyncio
async def test_dead_replica_callback_does_not_join_ancestor(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    await orch._handle_add_request(admissions._add())
    calls = []

    async def report_dead(ids):
        calls.append(ids)
        await orch._handle_dead_replica(0, 0, EngineDeadError("evicted"))

    monkeypatch.setattr(clients[0], "abort_requests_async", report_dead)
    await asyncio.wait_for(orch._cleanup_request_ids(["r"], abort=True), 2)
    assert calls == [["r"]] and not orch.request_states
    assert not orch.stage_pools[0].live_replica_ids()


@pytest.mark.asyncio
async def test_shared_abort_result_and_processor_checkpoint_once(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    await orch._handle_add_request(admissions._add())
    reached, resume = asyncio.Event(), asyncio.Event()

    async def delayed(ids):
        reached.set()
        await resume.wait()

    monkeypatch.setattr(clients[0], "abort_requests_async", delayed)
    first = asyncio.create_task(orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="one")))
    await asyncio.wait_for(reached.wait(), 2)
    second = asyncio.create_task(orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="two")))
    await asyncio.sleep(0)
    resume.set()
    await asyncio.wait_for(asyncio.gather(first, second), 2)
    responses = [orch.rpc_async_queue.get_nowait() for _ in range(2)]
    assert all(r.success for r in responses)
    assert sorted(len(r.abort_outputs or []) for r in responses) == [0, 1]
    assert orch.stage_pools[0].output_processor.abort_calls == [["r"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["owner", "processor", "watermark"])
async def test_worker_abort_checks_ownership_after_each_await(native, monkeypatch, replacement):
    # Simulate an independently evicted engine or processor while the RPC is
    # in flight. The admission gate normally blocks a second ADD until then.
    from vllm_omni.engine.orchestrator import OrchestratorRequestState

    orch, clients = admissions._stages("llm", "llm")
    await orch._handle_add_request(admissions._add(1))
    old = orch.request_states["r"]
    fresh = OrchestratorRequestState(request_id="r", shm_stream_ids=(uuid4().hex,))
    await orch.stage_pools[1].submit_initial("r", old, admissions._add(1).prompt)
    pool = orch.stage_pools[0]
    op = pool.output_processor
    op.request_states["r"] = object()
    commits = []
    discards: list[str] = []
    reached = asyncio.Event()

    def commit(ids, *, internal):
        commits.append(ids)

    monkeypatch.setattr(op, "commit_aborted_request_state", commit, raising=False)
    pool._watermarkers = {"x": SimpleNamespace(discard_request_state=discards.append)}

    async def swap(ids):
        if replacement == "owner":
            orch.request_states["r"] = fresh
        if replacement == "processor":
            op.request_states["r"] = object()
        reached.set()

    monkeypatch.setattr(clients[0], "abort_requests_async", swap)
    async with pool._watermark_lock:
        abort = asyncio.create_task(orch._cleanup_request_ids(["r"], abort=True))
        await asyncio.wait_for(reached.wait(), 2)
        if replacement == "watermark":
            assert not discards and commits == [["r"]]
            orch.request_states["r"] = fresh
    await asyncio.wait_for(abort, 2)
    if replacement != "watermark":
        assert not commits
    if replacement != "processor":
        assert not clients[1].abort_calls and not discards
        assert orch.request_states.get("r") is fresh
        assert all(p.get_bound_replica_id("r") == 0 for p in orch.stage_pools)


@pytest.mark.asyncio
async def test_late_duplex_session_waiter_cannot_unregister_successor(monkeypatch):
    from tests.engine import test_duplex_orchestrator as duplex
    from vllm_omni.engine.orchestrator import OrchestratorRequestState

    orch, _, _, _ = duplex._build()
    manager = orch.session_manager
    manager.register_request("r", "old")
    orch.request_states["r"] = OrchestratorRequestState(request_id="r", shm_stream_ids=(uuid4().hex,))
    fresh = OrchestratorRequestState(request_id="r", shm_stream_ids=(uuid4().hex,))

    def close(*args, **kwargs):
        return {"old": ["r"]}

    async def finalize(keys):
        assert keys == ["old"] and "r" not in orch.request_states
        orch.request_states["r"] = fresh
        manager.register_request("r", "new")

    monkeypatch.setattr(manager, "close_sessions_for_request_ids", close)
    monkeypatch.setattr(manager, "finalize_closed_sessions", finalize)
    await orch._cleanup_request_ids(["r"], abort=True, release_owners=True)
    assert orch.request_states["r"] is fresh and manager._request_index["r"] == "new"
    await manager.shutdown()


@pytest.mark.asyncio
async def test_uncontended_normal_completion_remains_synchronous(native):
    orch, _ = admissions._stages("llm")
    await orch._handle_add_request(admissions._add())
    interleaved = asyncio.Event()
    asyncio.get_running_loop().call_soon(interleaved.set)
    await orch._cleanup_request_ids(["r"])
    assert not interleaved.is_set() and not orch.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_late_release_rpc_targets_only_the_settled_wire(native, monkeypatch, atomic):
    with ExitStack() as stack:
        _, _, planes, orch, clients = handoff._open(stack, atomic)
        state = await handoff._admit(orch)
        tx = planes[1]
        old = handoff._publish(tx, state, [11])
        reached, resume = asyncio.Event(), asyncio.Event()
        released = []

        async def delayed(method, ids):
            assert method == "omni_release_request_resources" and ids == [old]
            reached.set()
            await resume.wait()
            released.append(tx.release_shm_resources(ids))

        monkeypatch.setattr(clients[1], "call_utility_async", delayed, raising=False)
        await orch._cleanup_request_ids(["r"], abort=True)
        await asyncio.wait_for(reached.wait(), 2)
        fresh = await handoff._admit(orch)
        wire = handoff._publish(tx, fresh, [17])
        resume.set()
        await _flush(orch)
        assert released == [1] and wire != old
        reader = native.ShmBackend(tx.coverage()["runtime"][2], 2, atomic)
        stack.callback(reader.close)
        assert not Path("/dev/shm", reader.name(f"{old}_1_0")).exists()
        assert Path("/dev/shm", reader.name(f"{wire}_1_0")).exists()
        assert orch.request_states["r"] is fresh


def _parallel_add(n):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    msg = admissions._add(n=n)
    params = SamplingParams(n=n, max_tokens=8, detokenize=False)
    msg.sampling_params_list = [params]
    msg.prompt = EngineCoreRequest(
        request_id="r",
        external_req_id="r",
        prompt_token_ids=[3],
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=1.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return msg


def _sample_output(processor, name, value, finished=True):
    from vllm.v1.engine import FinishReason

    from vllm_omni.engine import OmniEngineCoreOutput

    return processor.process_outputs(
        [
            OmniEngineCoreOutput(
                request_id=name,
                new_token_ids=[value],
                num_generation_tokens=1,
                finish_reason=FinishReason.STOP if finished else None,
            )
        ]
    ).request_outputs


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("finish", [0, 1, 2])
async def test_surviving_sample_rows_retire_during_engine_abort(native, monkeypatch, atomic, finish):
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    with ExitStack() as stack:
        _, _, planes, orch, clients = handoff._open(stack, atomic)
        processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
        orch.stage_pools[0]._output_processor = processor
        await orch._handle_add_request(_parallel_add(2))
        _sample_output(processor, "0_r", 4, False)
        processor._native_text_metrics_by_request["r"]["vllm_itls_ms"] = [17.0]
        rows = dict(processor.request_states)
        parent = processor.parent_requests["r"]
        sent = clients[0].abort_requests_async

        async def race(ids):
            await sent(ids)
            for i in range(finish):
                _sample_output(processor, f"{i}_r", 11)
            assert len(processor.request_states) == 2 - finish

        monkeypatch.setattr(clients[0], "abort_requests_async", race)
        await orch._cleanup_request_ids(["r"], abort=True)
        assert clients[0].abort_calls == [["0_r", "1_r"]]
        assert not processor.request_states and not processor.external_req_ids
        assert not processor.parent_requests and not parent.child_requests
        assert "r" not in processor._native_text_metrics_by_request

        await orch._handle_add_request(_parallel_add(2))
        assert set(processor.request_states) == {"0_r", "1_r"}
        assert processor.parent_requests["r"] is not parent
        assert all(processor.request_states[k] is not v for k, v in rows.items())
        seen: list[int] = []
        for i in (0, 1):
            for output in _sample_output(processor, f"{i}_r", 17):
                seen.extend(token for piece in output.outputs for token in piece.token_ids)
        assert seen == [17, 17]
        assert not processor._native_text_metrics_by_request["r"]["vllm_itls_ms"]
        assert not processor.request_states and not processor.parent_requests and not processor.external_req_ids
        request = handoff.full._request()
        request.req_id = "1_r"
        request.external_req_id = orch.request_states["r"].shm_stream_ids[1].wire
        tx, rx = planes[1:]
        tx.register_request(request)
        row = handoff.full._output(17)
        row.req_ids = ["1_r"]
        tx.reserve_output(row)
        tx.publish_output(row)
        tx.request_terminal({"1_r"})
        tx.drain_outputs()
        rx.register_receivers([handoff.OmniChunkRecvHandle("1_r", request.external_req_id)])
        handoff.full._until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert rx.recv_full_payload_inputs(None) is not None
        assert list(rx.pop_local_stage_payload("1_r")["codes"]["audio"]) == [17, 27]
        rx.abort_requests({"1_r"})


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_retry_preserves_acknowledged_stage_prefix_and_does_not_abort_twice(native, monkeypatch, n):
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    orch, clients = admissions._stages("llm", "llm")
    for pool, c in zip(orch.stage_pools, clients, strict=True):
        pool._output_processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
        c.final_output = True
    msg = _parallel_add(n)
    await orch._handle_add_request(msg)
    state = orch.request_states["r"]
    state.final_stage_id = 1
    state.final_output_stage_ids = {0, 1}
    state.sampling_params_list *= 2
    await orch.stage_pools[1].submit_initial("r", state, msg.prompt)
    labels = ["r"] if n == 1 else ["0_r", "1_r"]
    for index, pool in enumerate(orch.stage_pools):
        for name in labels:
            _sample_output(pool.output_processor, name, 40 + index, False)

    first, second = clients
    send_first = first.abort_requests_async

    async def finish_first(ids):
        await send_first(ids)
        if n == 2:
            _sample_output(orch.stage_pools[0].output_processor, "0_r", 51)

    monkeypatch.setattr(first, "abort_requests_async", finish_first)
    send_second = second.abort_requests_async

    async def fail_once(ids):
        await send_second(ids)
        if len(second.abort_calls) == 1:
            raise RuntimeError("transient stage 1")

    monkeypatch.setattr(second, "abort_requests_async", fail_once)
    await orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="abort"))
    failed = orch.rpc_async_queue.get_nowait()
    assert not failed.success and "transient stage 1" in failed.error
    assert not orch.stage_pools[0].output_processor.request_states
    assert set(orch.stage_pools[1].output_processor.request_states) == set(labels)
    await orch._handle_abort(AbortRequestMessage(request_ids=["r"], rpc_id="retry"))
    reply = orch.rpc_async_queue.get_nowait()
    assert reply.success and not orch.request_states
    assert first.abort_calls == [labels] and second.abort_calls == [labels, labels]
    assert [out.stage_id for out in reply.abort_outputs] == [0] * n + [1] * n
    assert [out.finished for out in reply.abort_outputs] == [False] * (2 * n - 1) + [True]
    assert [list(out.engine_outputs.outputs[0].token_ids) for out in reply.abort_outputs] == [[40]] * n + [[41]] * n


@pytest.mark.asyncio
async def test_inherited_callback_context_joins_next_admission(native, monkeypatch):
    orch, clients = admissions._stages("llm")
    spawn, trigger, ready, resume = (asyncio.Event() for _ in range(4))
    observers: list[asyncio.Task[None]] = []

    async def observe_later():
        await trigger.wait()
        spawn.set()
        await orch._cleanup_request_ids(["r"])

    async def abort(ids):
        if not observers:
            observers.append(asyncio.create_task(observe_later()))
        else:
            ready.set()
            await resume.wait()

    monkeypatch.setattr(clients[0], "abort_requests_async", abort)
    await orch._handle_add_request(admissions._add())
    await orch._cleanup_request_ids(["r"], abort=True)
    await orch._handle_add_request(admissions._add())
    second = asyncio.create_task(orch._cleanup_request_ids(["r"], abort=True))
    await asyncio.wait_for(ready.wait(), 2)
    trigger.set()
    await asyncio.wait_for(spawn.wait(), 2)
    assert not observers[0].done()
    resume.set()
    await asyncio.wait_for(asyncio.gather(second, *observers), 2)


@pytest.mark.asyncio
async def test_partial_row_replacement_keeps_the_new_parent_and_metrics(native, monkeypatch):
    from vllm.v1.engine.parallel_sampling import ParentRequest

    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    orch, clients = admissions._stages("llm")
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    orch.stage_pools[0]._output_processor = processor
    await orch._handle_add_request(_parallel_add(2))
    old_parent = processor.parent_requests["r"]
    replacement = _parallel_add(2).prompt
    new_parent = ParentRequest(replacement)
    replacement.request_id, replacement.sampling_params = new_parent.get_child_info(0)

    async def replace_one(ids):
        _sample_output(processor, "0_r", 11)
        processor.add_request(replacement, prompt=None, parent_req=new_parent)
        processor._native_text_metrics_by_request["r"] = {"num_generation_tokens": 17}

    monkeypatch.setattr(clients[0], "abort_requests_async", replace_one)
    await orch._cleanup_request_ids(["r"], abort=True)
    assert not old_parent.child_requests
    assert set(processor.request_states) == {"0_r"}
    assert processor.external_req_ids == {"r": ["0_r"]}
    assert processor.request_states["0_r"].parent_req is new_parent
    assert processor.parent_requests["r"] is new_parent
    assert processor._native_text_metrics_by_request["r"]["num_generation_tokens"] == 17


@pytest.mark.asyncio
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("first", [False, True])
async def test_real_abort_prefix_logprobs_are_detached(native, monkeypatch, flat, first):
    import numpy as np
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsLists

    from vllm_omni.engine import OmniEngineCoreOutput
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    orch, clients = admissions._stages("llm")
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    orch.stage_pools[0]._output_processor = processor
    msg = _parallel_add(1)
    params = SamplingParams(n=1, max_tokens=8, detokenize=False, logprobs=1, flat_logprobs=flat)
    msg.prompt.sampling_params = params
    msg.sampling_params_list = [params]
    await orch._handle_add_request(msg)

    def poll(token):
        packed = LogprobsLists(
            np.array([[token, token + 1]], dtype=np.int32),
            np.array([[-1, -2]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            None,
        )
        processor.process_outputs([OmniEngineCoreOutput(request_id="r", new_token_ids=[token], new_logprobs=packed)])

    if first:
        poll(7)
    live = processor.request_states["r"].logprobs_processor.logprobs

    async def pause(ids):
        poll(17)

    monkeypatch.setattr(clients[0], "abort_requests_async", pause)
    [aborted] = await orch._cleanup_request_ids(["r"], abort=True)
    item = aborted.engine_outputs.outputs[0]
    assert len(item.token_ids) == len(item.logprobs) == int(first)
    assert type(item.logprobs) is type(live) and len(live) == 1 + int(first)
    assert list(item.token_ids) == ([7] if first else [])
    if first:
        assert 7 in item.logprobs[0]


@pytest.mark.asyncio
async def test_nested_observer_does_not_wait_on_live_grandparent():
    from vllm_omni.engine.request_retirement import Retirements

    retiring = Retirements()
    a, b = object(), object()
    gate = asyncio.Event()
    children: list[asyncio.Task[list]] = []

    async def noop(ids):
        raise AssertionError("already owned")

    async def observe():
        await gate.wait()
        return await retiring.settle({"a": a}, noop, abort=True, notify_parent=False)

    async def child(ids):
        children.append(asyncio.create_task(observe()))
        return []

    async def parent(ids):
        await retiring.settle({"b": b}, child, abort=True, notify_parent=False)
        gate.set()
        return await asyncio.wait_for(children[0], 2)

    assert await retiring.settle({"a": a}, parent, abort=True, notify_parent=False) == []
    assert not retiring.closing


async def _output_fixture(n=1):
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    orch, clients = admissions._stages("llm")
    pool = orch.stage_pools[0]
    pool.stage_vllm_config.model_config.supports_native_mrv2_data_plane = True
    pool.stage_vllm_config.model_config.stage_connector_config = {"name": "SharedMemoryConnector"}
    pool._output_processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    if n:
        await orch._handle_add_request(_parallel_add(n))
    sibling = _parallel_add(1)
    sibling.request_id = sibling.prompt.request_id = sibling.prompt.external_req_id = "s"
    await orch._handle_add_request(sibling)
    return orch, clients[0], pool


def _terminal(name, token=51, *, error=False, **kwargs):
    from vllm.v1.engine import FinishReason

    from vllm_omni.engine import OmniEngineCoreOutput

    return OmniEngineCoreOutput(
        request_id=name,
        new_token_ids=[token],
        num_generation_tokens=1,
        finish_reason=FinishReason.ERROR if error else FinishReason.STOP,
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
async def test_routing_sibling_cannot_reassign_processed_parent_to_successor(native, monkeypatch, backend):
    """Both n=2 rows are already aggregated when a sibling stalls routing."""
    from vllm_omni.engine import OmniEngineCoreOutputs

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    orch, client, pool = await _output_fixture(2)
    processor = pool.output_processor
    _sample_output(processor, "0_r", 4, False)
    processor._native_text_metrics_by_request["r"]["vllm_itls_ms"] = [17.0]
    entered, resume = asyncio.Event(), asyncio.Event()
    tasks = []

    async def slow_route(*args):
        entered.set()
        await resume.wait()
        return False

    async def pause(ids):
        batch = OmniEngineCoreOutputs(outputs=[_terminal(key) for key in ("s", "0_r", "1_r")])
        processed = await pool.process_llm_raw_outputs(0, batch)
        assert [row.request_id for row in processed] == ["s", "r", "r"]
        tasks.append(asyncio.create_task(orch._handle_processed_outputs(0, 0, processed)))
        await asyncio.wait_for(entered.wait(), 2)
        assert not processor.request_states

    monkeypatch.setattr(orch, "_intercept_stage_output", slow_route)
    monkeypatch.setattr(client, "abort_requests_async", pause)
    await orch._cleanup_request_ids(["r"], abort=True)
    await orch._handle_add_request(_parallel_add(2))
    fresh = orch.request_states["r"]
    _sample_output(processor, "1_r", 17, False)
    processor._native_text_metrics_by_request["r"]["vllm_itls_ms"] = [25.0]
    resume.set()
    await asyncio.wait_for(tasks[0], 2)
    assert orch.output_async_queue.get_nowait().request_id == "s" and orch.output_async_queue.empty()
    assert orch.request_states.get("r") is fresh
    assert set(processor.request_states) == {"0_r", "1_r"}
    assert processor._native_text_metrics_by_request["r"]["vllm_itls_ms"] == [25.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [0, 1, 2])
async def test_queued_poll_cannot_finish_new_owner_or_overwrite_stage_payload(native, monkeypatch, n):
    from vllm_omni.engine import OmniEngineCoreOutputs

    orch, client, pool = await _output_fixture(n)
    paused, resume, queued = asyncio.Event(), asyncio.Event(), asyncio.Event()
    batches: asyncio.Queue[OmniEngineCoreOutputs] = asyncio.Queue()
    submitted = 0

    async def receive():
        nonlocal submitted
        if submitted == 2:
            queued.set()  # Reader has enqueued both batches before calling again.
        batch = await batches.get()
        submitted += 1
        return batch

    async def intercept(_stage, _replica, output, *_args):
        if output.request_id == "s":
            paused.set()
            await resume.wait()
        return False

    monkeypatch.setattr(client, "get_output_async", receive)
    monkeypatch.setattr(orch, "_intercept_stage_output", intercept)
    loop = asyncio.create_task(orch._orchestration_loop_event_driven())
    try:
        batches.put_nowait(OmniEngineCoreOutputs(outputs=[_terminal("s")]))
        await asyncio.wait_for(paused.wait(), 2)
        assert orch.output_async_queue.get_nowait().request_id == "s"
        name = "0_r" if n == 2 else "r"
        batches.put_nowait(OmniEngineCoreOutputs(outputs=[_terminal(name, error=n == 2, stage_payload=b"old")]))
        await asyncio.wait_for(queued.wait(), 2)
        if n:
            await orch._cleanup_request_ids(["r"], abort=True)
        await orch._handle_add_request(_parallel_add(1))
        batches.put_nowait(OmniEngineCoreOutputs(outputs=[_terminal("r", 17)]))
        resume.set()
        result = await asyncio.wait_for(orch.output_async_queue.get(), 2)
        assert result.request_id == "r" and result.finished
        assert list(result.engine_outputs.outputs[0].token_ids) == [17]
        assert "r" not in pool._stage_payloads and "r" not in orch.request_states
        assert orch.output_async_queue.empty()
    finally:
        resume.set()
        orch._shutdown_event.set()
        await asyncio.wait_for(loop, 2)


@pytest.mark.asyncio
async def test_watermark_wait_preserves_new_processor_and_updates_stats(native, monkeypatch):
    from vllm_omni.engine import OmniEngineCoreOutputs
    from vllm_omni.engine.output_ownership import RawTerminals

    orch, _, pool = await _output_fixture()
    stats: list[object] = []
    raw = OmniEngineCoreOutputs(outputs=[_terminal("r")], scheduler_stats=SimpleNamespace())
    terminal = RawTerminals(orch.request_states, pool, raw)

    async def watermark(rows, **kwargs):
        await orch._cleanup_request_ids(["r"], abort=True)
        await orch._handle_add_request(_parallel_add(1))
        return {"r"}

    monkeypatch.setattr(pool, "_process_watermark_outputs", watermark)
    monkeypatch.setattr(pool.output_processor, "update_scheduler_stats", stats.append)
    assert await orch._process_llm_stage_outputs(0, 0, raw, terminal) == []
    assert stats == [raw.scheduler_stats] and terminal == {"r"}
    fresh = orch.request_states["r"]
    fresh.finished_final_output_stage_ids.add(0)
    await orch._finish_raw_terminal_requests(0, 0, terminal)
    assert orch.request_states.get("r") is fresh and "r" in pool.output_processor.request_states
    assert orch.output_async_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["intercept", "forward"])
async def test_stale_route_does_not_forward_or_publish_pending_terminal(native, monkeypatch, during):
    orch, _ = admissions._stages("llm", "llm")
    await orch._handle_add_request(admissions._add(1))
    owner = orch.request_states["r"]
    owner.pending_final_output = object()
    forwarded = []

    async def replace():
        await orch._cleanup_request_ids(["r"], abort=True)
        await orch._handle_add_request(admissions._add(1))

    async def intercept(*args):
        if during == "intercept":
            await replace()
        return False

    async def forward(*args, **kwargs):
        forwarded.append(args[0])
        if during == "forward":
            await replace()

    monkeypatch.setattr(orch, "_intercept_stage_output", intercept)
    monkeypatch.setattr(orch, "_forward_to_next_stage", forward)
    await orch._route_output(0, 0, handoff._source("r", [8]), owner, None)
    assert forwarded == (["r"] if during == "forward" else [])
    assert orch.request_states["r"] is not owner and orch.output_async_queue.empty()


@pytest.mark.asyncio
async def test_post_processor_abort_cannot_clear_replacement_watermark(native, monkeypatch):
    from dataclasses import replace

    from vllm_omni.engine import OmniEngineCoreOutputs

    orch, client, pool = await _output_fixture()
    old = orch.request_states["r"]
    fresh = replace(old)
    released: list[str] = []

    def process(*args, **kwargs):
        return SimpleNamespace(request_outputs=[handoff._source("r", [51])], reqs_to_abort=["r"])

    async def abort(ids):
        assert ids == ["r"]
        orch.request_states["r"] = fresh

    pool._watermarkers = {"audio": object()}
    pool._request_watermarking["r"] = False
    monkeypatch.setattr(pool.output_processor, "process_outputs", process)
    monkeypatch.setattr(pool, "_discard_watermark_state", released.extend)
    monkeypatch.setattr(client, "abort_requests_async", abort)
    raw = OmniEngineCoreOutputs(outputs=[_terminal("r")])
    assert await orch._process_llm_stage_outputs(0, 0, raw, set()) == []
    assert orch.request_states["r"] is fresh and not released


@pytest.mark.asyncio
async def test_suspended_kv_dispatch_cannot_send_a_late_sibling(native, monkeypatch):
    from dataclasses import replace

    from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
    from vllm_omni.engine.output_ownership import RawTerminals

    orch, _ = admissions._stages("llm", "llm")
    for name in ("s", "r"):
        request = admissions._add(1)
        request.request_id = request.prompt.request_id = request.prompt.external_req_id = name
        await orch._handle_add_request(request)
    orch.async_chunk = False
    fresh = replace(orch.request_states["r"])
    calls = []

    async def forward(name, *args, **kwargs):
        calls.append(name)
        orch.request_states["r"] = fresh

    monkeypatch.setattr(orch, "_forward_to_next_stage", forward)
    raw = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(request_id=name, new_token_ids=[], kv_transfer_params={"kv_ready": True})
            for name in ("s", "r")
        ]
    )
    await orch._process_llm_stage_outputs(0, 0, raw, RawTerminals(orch.request_states, orch.stage_pools[0], raw))
    assert calls == ["s"] and orch.request_states["r"] is fresh


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_parent", [True, False])
async def test_repeated_companion_rows_report_cache_error_only_to_original_parent(native, replace_parent):
    from dataclasses import replace

    from vllm_omni.engine import OmniEngineCoreOutput, OmniEngineCoreOutputs
    from vllm_omni.engine.output_ownership import RawTerminals

    orch, _, pool = await _output_fixture()
    orch._cfg_tracker.register_companion("r", "uncond", "branch")
    raw = OmniEngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(request_id="branch", new_token_ids=[]),
            OmniEngineCoreOutput(request_id="branch", new_token_ids=[], kv_transfer_params={"kv_error": "old"}),
        ]
    )
    terminal = RawTerminals(orch.request_states, pool, raw, orch._cfg_tracker)
    if replace_parent:
        fresh = orch.request_states["r"] = replace(orch.request_states["r"])
    assert await orch._process_llm_stage_outputs(0, 0, raw, terminal) == []
    if replace_parent:
        assert orch.request_states["r"] is fresh and orch.output_async_queue.empty()
    else:
        assert "r" not in orch.request_states
        assert orch.output_async_queue.get_nowait().request_id == "r"


@pytest.mark.asyncio
@pytest.mark.parametrize("reserved", [False, True])
async def test_aborted_poll_does_not_install_unowned_payload(native, reserved):
    from vllm_omni.engine import OmniEngineCoreOutputs
    from vllm_omni.engine.output_ownership import RawTerminals

    orch, _, pool = await _output_fixture()
    raw = OmniEngineCoreOutputs(outputs=[_terminal("r", stage_payload=b"old")])
    terminal = RawTerminals(orch.request_states, pool, raw)
    await orch._cleanup_request_ids(["r"], abort=True)
    if reserved:
        # A route reservation alone does not authorize an old write.
        pool.select_replica_id("r")
    assert await orch._process_llm_stage_outputs(0, 0, raw, terminal) == []
    assert "r" not in pool._stage_payloads
    await orch._handle_add_request(_parallel_add(1))
    assert pool.get_payload_sender_info("r") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
@pytest.mark.parametrize("delay", ["build", "submit", "update", "success", "turn"])
async def test_forward_completion_respects_original_owner(native, monkeypatch, backend, delay):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    with ExitStack() as stack:
        local, _, _, orch, clients = handoff._open(stack, True)
        if backend == "rust_full":
            await handoff.verify_rust_full_stages(orch.stage_pools, local_stages=local)
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        original = await handoff._admit(orch)
        pool, client = orch.stage_pools[2], clients[2]
        if delay == "update":
            await orch._forward_to_next_stage("r", 1, handoff._source("r", [4]), original, is_streaming_session=True)
        entered, resume = asyncio.Event(), asyncio.Event()
        rollback: list[str] = []
        recorded = []

        async def pause(*args, **kwargs):
            entered.set()
            await resume.wait()
            if delay == "build":
                raise ValueError("late rendering failure")
            if delay in {"submit", "update"}:
                raise StageUnavailableError("late worker rejection")

        def on_submit(stage, name, replica, state):
            recorded.append(state)

        monkeypatch.setattr(orch, "_on_stage_submitted", on_submit)
        monkeypatch.setattr(pool.output_processor, "remove_request", rollback.append, raising=False)
        with monkeypatch.context() as patch:
            if delay == "build":
                patch.setattr(orch, "_build_next_stage_request", pause)
            else:
                patch.setattr(client, "add_request_async", pause)
            in_flight = asyncio.create_task(
                orch._forward_to_next_stage(
                    "r", 1, handoff._source("r", [11]), original, is_streaming_session=delay == "update"
                )
            )
            await asyncio.wait_for(entered.wait(), 2)
        if delay == "turn":
            # A legitimate append keeps the owner and must not invalidate
            # an unrelated in-flight handoff.
            update = admissions._add(2)
            update.type = "streaming_update"
            update.prompt.additional_information = None
            await orch._handle_streaming_update(update)
            assert original.streaming.enabled
            current = original
        else:
            await orch._cleanup_request_ids(["r"], abort=True)
            current = await handoff._admit(orch)
            await orch._forward_to_next_stage("r", 1, handoff._source("r", [17]), current)

        prior = list(client.abort_calls)
        resume.set()
        await asyncio.wait_for(in_flight, 2)
        await _flush(orch)
        assert orch.output_async_queue.empty() and orch.request_states.get("r") is current
        assert client.abort_calls == prior and not rollback
        assert pool.get_bound_replica_id("r") == 0
        assert len(recorded) == 1 and recorded[0] is current


@pytest.mark.asyncio
async def test_rotated_worker_cannot_fail_the_next_turn(monkeypatch):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    orch, clients = admissions._stages("llm", "llm")
    clients[1].next_inputs = [{"prompt_token_ids": [17]}]
    await orch._handle_add_request(admissions._add(1))
    owner = orch.request_states["r"]
    pool = orch.stage_pools[1]
    pool.bind_worker_request_id("r", "r.g.1")

    async def fail_after_next_turn(request):
        assert request.request_id == "r.g.1"
        pool.retire_worker_request_id("r")
        pool.bind_worker_request_id("r", "r.g.2")
        raise StageUnavailableError("prior turn rejected")

    monkeypatch.setattr(clients[1], "add_request_async", fail_after_next_turn)
    await orch._forward_to_next_stage("r", 0, handoff._source("r", [51]), owner)
    await _flush(orch)
    assert orch.request_states.get("r") is owner and orch.output_async_queue.empty()
    assert pool._worker_request_ids["r"] == "r.g.2" and not clients[1].abort_calls


@pytest.mark.asyncio
async def test_replaced_while_releasing_unsent_media_cannot_yield_old_input(monkeypatch):
    import threading

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    orch, clients = admissions._stages("llm", "llm")
    clients[1].next_inputs = [{"prompt": "some text"}]
    await orch._handle_add_request(admissions._add(1))
    old = orch.request_states["r"]
    old.yield_stage_id = 0
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    resume = threading.Event()

    def hold(_stage):
        loop.call_soon_threadsafe(entered.set)
        assert resume.wait(3)

    async def render(*args, **kwargs):
        return admissions._add(1).prompt

    monkeypatch.setattr(orch, "_clear_stage_input_cache", hold)
    monkeypatch.setattr(orch, "_build_next_stage_request", render)
    pending = asyncio.create_task(orch._forward_to_next_stage("r", 0, handoff._source("r", [11]), old))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await orch._cleanup_request_ids(["r"], abort=True)
        await orch._handle_add_request(admissions._add(1))
        fresh = orch.request_states["r"]
    finally:
        resume.set()
    await asyncio.wait_for(pending, 2)
    assert orch.request_states.get("r") is fresh and orch.output_async_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("bind_now", [False, True])
@pytest.mark.parametrize("update", [False, True])
async def test_retired_distributed_pick_cannot_claim_successor(monkeypatch, bind_now, update):
    from tests.engine.test_orchestrator import ReplicaStatus, _distributed_routing_pool

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    orch, clients = admissions._stages("llm", "llm")
    clients[1].next_inputs = [{"prompt_token_ids": [17]}]
    pool, workers, hub = _distributed_routing_pool((ReplicaStatus.DOWN, ReplicaStatus.DOWN))
    pool.stage_id = 1
    pool._stage_vllm_config = orch.stage_pools[1].stage_vllm_config
    orch.stage_pools[1] = pool
    for replica in hub.replicas:
        replica.stage_id = 1
    waiting = asyncio.Event()
    collect = pool._collect_serviceable_replicas

    def collect_and_report():
        waiting.set()
        return collect()

    monkeypatch.setattr(pool, "_collect_serviceable_replicas", collect_and_report)
    monkeypatch.setattr(pool, "DISPATCH_RETRY_INTERVAL_S", 0.02)
    await orch._handle_add_request(admissions._add(1))
    old = orch.request_states["r"]
    if update:
        old.stage_submit_ts[1] = 1
    pick = asyncio.create_task(
        orch._forward_to_next_stage("r", 0, handoff._source("r", [11]), old, is_streaming_session=update)
    )
    await asyncio.wait_for(waiting.wait(), 2)
    await orch._cleanup_request_ids(["r"], abort=True)
    await orch._handle_add_request(admissions._add(1))
    fresh = orch.request_states["r"]
    for replica in hub.replicas:
        replica.status = ReplicaStatus.UP
    if bind_now:
        assert pool.bind_requested_replica("r", 1) == 1
    await asyncio.wait_for(pick, 2)
    assert orch.request_states["r"] is fresh and orch.output_async_queue.empty()
    assert pool.get_bound_replica_id("r") == (1 if bind_now else None)
    assert pool.bind_requested_replica("r", 1) == 1
    assert not any(worker.add_request_calls for worker in workers)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
async def test_controller_submit_rollback_and_external_abort_join_one_worker_rpc(native, monkeypatch, backend):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    with ExitStack() as stack:
        local, _, _, orch, clients = handoff._open(stack, True)
        if backend == "rust_full":
            await handoff.verify_rust_full_stages(orch.stage_pools, local_stages=local)
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        current = await handoff._admit(orch)
        entered, resume = asyncio.Event(), asyncio.Event()
        sends = []

        async def fail(request):
            raise StageUnavailableError("worker rejected ADD")

        async def blocked(ids):
            if not entered.is_set():
                entered.set()
                await resume.wait()
            sends.append((tuple(ids), orch.request_states.get("r") is current))

        monkeypatch.setattr(clients[2], "abort_requests_async", blocked)
        with monkeypatch.context() as patch:
            patch.setattr(clients[2], "add_request_async", fail)
            rejected = asyncio.create_task(orch._forward_to_next_stage("r", 1, handoff._source("r", [11]), current))
            await asyncio.wait_for(entered.wait(), 2)
        try:
            abort = asyncio.create_task(orch._cleanup_request_ids(["r"], abort=True))
            await asyncio.sleep(0)
            assert not abort.done() and not sends
            assert orch.output_async_queue.get_nowait().request_id == "r"
            await orch._handle_add_request(admissions._add(2))
            assert orch.output_async_queue.get_nowait().status_code == 409
            assert orch.request_states.get("r") is current
        finally:
            resume.set()
        await asyncio.wait_for(asyncio.gather(abort, rejected), 2)
        assert sends == [(("r",), True)]
        fresh = await handoff._admit(orch)
        await orch._forward_to_next_stage("r", 1, handoff._source("r", [17]), fresh)
        assert orch.request_states["r"] is fresh and orch.output_async_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["transport", "cancelled", "release", "classified_release"])
async def test_submit_error_preserved_and_failed_release_retryable(native, monkeypatch, fault):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    with ExitStack() as stack:
        _, _, _, orch, clients = handoff._open(stack, True)
        owner = await handoff._admit(orch)

        async def fail(request):
            if fault == "cancelled":
                raise asyncio.CancelledError
            if fault == "classified_release":
                raise StageUnavailableError("rejected submission")
            raise RuntimeError("lost acknowledgement")

        async def release_fails(ids):
            raise OSError("release failed")

        with monkeypatch.context() as patch:
            patch.setattr(clients[2], "add_request_async", fail)
            if fault.endswith("release"):
                patch.setattr(clients[2], "abort_requests_async", release_fails)
            error = {"cancelled": asyncio.CancelledError, "classified_release": OSError}.get(fault, RuntimeError)
            with pytest.raises(error, match="release failed" if fault == "classified_release" else None):
                await asyncio.wait_for(orch._forward_to_next_stage("r", 1, handoff._source("r", [11]), owner), 2)
        if fault.endswith("release"):
            assert orch.request_states.get("r") is owner and orch._worker_retiring("r")
            await asyncio.wait_for(orch._cleanup_request_ids(["r"], abort=True), 2)
        assert not orch.request_states and clients[2].abort_calls == [["r"]]
        assert await handoff._admit(orch) is not owner


@pytest.mark.asyncio
async def test_retired_state_without_streams_cannot_start_an_untracked_forward(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
    orch, clients = admissions._stages("llm", "llm")
    clients[1].next_inputs = [{"prompt_token_ids": [17]}]
    await orch._handle_add_request(admissions._add(1))
    old = orch.request_states["r"]
    assert not old.shm_stream_ids
    await orch._cleanup_request_ids(["r"], abort=True)

    async def build(*args, **kwargs):
        pytest.fail("retired forward reached input construction")

    monkeypatch.setattr(orch, "_build_next_stage_request", build)
    await orch._forward_to_next_stage("r", 0, handoff._source("r", [11]), old)
    await orch._forward_to_next_stage_unguarded("r", 0, handoff._source("r", [11]), old)
    assert orch.output_async_queue.empty() and not clients[1].add_request_calls


@pytest.mark.asyncio
async def test_direct_pool_failure_still_rolls_back_without_dispatcher(native, monkeypatch):
    with ExitStack() as stack:
        _, _, _, orch, clients = handoff._open(stack, True)
        owner = await handoff._admit(orch)
        pool = orch.stage_pools[2]

        async def fail(request):
            raise RuntimeError("failed direct ADD")

        monkeypatch.setattr(clients[2], "add_request_async", fail)
        with pytest.raises(RuntimeError, match="failed direct ADD"):
            await pool.submit_initial(
                "r", owner, admissions._add(2).prompt, current_owner=orch._submission_owner("r", owner, pool)
            )
        assert clients[2].abort_calls == [["r"]] and pool.get_bound_replica_id("r") is None
        assert orch.request_states["r"] is owner
