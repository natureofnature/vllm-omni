# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real engine admission/worker ID boundaries, without loading model weights."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from vllm.sampling_params import SamplingParams

from tests.engine.test_duplex_orchestrator import DuplexFence, DuplexStageRequestContext, _build
from tests.engine.test_orchestrator import (
    FakePromptRequest,
    FakeStageClient,
    _build_stage_pools,
    stage_metadata_for_client,
)
from vllm_omni.engine.messages import AddCompanionRequestMessage, StageSubmissionMessage
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.worker_stream import WorkerStream, admit_samples

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")


def _stages(*types):
    clients = [FakeStageClient(stage_type=name, final_output=i + 1 == len(types)) for i, name in enumerate(types)]
    pools = _build_stage_pools([[c] for c in clients])
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(i, c) for i, c in enumerate(clients)],
    )
    return orch, clients


def _add(end=0, *, n=1, companion=None, admission=None):
    params = SamplingParams(max_tokens=8, n=n)
    prompt = SimpleNamespace(request_id="r", external_req_id="r", prompt_token_ids=[1], params=params, resumable=False)
    return StageSubmissionMessage(
        type="add_request",
        request_id="r",
        prompt=prompt,
        original_prompt={"prompt": "text"},
        output_prompt_text=None,
        sampling_params_list=[params] + [SamplingParams(max_tokens=8) for _ in range(end)],
        final_stage_id=end,
        preprocess_ms=0,
        request_timestamp=0,
        enqueue_ts=0,
        cfg_companion_ids=companion,
        cfg_admission=admission,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider", ["SharedMemoryConnector", "MooncakeStoreConnector", "YuanrongConnector", "NixlConnector", None]
)
@pytest.mark.parametrize("target", ["llm", "diffusion"])
async def test_mixed_admission_updates_and_release(provider, target, monkeypatch):
    orch, clients = _stages("llm", target)
    upstream, downstream = orch.stage_pools
    upstream.stage_vllm_config.model_config.stage_connector_config = {"name": provider} if provider else None
    msg = _add(1)
    await orch._handle_add_request(msg)
    state = orch.request_states["r"]
    (stream,) = state.shm_stream_ids
    assert isinstance(stream, WorkerStream)
    assert UUID(hex=stream.wire).version == 4
    first = clients[0].add_request_calls[0][0]
    assert first.external_req_id == stream.wire and first.request_id == "r"
    assert msg.prompt.external_req_id == "r"
    await upstream.submit_update("r", state, msg.prompt)
    assert clients[0].add_request_calls[1][0].external_req_id == stream.wire
    if target == "llm":
        await downstream.submit_initial("r", state, msg.prompt)
        assert clients[1].add_request_calls[0][0].external_req_id == stream.wire
    pending: list[list[str]] = []
    monkeypatch.setattr(upstream, "schedule_release_request_resources", pending.append)
    orch._release_stage_transfer_resources(["r"])
    orch.request_states.pop("r")
    orch._release_stage_transfer_resources(["r"])
    assert pending == [[stream.wire]]
    await orch._handle_add_request(_add(1))
    assert clients[0].add_request_calls[-1][0].external_req_id != stream.wire


@pytest.mark.asyncio
async def test_multi_sample_unique_owner_and_key():
    orch, clients = _stages("llm")
    await orch._handle_add_request(_add(n=3))
    streams = orch.request_states["r"].shm_stream_ids
    assert len({stream.wire for stream in streams}) == 3
    for i, (row,) in enumerate(clients[0].add_request_calls):
        assert row.request_id == f"{i}_r"
        assert row.external_req_id == streams[i].wire
        with pytest.raises(ValueError, match="admission UUID"):
            orch.stage_pools[0]._worker_request(row, streams[(i + 1) % 3])


@pytest.mark.asyncio
async def test_cfg_stream_pairing_epoch_and_scheduler(monkeypatch):
    from vllm_omni.core.sched.omni_cfg_ar_scheduler import OmniARScheduler, OmniCFGARScheduler
    from vllm_omni.engine.serialization import serialize_additional_information

    orch, clients = _stages("llm")
    branch = "r__cfg_uncond"
    admission = uuid4().hex
    await orch._handle_add_request(_add(companion={"uncond": branch}, admission=admission))

    def companion(epoch):
        return AddCompanionRequestMessage(
            companion_id=branch,
            parent_id="r",
            role="uncond",
            cfg_admission=epoch,
            prompt=FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
            companion_prompt_text=None,
            sampling_params_list=[SamplingParams(max_tokens=8)],
        )

    await orch._handle_add_companion(companion(uuid4().hex))
    assert len(clients[0].add_request_calls) == 1
    await orch._handle_add_companion(companion(admission))
    await orch._handle_add_companion(companion(admission))
    scheduler = object.__new__(OmniCFGARScheduler)
    scheduler._request_pairs = {}
    scheduler._pairs = {}
    monkeypatch.setattr(OmniARScheduler, "add_request", lambda *_: None)
    assert len(clients[0].add_request_calls) == 2
    for role, (request,) in zip(("cond", "uncond"), clients[0].add_request_calls):
        request.additional_information = serialize_additional_information(
            {"cfg_group": {"role": role, "uncond_suffix": "__cfg_uncond"}}
        )
        scheduler.add_request(request)
    wire = clients[0].add_request_calls[0][0].external_req_id
    assert wire != admission
    assert scheduler._pairs == {wire: {"cond": "r", "uncond": branch}}


@pytest.mark.parametrize("role", ["cfg_text", "cfg_img", "uncond"])
def test_cfg_rejects_unpaired_stream(role):
    suffix = "__cfg_uncond" if role == "uncond" else "__" + role
    branch = "r" + suffix
    epoch = uuid4().hex
    (stream,) = admit_samples("r", 1, {role: branch}, epoch)
    assert stream.companion(role, branch).wire == stream.wire + suffix
    assert stream.wire != epoch
    with pytest.raises(ValueError):
        admit_samples("r", 2, {role: branch}, epoch)
    with pytest.raises(ValueError):
        admit_samples("r", 1, {role: branch + "_other"}, epoch)
    with pytest.raises(ValueError):
        admit_samples("r", 1, {role: branch}, None)


@pytest.mark.asyncio
async def test_duplex_turn_identities_survive_update_but_not_rebind(monkeypatch):
    orch, clients, _, _ = _build(stages=4)
    logical = "duplex-s.42"
    monkeypatch.setattr(orch, "_isolates_draining_requests", lambda: True)
    monkeypatch.setattr(orch, "_is_auxiliary_stage", lambda idx: idx == 1)
    context = DuplexStageRequestContext(
        request_id=logical,
        session_id="s",
        fence=DuplexFence("s"),
        stage_id=0,
        final_stage_id=3,
        config_generation=0,
        sampling_params=orch.sampling_defaults(),
    )
    orch.ensure_request(context)
    state = orch.request_states[logical]
    root, _, talker, dac = orch.stage_pools
    release: list[list[str]] = []
    monkeypatch.setattr(talker, "schedule_release_request_resources", release.append)
    req = SimpleNamespace(request_id=logical, external_req_id=logical, prompt_token_ids=[1])
    await root.submit_initial(logical, state, req)
    initial = clients[0].add_request_calls[0][0].external_req_id
    orch._bind_downstream_workers(state, 2)
    assert set(state.downstream_worker_ids) == {2, 3}
    for i, pool in [(2, talker), (3, dac)]:
        await pool.submit_initial(logical, state, req)
        state.stage_submit_ts[i] = 1.0
        await pool.submit_update(logical, state, req)
    old = talker._worker_streams[logical]
    old_worker = state.downstream_worker_ids[2]
    assert old_worker.startswith(logical + ".g.")
    assert old.wire not in (old_worker, initial)
    for client in clients[2:]:
        assert [(row.request_id, row.external_req_id) for (row,) in client.add_request_calls] == [
            (old_worker, old.wire)
        ] * 2
    await orch.abort_downstream_stages(logical, from_stage_id=2)
    for client in clients[2:]:
        assert client.abort_calls == [[old_worker]]
    assert not talker._worker_streams and not dac._worker_streams
    talker.retire_worker_request_id(logical)
    assert release == [[old_worker, old.wire]]
    orch.ensure_request(context)
    await root.submit_update(logical, state, req)
    assert clients[0].add_request_calls[-1][0].external_req_id == initial
    orch._bind_downstream_workers(state, 2)
    assert talker._worker_streams[logical].wire != old.wire
    with pytest.raises(ValueError, match="admission UUID"):
        talker._worker_request(req, old)
    await talker.submit_initial(logical, state, req)
    fresh = clients[2].add_request_calls[-1][0]
    assert fresh.request_id != old_worker and fresh.external_req_id != old.wire

    async def dispatch(_, stage_id, replica_id, raw, ids):
        return [e.request_id for e in raw.outputs]

    monkeypatch.setattr(Orchestrator, "_process_llm_stage_outputs", dispatch)
    batch = SimpleNamespace(
        outputs=[SimpleNamespace(request_id=old_worker), SimpleNamespace(request_id=fresh.request_id)]
    )
    assert await orch._process_llm_stage_outputs(2, 0, batch, set()) == [logical]
    await orch.session_manager.shutdown()


@pytest.mark.parametrize("control", ["python", "rust"])
def test_control_paths_keep_original_wire_rules(monkeypatch, control):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", control)
    (pool,) = _build_stage_pools([[FakeStageClient()]])
    req = SimpleNamespace(request_id="logical", external_req_id="logical")
    if control == "rust":
        identity = uuid4().hex
        assert pool._worker_request(req, identity).external_req_id == identity
        with pytest.raises(ValueError):
            pool._worker_request(req)
    else:
        assert pool._worker_request(req) is req
    pool.bind_worker_request_id("logical", "physical")
    if control == "rust":
        with pytest.raises(ValueError):
            pool._worker_request(req, uuid4().hex)
    else:
        transformed = pool._worker_request(req)
        assert transformed.request_id == transformed.external_req_id == "physical"


@pytest.mark.asyncio
@pytest.mark.parametrize("first,second", [(3, 1), (1, 2)])
async def test_invalid_sample_topology_rejected_before_first_worker(first, second):
    orch, clients = _stages("llm", "llm")
    msg = _add(1, n=first)
    msg.sampling_params_list[1] = SamplingParams(max_tokens=4, n=second)
    await orch._handle_add_request(msg)
    error = orch.output_async_queue.get_nowait()
    assert error.status_code == 400 and "n > 1" in error.error
    assert "r" not in orch.request_states
    assert not any(c.add_request_calls for c in clients)

    # Enforce the shape at the pool too, including internal overrides.
    await orch._handle_add_request(_add(1))
    state = orch.request_states["r"]
    state.shm_stream_ids = admit_samples("r", first)
    if first == 1:
        state.sampling_params_list[1] = SamplingParams(max_tokens=4, n=second)
    downstream = orch.stage_pools[1]
    for submit in [downstream.submit_initial, downstream.submit_update]:
        with pytest.raises(ValueError, match="sample"):
            await submit("r", state, msg.prompt)
    assert not clients[1].add_request_calls
    assert downstream.get_bound_replica_id("r") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", ["completed", "aborted", "lost_state", "lost_done"])
async def test_cfg_reuse_conflicts_are_visible(stale):
    orch, clients = _stages("llm")
    branch = "r__cfg_uncond"

    def companion(epoch):
        return AddCompanionRequestMessage(
            companion_id=branch,
            parent_id="r",
            role="uncond",
            cfg_admission=epoch,
            prompt=FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
            companion_prompt_text=None,
            sampling_params_list=[SamplingParams(max_tokens=8)],
        )

    prior = uuid4().hex
    current = uuid4().hex
    await orch._handle_add_request(_add(companion={"uncond": branch}, admission=prior))
    await orch._handle_add_companion(companion(prior))
    old_state = orch.request_states[branch]
    if stale == "completed":
        orch._cfg_tracker.on_companion_completed(branch)
    await orch._cleanup_request_ids(["r"], abort=stale != "completed")
    assert not orch.request_states and not orch._cfg_tracker.has_companions("r")
    await orch._handle_add_request(_add(companion={"uncond": branch}, admission=current))
    await orch._handle_add_companion(companion(prior))
    assert len(clients[0].add_request_calls) == 3
    if stale == "lost_state":
        orch.request_states[branch] = old_state
    if stale == "lost_done":
        orch._cfg_tracker.on_companion_completed(branch)
    await orch._handle_add_companion(companion(current))
    if stale.startswith("lost"):
        error = orch.output_async_queue.get_nowait()
        assert error.request_id == "r" and "conflicting native CFG" in error.error
        assert not orch.request_states
        assert not orch._cfg_tracker.has_companions("r")
    else:
        assert len(clients[0].add_request_calls) == 4
        wire = clients[0].add_request_calls[-2][0].external_req_id
        assert clients[0].add_request_calls[-1][0].external_req_id == wire + "__cfg_uncond"
        assert orch.output_async_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("rows, n", [(2, 1), (1, 2), (1, 1)])
async def test_next_stage_input_cardinality(rows, n):
    from tests.engine.test_orchestrator import _processed_request
    from vllm_omni.engine import OmniEngineCoreRequest
    from vllm_omni.engine.messages import NextStageInputMessage

    orch, clients = _stages("llm", "llm")
    params = SamplingParams(max_tokens=4, n=n)
    requests = [OmniEngineCoreRequest.from_request(_processed_request("old", params)) for _ in range(rows)]
    await orch._handle_next_stage_input(
        NextStageInputMessage(
            request_id="new",
            source_stage_id=0,
            receiver_stage_id=1,
            requests=requests,
            submit_kwargs=None,
            stage_output=None,
            prompt={"prompt": "text"},
            sampling_params_list=[SamplingParams(), params],
        )
    )
    if rows == n == 1:
        sent = clients[1].add_request_calls[0][0]
        assert sent.request_id == "new" and UUID(hex=sent.external_req_id).version == 4
    else:
        error = orch.output_async_queue.get_nowait()
        assert error.status_code == 400 and "requires one request" in error.error
        assert not clients[1].add_request_calls
        assert not orch.request_states


@pytest.mark.asyncio
async def test_parallel_kv_samples_preserve_receiver_ids():
    from vllm_omni.distributed.omni_connectors.utils.kv_utils import PER_SAMPLE_KV_COUNT_KEY, per_sample_kv_request_id
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    orch, clients = _stages("llm", "diffusion")
    upstream, downstream = orch.stage_pools
    upstream.stage_vllm_config.model_config.omni_kv_config = {"per_sample_kv": True}
    msg = _add(1, n=3)
    msg.prompt.additional_information = None
    await orch._handle_add_request(msg)
    state = orch.request_states["r"]
    assert len(clients[0].add_request_calls) == 3
    for sample, (req,) in enumerate(clients[0].add_request_calls):
        assert req.external_req_id == state.shm_stream_ids[sample].wire
        entry = req.additional_information.entries["global_request_id"]
        assert entry.list_data == [per_sample_kv_request_id("r", sample)]
    params = orch._diffusion_params_for_samples(state, 0, OmniDiffusionSamplingParams())
    await downstream.submit_initial("r", state, {}, params_override=params)
    assert clients[1].add_request_calls[0][0] == "r"
    assert clients[1].add_request_calls[0][2].extra_args[PER_SAMPLE_KV_COUNT_KEY] == 3


@pytest.mark.asyncio
async def test_unverified_worker_to_diffusion_is_rejected_before_admission():
    from vllm_omni.worker.rust_full import verify_rust_full_stages

    orch, clients = _stages("llm", "diffusion")
    with pytest.raises(ValueError, match="verified diffusion stage"):
        await verify_rust_full_stages(orch.stage_pools)
    assert not any(c.add_request_calls for c in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("collision", ["parent", "cfg_parent", "branch", "pending_branch"])
async def test_live_native_id_cannot_be_replaced_by_an_add(collision):
    orch, clients = _stages("llm")
    branch = "r__cfg_uncond"
    guided = collision != "parent"
    tag = uuid4().hex if guided else None
    msg = _add(companion={"uncond": branch} if guided else None, admission=tag)
    await orch._handle_add_request(msg)
    if collision == "branch":
        await orch._handle_add_companion(
            AddCompanionRequestMessage(
                companion_id=branch,
                parent_id="r",
                role="uncond",
                cfg_admission=tag,
                prompt=FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
                companion_prompt_text=None,
                sampling_params_list=[SamplingParams(max_tokens=4)],
            )
        )
    original = dict(orch.request_states)
    calls = list(clients[0].add_request_calls)
    new = _add()
    if collision == "cfg_parent":
        new = _add(companion={"uncond": branch}, admission=uuid4().hex)
    if collision.endswith("branch"):
        new.request_id = new.prompt.request_id = branch
    await orch._handle_add_request(new)
    assert all(orch.request_states.get(key) is state for key, state in original.items())
    assert orch.request_states.keys() == original.keys()
    assert clients[0].add_request_calls == calls and not clients[0].abort_calls
    assert orch.output_async_queue.get_nowait().status_code == 409


@pytest.mark.asyncio
async def test_cfg_bad_sample_count_releases_parent():
    orch, clients = _stages("llm")
    tag = uuid4().hex
    branch = "r__cfg_uncond"
    await orch._handle_add_request(_add(companion={"uncond": branch}, admission=tag))
    await orch._handle_add_companion(
        AddCompanionRequestMessage(
            companion_id=branch,
            parent_id="r",
            role="uncond",
            cfg_admission=tag,
            prompt=FakePromptRequest(request_id=branch, prompt_token_ids=[2]),
            companion_prompt_text=None,
            sampling_params_list=[SamplingParams(max_tokens=4, n=2)],
        )
    )
    assert len(clients[0].add_request_calls) == 1
    assert not orch.request_states and not orch._cfg_tracker.has_companions("r")
    assert orch.output_async_queue.get_nowait().request_id == "r"


@pytest.mark.asyncio
@pytest.mark.parametrize("child", ["0_r", "r__cfg_uncond"])
@pytest.mark.parametrize("reverse", [True, False])
async def test_logical_and_worker_names_exclude_each_other_until_parent_retires(child, reverse):
    orch, clients = _stages("llm")
    plain = _add()
    plain.request_id = plain.prompt.request_id = child
    group = _add(n=2) if child == "0_r" else _add(companion={"uncond": child}, admission=uuid4().hex)
    first, second = (plain, group) if reverse else (group, plain)
    await orch._handle_add_request(first)
    owner = orch.request_states[first.request_id]
    sent = list(clients[0].add_request_calls)
    await orch._handle_add_request(second)
    assert orch.output_async_queue.get_nowait().status_code == 409
    assert clients[0].add_request_calls == sent and not clients[0].abort_calls
    assert orch.request_states[first.request_id] is owner
    await orch._cleanup_request_ids([first.request_id], abort=True)
    assert not orch._native_worker_owners
    await orch._handle_add_request(second)
    assert second.request_id in orch.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [True, False])
async def test_handoff_collision_does_not_clean_active_sample(bad):
    from tests.engine.test_orchestrator import _processed_request
    from vllm_omni.engine import OmniEngineCoreRequest
    from vllm_omni.engine.messages import NextStageInputMessage

    orch, clients = _stages("llm", "llm")
    await orch._handle_add_request(_add(n=2))
    current = orch.request_states["r"]
    params = SamplingParams(max_tokens=4)
    msg = NextStageInputMessage(
        request_id="0_r",
        source_stage_id=0,
        receiver_stage_id=1,
        requests=[] if bad else [OmniEngineCoreRequest.from_request(_processed_request("old", params))],
        submit_kwargs=None,
        stage_output=None,
        prompt={},
        sampling_params_list=[params, params],
    )
    await orch._handle_next_stage_input(msg)
    assert orch.output_async_queue.get_nowait().status_code == 409
    assert orch.request_states["r"] is current and set(orch.request_states) == {"r"}
    assert not clients[1].add_request_calls and not clients[0].abort_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [True, False])
async def test_duplex_mixed_release_reclaims_real_shm(atomic, monkeypatch):
    from contextlib import ExitStack

    from tests.worker.test_rust_full import _config, _plane, _runner
    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc

    native = pytest.importorskip("_omni_shm")
    scope = uuid4().hex
    cfg = _config(0, scope, atomic=atomic)
    client = FakeStageClient()
    (pool,) = _build_stage_pools([[client]], stage_vllm_configs=[cfg])
    worker = "duplex-s.42.g." + uuid4().hex
    stream = WorkerStream(worker)
    pool.bind_worker_request_id("duplex-s.42", worker, stream=stream)
    with ExitStack() as stack:
        tx = _plane(cfg, stack)
        peer = native.ShmBackend(scope, 1, atomic)
        stack.callback(peer.close)
        ep = tx._endpoint
        epoch = ep.activate(worker, stream.wire)
        key = stream.wire + "_0_0"
        assert ep.deliver([(worker, epoch, key, b"data", None)]) == [("delivered", None)]
        assert ep.retire(worker, epoch)
        counts = []

        def rpc(handler, *, args):
            counts.append(handler(SimpleNamespace(model_runner=_runner(tx)), *args))

        engine = SimpleNamespace(
            scheduler=SimpleNamespace(_native_data_plane=True),
            model_executor=SimpleNamespace(collective_rpc=rpc),
        )

        async def utility(method, ids):
            assert method == "omni_release_request_resources" and ids == [worker, stream.wire]
            StageEngineCoreProc.omni_release_request_resources(engine, ids)

        monkeypatch.setattr(client, "call_utility_async", utility, raising=False)
        pool.retire_worker_request_id("duplex-s.42")
        await asyncio.gather(*pool._release_flushers.values())
        assert counts == [1]
        assert peer.claim(key)[0] == "miss"


@pytest.mark.asyncio
@pytest.mark.parametrize("limited", [False, True])
async def test_invalid_parallel_sample_topology_never_allocates_sample_names(monkeypatch, limited):
    import vllm_omni.engine.orchestrator as module

    orch, clients = _stages("llm", "diffusion" if limited else "llm")
    if limited:
        cfg = orch.stage_pools[0].stage_vllm_config
        cfg.model_config.omni_kv_config = {"per_sample_kv": True}
        cfg.scheduler_config = SimpleNamespace(max_num_seqs=32)
    msg = _add(1, n=2)
    msg.sampling_params_list[0].n = 10**8

    def bounded_range(*args):
        result = range(*args)
        assert len(result) < 1000
        return result

    monkeypatch.setattr(module, "range", bounded_range, raising=False)
    monkeypatch.setattr(module, "admit_samples", lambda *_: pytest.fail("sample admission before shape checks"))
    await orch._handle_add_request(msg)
    assert ("max_num_seqs" if limited else "n > 1") in orch.output_async_queue.get_nowait().error
    assert not any(c.add_request_calls for c in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["sample", "pending", "active"])
@pytest.mark.parametrize("with_ack", [True, False])
async def test_reserved_child_external_followups_cannot_change_or_abort_owner(role, with_ack):
    from vllm_omni.engine.messages import AbortRequestMessage, InteractionMessage, TextInputUpdate

    orch, clients = _stages("llm")
    child = "0_r" if role == "sample" else "r__cfg_uncond"
    epoch = uuid4().hex
    parent = _add(n=2) if role == "sample" else _add(companion={"uncond": child}, admission=epoch)
    await orch._handle_add_request(parent)
    if role == "active":
        await orch._handle_add_companion(
            AddCompanionRequestMessage(
                companion_id=child,
                parent_id="r",
                role="uncond",
                cfg_admission=epoch,
                prompt=FakePromptRequest(request_id=child, prompt_token_ids=[2]),
                companion_prompt_text=None,
                sampling_params_list=[SamplingParams(max_tokens=4)],
            )
        )
    initial = dict(orch.request_states)
    streams = {name: state.shm_stream_ids for name, state in initial.items()}
    rejected = _add()
    rejected.request_id = rejected.prompt.request_id = child
    rejected.prompt.resumable = True
    await orch._handle_add_request(rejected)
    assert orch.output_async_queue.get_nowait().status_code == 409
    count = len(clients[0].add_request_calls)
    rejected.type = "streaming_update"
    rejected.prompt.prompt_token_ids = [991]
    await orch._dispatch_message(rejected)
    await orch._dispatch_message(TextInputUpdate(request_id=child, token_ids=[992], final=True))
    interaction = InteractionMessage(request_id=child, interaction={"event_id": "late"})
    await orch._dispatch_message(interaction)
    await orch._handle_interaction(interaction)
    assert orch._interaction_queue.empty()

    async def abort(ids, tag):
        await orch._handle_abort(AbortRequestMessage(request_ids=ids, rpc_id=tag if with_ack else None))
        if with_ack:
            ack = orch.rpc_async_queue.get_nowait()
            assert ack.success and ack.rpc_id == tag
        assert orch.rpc_async_queue.empty()

    await abort([child], "child")
    assert not clients[0].abort_calls
    assert len(clients[0].add_request_calls) == count

    other = _add()
    other.request_id = other.prompt.request_id = "other"
    await orch._handle_add_request(other)
    await abort([child, "other"], "mixed")
    assert clients[0].abort_calls == [["other"]]
    if not with_ack:
        # Fire-and-forget aborts publish an output for the actual owner.
        assert orch.output_async_queue.get_nowait().request_id == "other"
    assert initial.keys() == orch.request_states.keys()
    for key, state in initial.items():
        assert orch.request_states[key] is state and state.shm_stream_ids == streams[key]
        assert not state.streaming.enabled
    assert orch.output_async_queue.empty()
    await abort(["r", child], "owner")
    assert not orch.request_states and not orch._native_worker_owners
    assert not orch._cfg_tracker.has_companions("r")

    # A former private name is a normal owner after its parent retires.
    fresh = _add()
    fresh.request_id = fresh.prompt.request_id = child
    await orch._handle_add_request(fresh)
    await orch._dispatch_message(rejected)
    assert clients[0].add_request_calls[-1][0].prompt_token_ids == [991]
    await abort([child], "former")
    assert not orch.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("child", ["0_r", "r__cfg_uncond"])
@pytest.mark.parametrize("pending", [False, True])
async def test_shared_queue_rejects_reserved_add_before_it_can_outlive_parent(child, pending, tmp_path):
    from unittest.mock import AsyncMock, Mock

    from vllm_omni.engine.messages import AbortRequestMessage, NextStageInputMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue

    orch, clients = _stages("llm")
    group = Mock(state="READY", drain_requests=AsyncMock())
    gate = SharedRequestQueue(group)
    orch.weight_sharing = group
    orch._shared_requests = gate
    stop = asyncio.Event()
    task = asyncio.create_task(orch._request_handler())
    worker = asyncio.create_task(gate.run(orch._dispatch_message, stop))
    queue = orch.request_async_queue

    async def wait_for(condition):
        async def poll():
            while not condition():
                await asyncio.sleep(0)

        await asyncio.wait_for(poll(), timeout=3)

    async def abort(name):
        await queue.put(AbortRequestMessage(request_ids=[name], rpc_id=name))
        ack = await asyncio.wait_for(orch.rpc_async_queue.get(), timeout=3)
        assert ack.rpc_id == name and ack.success

    try:
        if pending:
            blocker = _add()
            blocker.request_id = blocker.prompt.request_id = "other"
            await queue.put(blocker)
            await wait_for(lambda: "other" in orch.request_states)
        parent = _add(n=2) if child == "0_r" else _add(companion={"uncond": child}, admission=uuid4().hex)
        retained = tmp_path / "owner"
        retained.mkdir()
        parent.request_artifact_dirs = [str(retained)]
        await queue.put(parent)
        await wait_for(lambda: "r" in (gate.pending if pending else orch.request_states))

        for duplicate in ("r", child):
            rejected = tmp_path / duplicate
            rejected.mkdir()
            msg = _add()
            msg.request_id = msg.prompt.request_id = duplicate
            msg.request_artifact_dirs = [str(retained), str(rejected)]
            await queue.put(msg)
            conflict = await asyncio.wait_for(orch.output_async_queue.get(), timeout=3)
            assert conflict.status_code == 409 and conflict.request_id == duplicate
            assert retained.is_dir() and not rejected.exists()
        await queue.put(
            NextStageInputMessage(
                request_id=child,
                source_stage_id=0,
                receiver_stage_id=1,
                requests=[],
                submit_kwargs=None,
                stage_output=None,
                prompt={},
                sampling_params_list=[],
            )
        )
        conflict = await asyncio.wait_for(orch.output_async_queue.get(), timeout=3)
        assert conflict.status_code == 409 and conflict.request_id == child
        assert child not in gate.pending
        await abort(child)
        assert not clients[0].abort_calls
        if pending:
            await abort("other")
            await wait_for(lambda: "r" in orch.request_states)
        await abort("r")
        await wait_for(lambda: gate.active is None and not gate.pending)
        assert not retained.exists()
        assert len(clients[0].add_request_calls) == (2 if child == "0_r" else 1) + int(pending)
        assert not orch.request_states
        assert not task.done() and not worker.done()
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, worker, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed_submit", [False, True])
async def test_shared_stream_defers_terminal_update_until_initial_submit(delayed_submit, tmp_path):
    from unittest.mock import AsyncMock, Mock

    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue

    orch, clients = _stages("llm")
    group = Mock(state="READY", drain_requests=AsyncMock())
    gate = SharedRequestQueue(group)
    orch.weight_sharing = group
    orch._shared_requests = gate
    stop, reached, release, finished = (asyncio.Event() for _ in range(4))
    queue = orch.request_async_queue

    async def dispatch(msg):
        if msg.type == "add_request" and msg.request_id == "r" and delayed_submit:
            reached.set()
            await release.wait()
        ok = await orch._dispatch_message(msg)
        if msg.type == "add_request" and msg.request_id == "other":
            reached.set()
        if msg.type == "streaming_update" and not msg.prompt.resumable:
            finished.set()
        return ok

    task = asyncio.create_task(orch._request_handler())
    worker = asyncio.create_task(gate.run(dispatch, stop))
    retained = tmp_path / "live"
    retained.mkdir()
    deferred = tmp_path / "update"
    deferred.mkdir()
    try:
        if not delayed_submit:
            blocker = _add()
            blocker.request_id = blocker.prompt.request_id = "other"
            await queue.put(blocker)
        parent = _add()
        parent.prompt.resumable = True
        parent.request_artifact_dirs = [str(retained)]
        await queue.put(parent)
        await asyncio.wait_for(reached.wait(), 3)
        for token in [2, 3]:
            update = _add()
            update.type = "streaming_update"
            if token == 2:
                update.request_artifact_dirs = [str(deferred)]
            update.prompt.prompt_token_ids = [token]
            update.prompt.resumable = token != 3
            await queue.put(update)
        duplicate = _add()
        duplicate.request_artifact_dirs = [str(retained), str(deferred)]
        await queue.put(duplicate)
        conflict = await asyncio.wait_for(orch.output_async_queue.get(), 3)
        assert conflict.status_code == 409 and retained.is_dir() and deferred.is_dir()
        assert "r" not in orch.request_states
        if delayed_submit:
            release.set()
        else:
            await queue.put(AbortRequestMessage(request_ids=["other"]))
        await asyncio.wait_for(finished.wait(), 3)
        rows = [row for (row,) in clients[0].add_request_calls if row.request_id == "r"]
        assert [row.prompt_token_ids for row in rows] == [[1], [2], [3]]
        assert [row.resumable for row in rows] == [True, True, False]
        assert len({row.external_req_id for row in rows}) == 1
        assert orch.request_states["r"].request_artifact_dirs == {str(retained), str(deferred)}
        await queue.put(AbortRequestMessage(request_ids=["r"], rpc_id="done"))
        assert (await asyncio.wait_for(orch.rpc_async_queue.get(), 3)).success
        assert not retained.exists() and not deferred.exists()
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, worker, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["0_r", "r__cfg_uncond"])
async def test_active_standalone_abort_precedes_later_child_reservation(name, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue

    orch, clients = _stages("llm")
    group = Mock(state="READY", drain_requests=AsyncMock())
    gate = SharedRequestQueue(group)
    orch.weight_sharing, orch._shared_requests = group, gate
    blocked, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def send(*args, **kwargs):
        blocked.set()
        await release.wait()

    monkeypatch.setattr(clients[0], "add_request_async", send)
    first = _add()
    first.request_id = first.prompt.request_id = name
    assert gate.enqueue(first)
    consumer = asyncio.create_task(gate._consume(orch._dispatch_message, stop))
    try:
        # One event-loop turn reaches the public client submission. There
        # is no suspension with an unpublished owner on a successful ADD.
        await asyncio.sleep(0)
        assert blocked.is_set() and name in orch.request_states and gate.active == name
        later = _add(n=2) if name == "0_r" else _add(companion={"uncond": name}, admission=uuid4().hex)
        assert gate.enqueue(later)
        await orch._handle_abort(AbortRequestMessage(request_ids=[name], rpc_id="abort"))
        assert (await asyncio.wait_for(orch.rpc_async_queue.get(), 3)).success
        assert clients[0].abort_calls == [[name]]
        assert name not in orch.request_states and "r" in gate.pending
        # Even after cleanup the in-flight owner is still draining.
        assert not orch._pending_native_child(name)
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(consumer, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [True, False])
async def test_abort_discards_deferred_stream_artifacts(pending, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from vllm_omni.engine.messages import AbortRequestMessage
    from vllm_omni.engine.shared_request_queue import SharedRequestQueue

    orch, clients = _stages("llm")
    group = Mock(state="READY", drain_requests=AsyncMock())
    gate = SharedRequestQueue(group)
    orch.weight_sharing, orch._shared_requests = group, gate
    blocked, release, stop = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def send(*args, **kwargs):
        blocked.set()
        await release.wait()

    monkeypatch.setattr(clients[0], "add_request_async", send)
    queue = orch.request_async_queue
    task = asyncio.create_task(orch._request_handler())
    worker = asyncio.create_task(gate.run(orch._dispatch_message, stop))
    path = tmp_path / "update"
    path.mkdir()
    try:
        if pending:
            first = _add()
            first.request_id = first.prompt.request_id = "other"
            await queue.put(first)
        parent = _add()
        parent.prompt.resumable = True
        await queue.put(parent)
        await asyncio.wait_for(blocked.wait(), 3)
        update = _add()
        update.type = "streaming_update"
        update.request_artifact_dirs = [str(path)]
        await queue.put(update)
        duplicate = _add()
        duplicate.request_artifact_dirs = [str(path)]
        await queue.put(duplicate)
        assert (await asyncio.wait_for(orch.output_async_queue.get(), 3)).status_code == 409
        assert path.is_dir()
        await queue.put(AbortRequestMessage(request_ids=["r"], rpc_id="cancel"))
        assert (await asyncio.wait_for(orch.rpc_async_queue.get(), 3)).success
        assert not path.exists() and "r" not in gate.pending and "r" not in orch.request_states
    finally:
        stop.set()
        release.set()
        task.cancel()
        await asyncio.gather(task, worker, return_exceptions=True)
