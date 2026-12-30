# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Controller ownership of the token envelope for a worker-supplied full payload."""

import asyncio
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.engine import test_rust_worker_stream as admissions
from tests.worker import test_rust_full as full
from tests.worker import test_rust_stage_topology as topology
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine import stage_engine_core_client as client
from vllm_omni.worker.rust_full import verify_rust_full_stages

native = topology.native
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
PATH = "vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_full_payload"
process = client.StageEngineCoreClientBase.process_engine_inputs


BUILDER = PATH.replace("talker2code2wav", "thinker2talker")
TOKEN_ONLY = BUILDER.replace("full_payload", "token_only")


def _source(name, tokens):
    return SimpleNamespace(
        request_id=name, outputs=[SimpleNamespace(token_ids=tokens), SimpleNamespace(token_ids=[91])], finished=True
    )


def _open(stack, atomic, key="qwen3_omni_moe", *, streaming=False):
    from transformers import Qwen3OmniMoeConfig

    profile = topology.resolve_pipeline_config(key, Qwen3OmniMoeConfig(enable_audio_output=True))
    assert profile is not None and len(profile.stages) == 3
    deploy = topology.DEPLOY / profile.default_deploy_config_name
    config = topology.VllmOmniConfig.from_pipeline_config(
        profile,
        cli_overrides={"skip_tokenizer_init": True, "async_chunk": streaming},
        user_deploy_config=topology.cfg.load_deploy_config(deploy),
    )
    local = [config.stage_by_id(s.stage_id) for s in profile.stages]
    transfer = topology.init.load_omni_transfer_config_for_model(key, str(deploy), local_stages=local)
    for spec in transfer.connectors.values():
        spec.extra["atomic_chunk_shm"] = atomic
    configs = topology._project(local, transfer)
    for cfg in configs:
        cfg.model_config.max_model_len = 4096
    planes, pools = topology._open(local, configs, stack)
    orch, clients = admissions._stages("llm", "llm", "llm")
    orch.async_chunk = streaming
    orch.stage_pools = admissions._build_stage_pools([[c] for c in clients], stage_vllm_configs=configs)
    for i, (peer, src) in enumerate(zip(clients, pools, strict=True)):
        metadata = src.stage_client
        orch.stage_metadata[i] = metadata
        for field in (
            "engine_input_source",
            "custom_process_input_func",
            "requires_multimodal_data",
            "model_stage",
            "async_chunk_prewarm_payload_func",
        ):
            setattr(peer, field, getattr(metadata, field))
        peer.collective_rpc_async = AsyncMock(return_value=src.collective_rpc.return_value)
    return local, configs, planes, orch, clients


async def _admit(orch):
    msg = admissions._add(2)
    msg.prompt.additional_information = None
    await orch._handle_add_request(msg)
    return orch.request_states["r"]


def _publish(tx, state, tokens):
    producer = full._request()
    producer.external_req_id = state.shm_stream_ids[0].wire
    tx.register_request(producer)
    for token in tokens:
        row = full._output(token)
        tx.reserve_output(row)
        tx.publish_output(row)
    tx.request_terminal({"r"})
    tx.drain_outputs()
    return producer.external_req_id


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("key", ["qwen3_omni_moe", "qwen3_omni_moe_resumable", "qwen3_omni_moe_thinker"])
async def test_qwen3_omni_uses_typed_default_on_full_worker_edge(native, monkeypatch, atomic, key):
    with ExitStack() as stack:
        local, configs, planes, orch, clients = _open(stack, atomic, key)
        await verify_rust_full_stages(orch.stage_pools, local_stages=local)
        assert orch.stage_metadata[2].custom_process_input_func is None
        state = await _admit(orch)
        output = _source("r", [11, 24, 33])
        before = native.default_input_counts()[PATH]
        _, tx, rx = planes
        wire = _publish(tx, state, output.outputs[0].token_ids)

        def fallback(*args, **kwargs):
            raise AssertionError("Python default reached")

        monkeypatch.setattr(client, "_default_process_engine_inputs", fallback)
        await orch._forward_to_next_stage("r", 1, output, state, src_replica_id=0)
        assert len(clients[2].add_request_calls) == 1
        assert native.default_input_counts()[PATH] == before + 1
        received = clients[2].add_request_calls[0][0]
        assert list(received.prompt_token_ids) == [11, 24, 33]
        assert received.external_req_id == wire
        rx.register_receivers([OmniChunkRecvHandle("r", received.external_req_id)])
        full._until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert rx.recv_full_payload_inputs(None) is not None
        packet = rx.pop_local_stage_payload("r")
        assert list(packet["codes"]["audio"]) == [11, 24, 33, 21, 34, 43]
        assert tx.coverage()["endpoint"]["sent"] == 1
        rx.abort_requests({"r"})


def _metadata(media=False):
    return SimpleNamespace(
        stage_id=2,
        stage_type="llm",
        model_stage="code2wav",
        custom_process_input_func=None,
        engine_input_source=[1],
        requires_multimodal_data=media,
    )


def _configs():
    return full._config(1, "scope", streaming=False), full._config(2, "scope", streaming=False)


@pytest.mark.parametrize("media", [True, False])
@pytest.mark.parametrize(
    "shape", ["single", "batch", "duplicate", "short", "long", "empty", "no_outputs", "nondict", "none", "missing_id"]
)
def test_default_prompt_reference_parity(native, monkeypatch, media, shape):
    source, target = _configs()
    meta = _metadata(media)
    first, second = object(), object()
    rows = [_source("a", [5, 6]), _source("b", (9, 8))]
    prompt: Any = [{"multi_modal_data": first}, {"multi_modal_data": second}]
    if shape == "single":
        rows = rows[:1]
        prompt = prompt[0]
    if shape == "duplicate":
        rows[1].request_id = "a"
    if shape == "short":
        prompt = prompt[:1]
    if shape == "long":
        prompt.append("extra")
    if shape == "empty":
        rows = []
    if shape == "no_outputs":
        rows[-1].outputs = []
    if shape == "nondict":
        prompt = "text"
    if shape == "none":
        prompt = None
    if shape == "missing_id":
        del rows[0].request_id

    def run():
        return process(meta, target, rows, prompt, source_vllm_config=source)

    with monkeypatch.context() as mp:
        mp.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "python")
        try:
            expected = run()
        except (AttributeError, KeyError, IndexError) as exc:
            expected = type(exc)
    before = native.default_input_counts()[PATH]
    if isinstance(expected, type):
        with pytest.raises(expected):
            run()
        assert native.default_input_counts()[PATH] == before
    else:
        actual = run()
        assert actual == expected
        assert all(item["prompt_token_ids"] is row.outputs[0].token_ids for item, row in zip(actual, rows, strict=True))
        assert native.default_input_counts()[PATH] == before + 1


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_controller_default_tripwire_is_specific_to_rust_full(native, monkeypatch, backend):
    row = _source("a", [8])
    with pytest.raises(RuntimeError, match="Python default"):
        client._default_process_engine_inputs([row], {}, False)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    assert process(_metadata(), None, [row], {}) == [{"prompt_token_ids": [8], "multi_modal_data": None}]


@pytest.mark.parametrize(
    "case", ["unbound", "source", "target", "mode", "hook", "id", "bool", "name", "stage", "media", "python"]
)
def test_unregistered_default_edges_are_rejected_before_reading_rows(native, case):
    source, target = _configs()
    meta = _metadata()
    if case == "unbound":
        source = None
    if case == "source":
        source = full._config(0, "scope", streaming=False)
    if case == "target":
        target = full._config(1, "scope", streaming=False)
    if case == "mode":
        source = full._config(1, "scope")
        target = full._config(2, "scope")
    if case == "hook":
        source.model_config.custom_process_next_stage_input_func = PATH.replace("qwen3_omni", "qwen2_5_omni")
    if case == "id":
        meta.engine_input_source = [0]
    if case == "bool":
        meta.engine_input_source = [True]
    if case == "name":
        meta.model_stage = "talker"
    if case == "stage":
        meta.stage_id = 1
    if case == "media":
        local, transfer = topology._stages("qwen3_omni_moe", False)
        _, source, target = topology._project(local, transfer)
        meta.requires_multimodal_data = True
    if case == "python":
        meta.custom_process_input_func = lambda *a: pytest.fail("fallback invoked")
    before = native.default_input_counts()[PATH]
    expected = "native stage input processor" if case == "python" else "unregistered rust_full default input edge"
    with pytest.raises(ValueError, match=expected):
        process(meta, target, [object()], None, source_vllm_config=source)
    assert native.default_input_counts()[PATH] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("fault", ["empty", "no_tokens", "source", "update"])
async def test_handoff_rejection_reclaims_only_its_published_frame(native, monkeypatch, atomic, fault):
    with ExitStack() as stack:
        local, _, (first, tx, rx), orch, clients = _open(stack, atomic)
        await verify_rust_full_stages(orch.stage_pools, local_stages=local)
        state = await _admit(orch)
        update = fault == "update"
        if update:
            await orch._forward_to_next_stage(
                "r", 1, _source("r", [9]), state, src_replica_id=0, is_streaming_session=True
            )
            assert len(clients[2].add_request_calls) == 1
            assert 2 in state.stage_submit_ts

        peer = native.ShmBackend(tx.coverage()["runtime"][2], 2, atomic)
        stack.callback(peer.close)
        wire = _publish(tx, state, [11])
        key = f"{wire}_1_0"
        path = Path("/dev/shm", peer.name(key))
        assert path.exists()
        released = []
        for c, p in zip(clients, (first, tx, rx), strict=True):

            async def utility(method, ids, plane=p):
                assert method == "omni_release_request_resources"
                released.append((tuple(ids), plane.release_shm_resources(ids)))

            monkeypatch.setattr(c, "call_utility_async", utility, raising=False)
        before = native.default_input_counts()[PATH]
        bad = _source("r", [11])
        with monkeypatch.context() as patch:
            if fault == "source":
                patch.setattr(orch.stage_pools[1], "_stage_vllm_config", None)
            elif fault == "no_tokens":
                del bad.outputs[0].token_ids
            else:
                bad.outputs.clear()
            await orch._forward_to_next_stage(
                "r", 1, bad, state, src_replica_id=0, is_streaming_session=update, is_final_update=update
            )
        await asyncio.gather(*(f for pool in orch.stage_pools for f in pool._release_flushers.values()))
        error = orch.output_async_queue.get_nowait()
        assert error.request_id == "r" and error.stage_id == 2 and not error.fatal
        assert error.status_code == 502 and error.error_type == "NativeWorkerHandoffError"
        assert ("Missing source" if fault == "source" else "Missing token output") in error.error
        assert native.default_input_counts()[PATH] == before
        assert not orch.request_states and rx._endpoint.stream("r") is None
        assert len(clients[2].add_request_calls) == int(update)
        assert clients[2].abort_calls == ([["r"]] if update else [])
        assert sorted(released) == [((wire,), 0), ((wire,), 0), ((wire,), 1)]
        assert not path.exists() and peer.claim(key)[0] == "miss"

        # A late callback for the old request must not tear down a reused ID.
        fresh = await _admit(orch)
        new_wire = _publish(tx, fresh, [17])
        assert new_wire != wire
        bad.outputs.clear()
        with monkeypatch.context() as patch:
            patch.setattr(orch.stage_pools[2], "live_replica_ids", lambda: [])
            await orch._forward_to_next_stage("r", 1, bad, state, src_replica_id=0)
        assert orch.request_states.get("r") is fresh and orch.output_async_queue.empty()
        assert len(released) == 3 and native.default_input_counts()[PATH] == before
        await orch._forward_to_next_stage("r", 1, _source("r", [17]), fresh, src_replica_id=0)
        received = clients[2].add_request_calls[-1][0]
        assert received.external_req_id == new_wire
        rx.register_receivers([OmniChunkRecvHandle("r", new_wire)])
        full._until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert rx.recv_full_payload_inputs(None) is not None
        assert list(rx.pop_local_stage_payload("r")["codes"]["audio"]) == [17, 27]
        assert native.default_input_counts()[PATH] == before + 1
        rx.abort_requests({"r"})


@pytest.mark.asyncio
@pytest.mark.parametrize("exception", [RuntimeError, IndexError, asyncio.CancelledError])
async def test_handoff_does_not_intercept_unrelated_errors(native, monkeypatch, exception):
    with ExitStack() as stack:
        _, _, _, orch, _ = _open(stack, False)
        state = await _admit(orch)

        def broken(*args, **kwargs):
            raise exception("unexpected")

        monkeypatch.setattr(client.StageEngineCoreClientBase, "process_engine_inputs", staticmethod(broken))
        with pytest.raises(exception, match="unexpected"):
            await orch._forward_to_next_stage("r", 1, _source("r", [7]), state)
        assert orch.request_states["r"] is state and orch.output_async_queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["python", "rust"])
async def test_control_handoff_preserves_previous_call_signature(native, monkeypatch, backend):
    with ExitStack() as stack:
        _, _, _, orch, clients = _open(stack, False)
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        state = await _admit(orch)

        def control(metadata, vllm_config, source_outputs, prompt, streaming_context):
            return process(metadata, vllm_config, source_outputs, prompt, streaming_context)

        monkeypatch.setattr(client.StageEngineCoreClientBase, "process_engine_inputs", staticmethod(control))
        await orch._forward_to_next_stage("r", 1, _source("r", [3, 4]), state)
        assert list(clients[2].add_request_calls[0][0].prompt_token_ids) == [3, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize("placement", ["source", "target", "media", "distributed-media"])
async def test_default_input_topology_rejected_before_worker_rpc(native, placement):
    with ExitStack() as stack:
        _, configs, _, orch, clients = _open(stack, False)
        if placement in {"source", "target"}:
            index = 1 if placement == "source" else 2
            del configs[index].model_config.stage_connector_config[topology.TOPOLOGY]
            expected = "complete projection"
        else:
            clients[2].requires_multimodal_data = True
            for config in configs:
                spec = config.model_config.stage_connector_config
                if placement == "distributed-media":
                    del spec[topology.TOPOLOGY]
                else:
                    spec[topology.TOPOLOGY][2]["multimodal"] = True
            expected = "Code2Wav default input cannot require prompt media"
        with pytest.raises(ValueError, match=expected):
            await verify_rust_full_stages(orch.stage_pools)
        for c in clients:
            c.collective_rpc_async.assert_not_awaited()


def test_projected_target_includes_source_identity_for_direct_use(native):
    local, transfer = topology._stages("qwen3_omni_moe", False)
    _, _, target = topology._project(local, transfer)
    # Standalone projected calls bind both ends from the verified graph.
    before = native.default_input_counts()[PATH]
    assert process(_metadata(), target, [_source("r", [12])], {}, source_vllm_config=None) == [
        {"prompt_token_ids": [12], "multi_modal_data": None}
    ]
    assert native.default_input_counts()[PATH] == before + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_resolved_controller_counts_only_the_active_handoffs(native, streaming):
    with ExitStack() as stack:
        local, _, _, orch, clients = _open(stack, False, streaming=streaming)
        await verify_rust_full_stages(orch.stage_pools, local_stages=local)
        assert native.CONTROLLER_COUNTER_ABI == 2
        assert TOKEN_ONLY not in native.engine_edge_counts()

        def counters():
            return {
                "calls": native.input_policy_counts()[TOKEN_ONLY],
                "default": native.default_input_counts()[PATH],
                **native.worker_input_counts(BUILDER, TOKEN_ONLY),
                **native.prewarm_prompt_counts(),
            }

        before = counters()
        state = await _admit(orch)
        if not streaming:
            first = _source("r", [41])
            first.prompt_token_ids = [151644, 872, 11, 151644, 77091]
            first.outputs[0].cumulative_token_ids = [41]
            await orch._forward_to_next_stage("r", 0, first, state, src_replica_id=0)
            await orch._forward_to_next_stage("r", 1, _source("r", [55]), state, src_replica_id=0)
        assert [len(c.add_request_calls) for c in clients] == [1, 1, 1]
        used = int(not streaming)
        assert {name: value - before[name] for name, value in counters().items()} == {
            "calls": used,
            "attempts": used,
            "succeeded": used,
            "errors": 0,
            "default": used,
            "target_1": int(streaming),
            "target_2": int(streaming),
            "unattributed": 0,
        }


def test_controller_diagnostics_reject_misattribution_and_failed_sizing(native):
    engine = native.engine_edge_counts()
    with pytest.raises(ValueError, match="not exclusive"):
        native.worker_input_counts(PATH, TOKEN_ONLY)
    with pytest.raises(ValueError, match="not exclusive"):
        native.worker_input_counts(BUILDER, next(iter(engine)))
    before = native.worker_input_counts(BUILDER, TOKEN_ONLY)
    with pytest.raises(IndexError):
        native.InputPolicy(TOKEN_ONLY).transform([SimpleNamespace(outputs=[])])
    after = native.worker_input_counts(BUILDER, TOKEN_ONLY)
    assert {name: value - before[name] for name, value in after.items()} == {"attempts": 1, "succeeded": 0, "errors": 1}
    assert engine == native.engine_edge_counts()

    sizes = native.prewarm_prompt_counts()
    for target in (None, 0, -1, 3, True, "1", 10**40):
        assert native.prewarm_prompt_length([3], target=target) == 1
    assert native.prewarm_prompt_length([]) == 1
    with pytest.raises(TypeError):
        native.prewarm_prompt_length([None], target=1)
    assert native.prewarm_prompt_counts() == dict(sizes, unattributed=sizes["unattributed"] + 8)


def test_default_input_outcomes_include_failed_handoffs(native):
    local, transfer = topology._stages("qwen3_omni_moe", False)
    _, source, target = topology._project(local, transfer)
    with pytest.raises(ValueError, match="unregistered default"):
        native.worker_input_counts(BUILDER, None)

    before = native.worker_input_counts(PATH, None)
    rejected = _source("r", [1])
    rejected.outputs.clear()
    with pytest.raises(IndexError):
        process(_metadata(), target, [rejected], {}, source_vllm_config=source)
    process(_metadata(), target, [_source("r", [2])], {}, source_vllm_config=source)
    after = native.worker_input_counts(PATH, None)
    assert {name: value - before[name] for name, value in after.items()} == {"attempts": 2, "succeeded": 1, "errors": 1}


def test_outdated_controller_abi_rejected_before_admission(native, monkeypatch):
    from vllm_omni.worker import rust_full

    monkeypatch.setattr(native, "CONTROLLER_COUNTER_ABI", 1)
    with pytest.raises(RuntimeError, match="controller ABI 2"):
        rust_full._extension()
