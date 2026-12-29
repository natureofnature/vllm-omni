# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Qwen3-TTS processor parity and real two-stage SHM handoff."""

import uuid
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_full import _config, _output, _plane, _request, _until
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.core.sched.output import OmniChunkCommit, OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE
from vllm_omni.model_executor.stage_input_processors import qwen3_tts as reference
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
MODULE = "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _configuration(stage, scope, streaming=True, atomic=True, **extra):
    config = _config(stage, scope, streaming=streaming, atomic=atomic)
    model = config.model_config
    model.model_stage = ("qwen3_tts", "code2wav")[stage]
    model.worker_type = "generation" if stage else "ar"
    model.custom_process_next_stage_input_func = (
        None if stage else MODULE + ("async_chunk" if streaming else "full_payload")
    )
    model.supports_resumable_speech = False
    model.stage_connector_config["extra"].update(extra)
    return config


def _policy(native, streaming, settings):
    config = _configuration(0, "standalone", streaming)
    model = config.model_config
    return native.StagePolicy(model.custom_process_next_stage_input_func, config, model, settings)


def _request_info(stream="s", **overrides):
    entries = {
        "speaker": SimpleNamespace(list_data=["  Test Voice  "]),
        "language": SimpleNamespace(list_data=["Chinese"]),
        "_qwen3_tts_text_ids": SimpleNamespace(list_data=[[1, 2, 3]]),
        "meta.joyai_finish_on_next_stop": SimpleNamespace(scalar_data=True),
    }
    entries.update({key: SimpleNamespace(list_data=[value]) for key, value in overrides.items()})
    req = _request()
    req.external_req_id = stream
    req.output_token_ids = [8, 9, 2150]
    req.additional_information = SimpleNamespace(entries=entries)
    req.is_finished = lambda: False
    return req


def _equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k, value in expected.items():
            _equal(actual[k], value)
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


def _manager(settings):
    return SimpleNamespace(
        connector=SimpleNamespace(config=settings),
        code_prompt_token_ids=defaultdict(list),
        ramp_chunk_count=defaultdict(int),
        scheduler_max_num_seqs=4,
        request_payload={},
    )


def _step(native, manager, request, payload, finished=False):
    stream = request.external_req_id
    index = manager.ramp_chunk_count[stream]
    expected = reference.talker2code2wav_async_chunk(manager, payload, request, finished)
    actual = native.build(payload, request, finished, index)
    _equal(actual, None if expected is None else to_dict(expected))
    if actual:
        manager.ramp_chunk_count[stream] += 1
    return actual


@pytest.mark.parametrize(
    "settings",
    [
        {"codec_chunk_frames": 25, "initial_codec_chunk_frames": 1, "codec_left_context_frames": 72},
        {"codec_chunk_frames": 7, "initial_codec_chunk_frames": 99},
        {"codec_chunk_frames": 7},
        {"codec_chunk_frames": 4, "codec_chunk_ramp": [1, 2, 4]},
        {"codec_chunk_frames": 3, "codec_chunk_ramp": "1,1,2"},
        {"codec_chunk_frames": 3, "codec_chunk_ramp": "bad,0"},
        {"codec_chunk_frames": 1},
        {
            "codec_chunk_frames": 5,
            "codec_chunk_adaptive": True,
            "codec_chunk_safety_margin_ms": 1e9,
            "codec_chunk_ramp_divisor": 10**9,
            "codec_chunk_ramp": [1, 2],
            "initial_codec_chunk_frames": 1,
        },
    ],
)
def test_independent_streams_flush_only_unpublished_frames(native, settings):
    policy = _policy(native, True, settings)
    manager = _manager(settings)
    requests = [_request_info("a"), _request_info("b", initial_codec_chunk_frames=3)]
    for index in range(30):
        for request in requests:
            valid = index not in (0, 9)
            packet = {
                "codes": {"audio": torch.tensor([[9, 9], [index, index + 1]], dtype=torch.int32)},
                "meta": {
                    "codec_frame_valid": torch.tensor([not valid, valid]),
                    "first_audio": torch.tensor([False, index == 1]),
                },
            }
            _step(policy, manager, request, packet)
    for request in requests:
        _step(policy, manager, request, None, True)
        eof = _step(policy, manager, request, None, True)
        assert eof["codes"]["audio"].numel() == 0
        policy.clear(request.external_req_id)


@pytest.mark.parametrize(
    "reference_codes", [torch.arange(10), torch.arange(10).reshape(5, 2), torch.arange(3), torch.ones(1, 2, 1)]
)
def test_reference_tail_once_per_segment_and_reuse(native, reference_codes):
    settings = {"codec_chunk_frames": 2, "initial_codec_chunk_frames": 1, "ref_code_context_frames": 2}
    policy, manager = _policy(native, True, settings), _manager(settings)
    request = _request_info()
    request.additional_information.entries["_qwen3_tts_text_ids"] = SimpleNamespace(
        tensor_data=b"ids", tensor_shape=[1, 5]
    )
    first = {"codes": {"audio": torch.tensor([2, 3]), "ref": reference_codes}, "meta": {"first_audio": True}}
    _step(policy, manager, request, first)
    _step(policy, manager, request, {"codes": {"audio": torch.tensor([0, 0])}})
    _step(policy, manager, request, {"codes": {"audio": torch.tensor([4, 5])}}, True)
    policy.reset_segment("s")
    manager.ramp_chunk_count.clear()
    manager.code_prompt_token_ids.clear()
    manager._qwen3_tts_emitted_frames.clear()
    _step(policy, manager, request, {"codes": {"audio": torch.tensor([6, 7])}})
    policy.clear("s")
    _step(policy, _manager(settings), request, {"codes": {"audio": torch.tensor([7, 8])}})


def test_explicit_whole_utterance_and_invalid_frames(native):
    settings = {"codec_chunk_frames": 2, "initial_codec_chunk_frames": 1}
    policy, manager = _policy(native, True, settings), _manager(settings)
    req = _request_info(full_utterance_decode=True)
    for index in range(5):
        assert _step(policy, manager, req, {"codes": {"audio": torch.tensor([index, index + 1])}}) is None
    final = _step(policy, manager, req, None, True)
    assert final["codes"]["audio"].numel() == 10
    for data in (
        {"codes": {"audio": torch.ones(2, 2, 2)}},
        {"codes": {"audio": torch.ones(2)}, "meta": {"codec_frame_valid": torch.empty(0)}},
    ):
        with pytest.raises(ValueError):
            policy.build(data, req, False, 1)
    assert policy.stats()["build_errors"] == 2


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("ref", [None, torch.tensor([1, 2, 3]), [torch.arange(6).reshape(3, 2)], torch.arange(4)])
def test_full_and_token_placeholder_match_filtered_rows_and_reference(native, nested, ref):
    request = _request_info()
    mm = {
        "codes": {
            "audio": torch.tensor([[0, 0], [-1, 4], [2, 3], [7, 8], [2048, 9], [10, 11]], dtype=torch.int32),
            "ref": ref,
        },
        "meta": {"ref_code_len": torch.tensor([3, 1])},
    }
    payload = mm if nested else {f"{k}.{name}": value for k, entries in mm.items() for name, value in entries.items()}
    actual = _policy(native, False, {}).build(payload, request, True, 0)
    _equal(actual, reference.talker2code2wav_full_payload(None, payload, request))
    source = SimpleNamespace(
        finished=True, outputs=[SimpleNamespace(multimodal_output=mm, cumulative_token_ids=request.output_token_ids)]
    )
    sources = [SimpleNamespace(finished=False), source, SimpleNamespace(finished=True, outputs=[SimpleNamespace()])]
    prompt = [{}, {"additional_information": {"speaker": ["A"], "language": ["English"]}}]
    actual = native.InputPolicy(MODULE + "token_only").transform(sources, prompt)
    assert actual == reference.talker2code2wav_token_only(sources, prompt)


@pytest.mark.parametrize(
    "payload", [None, {}, {"codes.audio": torch.empty(0)}, {"codes.audio": torch.tensor([[-1, 1], [0, 0]])}]
)
def test_unusable_full_payload_delivers_one_placeholder_frame(native, payload):
    req = _request_info()
    result = _policy(native, False, {}).build(payload, req, True, 0)
    _equal(result, reference.talker2code2wav_full_payload(None, payload, req))
    assert result["codes"]["audio"].tolist() == [1] * 16


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_real_tts_edge_evidence_and_shipped_topology(native, monkeypatch, atomic, streaming):
    # Use one strict guard per process. Two real worker planes share the
    # process here so a reference callback on either stage fails the test.
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    scope = uuid.uuid4().hex
    config = VllmOmniConfig.from_pipeline_config(QWEN3_TTS_PIPELINE, cli_overrides={"async_chunk": streaming})
    pools = []
    planes = []
    with ExitStack() as stack:
        for stage in (0, 1):
            runtime = _configuration(
                stage,
                scope,
                streaming,
                atomic,
                codec_chunk_frames=25,
                initial_codec_chunk_frames=1,
                codec_left_context_frames=72,
            )
            declared = config.stage_by_id(stage)
            metadata = extract_stage_metadata_from_omni_stage_config(declared)
            assert (
                declared.custom_process_next_stage_input_func
                == runtime.model_config.custom_process_next_stage_input_func
            )
            plane = _plane(runtime, stack)
            plane.set_omni_connector_output_sink(lambda output: None)
            planes.append(plane)
            pools.append(
                SimpleNamespace(
                    stage_client=metadata,
                    stage_type="llm",
                    stage_vllm_config=runtime,
                    live_replica_ids=lambda: [0],
                    collective_rpc=AsyncMock(return_value=[plane.coverage()]),
                )
            )
        await verify_rust_full_stages(pools)
        sender, receiver = planes
        receiver.set_omni_connector_output_sink(None)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request_info())
        for value in (4, 5, 2150):
            output = _output(value)
            row = output.inter_stage_outputs[0]
            row["meta.codec_frame_valid"] = torch.tensor([value != 2150])
            if value == 4:
                ref = torch.tensor([[8, 9]])
                row["codes.ref"] = ref if streaming else [ref]
                row["meta.ref_code_len"] = torch.tensor([1])
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
        if not streaming:
            assert receiver.recv_full_payload_inputs(None)
        signals = receiver.get_omni_connector_output()
        assert signals.request_metadata["r"].prompt_token_ids
        assert sender.coverage()["endpoint"]["sent"] == (2 if streaming else 1)
        first = receiver.pop_local_stage_payload("r")
        assert first["meta"]["left_context_size"] == 1
        assert first["codes"]["audio"].tolist() == ([8, 4, 9, 14] if streaming else [8, 4, 5, 9, 14, 15])
        if streaming:
            _until(lambda: receiver.coverage()["endpoint"]["received"] == 2)
            assert receiver.get_omni_connector_output().chunk_finished_req_ids == {"r"}
            last = receiver.pop_local_stage_payload("r")
            assert last["codes"]["audio"].tolist() == [5, 15]
            assert last["meta"]["finished"]
        receiver.abort_requests({"r"})
        for plane in planes:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        tx = sender.coverage()["execution"]
        rx = receiver.coverage()["execution"]
        assert tx["policy"]["emitted"] > 0 and tx["policy"]["request_errors"] == 0
        assert (
            tx["outbound"]["encoded"] == tx["outbound"]["sent"] == rx["inbound"]["decoded"] == rx["inbound"]["received"]
        )
        assert rx["outbound"] is tx["inbound"] is None


@pytest.mark.parametrize("atomic", [False, True])
def test_batch_dynamic_initial_width_includes_every_valid_stream(native, atomic):
    settings = {"codec_chunk_frames": 25, "initial_codec_chunk_frames": 0}
    scope = uuid.uuid4().hex
    manager = _manager(settings)
    requests = [_request_info(f"s{i}") for i in range(4)]
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, atomic)
        stack.callback(peer.close)
        sender = _plane(_configuration(0, scope, atomic=atomic, **settings), stack)
        for i, request in enumerate(requests):
            request.req_id = f"r{i}"
            sender.register_request(request)
        for step in range(1, 17):
            rows = [{"codes": {"audio": torch.tensor([[step, i]])}} for i in range(4)]
            expected = reference.talker2code2wav_async_chunk_batch(manager, rows, requests, [False] * 4)
            output = _output(step)
            output.req_ids = [request.req_id for request in requests]
            output.pooler_output = output.inter_stage_outputs = rows
            output.sampled_token_ids = [[step] for _ in requests]
            sender.reserve_output(output)
            sender.publish_output(output)
            sender.drain_outputs()
            for req, packet in zip(requests, expected, strict=True):
                status, data, reason = peer.claim(f"{req.external_req_id}_0_0")
                if packet is None:
                    assert status == "miss", reason
                else:
                    assert step == 16 and status == "claimed", reason
                    _equal(native.decode_payload(data), to_dict(packet))
        assert sender.coverage()["producer"]["emitted"] == 4
        sender.abort_requests({req.req_id for req in requests})


def test_malformed_frame_failure_is_request_local_under_dynamic_schedule(native):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        sender = _plane(_configuration(0, scope, codec_chunk_frames=1, initial_codec_chunk_frames=0), stack)
        bad, good = _request_info("a"), _request_info("b")
        bad.req_id, good.req_id = "bad", "good"
        for req in (bad, good):
            sender.register_request(req)
        output = _output(6)
        output.req_ids = ["bad", "good"]
        output.sampled_token_ids = [[1], [6]]
        output.pooler_output = output.inter_stage_outputs = [
            {"codes.audio": torch.ones(1, 2, 1)},
            {"codes.audio": torch.tensor([[6, 10]])},
        ]
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.drain_outputs()
        assert set(sender.get_omni_connector_output().permanent_send_failures) == {"bad"}
        assert peer.claim("a_0_0")[0] == "miss"
        status, data, reason = peer.claim("b_0_0")
        assert status == "claimed", reason
        assert native.decode_payload(data)["codes"]["audio"].tolist() == [6, 10]
        policy = sender.coverage()["execution"]["policy"]
        assert policy["request_errors"] == policy["build_errors"] == 1 and policy["emitted"] == 1
        sender.abort_requests({"bad", "good"})


def test_tts_legacy_builder_hooks_cannot_be_used_in_strict_mode(native):
    from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires

    guard = WorkerTripwires(strict=True)
    try:
        for name in ("async_chunk", "async_chunk_batch", "full_payload", "token_only"):
            with pytest.raises(RuntimeError, match="python_builder"):
                getattr(reference, "talker2code2wav_" + name)()
        assert guard.snapshot()["counts"]["python_builder"] == 4
    finally:
        guard.close()


@pytest.mark.parametrize("trace", ["fast", "slow", "stall", "greedy"])
def test_default_adaptive_controller_replays_reference_timestamps(native, monkeypatch, trace):
    settings = {"codec_chunk_adaptive": True}
    manager = _manager(settings)
    policy = _policy(native, True, settings)
    request = _request_info()
    now = 100.0
    monkeypatch.setattr(reference, "time", SimpleNamespace(monotonic=lambda: now))
    emitted = []
    for i in range(125):
        if trace == "fast":
            now += 0.003
        elif trace == "slow":
            now += 0.135
        elif trace == "stall":
            now += 1.45 if i in (11, 37, 85) else 0.019
        else:
            now += 0.031
        data = {"codes": {"audio": torch.tensor([i, i + 1])}}
        index = manager.ramp_chunk_count["s"]
        expected = reference.talker2code2wav_async_chunk(manager, data, request, i == 124)
        actual = policy.build(data, request, i == 124, index, observed_at=now)
        _equal(actual, None if expected is None else to_dict(expected))
        if actual is not None:
            manager.ramp_chunk_count["s"] += 1
            emitted.append(actual["codes"]["audio"].numel() // 2)
    state = manager._adaptive_states["s"]
    assert sum(emitted) == 125 and emitted[:2] == [4, 6]
    if trace == "fast":
        assert state.steady_state_reached and emitted[2] == 25
    elif trace == "slow":
        assert not state.steady_state_reached and emitted[2] > 8
    elif trace == "greedy":
        assert 8 < emitted[2] < 25


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
def test_real_plane_reports_placeholder_and_malformed_reference(native, caplog, streaming, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, atomic)
        stack.callback(peer.close)
        plane = _plane(_configuration(0, scope, streaming, atomic), stack)
        plane.register_request(_request())
        output = _output(7)
        row = output.inter_stage_outputs[0]
        if streaming:
            row["codes.ref"] = torch.arange(3)
        else:
            row["codes.audio"] = torch.tensor([[0, 0], [-1, 3], [2048, 7]])
        plane.reserve_output(output)
        plane.publish_output(output)
        plane.request_terminal({"r"})
        plane.drain_outputs()
        status, data, error = peer.claim("s_0_0")
        assert status == "claimed", error
        packet = native.decode_payload(data)
        metrics = plane.coverage()["execution"]["policy"]
        assert metrics["placeholder_frames"] == int(not streaming)
        assert metrics["skipped_references"] == int(streaming)
        if streaming:
            assert "Ignoring malformed ref_code" in caplog.text
            assert packet["codes"]["audio"].tolist() == [7, 17]
        else:
            assert "audio empty after codec filter" in caplog.text
            assert packet["codes"]["audio"].tolist() == [1] * 16


@pytest.mark.parametrize("source", ["attribute", "additional", "buffer", "absent"])
def test_real_plane_preserves_terminal_stamp_sources(native, source):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        plane = _plane(_configuration(0, scope), stack)
        request = _request()
        if source == "attribute":
            request._joyai_finish_on_next_stop = True
        elif source == "additional":
            request.additional_information = SimpleNamespace(
                entries={"meta.joyai_finish_on_next_stop": SimpleNamespace(scalar_data=True)}
            )
        elif source == "buffer":
            request.model_intermediate_buffer = {"meta": {"joyai_finish_on_next_stop": 1}}
        plane.register_request(request)
        plane.request_terminal({"r"})
        plane.drain_outputs()
        status, data, error = peer.claim("s_0_0")
        assert status == "claimed", error
        packet = native.decode_payload(data)
        assert packet["meta"]["finished"] and packet["codes"]["audio"].numel() == 0
        assert packet["meta"].get("joyai_finish_on_next_stop", False) is (source != "absent")


@pytest.mark.parametrize("settings", [{"codec_chunk_ramp": [1, 3]}, {"codec_chunk_adaptive": True}])
def test_segment_reference_reuse_via_real_manager_and_commit(native, monkeypatch, settings):
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    def run(backend):
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        scope = uuid.uuid4().hex
        config = _configuration(0, scope, codec_chunk_frames=3, **settings)
        config.model_config.supports_resumable_speech = True
        with ExitStack() as stack:
            peer = native.ShmBackend(scope, 1, True)
            stack.callback(peer.close)
            if backend == "python":
                tx = OmniRunnerDataPlane(config, config.model_config)
                stack.callback(tx.close)
            else:
                tx = _plane(config, stack)
            results = []
            for segment in range(2):
                request = _request()
                request.resumable = segment == 0
                request.segment_generation = segment
                tx.register_request(request)
                output = _output(segment + 1)
                if segment == 0:
                    output.inter_stage_outputs[0]["codes.ref"] = torch.tensor([[6, 7]])
                if backend == "python":
                    tx.reserve_outputs(["r"])
                else:
                    tx.reserve_output(output)
                tx.publish_output(output)
                tx.drain_outputs()
                tx.commit_resumable_outputs(
                    [OmniChunkCommit("r", [segment + 1], segment_finished=segment == 0, request_finished=segment == 1)]
                )
                tx.drain_outputs()
                status, data, error = peer.claim(f"s_0_{segment}")
                assert status == "claimed", error
                results.append(native.decode_payload(data))
            return results

    reference_packets = run("python")
    actual = run("rust_full")
    for packet, expected in zip(actual, reference_packets, strict=True):
        _equal(packet, expected)
