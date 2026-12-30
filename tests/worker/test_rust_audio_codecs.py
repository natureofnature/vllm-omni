# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential codec windows with real pipeline hooks, wire data, and SHM."""

import importlib
import uuid
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires
from tests.worker.test_rust_full import _config, _output, _plane, _request, _until
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import _select_processor_funcs
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
STREAM = ["lfm3_audio", "lfm3_omni", "arktts", "breeze", "fish_omni", "fish_qwen3_omni", "voxtral_tts", "miso_tts"]
FULL = ["lfm3_audio", "lfm3_omni", "covo_audio"]
ROUTES = [(key, True) for key in STREAM] + [(key, False) for key in FULL]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _configuration(key, stage, streaming, settings, *, scope="standalone", atomic=True):
    profile = resolve_pipeline_config(key)
    declared = profile.stages[stage]
    config = _config(stage, scope, streaming=streaming, atomic=atomic)
    model = config.model_config
    model.model_stage = declared.model_stage
    model.worker_type = declared.execution_type.value.removeprefix("llm_")
    model.custom_process_next_stage_input_func = _select_processor_funcs(declared, streaming)[1]
    model.supports_resumable_speech = False
    extra = model.stage_connector_config["extra"]
    extra.pop("codec_chunk_frames", None)
    extra.update(settings)
    return config


def _hook(path):
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _request_info(stream="s", initial=None):
    request = _request()
    request.external_req_id = stream
    request.is_finished = lambda: False
    request.output_token_ids = []
    entries = {} if initial is None else {"initial_codec_chunk_frames": SimpleNamespace(list_data=[initial])}
    request.additional_information = SimpleNamespace(entries=entries)
    return request


def _manager(settings):
    return SimpleNamespace(
        connector=SimpleNamespace(config={"extra": settings}),
        request_payload={},
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        scheduler_max_num_seqs=4,
    )


def _codec(native, key, settings, streaming=True):
    config = _configuration(key, 0, streaming, settings)
    model = config.model_config
    path = model.custom_process_next_stage_input_func
    return native.StagePolicy(path, config, model, settings), _hook(path)


def _frame(key, value):
    if key == "miso_tts":
        return torch.arange(32, dtype=torch.int16).reshape(1, 32) + value
    if key.startswith("lfm3"):
        return torch.arange(12, dtype=torch.int16).reshape(1, 12) + value
    if key == "fish_omni":
        return torch.tensor([[248099 + value, *range(value, value + 10)]], dtype=torch.int32)
    if key == "breeze":
        return torch.arange(16, dtype=torch.int32).reshape(1, 16) + value
    return torch.tensor([[value, value + 1, value + 2]], dtype=torch.int32)


def _compare(native, builder, reference, manager, request, row, finished):
    stream = request.external_req_id
    index = manager.put_req_chunk[stream]
    expected = reference(manager, row, request, finished)
    actual = builder.build(row, request, finished, index)
    if expected is None:
        assert actual is None
    else:
        manager.put_req_chunk[stream] += 1
        _equal(actual, to_dict(expected))
        _equal(native.decode_payload(native.encode_payload(actual)), actual)
    return actual


@pytest.mark.parametrize("key", STREAM)
@pytest.mark.parametrize("on_last", [False, True])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {
            "codec_chunk_frames": 5,
            "codec_left_context_frames": 1,
            "initial_codec_chunk_frames": 2,
            "codec_chunk_frames_at_begin": 2,
            "codec_chunk_ramp": [2, 1, 4],
            "fish_speech_tensor_codes": True,
        },
    ],
)
def test_streaming_matches_reference_through_ramp_overlap_and_terminal(native, key, settings, on_last):
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    request = _request_info()
    for i in range(1, 80):
        if i % 7 == 0:
            _compare(native, builder, reference, manager, request, {}, False)
        frame = _frame(key, i)
        if key == "voxtral_tts" and i % 2 == 0:
            frame = [torch.zeros_like(frame), frame]
        row = {"codes": {"audio": frame}}
        _compare(native, builder, reference, manager, request, row, on_last and i == 79)
    if not on_last:
        _compare(native, builder, reference, manager, request, None, True)
    assert builder.stats()["emitted"] == manager.put_req_chunk["s"] > 1
    builder.clear("s")
    _compare(native, builder, reference, _manager(settings), request, None, True)


@pytest.mark.parametrize("key", ["arktts", "fish_qwen3_omni"])
@pytest.mark.parametrize("initial", [None, 0, 2, 9])
@pytest.mark.parametrize("flat", [False, True])
def test_frame_validity_legacy_and_nested_payloads(native, key, initial, flat):
    settings = {"codec_chunk_frames": 5, "codec_left_context_frames": 0, "initial_codec_chunk_frames": 1}
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    request = _request_info(initial=initial)
    for values, valid in (
        ([0, 0], False),
        ([[0, 0]], None),
        ([[0, 0]], torch.tensor([True])),
        ([[0, 0], [1, 2]], torch.tensor([True, False])),
        ([[1, 2], [3, 4]], True),
        ([1, 2], None),
        ([[5, 6]], None),
    ):
        frame = torch.tensor(values)
        row = (
            {"audio_codes": frame, "audio_code_valid": valid}
            if flat
            else {"codes": {"audio": frame}, "meta": {"codec_frame_valid": valid}}
        )
        _compare(native, builder, reference, manager, request, row, False)
    _compare(native, builder, reference, manager, request, None, True)


@pytest.mark.parametrize("key", ["lfm3_omni", "breeze", "fish_omni"])
def test_multirow_partial_and_terminal_batch(native, key):
    settings = {"codec_chunk_ramp": "2,1,5" if key == "fish_omni" else [2, 1, 5]}
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    request = _request_info()
    frames = torch.cat([_frame(key, i) for i in range(11)])
    if key == "fish_omni":
        frames[:2, 0] = torch.tensor([248098, 248099 + 4096])
    for row in ({"codes": {"audio": frames}}, {}, {"codes": {"audio": _frame(key, 12)}}):
        _compare(native, builder, reference, manager, request, row, False)
    _compare(native, builder, reference, manager, request, None, True)


@pytest.mark.parametrize("single", [True, False])
def test_fish_speech_backlog_uses_active_ready_and_absolute_frontier(native, single):
    key = "fish_qwen3_omni"
    settings = {
        "codec_chunk_frames": 4,
        "initial_codec_chunk_frames": 2,
        "codec_left_context_frames": 1,
        "fish_speech_backlog_codec_chunk_frames": 7,
        "fish_speech_backlog_load_threshold": 0.75,
        "fish_speech_backlog_min_ready": 2,
        "fish_speech_single_initial_chunk": single,
    }
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    requests = [_request_info(stream) for stream in ["a", "b", "c"]]
    widths = []
    for i in range(24):
        if i == 16:
            for stream in ("b", "c"):
                builder.clear(stream)
                manager.code_prompt_token_ids.pop(stream)
        for request in requests[: 3 if 2 <= i < 16 else 1]:
            row = {"codes": {"audio": _frame(key, i + 1)}}
            result = _compare(native, builder, reference, manager, request, row, False)
            if result is not None and request is requests[0]:
                widths.append(result["codes"]["audio"].numel() // 3 - result["meta"]["left_context_size"])
    _compare(native, builder, reference, manager, requests[0], None, True)
    assert 7 in widths and 4 in widths


@pytest.mark.parametrize("key", FULL)
def test_full_payload_and_engine_input_sizing(native, key):
    builder, reference = _codec(native, key, {}, streaming=False)
    manager = _manager({})
    request = _request_info()
    sources = []
    for tokens in ([], [0, 4], [1, 151671, 151672, 3, 151684]):
        row = {"codes.audio": torch.cat([_frame(key, token % 100) for token in tokens])} if tokens else None
        request.output_token_ids = tokens
        _equal(builder.build(row, request, True, 0), reference(manager, row, request))
        sources.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens)]))
    path = _select_processor_funcs(resolve_pipeline_config(key).stages[1], False)[0]
    _equal(native.InputPolicy(path).transform(sources), _hook(path)(sources))


def test_breeze_companion_and_malformed_codes(native):
    builder, _ = _codec(native, "breeze", {})
    request = _request_info("r__cfg_uncond")
    row = {"codes": {"audio": torch.ones((1, 16))}}
    assert builder.build(row, request, True, 0) is None
    request = _request_info()
    for bad in (torch.ones(16), torch.ones((1, 15)), torch.full((1, 16), 2048), torch.full((1, 16), -1)):
        with pytest.raises(ValueError, match="Breeze"):
            builder.build({"codes": {"audio": bad}}, request, False, 0)
    assert builder.build(row, request, True, 0)["codes"]["audio"].numel() == 16


@pytest.mark.parametrize("streaming", [False, True])
def test_liquid_rejects_reserved_and_terminal_codes(native, streaming):
    builder, _ = _codec(native, "lfm3_audio", {}, streaming)
    for code in (-1, 2016):
        with pytest.raises(ValueError, match="LiquidCodec"):
            builder.build({"codes.audio": torch.full((1, 12), code)}, _request_info(), True, 0)


@pytest.mark.parametrize("key,streaming", ROUTES)
def test_active_profile_tripwire_probes_legacy_builders(native, key, streaming):
    config = _configuration(key, 0, streaming, {})
    path = config.model_config.custom_process_next_stage_input_func
    guard = WorkerTripwires(strict=True, processor=path)
    try:
        with pytest.raises(RuntimeError, match="python_builder"):
            _hook(path)()
        if key == "fish_omni":
            with pytest.raises(RuntimeError, match="python_builder"):
                _hook(path + "_batch")()
        assert guard.snapshot()["counts"]["python_builder"] == 1 + (key == "fish_omni")
    finally:
        guard.close()


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("key,streaming", ROUTES)
def test_real_profile_stage_route_and_delivery(native, monkeypatch, key, streaming, atomic):
    scope = uuid.uuid4().hex
    settings = {"initial_codec_chunk_frames": 3, "codec_chunk_frames": 4, "codec_chunk_frames_at_begin": 3}
    configs = [_configuration(key, index, streaming, settings, scope=scope, atomic=atomic) for index in (0, 1)]
    profile = resolve_pipeline_config(key)
    routes = [
        native.StageRoute(
            index,
            cfg.model_config.model_stage,
            cfg.model_config.worker_type,
            streaming,
            cfg.model_config.custom_process_next_stage_input_func,
        )
        for index, cfg in enumerate(configs)
    ]
    native.check_topology(
        routes,
        [list(stage.input_sources) for stage in profile.stages],
        [_select_processor_funcs(stage, streaming)[0] for stage in profile.stages],
    )
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = (_plane(cfg, stack) for cfg in configs)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request())
        for i in (4, 5):
            output = _output(i)
            if key == "covo_audio":
                output.inter_stage_outputs = output.pooler_output = None
                output.sampled_token_ids = [[151671 + i]]
            else:
                output.inter_stage_outputs[0]["codes.audio"] = _frame(key, i)
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        tx = sender.coverage()
        assert not sender.get_omni_connector_output().permanent_send_failures
        assert tx["execution"]["policy"]["emitted"] == 1
        assert tx["execution"]["outbound"]["sent"] == 1
        _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
        if not streaming:
            assert receiver.recv_full_payload_inputs(None)
        signals = receiver.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        payload = receiver.pop_local_stage_payload("r")
        assert payload["meta"]["finished"]
        if key == "covo_audio":
            expected = [4, 5]
            assert payload["codes"]["audio"] == expected
        else:
            frames = torch.cat([_frame(key, i) for i in (4, 5)])
            if key == "fish_omni":
                frames = frames[:, 1:]
            expected = frames.T.flatten().tolist() if key != "voxtral_tts" else [0, 2, *frames.flatten().tolist()]
            assert payload["codes"]["audio"].flatten().tolist() == expected
        assert signals.request_metadata["r"].prompt_token_ids == tuple(expected)
        rx = receiver.coverage()
        assert rx["execution"]["inbound"]["decoded"] == 1
        assert not any(tx["tripwires"]["counts"].values())
        assert not any(rx["tripwires"]["counts"].values())
        receiver.abort_requests({"r"})


def test_full_only_and_stream_only_hooks_fail_in_wrong_mode(native):
    for key in ("covo_audio", "breeze"):
        streaming = key != "covo_audio"
        model = _configuration(key, 0, streaming, {}).model_config
        with pytest.raises(ValueError, match="processor"):
            native.StageRoute(
                0, model.model_stage, model.worker_type, not streaming, model.custom_process_next_stage_input_func
            )


@pytest.mark.parametrize("key", ["arktts", "breeze", "fish_omni", "fish_qwen3_omni", "voxtral_tts"])
def test_invalid_chunk_width_is_rejected_at_startup(native, key):
    with pytest.raises(ValueError, match="codec_chunk_frames"):
        _codec(native, key, {"codec_chunk_frames": 0})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_liquid_normalizes_device_before_bounds_and_window_storage(native, monkeypatch, device, streaming):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    builder, _ = _codec(native, "lfm3_omni", {}, streaming)
    source = _frame("lfm3_omni", 7).to(device)
    cpu = torch.Tensor.cpu
    normalized = []

    def record(tensor, *args, **kwargs):
        normalized.append(tensor.device.type)
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", record)
    request = _request_info()
    result = builder.build({"codes.audio": source}, request, not streaming, 0)
    if streaming:
        assert result is None
        result = builder.build(None, request, True, 0)
    assert normalized == [device]
    audio = result["codes"]["audio"]
    assert audio.device.type == "cpu"
    assert audio.T.tolist() == source.tolist()


def test_fish_speech_finished_peers_count_only_until_cleanup(native):
    key = "fish_qwen3_omni"
    settings = {
        "codec_chunk_frames": 4,
        "codec_left_context_frames": 0,
        "fish_speech_backlog_codec_chunk_frames": 7,
        "fish_speech_backlog_load_threshold": 0.75,
        "fish_speech_backlog_min_ready": 2,
    }
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    requests = [_request_info(stream) for stream in ("a", "b", "c")]
    for request in requests[1:]:
        for i in range(1, 5):
            _compare(native, builder, reference, manager, request, {"codes": {"audio": _frame(key, i)}}, i == 4)
    for i in range(1, 8):
        row = {"codes": {"audio": _frame(key, i)}}
        result = _compare(native, builder, reference, manager, requests[0], row, False)
        assert (result is not None) == (i == 7)
    for peer in ("b", "c"):
        builder.clear(peer)
        manager.code_prompt_token_ids.pop(peer)
    for i in range(8, 12):
        row = {"codes": {"audio": _frame(key, i)}}
        result = _compare(native, builder, reference, manager, requests[0], row, False)
        assert (result is not None) == (i == 11)


@pytest.mark.parametrize(
    "key,settings,expected",
    [
        ("breeze", {"codec_chunk_ramp": None}, TypeError),
        ("fish_omni", {"codec_chunk_ramp": None}, TypeError),
        (
            "fish_qwen3_omni",
            {"fish_speech_backlog_codec_chunk_frames": 40, "fish_speech_backlog_load_threshold": None},
            ValueError,
        ),
    ],
)
def test_explicit_null_schedule_is_invalid_in_both_builders(native, key, settings, expected):
    _, reference = _codec(native, key, {})
    with pytest.raises(expected):
        reference(_manager(settings), {"codes": {"audio": _frame(key, 5)}}, _request_info(), False)
    with pytest.raises(expected):
        _codec(native, key, settings)


@pytest.mark.parametrize("atomic", [False, True])
def test_covo_empty_output_settles_the_real_consumer_once(native, caplog, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        sender, receiver = (
            _plane(_configuration("covo_audio", stage, False, {}, scope=scope, atomic=atomic), stack)
            for stage in (0, 1)
        )
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request())
        output = _output(0)
        output.sampled_token_ids = [[]]
        output.inter_stage_outputs = output.pooler_output = None
        sender.reserve_output(output)
        assert sender.coverage()["producer"]["reserved"] == 1
        sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        tx = sender.coverage()
        assert tx["producer"]["withheld_full_payloads"] == tx["endpoint"]["sent"] == 1
        assert "withheld unusable full-payload" in caplog.text
        assert tx["producer"]["reserved"] == 0 and tx["quiescent"]
        _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
        received = receiver.recv_full_payload_inputs(None)
        assert received["r"]["meta"]["finished"] and "codes" not in received["r"]
        signals = receiver.get_omni_connector_output()
        assert signals.stage_recv_req_ids == {"r"}
        assert not signals.permanent_recv_failures
        assert not receiver.recv_full_payload_inputs(None)
        receiver.abort_requests({"r"})
        receiver.drain_outputs()
        _until(lambda: receiver.coverage()["quiescent"])


@pytest.mark.parametrize("key", FULL)
def test_engine_input_transform_has_no_legacy_dispatch(native, key, monkeypatch):
    from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
    from vllm_omni.worker.rust_full import resolve_input_processor

    path = _select_processor_funcs(resolve_pipeline_config(key).stages[1], False)[0]
    sources = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[151672, 4, 151685])])]
    expected = _hook(path)(sources)

    def reject(*args, **kwargs):
        pytest.fail("Python token-only input called")

    monkeypatch.setattr(path, reject)
    metadata = SimpleNamespace(custom_process_input_func=resolve_input_processor(path), requires_multimodal_data=False)
    before = native.input_policy_counts()[path]
    actual = StageEngineCoreClientBase.process_engine_inputs(metadata, _configuration(key, 1, False, {}), sources)
    assert native.input_policy_counts()[path] == before + 1
    assert actual == expected


@pytest.mark.parametrize("key", ["arktts", "fish_qwen3_omni"])
@pytest.mark.parametrize("override", [-1, "invalid"])
def test_bad_override_discards_window_and_only_fails_its_own_request(native, key, override):
    settings = {"codec_chunk_frames": 1}
    builder, _ = _codec(native, key, settings)
    bad, good = _request_info("a", override), _request_info("b")
    bad.req_id, good.req_id = "bad", "good"
    with pytest.raises(ValueError, match="initial_codec_chunk_frames"):
        builder.build({"codes": {"audio": _frame(key, 4)}}, bad, False, 0)
    packet = builder.build({"codes": {"audio": _frame(key, 9)}}, _request_info("a"), True, 0)
    assert packet["codes"]["audio"].flatten().tolist() == [9, 10, 11]
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        sender = _plane(_configuration(key, 0, True, settings, scope=scope), stack)
        for request in (bad, good):
            sender.register_request(request)
        output = _output(4)
        output.req_ids = ["bad", "good"]
        output.sampled_token_ids = [[4], [8]]
        output.pooler_output = output.inter_stage_outputs = [{"codes.audio": _frame(key, i)} for i in (4, 8)]
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.drain_outputs()
        assert set(sender.get_omni_connector_output().permanent_send_failures) == {"bad"}
        assert peer.claim("a_0_0")[0] == "miss"
        status, data, error = peer.claim("b_0_0")
        assert status == "claimed", error
        assert native.decode_payload(data)["codes"]["audio"].flatten().tolist() == [8, 9, 10]
        metrics = sender.coverage()["execution"]["policy"]
        assert metrics["request_errors"] == metrics["build_errors"] == metrics["emitted"] == 1
        sender.abort_requests({"bad", "good"})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("final_row", [None, 37])
@pytest.mark.parametrize("by_request", [False, True])
@pytest.mark.parametrize("count", [0, 1, 6, 8])
def test_miso_codebook_order_and_final_frame(native, streaming, final_row, by_request, count):
    settings = {"codec_chunk_frames": 3, "codec_left_context_frames": 2}
    policy, reference = _codec(native, "miso_tts", settings, streaming)
    manager = _manager(settings)
    request = _request_info()

    def compare(data, finished=False):
        return _compare(native, policy, reference, manager, request, data, finished)

    for i in range(count):
        frame = _frame("miso_tts", i + 1)
        sample = frame if i % 2 else [torch.zeros(1), frame, None, torch.empty(0)]
        compare({"codes": {"audio": sample}})
        frame.fill_(0)
        for empty in (None, {}, {"codes": {"audio": torch.zeros(32)}}, {"codes": {"audio": torch.ones(1, 1, 32)}}):
            assert compare(empty) is None
    request.is_finished = lambda: by_request
    end = None if final_row is None else {"codes": {"audio": _frame("miso_tts", final_row)}}
    last = compare(end, not by_request)
    audio = last["codes"]["audio"]
    assert audio.dtype == torch.long and last["meta"]["finished"].dtype == torch.bool
    if not streaming:
        # The full callback flushes only earlier frames, including when
        # the final callback carries a nonempty pooled output.
        frames = [_frame("miso_tts", i + 1) for i in range(count)]
        assert audio.tolist() == (torch.cat(frames).T.flatten().tolist() if frames else [])
    assert compare(None, True)["codes"]["audio"].numel() == 0
    manager.put_req_chunk.clear()
    request.is_finished = lambda: False
    compare({"codes": {"audio": _frame("miso_tts", 99)}})
    compare(None, True)


@pytest.mark.parametrize("streaming", [False, True])
def test_miso_rejects_ragged_frames_without_cross_request_contamination(native, streaming):
    settings = {"codec_chunk_frames": 2}
    policy, reference = _codec(native, "miso_tts", settings, streaming)
    manager = _manager(settings)
    a, b = _request_info("first"), _request_info("second")

    def row(size):
        return {"codes": {"audio": torch.arange(size)}} if size else None

    for req in (a, b):
        _compare(native, policy, reference, manager, req, row(32), False)
    if not streaming:
        _compare(native, policy, reference, manager, a, row(31), False)
    invalid = row(31)
    with pytest.raises((RuntimeError, ValueError)):
        reference(manager, invalid, a, True)
    with pytest.raises((RuntimeError, ValueError)):
        policy.build(invalid, a, True, 0)
    policy.clear("first")
    _compare(native, policy, reference, manager, b, row(32), False)
    _compare(native, policy, reference, manager, b, None, True)


def test_miso_placeholder_and_full_deploy_gate(native, monkeypatch):
    from tests.worker.test_rust_request_handoff import _pipeline
    from vllm_omni.model_executor.stage_input_processors import miso_tts
    from vllm_omni.worker.rust_full import resolve_input_processor

    rows = [SimpleNamespace(finished=True), SimpleNamespace(finished=False), SimpleNamespace()]
    expected = miso_tts.talker2mimi_token_only(rows)
    hook = miso_tts.__name__ + ".talker2mimi_token_only"
    monkeypatch.setattr(miso_tts, "talker2mimi_token_only", lambda *a, **kw: pytest.fail("Python prompt"))
    assert resolve_input_processor(hook)(rows) == expected
    for backend in ("python", "rust_full"):
        monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
        with pytest.raises(ValueError, match="requires supports_native_mrv2_data_plane"):
            _pipeline("miso_tts")
    with pytest.raises(ValueError, match="Missing rust_full input processor"):
        native.StageRoute(
            1, "mimi", "generation", False, None, requires_full_payload_input=False, has_downstream_stages=False
        )


@pytest.mark.parametrize("zero_eos", [False, True])
def test_miso_finishing_step_reaches_mimi_in_codebook_order(native, zero_eos):
    pytest.importorskip("torchtune")
    from vllm_omni.model_executor.models.miso_tts import miso_tts_talker as talker
    from vllm_omni.model_executor.models.miso_tts.miso_tts_mimi import _frames_from_runtime_info

    # Two actual Talker steps, replacing only the checkpoint's sampling.
    model = object.__new__(talker.MisoTTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=8, vocab_size=32)
    model._device = torch.device("cpu")
    model._sessions = {
        "s": talker._Session(
            torch.zeros(1, 1, 33), torch.ones(1, 1, 33, dtype=torch.bool), torch.zeros(1, 1), 2, 0.9, 50
        )
    }
    first = _frame("miso_tts", 3).long()
    last = torch.zeros_like(first) if zero_eos else _frame("miso_tts", 11).long()
    frames = iter([first, last])
    model._model = SimpleNamespace(generate_frame=lambda *args, **kwargs: next(frames))
    policy, reference = _codec(native, "miso_tts", {})
    manager = _manager({})
    req = _request_info()
    for stop in (False, True):
        output = model.forward(runtime_additional_information=[{"global_request_id": ["s"]}])
        sampled = model.compute_logits(output).argmax(dim=-1).item()
        assert (sampled == 2) == stop
        payload = _compare(native, policy, reference, manager, req, output.multimodal_outputs, stop)
    assert payload is not None
    actual = _frames_from_runtime_info(payload, torch.tensor([0]))
    torch.testing.assert_close(actual, first if zero_eos else torch.cat((first, last)))
    model.on_requests_finished(["s"])
    assert not model._sessions
