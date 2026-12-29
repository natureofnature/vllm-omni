# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Token-only AR steps, codec phase contracts and delayed agent codebooks."""

import uuid
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _compare, _configuration, _hook, _manager, _request_info
from tests.worker.test_rust_full import _output, _plane, _request, _until
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import _select_processor_funcs
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
SPEECH = ["audex_tts", "audex_s2s"]
STREAM = [*SPEECH, "personaplex", "mimo_audio"]
FULL = [*STREAM, "audex_tta"]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


@pytest.mark.parametrize("key", SPEECH)
@pytest.mark.parametrize("offset,size", [(131077, 65536), (70, 6)])
def test_audex_consumes_new_sampled_prefix_and_holds_terminal_frame(native, key, offset, size):
    settings = {
        "codec_token_offset": offset,
        "codec_vocab_size": size,
        "codec_chunk_frames": 3,
        "initial_codec_chunk_frames": 2,
    }
    builder, reference = _codec(native, key, settings)
    request = _request_info()
    manager = _manager(settings)
    emitted = []
    for chunk in (
        [offset - 1, offset],
        [offset + 1],
        [offset + 2, offset + size],
        [offset + 3, offset + 4, offset + 5],
        [],
    ):
        request.output_token_ids.extend(chunk)
        packet = _compare(native, builder, reference, manager, request, None, not chunk)
        if packet is not None:
            emitted.append(packet["codes"]["audio"].flatten().tolist())
    assert emitted == [[0, 1], [2, 3, 4], [5]]
    assert builder.build(None, request, True, 3) is None
    builder.clear("s")
    request.output_token_ids.clear()
    terminal = _compare(native, builder, reference, _manager(settings), request, None, True)
    assert terminal["codes"]["audio"].shape == (0, 1)
    assert builder.stats()["rejected_audio"] == 1


@pytest.mark.parametrize("key", SPEECH)
@pytest.mark.parametrize("ids", [[], [1, 131076, 196613], [131077, 131078, 196612, 7]])
def test_audex_speech_filters_codec_interval(native, key, ids):
    builder, reference = _codec(native, key, {}, False)
    request = _request_info()
    request.output_token_ids = torch.tensor(ids, dtype=torch.long)
    _equal(builder.build({}, request, True, 0), reference(_manager({}), {}, request))


@pytest.mark.parametrize(
    "codes,valid",
    [
        ([], False),
        ([1, 1025, 2049], False),
        ([1, 1025, 2049, 3073, 1], True),
        ([1023, 2047, 3071, 4095], True),
        ([1, 2048, 1024, 3072], False),
        ([1, 1024, 2048, 3072, 0, 1024, 2048, 4096], False),
    ],
)
def test_xcodec_validates_interleaved_layers_and_truncates_partial_tail(native, codes, valid, caplog):
    builder, reference = _codec(native, "audex_tta", {}, False)
    request = _request_info()
    request.output_token_ids = [6, *[196613 + v for v in codes], 196613 + 8192]
    actual = builder.build(None, request, True, 0)
    if not valid:
        assert "sending empty terminal payload" in caplog.text
    _equal(actual, reference(_manager({}), None, request))
    assert bool(actual["codes"]["audio"].numel()) == valid
    assert builder.stats()["rejected_audio"] == int(not valid)


@pytest.mark.parametrize("source", ["additional_information", "additional_information_cpu", "pooled", "flat"])
@pytest.mark.parametrize("rows,width", [(0, 8), (1, 8), (4, 2), (10, 16)])
def test_personaplex_full_realigns_only_agent_codebooks(native, source, rows, width):
    builder, reference = _codec(native, "personaplex", {}, False)
    request = _request_info()
    matrix = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)
    if rows > 3:
        matrix[2, 0] = -1
    row = {"codes": {"audio": matrix}}
    if source == "flat":
        row = {"codes.audio": matrix}
    elif source != "pooled":
        setattr(request, source, row)
        row = {"codes": {"audio": torch.full((5, 8), 555)}}
    _equal(builder.build(row, request, True, 0), to_dict(reference(_manager({}), row, request)))


def test_personaplex_pending_metadata_validity_and_resume(native):
    cfg = {"initial_codec_chunk_frames": 1, "codec_chunk_frames": 4}
    builder, reference = _codec(native, "personaplex", cfg)
    manager = _manager(cfg)
    request = _request_info()
    request.resumable = True
    for i in range(13):
        matrix = torch.arange(12).reshape(1, 12) + 100 * i
        if i < 2:
            request.additional_information = {"codes": {"audio": matrix}}
            row = None
        else:
            request.additional_information = None
            row = {"codes": {"audio": matrix}, "meta": {"codec_frame_valid": torch.tensor([i != 4])}}
        result = _compare(native, builder, reference, manager, request, row, i in (0, 1, 7))
        if i == 0:
            assert "codes" not in result and not result["meta"]["is_segment_finished"]
        if i == 1:
            assert result["codes"]["audio"].tolist() == [0, 101, 102, 103, 104, 105, 106, 107]
        if i in (0, 1, 7):
            builder.reset_segment("s")
    request.resumable = False
    _compare(native, builder, reference, manager, request, None, True)


def _mimo(i):
    return torch.arange(32).reshape(1, 1, 8, 4) + 100 * i


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"codec_chunk_frames": 3, "codec_left_context_frames": 42},
        {"codec_chunk_frames": 2, "codec_left_context_frames": 5},
    ],
)
@pytest.mark.parametrize("terminal", ["none", "empty", "sample"])
def test_mimo_pad_layout_and_exact_boundary_terminal_replay(native, settings, terminal):
    builder, reference = _codec(native, "mimo_audio", settings)
    manager = _manager(settings)
    request = _request_info()
    for i in range(90):
        frame = _mimo(i)
        row = {"codes": {"audio": frame[0] if i % 2 else frame.tolist()}}
        packet = _compare(native, builder, reference, manager, request, row, terminal == "sample" and i == 89)
    if terminal != "sample":
        packet = _compare(native, builder, reference, manager, request, None if terminal == "none" else {}, True)
    assert packet["meta"]["finished"]
    assert packet["codes"]["audio"].numel() == packet["meta"]["code_flat_numel"] > 0


@pytest.mark.parametrize("n", [0, 1, 5, 507])
def test_mimo_full_zero_padding_and_decoder_token_limit(native, n):
    builder, reference = _codec(native, "mimo_audio", {}, False)
    request = _request_info()
    audio = torch.arange(n * 32).reshape(n, 1, 8, 4)
    if n:
        audio[0] = 0
    row = {"codes.audio": audio}
    actual = builder.build(row, request, True, 0)
    _equal(actual, reference(_manager({}), row, request))
    if n > 1:
        assert len(actual["codes"]["audio"]) == min(18192, (n - 1) * 36)


@pytest.mark.parametrize("key", FULL)
def test_native_input_transform_matches_real_processor(native, key):
    path = _select_processor_funcs(resolve_pipeline_config(key).stages[1], False)[0]
    parents = []
    for n in (0, 1, 5):
        tokens = [4, 5, *range(n)]
        audio = torch.arange(n * 32).reshape(n, 1, 8, 4)
        if n:
            audio[0] = 0
        result = SimpleNamespace(
            cumulative_token_ids=tokens, token_ids=tokens, multimodal_output={"codes": {"audio": audio}}
        )
        parents.append(SimpleNamespace(finished=n != 1, prompt_token_ids=[4, 5], outputs=[result]))
    count = native.input_policy_counts()[path]
    actual = native.InputPolicy(path).transform(parents)
    assert actual == _hook(path)(parents)
    assert native.input_policy_counts()[path] == count + 1


@pytest.mark.parametrize("key,streaming", [(key, True) for key in STREAM] + [(key, False) for key in FULL])
@pytest.mark.parametrize("atomic", [False, True])
def test_real_two_plane_terminal_and_native_ownership(native, key, streaming, atomic, monkeypatch):
    scope = uuid.uuid4().hex
    settings = {"codec_chunk_frames": 5, "codec_left_context_frames": 40}
    configs = [_configuration(key, i, streaming, settings, scope=scope, atomic=atomic) for i in (0, 1)]
    profile = resolve_pipeline_config(key)
    native.check_topology(
        [
            native.StageRoute(
                i,
                c.model_config.model_stage,
                c.model_config.worker_type,
                streaming,
                c.model_config.custom_process_next_stage_input_func,
            )
            for i, c in enumerate(configs)
        ],
        [list(s.input_sources) for s in profile.stages],
        [_select_processor_funcs(s, streaming)[0] for s in profile.stages],
    )
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = (_plane(config, stack) for config in configs)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        request = _request()
        sender.register_request(request)
        for i in range(4):
            output = _output(i + 1)
            if key.startswith("audex"):
                output.inter_stage_outputs = output.pooler_output = None
                token = 196613 + i * 1024 if key == "audex_tta" else 131077 + i
                output.sampled_token_ids = [[token]]
            elif key == "mimo_audio":
                output.inter_stage_outputs[0]["codes.audio"] = _mimo(i + 1)
            else:
                output.inter_stage_outputs[0]["codes.audio"] = torch.arange(8).reshape(1, 8) + i * 8
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.get_omni_connector_output().permanent_send_failures
        tx = sender.coverage()
        assert tx["execution"]["policy"]["rejected_audio"] == 0
        sent = tx["execution"]["outbound"]["sent"]
        assert sent == (5 if streaming and key == "personaplex" else 1)
        _until(lambda: receiver.coverage()["endpoint"]["received"] == sent)
        if not streaming:
            assert receiver.recv_full_payload_inputs(None)
        signals = receiver.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        payload = receiver.pop_local_stage_payload("r")
        assert payload["meta"]["finished"]
        audio = payload["codes"]["audio"]
        values = audio if isinstance(audio, list) else audio.flatten().tolist()
        if key == "personaplex":
            rows = torch.arange(32).reshape(-1, 8)
            expected = torch.cat((rows[:-1, :1], rows[1:, 1:]), dim=1)
            assert values == expected.T.flatten().tolist()
        elif key == "mimo_audio":
            assert len(values) == 144 and values[:4] == [151667, 100, 104, 108]
        elif key == "audex_tta":
            assert values == [0, 1024, 2048, 3072]
        else:
            assert values == [0, 1, 2, 3]
        assert receiver.coverage()["execution"]["inbound"]["decoded"] == sent
        assert not any(tx["tripwires"]["counts"].values())
        assert not any(receiver.coverage()["tripwires"]["counts"].values())
        receiver.abort_requests({"r"})


def test_audex_sampled_only_worker_publishes_before_terminal_and_trims_stop(native):
    scope = uuid.uuid4().hex
    settings = {"codec_chunk_frames": 2}
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        sender = _plane(_configuration("audex_tts", 0, True, settings, scope=scope), stack)
        request = _request()
        request.sampling_params.stop_token_ids = [3]
        sender.register_request(request)
        for ids in ([131077, 131078], [131079], [131080, 131081, 3, 131082], [131083]):
            output = _output(1)
            output.sampled_token_ids = [ids]
            output.pooler_output = output.inter_stage_outputs = None
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.drain_outputs()
        assert sender.coverage()["endpoint"]["sent"] == 2
        sender.request_terminal({"r"})
        sender.drain_outputs()
        packets = []
        for index in range(3):
            status, data, error = peer.claim(f"s_0_{index}")
            assert status == "claimed", error
            packets.append(native.decode_payload(data))
        assert [p["codes"]["audio"].flatten().tolist() for p in packets] == [[0, 1], [2, 3], [4]]
        assert [bool(p["meta"]["finished"]) for p in packets] == [False, False, True]


@pytest.mark.parametrize("key,streaming", [("audex_tts", True), ("audex_tts", False), ("audex_tta", False)])
def test_empty_or_phase_invalid_terminal_reaches_waiter_and_records_rejection(native, key, streaming, caplog):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        sender, receiver = (_plane(_configuration(key, i, streaming, {}, scope=scope), stack) for i in (0, 1))
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request())
        output = _output(1)
        output.inter_stage_outputs = output.pooler_output = None
        output.sampled_token_ids = [[196613] * 4] if key == "audex_tta" else [[1]]
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert sender.coverage()["execution"]["policy"]["rejected_audio"] == 1
        assert "sending empty terminal payload" in caplog.text
        _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
        if not streaming:
            assert receiver.recv_full_payload_inputs(None)
        signals = receiver.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        assert (signals.chunk_finished_req_ids if streaming else signals.stage_recv_req_ids) == {"r"}
        receiver.abort_requests({"r"})


@pytest.mark.parametrize("streaming", [False, True])
def test_personaplex_prefers_nested_request_codes(native, streaming):
    builder, reference = _codec(native, "personaplex", {}, streaming)
    request = _request_info()
    request.additional_information = {
        "codes": {"audio": torch.arange(16).reshape(2, 8)},
        "codes.audio": torch.full((2, 8), 999),
    }
    unused = {"codes": {"audio": torch.zeros((2, 8))}}
    if streaming:
        manager = _manager({})
        _compare(native, builder, reference, manager, request, unused, False)
        request.additional_information["codes"]["audio"] += 32
        _compare(native, builder, reference, manager, request, unused, True)
    else:
        _equal(builder.build(unused, request, True, 0), to_dict(reference(None, unused, request)))


@pytest.mark.parametrize("terminal", [False, True])
def test_mimo_retains_zero_frames_in_streaming_only(native, terminal):
    cfg = {"codec_chunk_frames": 3, "codec_left_context_frames": 40}
    builder, reference = _codec(native, "mimo_audio", cfg)
    manager = _manager(cfg)
    req = _request_info()
    for i in range(6):
        sample = _mimo(i + 1) if i not in (1, 2, 5) else torch.zeros_like(_mimo(i))
        actual = _compare(native, builder, reference, manager, req, {"codes": {"audio": sample}}, terminal and i == 5)
        if i == 2:
            assert actual["meta"]["code_flat_numel"] == 108
            assert actual["codes"]["audio"][-9:].tolist() == [151667] + [0] * 8
    if not terminal:
        _compare(native, builder, reference, manager, req, None, True)


@pytest.mark.parametrize(
    "sequence,legacy_width",
    [
        ("empty", 0),
        ("empty valid", 0),
        ("valid empty", None),
        ("two two", 144),
        ("valid two", None),
        ("valid malformed", 36),
        ("valid valid empty two", None),
    ],
)
def test_mimo_rejects_batches_at_ingestion_instead_of_losing_or_mixing_audio(native, sequence, legacy_width):
    """MiMo splits [N,1,8,4] by request. A callback is exactly one [8,4] group.

    MiMoAudioCode2Wav strips left_context_size * total_upsample samples.
    Even uniform two-group rows would double the encoded frame count without
    doubling that trim. Unlike the reference's late/implicit handling of
    malformed input, reject before retaining any data from another request.
    """
    cfg = {"codec_chunk_frames": 5, "codec_left_context_frames": 40}
    builder, reference = _codec(native, "mimo_audio", cfg)
    manager = _manager(cfg)
    req = _request_info()
    frames = {
        "valid": _mimo(1),
        "two": _mimo(2).repeat(2, 1, 1, 1),
        "empty": torch.empty(0, 1, 8, 4),
        "malformed": torch.ones(1, 7, 4),
    }
    failed = False
    for kind in sequence.split():
        row = {"codes": {"audio": frames[kind]}}
        assert reference(manager, row, req, False) is None
        if failed:
            continue
        if kind == "valid":
            assert builder.build(row, req, False, 0) is None
        else:
            with pytest.raises(ValueError, match="one .* group"):
                builder.build(row, req, False, 0)
            failed = True
    if legacy_width is None:
        with pytest.raises(ValueError, match="sequence of length"):
            reference(manager, None, req, True)
    else:
        assert reference(manager, None, req, True).codes.audio.numel() == legacy_width
    assert failed
    # Reusing the logical ID cannot pick up the malformed window's prefix.
    assert builder.build({"codes": {"audio": _mimo(9)}}, req, True, 0)["codes"]["audio"].numel() == 36


@pytest.mark.parametrize("value", [None, torch.empty(0)])
def test_mimo_shapeless_absence_flushes_remaining_frames(native, value):
    cfg = {"codec_chunk_frames": 3, "codec_left_context_frames": 40}
    builder, reference = _codec(native, "mimo_audio", cfg)
    manager = _manager(cfg)
    req = _request_info()
    _compare(native, builder, reference, manager, req, {"codes": {"audio": _mimo(1)}}, False)
    _compare(native, builder, reference, manager, req, {"codes": {"audio": value}}, True)


def test_mimo_malformed_row_is_request_local_and_released(native):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        tx = _plane(_configuration("mimo_audio", 0, True, {}, scope=scope), stack)
        bad, good = _request_info("bad"), _request_info("good")
        bad.req_id, good.req_id = "bad", "good"
        for req in (bad, good):
            tx.register_request(req)
        output = _output(1)
        output.req_ids = ["bad", "good"]
        output.sampled_token_ids = [[1], [2]]
        output.pooler_output = output.inter_stage_outputs = [
            {"codes.audio": torch.empty(0, 1, 8, 4)},
            {"codes.audio": _mimo(2)},
        ]
        tx.reserve_output(output)
        tx.publish_output(output)
        tx.request_terminal({"bad", "good"})
        tx.drain_outputs()
        assert set(tx.get_omni_connector_output().permanent_send_failures) == {"bad"}
        assert peer.claim("bad_0_0")[0] == "miss"
        status, data, error = peer.claim("good_0_0")
        assert status == "claimed", error
        assert native.decode_payload(data)["codes"]["audio"][:3].tolist() == [151667, 200, 204]
        assert tx.coverage()["quiescent"]
        tx.register_request(bad)
        output = _output(3)
        output.req_ids = ["bad"]
        output.inter_stage_outputs[0] = {"codes.audio": _mimo(3)}
        tx.reserve_output(output)
        tx.publish_output(output)
        tx.request_terminal({"bad"})
        tx.drain_outputs()
        status, data, error = peer.claim("bad_0_0")
        assert status == "claimed", error
        assert native.decode_payload(data)["codes"]["audio"][:3].tolist() == [151667, 300, 304]


@pytest.mark.parametrize("backend", ["python", "rust_full"])
def test_personaplex_live_runner_owns_accumulated_rows_not_legacy_cpu_cache(native, monkeypatch, backend):
    """Only the direct processor accepts additional_information_cpu. The MRv2
    request snapshot takes additional_information and the runner's output rows.
    Reassigning a legacy cache before materialization must not override either.
    """
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    scope = uuid.uuid4().hex
    cfg = _configuration("personaplex", 0, False, {}, scope=scope)
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        if backend == "python":
            tx = OmniRunnerDataPlane(cfg, cfg.model_config)
            stack.callback(tx.close)
        else:
            tx = _plane(cfg, stack)
        request = _request()
        request.additional_information_cpu = {"codes": {"audio": torch.full((2, 8), 345)}}
        tx.register_request(request)
        request.additional_information_cpu = {"codes": {"audio": torch.full((3, 8), 999)}}
        rows = torch.arange(32).reshape(4, 8)
        for i, row in enumerate(rows):
            output = _output(i + 1)
            output.inter_stage_outputs[0]["codes.audio"] = row.reshape(1, 8)
            if backend == "python":
                tx.reserve_outputs(["r"])
            else:
                tx.reserve_output(output)
            tx.publish_output(output)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        status, data, error = peer.claim("s_0_0")
        assert status == "claimed", error
        expected = torch.cat((rows[:-1, :1], rows[1:, 1:]), dim=1)
        assert native.decode_payload(data)["codes"]["audio"].tolist() == expected.T.flatten().tolist()


@pytest.mark.parametrize("key", [*SPEECH, "audex_tta"])
def test_audex_rejects_segments_before_admission_and_clears_finished_or_aborted_stream(native, key):
    streaming = key != "audex_tta"
    assert not resolve_pipeline_config(key).stages[0].supports_resumable_speech
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        tx = _plane(_configuration(key, 0, streaming, {}, scope=scope), stack)
        request = _request()
        request.resumable = True
        with pytest.raises(ValueError, match="resumable requests are unsupported"):
            tx.register_request(request)
        assert tx.coverage()["quiescent"]
        request.resumable = False
        for i in (1, 2, 3):
            tx.register_request(request)
            output = _output(i)
            output.sampled_token_ids = [[131077 + i] if streaming else [196613 + i + n * 1024 for n in range(4)]]
            output.inter_stage_outputs = output.pooler_output = None
            tx.reserve_output(output)
            tx.publish_output(output)
            tx.drain_outputs()
            if i == 2:
                tx.abort_requests({"r"})
                tx.drain_outputs()
                assert peer.claim("s_0_0")[0] == "miss"
                continue
            tx.request_terminal({"r"})
            tx.drain_outputs()
            status, data, error = peer.claim("s_0_0")
            assert status == "claimed", error
            packet = native.decode_payload(data)
            expected = [i] if streaming else [i + n * 1024 for n in range(4)]
            assert packet["codes"]["audio"].flatten().tolist() == expected
            assert packet["meta"]["finished"]
            if streaming:
                assert packet["meta"]["stream_finished"]
            assert tx.coverage()["quiescent"]


def test_audex_log_failure_cannot_hide_terminal(native, monkeypatch):
    import logging

    def broken(*args, **kwargs):
        raise OSError("handler unavailable")

    monkeypatch.setattr(logging.getLogger("vllm_omni.rust_full.audio"), "error", broken)
    builder, _ = _codec(native, "audex_tts", {})
    result = builder.build(None, _request_info(), True, 0)
    assert result["codes"]["audio"].shape == (0, 1) and result["meta"]["finished"]
    assert builder.stats()["rejected_audio"] == 1
