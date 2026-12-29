# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Differential coverage for the native Qwen3-Omni producer policies."""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.utils import ConstantList

from vllm_omni.data_entry_keys import OmniPayloadStruct, to_dict
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
    _OmniConnectorPayloadTransportMixin,
)
from vllm_omni.model_executor.stage_input_processors import qwen3_omni as reference
from vllm_omni.worker.omni_data_plane import _NativeRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
THINKER = "thinker2talker_async_chunk"
CODEC = "talker2code2wav_async_chunk"
FULL_THINKER = "thinker2talker_full_payload"
FULL_CODEC = "talker2code2wav_full_payload"
TOKEN_ONLY = "thinker2talker_token_only"
TOOL = 151657
EOS = 151645
PROMPT = [151644, 8948, 151675, 151644, 872, 151655, 151675, 151656, 151644, 77091, 151675]


def _model():
    return SimpleNamespace(
        supports_native_mrv2_data_plane=True,
        hf_config=SimpleNamespace(
            im_start_token_id=151644,
            user_token_id=872,
            talker_config=SimpleNamespace(accept_hidden_layer=24),
            thinker_config=SimpleNamespace(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
        ),
    )


def _request(ids=(), *, stream="s", prompt=PROMPT, delta=None, resumable=False, history=True, stopped=False):
    state = _NativeRequestState(
        request_id="engine",
        external_req_id=stream,
        prompt_token_ids=list(prompt),
        output_token_ids=list(ids),
        sampling_params=SimpleNamespace(stop_token_ids=[EOS], all_stop_token_ids={EOS}, max_tokens=100),
        additional_information=SimpleNamespace(
            entries={
                "speaker": SimpleNamespace(list_data=["  Ethan "]),
                "language": SimpleNamespace(list_data=["English"]),
            }
        ),
        output_stopped=stopped,
        resumable=resumable,
    )
    req = state.snapshot(include_token_history=history, sampled_token_ids=delta)
    if resumable:
        req.is_segment_finished = False
    return req


def _rows(n, start=0):
    return torch.arange(start, start + n * 4, dtype=torch.bfloat16).reshape(n, 4)


def _thinker(count=1, sampled=None, *, string_keys=False):
    layers: dict[int | str, torch.Tensor] = {0: _rows(count), 24: _rows(count, 100)}
    embed = {"tts_bos": [_rows(1, 201)], "tts_pad": _rows(1, 202)}
    if sampled is not None:
        embed["sampled"] = sampled
    if string_keys:
        layers = {str(k): v for k, v in layers.items()}
    return {"hidden_states": {"layers": layers}, "embed": embed}


def _span(ids, **meta):
    return {
        "hidden_states": {"layers": {0: _rows(len(ids), 40)}},
        "meta": {"decode_span": True, "committed_token_count": len(ids), **meta},
        "ids": {"output": torch.tensor([*ids, -1])},
    }


def _same(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _same(actual[key], value)
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


class _Pair:
    """Advance the Python model and native policy with the same runner snapshots."""

    def __init__(self, processor, *, dflash=False, static=True, model=None, **extra):
        model = model or _model()
        self.builder = getattr(reference, processor)
        self.native = pytest.importorskip("_omni_shm").Qwen3Policy(processor, model, extra, dflash, static)
        self.manager = SimpleNamespace(
            connector=SimpleNamespace(config={"extra": extra}),
            config=model,
            model_config=model,
            vllm_config=SimpleNamespace(weight_transfer_config=None, lora_config=None if static else object()),
            uses_dflash=dflash,
            put_req_chunk=defaultdict(int),
            ramp_chunk_count=defaultdict(int),
            code_prompt_token_ids=defaultdict(list),
            request_payload={},
            _pending_streaming_prefills={},
        )

    def step(self, output, req, finished=False):
        stream = req.external_req_id
        index = self.manager.put_req_chunk[stream]
        kwargs = {}
        if self.builder.__name__.endswith("_async_chunk"):
            kwargs["is_finished"] = finished
            if self.builder is reference.thinker2talker_async_chunk and hasattr(req, "is_segment_finished"):
                kwargs["new_token_ids"] = req.sampled_token_ids
        expected = self.builder(self.manager, output, req, **kwargs)
        actual = self.native.build(output, req, finished, index, new_token_ids=kwargs.get("new_token_ids"))
        _same(actual, to_dict(expected) if isinstance(expected, OmniPayloadStruct) else expected)
        if actual is not None:
            self.manager.put_req_chunk[stream] += 1
            self.manager.ramp_chunk_count[stream] += 1
        return actual

    def reset_segment(self, stream="s"):
        self.native.reset_segment(stream)
        self.manager.code_prompt_token_ids.pop(stream, None)
        self.manager.ramp_chunk_count.pop(stream, None)

    def clear(self, stream="s"):
        self.reset_segment(stream)
        self.native.clear(stream)
        self.manager.request_payload.pop(stream, None)
        self.manager._pending_streaming_prefills.pop(stream, None)
        self.manager.put_req_chunk.pop(stream, None)


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("sampled", [True, False])
def test_prefill_split_merge_and_tool_speech(static, sampled):
    pair = _Pair(THINKER, static=static, talker_text_projection_cache=True)
    assert pair.step(_thinker(4), _request()) is None
    packet = pair.step(
        _thinker(len(PROMPT) - 4, _rows(1, 500) if sampled else None, string_keys=True),
        _request([1], delta=[1]),
    )
    if sampled:
        assert packet["meta"]["prefill_holds_accept_hidden"]
        assert packet["speaker"] == "ethan"
    else:
        assert packet is None
    packet = pair.step(_thinker(1, _rows(1, 600)), _request([1, 2], delta=[2], history=not sampled))
    assert ("decode_projection_keys" in packet["embed"]) is (static and sampled)
    last = pair.step(_thinker(1, _rows(1, 700)), _request([1, 2, TOOL], delta=[TOOL], history=False))
    assert (last is None) is sampled
    assert pair.step(_thinker(), _request([1, 2, TOOL, 7], history=False)) is None
    pair.clear()
    assert pair.step(_thinker(len(PROMPT), _rows(1)), _request([3])) is not None


def test_missing_sample_and_eos_on_sampled_stream():
    pair = _Pair(THINKER)
    pair.step(_thinker(len(PROMPT), _rows(1)), _request([1]))
    assert pair.step(_thinker(1, _rows(0)), _request([1, 2], history=False)) is None
    with pytest.raises(RuntimeError, match="sample embedding missing"):
        pair.native.build(_thinker(), _request([1, 2], history=False), False, 1)
    assert pair.step(_thinker(1, _rows(1)), _request([1, EOS], history=False)) is None
    assert pair.step(None, _request([1, EOS]), True) is None


def test_skip_tool_only_and_withhold_incomplete_conditioning():
    pair = _Pair(THINKER)
    assert pair.step({"hidden_states": {"layers": {0: _rows(1)}}}, _request()) is None
    assert pair.step(_thinker(4), _request()) is None
    assert pair.step(_thinker(len(PROMPT) - 4, _rows(1)), _request([TOOL])) is None
    assert pair.step(None, _request([TOOL, 19]), True)["meta"]["skip_generation"]
    full = _Pair(FULL_THINKER)
    assert full.step(None, _request([TOOL]), True)["meta"]["skip_generation"]


@pytest.mark.parametrize("flat_fallback", [False, True])
@pytest.mark.parametrize("span", [False, True])
def test_full_thinker_flattened_and_legacy_conditioning(flat_fallback, span):
    model = _model()
    model._qwen3_omni_handoff_config = model.hf_config
    model.hf_config = None
    pair = _Pair(FULL_THINKER, model=model)
    req = _request([31, EOS])
    req.all_token_ids = []
    payload = {
        "hidden" if flat_fallback else "hidden_states.layer_0": _rows(32),
        "hidden_states.layer_24": _rows(20, 100),
        "embed.tts_eos": [_rows(1, 10)],
        "meta.decode_span": span,
    }
    packet = pair.step(payload, req, True)
    assert packet["embed"]["prefill"].size(0) == (len(PROMPT) + 2 if span else 32)
    assert pair.step({}, req, True) is None
    assert pair.step({**payload, "hidden_states.layer_24": _rows(0)}, req, True) is None


@pytest.mark.parametrize("consumed", [True, False])
@pytest.mark.parametrize("spoken", [[], [10, 20]])
def test_verifier_releases_saved_prompt_and_clips_tool_span(consumed, spoken):
    model = _model()
    # Native tool-only turns have a separate skip marker, exercised above.
    # Without that capability the verifier must release the held prompt.
    model.supports_native_mrv2_data_plane = bool(spoken)
    pair = _Pair(THINKER, model=model)
    assert pair.step(_thinker(len(PROMPT)), _request()) is None
    ids = [*spoken, TOOL, 99]
    req = _request(ids, delta=ids[1:])
    req.is_segment_finished = False
    packet = pair.step(_span(ids, consumed_input_span=consumed), req)
    assert packet["meta"]["committed_token_count"] == len(spoken)
    assert packet["ids"]["all"] == PROMPT + spoken[:1]
    assert pair.step(_span([99]), _request(ids + [99], delta=[99])) is None


def test_verifier_seed_and_stop_with_omitted_history():
    pair = _Pair(THINKER)
    pair.step(_thinker(len(PROMPT), _rows(1)), _request([1]))
    req = _request([1, 2, EOS], history=False, delta=[2, EOS], stopped=True)
    packet = pair.step(_span([1, 2, EOS, 4], has_seed_row=True), req)
    assert packet["ids"]["output"] == [2]
    assert packet["embed"]["decode_token_start"] == 1


@pytest.mark.parametrize(
    ("output", "delta", "message"),
    [
        (_span([1], committed_token_count=3), None, "Committed token count mismatch"),
        ({**_span([1]), "hidden_states": {"layers": {0: _rows(2)}}}, None, "Committed token/embedding mismatch"),
        (_span([3], consumed_input_span=True), None, "scheduler's token delta"),
        (_span([3], consumed_input_span=True), [2], "does not match scheduler output"),
    ],
)
def test_verifier_rejects_malformed_spans(output, delta, message):
    pair = _Pair(THINKER)
    req = _request([1, 2], delta=delta)
    kwargs = {}
    if delta is not None:
        req.is_segment_finished = False
        kwargs["new_token_ids"] = delta
    with pytest.raises(RuntimeError, match=message):
        reference.thinker2talker_async_chunk(pair.manager, output, req, **kwargs)
    with pytest.raises(RuntimeError, match=message):
        pair.native.build(output, req, False, 0, new_token_ids=delta)


def test_resumable_captured_prefill_and_speech_restart():
    pair = _Pair(THINKER)
    assert pair.step(_thinker(len(PROMPT) + 1), _request([1], resumable=True))["hidden_states"]
    assert pair.step(_thinker(1), _request([1, TOOL], resumable=True)) is not None
    assert pair.step(_thinker(1), _request([1, TOOL, 9], resumable=True)) is None
    pair.reset_segment()
    assert pair.step(_thinker(3), _request([7], resumable=True)) is None
    packet = pair.step(_thinker(), _request([7, 8], resumable=True))
    assert packet["ids"]["prompt"] == PROMPT[-3:]
    assert pair.step(_thinker(), _request([7, 8, 9], resumable=True))["embed"]["decode"].size(0) == 1
    assert pair.step(_thinker(), _request([], resumable=True)) is None
    assert pair.step(_thinker(), _request([], resumable=True), True)["meta"]["finished"]


def test_resumable_dflash_continuation_and_final_span():
    pair = _Pair(THINKER, dflash=True)
    pair.step(_thinker(3), _request([], resumable=True))
    pair.step(_thinker(len(PROMPT) - 3), _request([7], resumable=True))
    packet = pair.step(_span([7, 8, 9, 10]), _request([7, 8, 9], delta=[8, 9], resumable=True))
    assert packet["meta"]["replace_streaming_prompt"]
    assert packet["meta"]["next_stage_prompt_len"] == 14
    assert packet["ids"]["all"] == PROMPT + [7]
    packet = pair.step(_span([10, 11, 12]), _request([7, 8, 9, 10, 11], delta=[10, 11], resumable=True), True)
    assert packet["ids"]["output"] == [10]
    pair.reset_segment()
    pair.step(_thinker(3), _request([12], resumable=True), True)
    assert pair.step(_thinker(3), _request([13], resumable=True)) is None
    assert (
        pair.step(_span([13, TOOL]), _request([13, TOOL], delta=[TOOL], resumable=True))["meta"][
            "committed_token_count"
        ]
        == 1
    )
    assert pair.step(_span([44]), _request([13, TOOL, 44], delta=[44], resumable=True)) is None


def test_streaming_token_only_prompt_offsets_and_voice():
    pair = _Pair(TOKEN_ONLY)
    prompt = [{"additional_information": {"speaker": ["A"], "language": ["Chinese"]}}, "hello"]
    context = SimpleNamespace(enabled=True, new_prompt_len_snapshot=0, bridge_states={})
    for n, trim, finished in [(1, 2, False), (2, 0, True), (1, None, True)]:
        context.new_prompt_len_snapshot = trim
        outputs = [
            SimpleNamespace(
                request_id=stream,
                prompt_token_ids=ConstantList(PROMPT * n + [17] * (trim or 0)),
                outputs=[SimpleNamespace(cumulative_token_ids=[6] * n)],
                finished=finished,
            )
            for stream in ["a", "b"]
        ]
        expected = reference.thinker2talker_token_only(outputs, prompt, streaming_context=context)
        assert pair.native.token_only(outputs, prompt, True, trim) == expected
    assert pair.native.token_only(outputs) == reference.thinker2talker_token_only(outputs)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"initial_codec_chunk_frames": 2},
        {"initial_codec_chunk_frames": 5},
        {"initial_codec_chunk_frames": None},
        {"codec_chunk_ramp": [1, 2, 3]},
        {"codec_chunk_ramp": "1, 2, 4", "initial_codec_chunk_frames": 3},
        {"codec_chunk_ramp": [0, 1]},
        {"codec_chunk_ramp": "1,x"},
    ],
)
@pytest.mark.parametrize("left", [0, 2, 15])
def test_codec_compact_matches_packet_windows_across_segments(config, left):
    pair = _Pair(
        CODEC,
        codec_chunk_frames=3,
        codec_left_context_frames=left,
        codec_state_slots=2,
        talker_compact_frames=True,
        **config,
    )
    for length in (1, 3, 10, 17, 30):
        for i in range(length):
            row = torch.tensor([[i + 1, i + 51]])
            meta = {"owned_frame": True, "first_audio": i == 0}
            flat = {"codes.audio": row, "meta.owned_frame": True, "meta.first_audio": i == 0}
            defer = pair.native.defer("s", flat)
            assert defer == reference._defer_frame(pair.manager, "s", flat)
            if not defer:
                pair.step({"codes": {"audio": row}, "meta": meta}, _request())
        pair.step(None, _request(), True)
        pair.reset_segment()


def test_codec_obeys_eager_validity_owns_rows_and_restarts_after_clear():
    pair = _Pair(CODEC, codec_chunk_frames=2, codec_state_slots=1)
    req = _request()
    codes = torch.tensor([[2, 3], [4, 5]], dtype=torch.int)
    payload = {"codes": {"audio": codes}, "meta": {"codec_frame_valid": torch.tensor([False, True])}}
    assert pair.step(payload, req) is None
    codes.fill_(90)
    payload["meta"]["codec_frame_valid"] = torch.tensor([True, False])
    assert pair.step(payload, req) is None
    assert pair.step({"codes": {"audio": torch.tensor([[0, 0]])}}, req) is None
    packet = pair.step({"codes": {"audio": torch.tensor([[EOS, 9]])}}, req, True)
    assert packet["codes"]["audio"].tolist() == [4, 5]
    pair.clear()
    payload["meta"] = {"codec_frame_valid": torch.tensor([True]), "first_audio": torch.tensor([False, True])}
    assert pair.step(payload, req, True)["meta"]["first_audio"]


def test_codec_streams_are_isolated_and_cleanup_releases_tensors():
    import weakref

    policy = pytest.importorskip("_omni_shm").Qwen3Policy(
        CODEC, None, {"codec_chunk_frames": 2, "codec_left_context_frames": 0, "talker_compact_frames": True}
    )
    row = torch.tensor([[3, 4]])
    retained = weakref.ref(row)
    assert policy.defer("a", {"codes.audio": row, "meta.owned_frame": True})
    del row
    assert retained() is not None
    assert policy.build(None, _request(stream="b"), True, 0) is None
    assert policy.build(None, _request(stream="a"), True, 0)["codes"]["audio"].tolist() == [3, 4]
    assert retained() is None
    row = torch.tensor([[5, 6]])
    retained = weakref.ref(row)
    assert policy.defer("a", {"codes.audio": row, "meta.owned_frame": True})
    del row
    policy.clear("a")
    assert retained() is None


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("ids", [[], [2, EOS], [2, -1, 5, 6, 7, 4198], [4197, 4196, 1, 2, 3, 4, 5, 6]])
def test_full_codec_filters_control_tokens_and_invalid_channels(nested, ids):
    pair = _Pair(FULL_CODEC)
    codes = [[1, 2], [5, 9], [3, 2048], [1, -1], [0, 0], [4, 7]]
    output = {"codes": {"audio": codes}} if nested else {"codes.audio": torch.tensor(codes, dtype=torch.int)}
    pair.step(output, _request(ids), True)
    assert pair.step({}, _request(ids), True) is None
    assert pair.step({"codes.audio": []}, _request(ids), True) is None


def test_policy_validation_and_no_python_builder_callback(monkeypatch):
    cls = pytest.importorskip("_omni_shm").Qwen3Policy
    with pytest.raises(ValueError, match="unknown"):
        cls("unknown", _model(), {})
    with pytest.raises(ValueError, match="integer accept_hidden_layer"):
        cls(THINKER, None, {})
    with pytest.raises(ValueError, match="codec_chunk_frames"):
        cls(CODEC, None, {"codec_chunk_frames": 0})

    def forbidden(*args, **kwargs):
        pytest.fail("native path called a Python builder or policy helper")

    for name in (
        THINKER,
        FULL_THINKER,
        CODEC,
        FULL_CODEC,
        TOKEN_ONLY,
        "_defer_frame",
        "parse_chunk_ramp",
        "compute_ramp_emit",
        "talker_hidden_state_rows",
        "spoken_span_end",
        "extract_speaker_from_request",
    ):
        monkeypatch.setattr(reference, name, forbidden)
    req = _request([2])
    assert cls(THINKER, _model(), {}).build(_thinker(len(PROMPT), _rows(1)), req, False, 0)
    assert cls(CODEC, None, {"codec_chunk_ramp": [1, 2]}).build(
        {"codes": {"audio": torch.tensor([[1, 2]])}}, req, False, 0
    )
    assert cls(FULL_THINKER, _model(), {}).build(
        {"hidden_states.layer_0": _rows(2), "hidden_states.layer_24": _rows(2)}, req, True, 0
    )
    assert cls(FULL_CODEC, None, {}).build({"codes.audio": [[3, 4]]}, req, True, 0)
    assert cls(TOKEN_ONLY, None, {}).token_only([]) == []


@pytest.mark.parametrize("committed", [True, False])
def test_adapter_consumed_span_delta_and_final_sample(committed):
    """Exercise actual adapter dispatch, including omission without a segment commit."""
    pair = _Pair(THINKER)
    req = _request([11, 12, EOS], delta=[12, EOS])
    req.is_finished = lambda: True
    if committed:
        req.is_segment_finished = True
    payload = _span([11, 12, EOS], consumed_input_span=True)
    manager = pair.manager
    manager._custom_process_func = reference.thinker2talker_async_chunk
    manager._custom_process_payload_kwarg = "multimodal_output"
    manager._custom_process_supports_is_finished = True
    manager.put_req_chunk["s"] = 1

    def dispatch():
        return _OmniConnectorPayloadTransportMixin._build_custom_process_payload(
            manager, "s", req, payload, propagate_errors=True
        )

    if not committed:
        with pytest.raises(RuntimeError, match="scheduler's token delta"):
            dispatch()
        with pytest.raises(RuntimeError, match="scheduler's token delta"):
            pair.native.build(payload, req, True, 1)
        return
    expected = to_dict(dispatch())
    assert expected["ids"]["output"] == [11, 12]
    _same(pair.native.build(payload, req, True, 1, new_token_ids=[12, EOS]), expected)


def test_sampled_stream_max_tokens_with_constant_list():
    pair = _Pair(THINKER)
    req = _request([1], delta=[1])
    req.prompt_token_ids = ConstantList(PROMPT)
    req.output_token_ids = ConstantList([1])
    req.all_token_ids = ConstantList([*PROMPT, 1])
    assert pair.step(_thinker(len(PROMPT), _rows(1)), req)
    req = _request([1, 2], history=False, delta=[2])
    req.sampling_params.max_tokens = 2
    assert pair.step(_thinker(1, _rows(1)), req) is None


def test_restarted_verifier_consumes_prior_sampled_seed_only_once():
    pair = _Pair(THINKER)
    pair.step(_thinker(len(PROMPT), _rows(1)), _request([1], delta=[1]))
    pair.manager.put_req_chunk["s"] = 0
    packet = pair.step(_span([1, 2], has_seed_row=True), _request([1, 2], delta=[2]))
    assert packet["ids"]["output"] == [2]
    packet = pair.step(_span([3, 4], has_seed_row=True), _request([1, 2, 3, 4], delta=[3, 4]))
    assert packet["ids"]["output"] == [3, 4]


@pytest.mark.parametrize(("ramp", "reason"), [([0], "fixed schedule"), ([1, 2], "codec_chunk_frames=3")])
def test_codec_warns_on_invalid_or_discontinuous_ramp(ramp, reason, caplog):
    _Pair(CODEC, codec_chunk_frames=3, codec_chunk_ramp=ramp)
    assert any(reason in record.message for record in caplog.records)
