# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o Talker → Code2Wav. Exercise both replay and real MRv2 admissions."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.stage_input_processors.test_minicpmo_4_5_async_chunk import (
    _delta,
    _duplex_delta,
    _live_delta,
    _manager,
    _request,
)
from tests.worker import test_rust_endpoint as endpoint_tests
from tests.worker.test_rust_producer import _output, _publish
from tests.worker.test_rust_producer import _request as admission
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.data_entry_keys import ASYNC_CHUNK_PREWARM_NS, to_dict
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.orchestrator import _attach_async_chunk_prewarm_payload
from vllm_omni.engine.stage_init_utils import _resolve_prewarm_payload_hook
from vllm_omni.model_executor.models.minicpmo_4_5 import handoff
from vllm_omni.model_executor.stage_input_processors import minicpmo_4_5_omni as m4
from vllm_omni.model_executor.stage_input_processors import minicpmo_5_5 as m5
from vllm_omni.worker.rust_full import resolve_input_processor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
STREAM = m4.__name__ + ".tts2code2wav_async_chunk"
UNIT = m5.__name__ + ".tts2code2wav"
FULL = m4.__name__ + ".tts2code2wav_full_payload"
INPUT = m4.__name__ + ".tts2code2wav_token_only"
PREWARM = m4.__name__ + ".code2wav_prewarm_payload"
BACKEND = "VLLM_OMNI_CONNECTOR_BACKEND"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv(BACKEND, "rust_full")
    return pytest.importorskip("_omni_shm")


def _model(path):
    return SimpleNamespace(
        stage_id=1, async_chunk=path != FULL, worker_type="ar", model_stage="tts", session_mode="duplex"
    )


def _policy(native, path=STREAM, **settings):
    return native.StagePolicy(path, SimpleNamespace(), _model(path), settings)


def _compare(native, path, rows, **settings):
    policy = _policy(native, path, **settings)
    manager = _manager()
    manager.connector.config["extra"] = settings
    fn = m5.tts2code2wav if path == UNIT else m4.tts2code2wav_async_chunk
    outputs = []
    index = 0
    for request, delta, terminal in rows:
        expected = (
            m4.tts2code2wav_full_payload(manager, delta, request)
            if path == FULL
            else fn(manager, delta, request, terminal)
        )
        actual = policy.build(delta, request, terminal, index)
        _equal(actual, to_dict(expected) if expected is not None else None)
        if actual is not None:
            _equal(native.decode_payload(native.encode_payload(actual)), actual)
            index += 1
        outputs.append(actual)
    return outputs


def _reject(*args, **kwargs):
    pytest.fail("unexpected call into the legacy payload path")


@pytest.mark.parametrize("shape", [(2, 4), (0, 4), (3, 0)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64, torch.int64])
def test_packed_handoff_cross_decodes_owned_bytes(native, monkeypatch, shape, dtype):
    source = torch.arange(shape[0] * shape[1], dtype=dtype).view(shape).T
    expected = source.float().clone()
    control = handoff.pack_handoff_tensor(source)
    packed = native.pack_minicpm_handoff(source)
    assert isinstance(packed, bytes) and packed == control
    outer = native.decode_payload(native.encode_payload({"hidden_states": {"tts": packed}}))
    assert outer["hidden_states"]["tts"] == packed
    source.fill_(42)
    monkeypatch.setenv(BACKEND, "python")
    baseline = handoff.resolve_handoff_decoder()
    monkeypatch.setenv(BACKEND, "rust_full")
    decoder = handoff.resolve_handoff_decoder()
    assert baseline is handoff.unpack_handoff_tensor
    assert decoder is native.unpack_minicpm_handoff
    _equal(baseline(packed), expected)
    monkeypatch.setenv(BACKEND, "python")
    monkeypatch.setattr(OmniSerializer, "deserialize", _reject)
    _equal(decoder(control), expected)
    assert decoder(source) is source


@pytest.mark.parametrize("value", [[], 3, torch.tensor([4]), torch.ones(4, dtype=torch.float16)])
def test_packed_handoff_validates_dtype_and_does_not_retry_invalid_payload(native, value):
    with pytest.raises(ValueError, match="CPU float32"):
        native.unpack_minicpm_handoff(OmniSerializer.serialize(value))
    assert native.unpack_minicpm_handoff(value) is value


@pytest.mark.parametrize(
    "prompt",
    [
        {"multi_modal_data": {"audio": [(torch.arange(60), 1)]}},
        {"multi_modal_data": {"audio": (torch.arange(61), 1)}},
        {"multi_modal_data": {"audio": {"samples": [[0, 1], [2, 3], [4, 5]], "sr": 24000}}},
        {"multi_modal_data": {"audio": {"wav": [[1, 2, 3], [4, 5, 6]], "sampling_rate": "16000"}}},
        {"_minicpmo45_reference_audio": ([1, 2], 24000)},
        {"multi_modal_data": {"audio": ([1, 2], 8000)}, "_minicpmo45_reference_audio": ([3], 16000)},
        SimpleNamespace(multi_modal_data={"audio": []}, _minicpmo45_reference_audio=([2.0], 22050)),
        SimpleNamespace(multi_modal_data={"audio": ([], 22050)}),
        SimpleNamespace(multi_modal_data={"audio": ([1.0], 0)}),
        None,
    ],
)
def test_prewarm_is_optional_and_never_mutates_the_prompt(native, monkeypatch, prompt):
    expected = m4.code2wav_prewarm_payload(prompt)
    monkeypatch.setattr(m4, "code2wav_prewarm_payload", _reject)
    prewarm = _resolve_prewarm_payload_hook(PREWARM)
    assert type(prewarm) is native.PrewarmPolicy and prewarm.processor == PREWARM
    cls, args = prewarm.__reduce__()
    client = SimpleNamespace(async_chunk_prewarm_payload_func=cls(*args))
    prior = {"speaker": ["user"]}
    base = {"additional_information": prior}
    before = native.prewarm_counts()
    payload = _attach_async_chunk_prewarm_payload(base, prompt, client, "r", 2)
    after = native.prewarm_counts()
    _equal(payload, expected)
    assert prior == {"speaker": ["user"]}
    key = "skipped" if expected is None else "emitted"
    assert after[key] == before[key] + 1 and after["attempts"] == before["attempts"] + 1
    assert after["errors"] == before["errors"]
    if payload is not None:
        assert payload["ref_audio"].is_contiguous()
        _equal(
            base["additional_information"],
            {**prior, **{f"{ASYNC_CHUNK_PREWARM_NS}.{key}": v for key, v in payload.items()}},
        )
    else:
        assert base["additional_information"] is prior


def test_prewarm_failure_does_not_dispatch_a_python_fallback_or_update_the_placeholder(native, monkeypatch):
    for path in (PREWARM + ".wrong", m5.__name__ + ".code2wav_prewarm_payload", STREAM):
        with pytest.raises(ValueError, match="prewarm"):
            _resolve_prewarm_payload_hook(path)
    client = SimpleNamespace(async_chunk_prewarm_payload_func=_reject)
    with pytest.raises(ValueError, match="prewarm"):
        _attach_async_chunk_prewarm_payload({}, None, client, "r", 2)
    client.async_chunk_prewarm_payload_func = _resolve_prewarm_payload_hook(PREWARM)
    before = native.prewarm_counts()
    base: dict = {}
    assert (
        _attach_async_chunk_prewarm_payload(base, {"multi_modal_data": {"audio": ([1], "invalid")}}, client, "r", 2)
        is None
    )
    assert base == {} and native.prewarm_counts()["errors"] == before["errors"] + 1


@pytest.mark.parametrize("path", [STREAM, FULL, UNIT])
@pytest.mark.parametrize("flat", [False, True])
def test_masked_rows_and_chunk_zero_reference_match_the_python_precedence(native, path, flat):
    wire = "external"
    request = _request(wire)
    voice = torch.arange(100).float()
    request.additional_information = {"codes": {"ref": [-1]}, "meta": {"ref_audio_sr": [48000]}}
    # The 60 s limit applies only to the optional inline prewarm.
    request.model_intermediate_buffer = {
        "codes": {"ref": handoff.pack_handoff_tensor(voice)},
        "meta": {"ref_audio_sr": [1], "native_duplex_segment_text": "word", "segment_end": True},
        "duplex": {"epoch": 3, "turn_id": 5, "model_turn_id": 6},
    }
    audio = torch.arange(8).reshape(4, 2)
    mask = torch.tensor([0, 1, 1, 0])
    row = (
        {"codes.audio": audio, "meta.codec_frame_valid": mask}
        if flat
        else {"codes": {"audio": audio}, "meta": {"codec_frame_valid": mask}}
    )
    (packet,) = _compare(native, path, [(request, row, True)])
    _equal(packet["codes"]["ref"], voice)
    assert packet["meta"]["ref_audio_sr"] == 1


@pytest.mark.parametrize("path", [STREAM, UNIT])
@pytest.mark.parametrize("width", [12, 13, 24, 25, 26])
def test_first_and_steady_thresholds_late_conditions_and_unvoiced_text(native, path, width):
    request = _request("wire")
    request.sampling_params = SimpleNamespace(stop_token_ids=[9])

    def messages():
        for seq, frames, flag, opts in [
            (0, width - 1, False, {}),
            (0, 1, False, {}),
            (0, width, False, {}),
            (0, 0, True, {}),
            (0, 9, True, {}),
            (1, 3, True, {}),
            (2, 0, True, {"text_without_audio": 1}),
            (3, 6, True, {"speech_flush": 1}),
            (4, 0, True, {"turn_end": 1}),
            (5, 0, True, {"turn_end": 1}),
        ]:
            data = _duplex_delta(*range(frames), text=f"unit{seq}🎵")
            data["meta"].update(streaming_condition_seq=seq, **opts)
            request.sampled_token_ids = [9] if flag else []
            yield request, data, False

    out = _compare(native, path, messages(), codec_first_chunk_frames=width, codec_chunk_frames=13)
    assert out[4] is None  # A lookahead output stamped with the closed condition.
    assert out[-1]["meta"]["is_segment_finished"] and "codes" not in out[-1]


@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_turn_interruption_request_reuse_and_abort_fences(native, path):
    old = _request("wire", "old")
    new = _request("wire", "new")
    aborted = _request("wire", "old")
    aborted.aborted = True
    out = _compare(
        native,
        path,
        [
            (old, _duplex_delta(*range(28), turn_id=1), False),
            (old, _duplex_delta(30, 31, turn_id=1), False),
            (old, _duplex_delta(90, turn_id=2), False),
            (old, _duplex_delta(32, turn_id=1), True),
            (old, _duplex_delta(91, turn_id=2, turn_end=True), True),
            (old, _duplex_delta(51, turn_id=3), False),
            (aborted, _duplex_delta(51, turn_id=3), True),
            (old, _delta(10), True),
            (new, _delta(99), False),
            (old, _delta(10), True),
            (new, _delta(100), True),
            (new, _delta(), True),
        ],
    )
    assert out[4]["codes"]["audio"].tolist()[-2:] == [90, 91]
    assert out[-2]["codes"]["audio"].tolist()[-2:] == [99, 100]
    assert out[-2]["meta"]["chunk_seq"] == 0 and out[-2]["meta"]["cache_epoch"] >= 2
    assert out[3] is out[6] is out[7] is out[9] is out[-1] is None


@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_live_flush_preserves_short_units_and_only_ends_the_turn_once(native, path):
    request = _request("wire")
    rows = [
        (request, _live_delta(5, 6), True),
        (request, _live_delta(7, 8, turn_end=True), True),
        (request, _live_delta(turn_end=True), True),
    ]
    first, end, empty = _compare(native, path, rows)
    assert first["codes"]["audio"].tolist()[-2:] == [5, 6] and not first["meta"]["finished"]
    assert end["meta"]["finished"] and end["meta"]["cache_epoch"] == 0
    assert empty["meta"]["cache_epoch"] == 1 and empty["codes"]["audio"].numel() == 0


@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_failed_voice_decode_rolls_back_pending_window_and_text(native, path):
    request = _request("wire")
    bad = native.encode_payload(torch.tensor([12]))
    request.model_intermediate_buffer = {"codes": {"ref": bad}}
    policy = _policy(native, path)
    assert policy.build(_duplex_delta(5, 6, text="one"), request, False, 0) is None
    with pytest.raises(ValueError, match="CPU float32"):
        policy.build(_duplex_delta(9, turn_end=True), request, True, 0)
    request.model_intermediate_buffer = {}
    packet = policy.build(_duplex_delta(8, turn_end=True), request, True, 0)
    assert packet["codes"]["audio"].tolist()[-3:] == [5, 6, 8]
    assert packet["meta"]["chunk_seq"] == 0
    assert bytes(packet["meta"]["llm_output_text_utf8"].tolist()).decode() == "one"


def test_full_placeholder_counts_nested_codes_and_drops_nonterminal_rows(native):
    def source(data, finished=True):
        return SimpleNamespace(finished=finished, outputs=[SimpleNamespace(multimodal_output=data)])

    sources = [source(_delta(1), False), source(_delta()), source({"codes.audio": [[4], torch.tensor([3, 2])]})]
    expected = m4.tts2code2wav_token_only(sources)
    assert resolve_input_processor(INPUT)(sources) == expected
    assert expected[0]["prompt_token_ids"] == [0] * 6


# Reuse the real endpoint pumps and their atomic/locked cleanup assertions.
_pair = endpoint_tests.stages


@contextmanager
def _running(native, pair, path, **options):
    start, scope, atomic, errors = pair
    streaming = path != FULL
    tx = start(1, "ar", streaming)
    rx = start(2, "generation", streaming)
    sender = native.Producer(tx, SimpleNamespace(), _model(path), options, path)

    def pump():
        try:
            sender.run()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=pump)
    thread.start()
    try:
        yield sender, tx, rx
    finally:
        sender.close()
        thread.join(5)
        assert not thread.is_alive()
        assert sender.stats()["active"] == sender.stats()["reserved"] == 0


@pytest.mark.parametrize("path", [STREAM, UNIT, FULL])
def test_live_stage_only_consumes_index_zero_when_the_actual_packet_arrives(native, monkeypatch, _pair, path):
    monkeypatch.setattr(m4, "tts2code2wav_async_chunk", _reject)
    monkeypatch.setattr(m4, "tts2code2wav_full_payload", _reject)
    monkeypatch.setattr(m5, "tts2code2wav", _reject)
    monkeypatch.setattr(m4, "code2wav_prewarm_payload", _reject)
    monkeypatch.setattr(OmniSerializer, "serialize", _reject)
    monkeypatch.setattr(OmniSerializer, "deserialize", _reject)
    with _running(native, _pair, path) as (sender, tx, rx):
        wakes = []
        rx.set_sink(lambda: wakes.append(1))
        rx.register("decoder", "s")
        before = rx.counters()
        assert before["authorized"] == 1 and before["received"] == 0
        if path != FULL:
            policy = _resolve_prewarm_payload_hook(PREWARM)
            assert policy({"_minicpmo45_reference_audio": ([9], 16000)})["ref_audio"].tolist() == [9]
        sender.register_request(
            admission(model_intermediate_buffer={"codes": {"ref": native.pack_minicpm_handoff(torch.arange(2))}})
        )
        _publish(
            sender, _output([{"codes.audio": torch.tensor([[1], [2]]), "meta.codec_frame_valid": torch.tensor([0, 1])}])
        )
        sender.drain_outputs()
        assert tx.counters()["submitted"] == rx.counters()["received"] == 0
        assert rx.counters()["sequence"] == before["sequence"] and not any(rx.drain()) and not wakes
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.drain_failures()
        endpoint_tests._until(lambda: rx.counters()["received"] == 1 if path == FULL else bool(wakes))
        assert tx.counters()["submitted"] == rx.counters()["received"] == 1
        packet = rx.full_inputs()["decoder"] if path == FULL else rx.pop("decoder")
        assert packet["meta"]["chunk_seq"] == packet["meta"]["cache_epoch"] == 0
        assert packet["meta"]["finished"]
        assert packet["codes"]["audio"].tolist() == ([2] if path == UNIT else [4218] * 3 + [2])
        _equal(packet["codes"]["ref"], torch.arange(2).float())


@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_late_materializer_after_abort_and_same_id_replay(native, _pair, path):
    with _running(native, _pair, path, codec_chunk_frames=13) as (sender, tx, rx):
        sender.register_request(admission())
        rx.register("decoder", "s")
        late = sender.reserve_outputs(["r"])
        sender.abort_requests({"r"})
        sender.register_request(admission(stream="new"))
        rx.register("decoder", "new")
        _publish(sender, _output([{"codes.audio": torch.tensor([8, 9])}]))
        sender.publish_output(_output([{"codes.audio": torch.arange(30)}]), late)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.drain_failures()
        endpoint_tests._until(lambda: rx.peek("decoder") is not None)
        packet = rx.pop("decoder")
        assert packet["codes"]["audio"].tolist() == ([8, 9] if path == UNIT else [4218] * 3 + [8, 9])
        assert tx.counters()["submitted"] == rx.counters()["received"] == 1
        assert packet["request_id"] == "new" and packet["meta"]["chunk_seq"] == 0


@pytest.mark.parametrize("match", [False, True])
def test_chunk_zero_voice_is_authoritative_even_after_native_prewarm(native, match):
    from tests.model_executor.models.minicpmo_4_5 import test_code2wav_ref_prefetch as prior
    from vllm_omni.core.sched.output import OmniRequestPrewarm

    model, backend = prior._prefetch_model(capacity=0, prefetch_setup=False)
    baseline, _ = prior._prefetch_model(capacity=0, ref_prefetch=False)
    prepare = _resolve_prewarm_payload_hook(PREWARM)
    payload = prepare({"multi_modal_data": {"audio": (prior._REF_A, prior._SR)}})
    model.on_requests_added([OmniRequestPrewarm(request_id="r", payload=payload)])
    assert model.run_idle_prefetch()
    request = _request("external-id")
    voice = prior._REF_A if match else prior._REF_B
    request.model_intermediate_buffer = {
        "codes": {"ref": native.pack_minicpm_handoff(voice)},
        "meta": {"ref_audio_sr": prior._SR},
    }
    packet = _policy(native, codec_left_context_frames=0, codec_chunk_frames=2).build(_delta(10, 11), request, False, 0)
    prior._assert_bit_exact(
        model, baseline, lambda: native.decode_payload(native.encode_payload(packet)), request_id="r"
    )
    assert backend.prompt_calls == (1 if match else 2)
    prior._assert_no_prefetch_state(model)


@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_closed_condition_and_checkpoint_preserve_stream_epoch(native, _pair, path):
    with _running(native, _pair, path) as (sender, tx, rx):
        sender.register_request(admission(resumable=True, sampling_params=SimpleNamespace(stop_token_ids=[9])))
        rx.register("decoder", "s")

        def send(seq, values, *, end=False):
            row = _duplex_delta(*values, turn_end=end)
            row["meta"]["streaming_condition_seq"] = seq
            _publish(sender, _output([row], tokens=[[9]]))

        send(0, range(5))
        sender.drain_outputs()
        endpoint_tests._until(lambda: rx.peek("decoder") is not None)
        first = rx.pop("decoder")
        assert first["meta"]["chunk_seq"] == 0 and not first["meta"]["finished"]
        rx.drain()
        sender.reset_request_checkpoint("r", 5)
        send(0, [101, 102, 103, 104, 105])
        send(1, [6, 7], end=True)
        sender.drain_outputs()
        endpoint_tests._until(lambda: rx.peek("decoder") is not None)
        packet = rx.pop("decoder")
        assert packet["codes"]["audio"].tolist()[-2:] == [6, 7]
        assert packet["meta"]["chunk_seq"] == 1 and packet["meta"]["cache_epoch"] == 0
        assert packet["meta"]["last_chunk"] and not packet["meta"]["finished"]
        assert tx.counters()["submitted"] == 2 and not sender.drain_failures()
        sender.abort_requests({"r"})


def test_delivery_collision_fails_once_and_cannot_publish_a_later_window(native, _pair):
    with _running(native, _pair, STREAM, codec_chunk_frames=2) as (sender, tx, rx):
        _, scope, atomic, _ = _pair
        peer = native.ShmBackend(scope, 2, atomic)
        try:
            assert peer.publish(1, "s_1_0", b"occupied")[0] == "published"
            sender.register_request(admission())
            for values in [[1, 2], [3, 4]]:
                _publish(sender, _output([{"codes.audio": torch.tensor(values)}]))
            sender.request_terminal({"r"})
            sender.drain_outputs()
            assert set(sender.drain_failures()) == {"r"} and not sender.drain_failures()
            assert sender.stats()["request_errors"] == 1 and sender.fault() is None
            assert peer.claim("s_1_0")[1] == b"occupied"
            assert peer.claim("s_1_1")[0] == "miss"
        finally:
            peer.close()


def test_real_talker_binds_decoder_during_init_before_backend_switch(native, monkeypatch):
    from tests.model_executor.models.minicpmo_4_5.test_talker_batching import _make_talker

    talker = _make_talker()
    # Stop before model weight setup, then exercise the same pinned callable
    # through the real chunked prefill branch on the lightweight model.
    probe = _make_talker()
    with pytest.raises(AttributeError, match="enforce_eager"):
        type(talker).__init__(probe, vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=None)))
    assert probe._decode_handoff is native.unpack_minicpm_handoff
    talker._decode_handoff = probe._decode_handoff
    monkeypatch.setenv(BACKEND, "python")
    monkeypatch.setattr(OmniSerializer, "deserialize", _reject)
    talker.emb_text = torch.nn.Embedding(1, 2)
    condition = torch.arange(18).float().reshape(9, 2)
    monkeypatch.setattr(talker, "_build_condition_embeddings", lambda *args, **kwargs: condition)
    _, embeds, _ = talker.preprocess(
        torch.zeros(9, dtype=torch.long),
        None,
        _omni_is_prefill=True,
        _omni_num_computed_tokens=59,
        _omni_prompt_len=68,
        request_id="r",
        tts_token_ids=torch.tensor([1]),
        tts_hidden_states=native.pack_minicpm_handoff(torch.ones(1, 2)),
    )
    _equal(embeds, condition)


@pytest.mark.parametrize("path", [STREAM, FULL, UNIT])
def test_rejects_incompatible_worker_role_mode_and_left_context(native, path):
    for field, value in [("stage_id", 0), ("stage_id", 2), ("model_stage", "other"), ("async_chunk", path == FULL)]:
        model = _model(path)
        setattr(model, field, value)
        with pytest.raises(ValueError, match="Invalid rust_full processor"):
            native.StagePolicy(path, SimpleNamespace(), model, {})
    with pytest.raises(ValueError, match="codec chunk config"):
        _policy(native, path, codec_left_context_frames=-1)


@pytest.mark.parametrize("with_ranges", [False, True])
def test_full_materialization_preserves_every_step_mask(native, _pair, with_ranges):
    with _running(native, _pair, FULL) as (sender, tx, rx):
        sender.register_request(admission())
        rx.register("decoder", "s")
        for index, valid in enumerate([True, False, True]):
            row = {"codes.audio": torch.tensor([[index + 1]]), "meta.codec_frame_valid": torch.tensor([valid])}
            opts = {"full_payload_token_ranges": {"r": (index, index + 1)}} if with_ranges else {}
            _publish(sender, _output([row], **opts))
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.drain_failures()
        endpoint_tests._until(lambda: rx.counters()["received"] == 1)
        assert tx.counters()["submitted"] == 1
        packet = rx.full_inputs()["decoder"]
        assert packet["codes"]["audio"].tolist() == [4218] * 3 + [1, 3]
        assert packet["meta"]["codec_chunk_frames"] == 2


@pytest.mark.parametrize(
    "data", [None, {"meta": [5], "codes": {"audio": [42]}}, [[1, 2], torch.tensor([3])], torch.tensor([4])]
)
@pytest.mark.parametrize("path", [STREAM, UNIT])
def test_non_mapping_terminal_rows_have_no_duplex_metadata(native, data, path):
    from vllm_omni.model_executor.models.minicpmo_4_5 import MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK

    assert MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK == 26
    _compare(native, path, [(_request("wire"), data, True)])
