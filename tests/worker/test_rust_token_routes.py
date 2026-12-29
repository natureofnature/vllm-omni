# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generated-token codecs, engine prompts and direct native deliveries."""

import uuid
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _compare, _configuration, _hook, _manager, _request_info
from tests.worker.test_rust_full import _output, _plane, _until
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
STEP = "step_audio_2"
ACE = "ace_music_v1_flash"
CHAT = "chatterbox"
PROFILES = [STEP, STEP + "_think", ACE, CHAT]
AUDIO = 151696
MUSIC = 248077
SCHEDULE = dict(
    codec_chunk_frames=4, codec_max_chunk_frames=9, codec_stream_scale_factor=2, codec_left_context_frames=5
)


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _voice(length=3, base=10):
    return {
        "embed": {
            "speech_token": torch.arange(length, dtype=torch.int32).reshape(1, -1) + base,
            "speech_feat": torch.arange(length * 3, dtype=torch.float32).reshape(1, length, 3),
            "embedding": torch.arange(6, dtype=torch.bfloat16).reshape(1, -1) + base,
        }
    }


def _request(stream="s", information=None):
    req = _request_info(stream)
    req.prompt_token_ids = [AUDIO + 1, 3, MUSIC + 7]
    req.all_token_ids = req.prompt_token_ids.copy()
    req.output_token_count = 0
    req.last_output_token_id = None
    req.additional_information = information
    req.sampling_params.extra_args = {}
    req.sampling_params.seed = 73
    return req


def _append(req, values):
    req.output_token_ids.extend(values)
    req.all_token_ids.extend(values)
    req.output_token_count += len(values)
    if values:
        req.last_output_token_id = values[-1]


def _state():
    manager = _manager({})
    manager.connector.config = SCHEDULE
    return manager


@pytest.mark.parametrize("length", [0, 1, 2, 24, 25, 27, 28, 29, 52, 53, 54, 106])
def test_step_only_generated_audio_with_reused_lookahead(native, length):
    builder, reference = _codec(native, STEP, {})
    manager = _state()
    req = _request()
    for i in range(length):
        _append(req, [AUDIO - 1, AUDIO + 6561, AUDIO + i])
        _compare(native, builder, reference, manager, req, None, False)
    req.all_token_ids = SimpleNamespace(_x=req.all_token_ids)
    req.prompt_token_ids = torch.tensor(req.prompt_token_ids)
    req.is_finished = lambda: True
    end = _compare(native, builder, reference, manager, req, None, False)
    assert end["meta"]["left_context_size"] == 1
    assert manager.code_prompt_token_ids["s"] == list(range(length))
    builder.clear("s")
    assert builder.build(None, _request(), True, 0)["codes"]["audio"].numel() == 0


@pytest.mark.parametrize("length", [0, 1, 255, 256, 257, 767, 768, 769, 2305])
@pytest.mark.parametrize("encoded", [False, True])
def test_ace_delta_flush_seeds_metadata_and_crossed_windows(native, length, encoded):
    builder, reference = _codec(native, ACE, {})
    info = {"ace_condition_json": ['{"voice":7}']}
    req = _request(information=serialize_additional_information(info) if encoded else info)
    req.sampling_params.extra_args = {"ace_music_token_start": "20", "ace_music_token_end": 30}
    manager = _state()
    remaining = length
    for size in [255, 1, 511, 1, 4096]:
        current = min(size, remaining)
        remaining -= current
        _append(req, [19, 20, 30, 31] * (current // 2) + [20] * (current % 2))
        _compare(native, builder, reference, manager, req, None, False)
    terminal = _compare(native, builder, reference, manager, req, None, True)
    if length in (256, 768):
        assert terminal["meta"]["codec_chunk_frames"] == 0
        assert terminal["meta"]["num_processed_tokens"] == length - 1
        assert terminal["codes"]["audio"].shape == (1, 1)
    _compare(native, builder, reference, manager, req, None, True)


@pytest.mark.parametrize("stage", ["plan", "abc"])
def test_ace_skips_non_audio_phases(native, stage):
    builder, reference = _codec(native, ACE, {})
    req = _request()
    req.sampling_params.extra_args = {"ace_stage": stage}
    _append(req, [MUSIC] * 300)
    assert _compare(native, builder, reference, _state(), req, None, True) is None


@pytest.mark.parametrize("length", [0, 1, 3, 4, 11])
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_chatterbox_alignment_overlap_and_rolling_snapshots(native, length, encoded, compact):
    builder, reference = _codec(native, CHAT, SCHEDULE)
    manager = _state()
    info = _voice(length)
    req = _request(information=serialize_additional_information(info) if encoded else info)
    chunks: list[dict] = []
    for token in [6561, *range(48), 6562]:
        _append(req, [token])
        if chunks and compact:
            req.output_token_ids = []
        packet = _compare(native, builder, reference, manager, req, {}, False)
        if packet:
            chunks.append(packet)
    chunks.append(_compare(native, builder, reference, manager, req, None, True))
    assert chunks[0]["codes"]["audio"].numel() == 4 + (-length) % 4 + 3
    assert "embed" in chunks[0] and all("embed" not in packet for packet in chunks[1:])
    assert all(packet["meta"]["left_context_size"] <= 5 for packet in chunks)
    assert _compare(native, builder, reference, manager, req, None, True) is None


def test_chatterbox_cfg_empty_final_missing_short_snapshot_and_cleanup(native):
    builder, reference = _codec(native, CHAT, SCHEDULE)
    manager = _state()
    assert _compare(native, builder, reference, manager, _request("x__cfg_uncond"), None, True) is None
    req = _request(information=_voice())
    _append(req, [6561, 6562])
    assert _compare(native, builder, reference, manager, req, None, True)["codes"]["audio"].numel() == 0
    builder.clear("s")
    broken = _request(information=_voice())
    broken.output_token_count = 3
    with pytest.raises(RuntimeError, match="missing"):
        builder.build(None, broken, False, 0)
    with pytest.raises(RuntimeError, match="missing"):
        reference(_state(), None, broken, False)
    builder.clear("s")
    _compare(native, builder, reference, _state(), _request(information=_voice()), None, True)


@pytest.mark.parametrize("field", SCHEDULE)
def test_chatterbox_requires_configured_schedule(native, field):
    settings = SCHEDULE.copy()
    del settings[field]
    with pytest.raises(KeyError, match=field):
        _codec(native, CHAT, settings)


def test_chatterbox_rejects_malformed_metadata_in_isolation(native):
    builder, reference = _codec(native, CHAT, SCHEDULE)
    encoded = serialize_additional_information(_voice())
    encoded.entries["embed.speech_token"].tensor_shape = [900, 200]
    with pytest.raises(ValueError, match="shape"):
        builder.build({}, _request("bad", encoded), False, 0)
    _compare(native, builder, reference, _state(), _request("ok", _voice()), None, True)


def _batch(key):
    if key == ACE:
        return [MUSIC - 1, *range(MUSIC, MUSIC + 256), MUSIC + 32767, MUSIC + 32768]
    if key == CHAT:
        return [6561, *range(10), 6562]
    return [AUDIO - 1, *range(AUDIO, AUDIO + 28), AUDIO + 6560, AUDIO + 6561]


def _stages(key, streaming, atomic, stack):
    pipeline = resolve_pipeline_config(key)
    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"async_chunk": streaming})
    scope = uuid.uuid4().hex
    pools = []
    for i in range(2):
        stage = config.stage_by_id(i)
        runtime = _configuration(key, i, streaming, SCHEDULE, scope=scope, atomic=atomic)
        model = runtime.model_config
        model.requires_full_payload_input = stage.model_config.requires_full_payload_input
        model.has_downstream_stages = stage.model_config.has_downstream_stages
        if not streaming:
            del model.stage_connector_config
        plane = _plane(runtime, stack)
        signals: list = []
        plane.set_omni_connector_output_sink(signals.append)
        pools.append(
            SimpleNamespace(
                stage_client=extract_stage_metadata_from_omni_stage_config(stage),
                stage_type="llm",
                stage_vllm_config=runtime,
                live_replica_ids=lambda: [0],
                collective_rpc=AsyncMock(return_value=[plane.coverage()]),
                plane=plane,
                signals=signals,
            )
        )
    return pools


def _reject(*args, **kwargs):
    pytest.fail("legacy stage processor invoked")


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
@pytest.mark.parametrize("length", [0, 1, 2, 513, 518])
async def test_engine_input_output_and_ownership(native, key, length, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        pools = _stages(key, False, False, stack)
        await verify_rust_full_stages(pools)
        for pool in pools:
            report = pool.plane.coverage()
            assert report["producer"] is report["endpoint"] is None
            assert not pool.plane.pumps_alive()
        sink = pools[-1]
        hook = sink.stage_client.custom_process_input_func
        assert hook.engine_only
        inputs = []
        for i, finished in enumerate([True, False, True]):
            ids = (_batch(key) * 520)[:length] if i < 2 else []
            inputs.append(
                SimpleNamespace(
                    finished=finished,
                    request_id="s",
                    sampling_params=SimpleNamespace(seed=13, extra_args={}),
                    outputs=[SimpleNamespace(token_ids=ids, cumulative_token_ids=ids)],
                    additional_information=serialize_additional_information({"ace_condition_json": '{"mode":"abc"}'}),
                )
            )
        prompt = {"additional_information": _voice()}
        expected = _hook(hook.path)(inputs, prompt)
        before = native.engine_edge_counts()[hook.path]
        monkeypatch.setattr(hook.path, _reject)
        actual = StageEngineCoreClientBase.process_engine_inputs(
            sink.stage_client, sink.stage_vllm_config, inputs, prompt
        )
        assert len(expected) == len(actual)
        for a, b in zip(actual, expected, strict=True):
            _equal(a, b)
        if key == ACE and length == 518:
            assert actual[0]["prompt_token_ids"] == [0, 0]
            assert actual[0]["additional_information"]["codes"]["audio"].shape == (514, 1)
        after = native.engine_edge_counts()[hook.path]
        assert after["succeeded"] == before["succeeded"] + 1 and after["errors"] == before["errors"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key,with_row", [(key, False) for key in PROFILES] + [(CHAT, True)])
@pytest.mark.parametrize("atomic", [False, True])
async def test_live_tokens_end_to_end(native, key, with_row, atomic, monkeypatch):
    info = _voice() if key == CHAT else {"ace_condition_json": ["{}"]}
    wire = serialize_additional_information(info)
    req = _request(information=wire)
    _append(req, _batch(key))
    _, reference = _codec(native, key, SCHEDULE)
    manager = _state()
    expected = [to_dict(reference(manager, {}, req, False)), to_dict(reference(manager, None, req, True))]
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    before = native.engine_edge_counts()
    with ExitStack() as stack:
        pools = _stages(key, True, atomic, stack)
        await verify_rust_full_stages(pools)
        tx, rx = [p.plane for p in pools]
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request(information=wire))
        output = _output(0)
        output.sampled_token_ids = [_batch(key)]
        output.pooler_output = output.inter_stage_outputs = (
            [{"meta.codec_frame_valid": torch.tensor(False)}] if with_row else None
        )
        tx.reserve_output(output)
        tx.publish_output(output)
        tx.drain_outputs()
        assert tx.coverage()["endpoint"]["sent"] == 1
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not pools[0].signals
        for i, packet in enumerate(expected):
            _until(lambda: len(pools[1].signals) > i)
            signals = pools[1].signals[i]
            assert not signals.permanent_recv_failures
            assert bool(signals.chunk_finished_req_ids) == bool(i)
            assert signals.request_metadata["r"].prompt_token_ids == tuple(packet["codes"]["audio"].flatten().tolist())
            payload = rx.pop_local_stage_payload("r")
            _equal(payload, packet)
        assert tx.coverage()["execution"]["policy"]["emitted"] == 2
        assert tx.coverage()["execution"]["outbound"]["sent"] == 2
        assert rx.coverage()["execution"]["inbound"]["received"] == 2
        for plane in (tx, rx):
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})
    assert native.engine_edge_counts() == before


def test_input_aliases_have_one_constructor_and_carrier(native):
    for path, kind in native.policy_hooks().items():
        if kind == "input":
            assert native.InputPolicy(path) is not None
    assert set(native.engine_edge_counts()) <= set(native.input_policy_counts())


def test_chatterbox_retained_plain_voice_is_private_and_isolated(native):
    builder, _ = _codec(native, CHAT, SCHEDULE)
    first, second = _voice(), _voice(base=80)
    requests = [_request("a", first), _request("b", second)]
    for req in requests:
        _append(req, [1])
        assert builder.build({}, req, False, 0) is None
    for info in first, second:
        for tensor in info["embed"].values():
            tensor.zero_()
    for req, base in zip(reversed(requests), [80, 10], strict=True):
        _append(req, list(range(10)))
        packet = builder.build({}, req, False, 0)
        _equal(packet["embed"], _voice(base=base)["embed"])


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
async def test_terminal_without_content_clears_speech_placeholder(native, key):
    with ExitStack() as stack:
        pools = _stages(key, True, True, stack)
        await verify_rust_full_stages(pools)
        tx, rx = [p.plane for p in pools]
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request(information=serialize_additional_information(_voice())))
        tx.request_terminal({"r"})
        tx.drain_outputs()
        _until(lambda: pools[1].signals)
        signals = pools[1].signals[0]
        assert signals.chunk_finished_req_ids == {"r"} and not signals.permanent_recv_failures
        assert signals.request_metadata["r"].prompt_token_ids == (None if key == ACE else ())
        assert tx.coverage()["endpoint"]["sent"] == 1
        rx.abort_requests({"r"})


def test_ace_default_seed_and_unfinished_phase_controls(native):
    builder, reference = _codec(native, ACE, {})
    manager = _state()
    request = _request(information={"ace_condition_json": []})
    request.sampling_params.seed = None
    request.sampling_params.extra_args = {"ace_music_token_start": 1}
    _append(request, [1, 2, MUSIC, MUSIC + 32767, MUSIC + 32768])
    request.is_finished = lambda: True
    packet = _compare(native, builder, reference, manager, request, None, False)
    assert packet["codes"]["audio"].flatten().tolist() == [0, 32767]
    assert packet["meta"]["audio_seed"] == 42


def test_step_single_token_override_and_empty_source_validation(native):
    builder, reference = _codec(native, STEP, {})
    request = _request()
    request.all_token_ids = AUDIO + 11
    request.prompt_token_ids = []
    _compare(native, builder, reference, _state(), request, None, True)
    cfg = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(STEP), cli_overrides={"async_chunk": False})
    hook = extract_stage_metadata_from_omni_stage_config(cfg.stage_by_id(1)).custom_process_input_func
    with pytest.raises(ValueError, match="empty"):
        hook([])


def test_music_vocabulary_changes_and_shrinking_prefix_require_cleanup(native):
    builder, reference = _codec(native, ACE, {})
    req = _request()
    _append(req, [MUSIC, MUSIC + 1])
    assert builder.build(None, req, False, 0) is None
    req.sampling_params.extra_args = {"ace_music_token_start": 0, "ace_music_token_end": 15}
    with pytest.raises(ValueError, match="vocabulary changed"):
        builder.build(None, req, False, 0)
    sibling = _request("sibling")
    _append(sibling, [MUSIC + 3])
    _compare(native, builder, reference, _state(), sibling, None, True)

    builder.clear("s")
    req.output_token_ids = [10, 11]
    assert builder.build(None, req, False, 0) is None
    req.output_token_ids = [12]
    with pytest.raises(RuntimeError, match="prefix shrank"):
        builder.build(None, req, False, 0)
    builder.clear("s")
    result = _compare(native, builder, reference, _state(), req, None, True)
    assert result["codes"]["audio"].flatten().tolist() == [12]


def test_sampled_token_boundaries_match_deployed_constants(native):
    from vllm_omni.model_executor.stage_input_processors import ace_music_flash as ace
    from vllm_omni.model_executor.stage_input_processors import chatterbox, step_audio2

    tokens = step_audio2.DEFAULT_TOKEN_CONFIG
    schedule = step_audio2.DEFAULT_STREAM_CONFIG
    assert tokens.audio_start == AUDIO
    assert ace.MUSIC_TOKEN_START == MUSIC
    builder, reference = _codec(native, STEP, {})
    req = _request()
    _append(
        req,
        [AUDIO + tokens.audio_eos, AUDIO + tokens.audio_eos - 1]
        * (schedule.chunk_size + schedule.pre_lookahead_len - 1),
    )
    manager = _state()
    assert _compare(native, builder, reference, manager, req, None, False) is None
    _append(req, [AUDIO])
    assert _compare(native, builder, reference, manager, req, None, False) is not None
    _compare(native, builder, reference, manager, req, None, True)

    for key, start, end, first in [
        (CHAT, 0, chatterbox.SPEECH_TOKEN_LIMIT - 1, SCHEDULE["codec_chunk_frames"] + chatterbox.PRE_LOOKAHEAD),
        (ACE, MUSIC, ace.MUSIC_TOKEN_END, ace.CONTEXT),
    ]:
        builder, reference = _codec(native, key, SCHEDULE)
        req = _request(information=_voice(SCHEDULE["codec_chunk_frames"]))
        manager = _state()
        _append(req, [end + 1, end] + [start] * (first - 2))
        assert _compare(native, builder, reference, manager, req, None, False) is None
        _append(req, [start])
        assert _compare(native, builder, reference, manager, req, None, False) is not None
        if key == ACE:
            _append(req, [start] * (ace.HOP - 1))
            assert _compare(native, builder, reference, manager, req, None, False) is None
            _append(req, [start])
            assert _compare(native, builder, reference, manager, req, None, False) is not None
        _compare(native, builder, reference, manager, req, None, True)
