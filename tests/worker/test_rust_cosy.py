# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CosyVoice3 reference conditioning, prompt cropping and scheduler delivery."""

import uuid
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _compare, _configuration, _hook, _manager, _request_info
from tests.worker.test_rust_full import _output, _plane, _runner, _until
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import serialize_payload, to_dict
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.outputs.mm_outputs import MultimodalPayload
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
KEY = "cosyvoice3"
FAST = dict(
    codec_chunk_frames=3,
    codec_pre_lookahead_frames=2,
    codec_max_chunk_frames=8,
    codec_stream_scale_factor=2,
    codec_vocab_size=6561,
)


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _voice(length=2, base=3):
    return {
        "speech_token": torch.arange(8).reshape(1, 8) + base,
        "speech_feat": torch.arange(48, dtype=torch.bfloat16).reshape(1, 16, 3) + base,
        "speech_token_len": torch.tensor([length]),
        "embedding": torch.arange(6, dtype=torch.float32).reshape(1, 6) + base,
    }


def _req(stream="s", info=None):
    request = _request_info(stream)
    request.additional_information = info
    return request


def _inputs():
    config = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(KEY), cli_overrides={"async_chunk": False})
    return extract_stage_metadata_from_omni_stage_config(config.stage_by_id(1))


def _sources(mm, ids):
    return SimpleNamespace(
        finished=True,
        request_id="r",
        prompt_token_ids=[1, 2],
        outputs=[SimpleNamespace(cumulative_token_ids=ids, multimodal_output=mm)],
    )


@pytest.mark.parametrize("position", ["nested", "flat", "container"])
def test_only_exact_token_prefixes_are_removed(native, position, monkeypatch):
    metadata = _inputs()
    hook = metadata.custom_process_input_func
    assert hook and not hook.engine_only
    speech = torch.tensor([[3, 4]])
    if position == "flat":
        mm = {"speech_token": speech}
    elif position == "nested":
        mm = {"embed": {"speech_token": speech}}
    else:
        mm = MultimodalPayload.from_dict({"embed": {"speech_token": speech}})
    sources = [
        _sources(mm, ids) for ids in ([1, 2, 3, 4, 5], [3, 4, 6], [1, 3, 4], [2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 4], [])
    ]
    sources.append(SimpleNamespace(finished=False))
    expected = _hook(hook.path)(sources)
    monkeypatch.setattr(hook.path, lambda *a, **kw: pytest.fail("Python input transform"))
    before = native.input_policy_counts()[hook.path]
    actual = StageEngineCoreClientBase.process_engine_inputs(metadata, _configuration(KEY, 1, False, {}), sources)
    assert native.input_policy_counts()[hook.path] == before + 1
    for a, b in zip(actual, expected, strict=True):
        _equal(a, b)


def test_missing_malformed_and_nested_prompt_ids_are_request_local(native):
    hook = _inputs().custom_process_input_func
    with pytest.raises(RuntimeError, match="Missing multimodal"):
        hook([_sources(None, [])])
    ids: list = []
    ids.append(ids)
    with pytest.raises(ValueError, match="nesting"):
        hook([_sources({"speech_token": ids}, [1, 2])])
    assert hook([_sources({"speech_token": [torch.tensor([3]), (4, [5])]}, [1, 2, 3, 4, 5, 6])])[0][
        "prompt_token_ids"
    ] == [6]


@pytest.mark.parametrize("length", [-1, 0, 1, 2, 3, 7, 8, 12])
@pytest.mark.parametrize("form", ["serialized", "plain", "lists", "output", "mixed"])
def test_unpad_start_growth_and_terminal_lookahead(native, length, form):
    builder, reference = _codec(native, KEY, FAST)
    info = {"embed": _voice(length)}
    output = None
    if form == "serialized":
        info = serialize_payload(info)
    elif form == "lists":
        info = {"embed": {name: [t] for name, t in info["embed"].items()}}
    elif form == "output":
        output = info
    elif form == "mixed":
        output = {"embed": _voice(length, 88)}
        del info["embed"]["speech_feat"]
    req = _req(info=None if form == "output" else info)
    manager = _manager(FAST)
    sent = []
    for token in [-1, 6561, *range(31)]:
        req.output_token_ids.append(token)
        packet = _compare(native, builder, reference, manager, req, output, False)
        output = None
        if packet:
            sent.append(packet)
    sent.append(_compare(native, builder, reference, manager, req, None, True))
    assert _compare(native, builder, reference, manager, req, None, True) is None
    width = length if 0 < length <= 8 else 8
    assert sent[0]["codes"]["audio"].numel() == 5 + (-width) % 3
    for item in sent:
        assert item["embed"]["speech_token"].shape[1] == width
        assert item["embed"]["speech_feat"].shape[1] == width * 2
        assert item["codes"]["audio"].tolist() == list(range(item["codes"]["audio"].numel()))
    assert sent[-1]["meta"]["finished"] and sent[-1]["meta"]["stream_finished"]


@pytest.mark.parametrize("count", [0, 1, 3, 4, 9])
def test_zero_lookahead_emits_one_terminal_without_duplicate_audio(native, count):
    settings = {**FAST, "codec_pre_lookahead_frames": 0}
    builder, reference = _codec(native, KEY, settings)
    manager = _manager(settings)
    req = _req()
    for token in range(count):
        req.output_token_ids.append(token)
        _compare(native, builder, reference, manager, req, None, False)
    end = _compare(native, builder, reference, manager, req, None, True)
    assert end["codes"]["audio"].numel() == (0 if count in (0, 3, 9) else count)
    builder.clear("s")
    restarted = _req(info={"embed": _voice()})
    _compare(native, builder, reference, _manager(settings), restarted, None, True)


def test_plain_prefill_snapshot_is_isolated_across_requests(native):
    builder, _ = _codec(native, KEY, FAST)
    users = [_req(str(i)) for i in (3, 8)]
    for req in users:
        voice = _voice(base=int(req.external_req_id))
        assert builder.build({"embed": voice}, req, False, 0) is None
        for value in voice.values():
            value.zero_()
    for req in reversed(users):
        req.output_token_ids = [10, 11, 12]
        packet = builder.build(None, req, True, 0)
        expected = _voice(base=int(req.external_req_id))
        assert torch.equal(packet["embed"]["speech_token"], expected["speech_token"][:, :2])
        assert torch.equal(packet["embed"]["speech_feat"], expected["speech_feat"][:, :4])


@pytest.mark.parametrize("key", FAST)
def test_invalid_schedule_rejected_before_admission(native, key):
    with pytest.raises(ValueError):
        _codec(native, KEY, {**FAST, key: -1})


@pytest.mark.parametrize("position", ["nested", "flat", "container", "none", "empty"])
def test_full_only_carries_conditioning(native, position):
    builder, reference = _codec(native, KEY, {}, False)
    flat = {f"embed.{key}": value for key, value in _voice().items()}
    row = {
        "flat": flat,
        "nested": {"embed": _voice()},
        "container": MultimodalPayload(tensors=flat),
        "empty": {"embed.speech_token": torch.empty(0)},
        "none": None,
    }[position]
    req = _req()
    packet = builder.build(row, req, True, 0)
    _equal(packet, reference(None, row, req))
    if packet is not None:
        assert set(packet) == {"meta", "embed"} and "speech_token_len" in packet["embed"]


async def _planes(streaming, atomic, stack):
    config = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(KEY), cli_overrides={"async_chunk": streaming})
    scope = uuid.uuid4().hex
    pools = []
    for i in range(2):
        stage = config.stage_by_id(i)
        cfg = _configuration(KEY, i, streaming, FAST, scope=scope, atomic=atomic)
        cfg.model_config.requires_full_payload_input = stage.model_config.requires_full_payload_input
        cfg.model_config.has_downstream_stages = stage.model_config.has_downstream_stages
        plane = _plane(cfg, stack)
        signals: list = []
        plane.set_omni_connector_output_sink(signals.append)
        pools.append(
            SimpleNamespace(
                stage_client=extract_stage_metadata_from_omni_stage_config(stage),
                stage_type="llm",
                stage_vllm_config=cfg,
                live_replica_ids=lambda: [0],
                collective_rpc=AsyncMock(return_value=[plane.coverage()]),
                plane=plane,
                signals=signals,
            )
        )
    await verify_rust_full_stages(pools)
    return pools


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("from_request", [True, False])
async def test_worker_streamed_cumulative_prefix_and_conditioning(native, atomic, from_request, monkeypatch):
    info = {"embed": _voice()}
    source = serialize_payload(info) if from_request else None
    _, reference = _codec(native, KEY, FAST)
    manager = _manager(FAST)
    req = _req(info=source)
    expected: list = []
    batches = [[1, 2, 3], [4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 6561]]
    for index, ids in enumerate([*batches, []]):
        req.output_token_ids.extend(ids)
        frame = None if from_request or index else info
        built = reference(manager, frame, req, index == len(batches))
        if built:
            expected.append(to_dict(built))
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = await _planes(True, atomic, stack)
        tx, rx = sender.plane, receiver.plane
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_req(info=source))
        for index, ids in enumerate(batches):
            output = _output(1)
            output.sampled_token_ids = [ids]
            output.pooler_output = output.inter_stage_outputs = None if from_request or index else [info]
            tx.reserve_output(output)
            tx.publish_output(output)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert tx.coverage()["endpoint"]["sent"] == len(expected) == 3
        assert not sender.signals
        for index, packet in enumerate(expected):
            _until(lambda: len(receiver.signals) > index)
            signals = receiver.signals[index]
            assert not signals.permanent_recv_failures
            assert bool(signals.chunk_finished_req_ids) == (index == len(expected) - 1)
            assert signals.request_metadata["r"].prompt_token_ids == tuple(packet["codes"]["audio"].tolist())
            _equal(rx.pop_local_stage_payload("r"), packet)
        assert not any(tx.coverage()["tripwires"]["counts"].values())
        assert not any(rx.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("missing", [True, False])
async def test_worker_full_replaces_voice_and_preserves_client_token_history(native, atomic, missing, monkeypatch):
    from vllm_omni.model_executor.models.cosyvoice3.utils import unpad_prompt_conditioning
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = await _planes(False, atomic, stack)
        tx, rx = sender.plane, receiver.plane
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_req())
        for index in (1, 2):
            output = _output(1)
            voice = _voice(index, index * 10)
            client = [{"embed": voice}]
            output.multimodal_outputs = client
            if not missing:
                output.pooler_output = output.inter_stage_outputs = [{f"embed.{key}": v for key, v in voice.items()}]
            tx.reserve_output(output)
            tx.publish_output(output)
            assert output.multimodal_outputs is client and output.pooler_output is None
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not sender.signals
        assert tx.coverage()["producer"]["withheld_full_payloads"] == int(missing)
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        packet = rx.recv_full_payload_inputs(None)["r"]
        assert packet["meta"]["finished"].item() and "codes" not in packet
        assert rx.get_omni_connector_output().stage_recv_req_ids == {"r"}
        if missing:
            assert "embed" not in packet
        else:
            _equal(packet["embed"], voice)
        ids = [1, 2, *voice["speech_token"].flatten().tolist(), 77, 78]
        inputs = StageEngineCoreClientBase.process_engine_inputs(
            receiver.stage_client, receiver.stage_vllm_config, [_sources(output.multimodal_outputs[0], ids)]
        )
        assert inputs[0]["prompt_token_ids"] == [77, 78]
        # When the connector has only a terminal marker the engine can
        # still carry a complete voice. Check the actual runner merge.
        runner = _runner(rx)
        runner.model = SimpleNamespace()
        buffer = OmniIntermediateBuffer(1)
        runner.model_state.intermediate_buffer = buffer
        buffer.add_request(
            0,
            SimpleNamespace(
                req_id="r",
                mm_features=[],
                additional_information=serialize_payload(inputs[0]["additional_information"]),
            ),
        )
        runner._sync_native_data_plane_payloads(SimpleNamespace(num_scheduled_tokens={"r": 2}))
        info = buffer.buffers[0]
        assert info["meta"]["finished"]
        _equal(info["embed"], voice)
        tokens, feat = unpad_prompt_conditioning(
            info["embed"]["speech_token"], info["embed"]["speech_feat"], info["embed"]["speech_token_len"]
        )
        assert torch.equal(tokens, voice["speech_token"][:, :2])
        assert torch.equal(feat, voice["speech_feat"][:, :4])
        for plane in (tx, rx):
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("conditioned", [False, True])
def test_stream_defaults_over_several_capped_hops(native, conditioned):
    builder, reference = _codec(native, KEY, {})
    manager = _manager({})
    req = _req(info={"embed": _voice()} if conditioned else None)
    offsets: list[int] = []
    for token in [6561, 6560, *range(315)]:
        req.output_token_ids.append(token)
        packet = _compare(native, builder, reference, manager, req, None, False)
        if packet:
            offsets.append(packet["meta"]["left_context_size"])
    _compare(native, builder, reference, manager, req, None, True)
    assert offsets == ([0, 48, 98, 198] if conditioned else [0, 25, 75, 175])


@pytest.mark.parametrize("key", [k for k in FAST if k != "codec_pre_lookahead_frames"])
def test_zero_width_growth_or_vocabulary_is_invalid(native, key):
    # Python accepts an empty vocabulary and silently discards all codes.
    # A native route rejects this unusable configuration before launching.
    with pytest.raises(ValueError):
        _codec(native, KEY, {**FAST, key: 0})


@pytest.mark.parametrize("shape", [(1, 0), (0,)])
def test_zero_width_positive_length_keeps_unpad_parity(native, shape):
    conditioning = _voice(length=2)
    conditioning["speech_token"] = torch.empty(shape, dtype=torch.long)
    req = _req(info={"embed": conditioning})
    req.output_token_ids = [1, 2]
    builder, reference = _codec(native, KEY, {})
    packet = _compare(native, builder, reference, _manager({}), req, None, True)
    assert packet["embed"]["speech_feat"].size(1) == (0 if len(shape) == 2 else 16)


@pytest.mark.parametrize("nested", [True, False])
def test_long_reference_fits_bounded_prompt_replay(native, nested):
    ids = list(range(4096))
    speech = [ids] if nested else torch.tensor([ids])
    source = _sources({"embed": {"speech_token": speech}}, [1, 2, *ids, 4097])
    hook = _inputs().custom_process_input_func
    assert hook([source])[0]["prompt_token_ids"] == [4097]


def test_padded_speech_prefix_uses_same_exact_match_as_python(native):
    # The reference matcher uses all padded speech IDs. A history carrying
    # only the unpadded prefix keeps those IDs, even though Code2Wav later
    # crops the reference tensors by speech_token_len.
    hook = _inputs().custom_process_input_func
    voice = _voice(length=2)
    sources = [_sources({"embed": voice}, [1, 2, 3, 4, 70, 71])]
    actual = hook(sources)
    _equal(actual[0], _hook(hook.path)(sources)[0])
    assert actual[0]["prompt_token_ids"] == [3, 4, 70, 71]
