# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Nemotron VoiceChat timeline, codec cursor, and deployed profile checks."""

import inspect
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.stage_input_processors.test_nemotron_voicechat import (
    _fake_transfer_manager,
    _streaming_request,
    _thinker_output,
)
from tests.worker.test_rust_full import _output, _request, _until
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.stage_input_processors import nemotron_voicechat as ref
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ROOT = ref.__name__ + "."
SPEECH = ROOT + "thinker2talker_async_chunk"
WAVE = ROOT + "talker2code2wav_async_chunk"
FULL = ROOT + "talker2code2wav_full_payload"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _policy(native, path, extra=None):
    model = SimpleNamespace(
        stage_id=int(path != SPEECH),
        model_stage="thinker" if path == SPEECH else "talker",
        worker_type="ar",
        async_chunk=path != FULL,
    )
    return native.StagePolicy(path, SimpleNamespace(model_config=model), model, extra or {})


def _equal(got, want):
    if isinstance(want, dict):
        assert got.keys() == want.keys()
        for key in want:
            _equal(got[key], want[key])
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want)
        for a, b in zip(got, want, strict=True):
            _equal(a, b)
    elif isinstance(want, torch.Tensor):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    else:
        assert got == want


def _check(got, packet):
    _equal(got, to_dict(packet) if packet is not None else None)
    return got


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"use_native_talker": True},
        {"use_native_talker": True, "talker_init_len": "11"},
        {"use_native_talker": True, "talker_init_len": 0},
    ],
)
def test_full_prompt_uses_resolved_speaker_config_only_on_first_edge(native, options):
    hf = SimpleNamespace(**options)
    thinker = resolve_input_processor(ROOT + "thinker2talker_token_only")
    codec = resolve_input_processor(ROOT + "talker2code2wav_token_only")
    assert "next_stage_hf_config" in inspect.signature(thinker).parameters
    assert "next_stage_hf_config" not in inspect.signature(codec).parameters
    first = _thinker_output(6, [5, 6])
    first.outputs[0].cumulative_token_ids = [9, 4, "12"]
    first.additional_information = {"meta": {"nvc_text_pad_id": 33}}
    rows = [SimpleNamespace(finished=False), first, _thinker_output(0, [])]
    assert thinker(rows, next_stage_hf_config=hf) == ref.thinker2talker_token_only(rows, next_stage_hf_config=hf)
    assert codec(rows) == ref.talker2code2wav_token_only(rows)
    with pytest.raises(TypeError):
        thinker(rows, next_stage_hf_config=SimpleNamespace(use_native_talker=True, talker_init_len=None))


@pytest.mark.parametrize("native_talker", [False, True])
@pytest.mark.parametrize("duplex", [False, True])
@pytest.mark.parametrize("wire", [False, True])
def test_timeline_coalescing_resets_and_terminal_backlog(native, native_talker, duplex, wire):
    tm = _fake_transfer_manager(native_talker=native_talker)
    policy = _policy(native, SPEECH, tm.connector.config["extra"])
    info = {"duplex": {"data_plane": duplex}, "meta": {"nvc_text_pad_id": torch.tensor(77)}}
    req = _streaming_request(5, [], info)
    req.sampling_params = SimpleNamespace(max_tokens=15)
    if wire:
        req.additional_information = serialize_additional_information(info)
    steps = [
        ([1, 2, 3], [1, 2, 3]),
        ([1, 2, 3], []),
        ([1, 2, 3], []),
        ([1, 2, 3], []),
        ([1, 2, 3, 4], None),
        ([1, 2, 3, 4], None),
        ([8], None),
        ([], None),
        ([4, 5, 6, 7], [4, 5, 6, 7]),
        ([], []),
    ]
    for i, (history, delta) in enumerate(steps):
        req.output_token_ids = history
        more = {} if delta is None else {"new_token_ids": delta}
        done = i + 1 == len(steps)
        got = policy.build({}, req, done, i, **more)
        _check(got, ref.thinker2talker_async_chunk(tm, {}, req, done, **more))
        if i == 5:
            policy.reset_segment(req.external_req_id)
    assert got["meta"]["finished"].item() is (not duplex)
    if native_talker and duplex:
        assert got["ids"]["all"] == [77, 1, 2, 3, 4, 4, 8, 4, 5]
        assert "next_stage_prompt_len" not in got["meta"]
    policy.clear(req.external_req_id)
    tm.request_payload.clear()
    req.output_token_ids = [1]
    _check(policy.build({}, req, False, 0), ref.thinker2talker_async_chunk(tm, {}, req))


def _codes(rows):
    return torch.arange(rows * 31, dtype=torch.int32).reshape(rows, 31) % 1024


@pytest.mark.parametrize("data", [None, {}, {"meta": {"nvc_logical_prompt_len": 1}}])
def test_offline_stack_preserves_source_precedence_and_trims(native, data):
    policy = _policy(native, FULL)
    req = SimpleNamespace(
        additional_information=data,
        additional_information_cpu=serialize_additional_information({"meta": {"nvc_logical_prompt_len": 3}}),
        model_intermediate_buffer={"nvc_logical_prompt_len": 4},
    )
    for stack in [_codes(6), _codes(1)[0], _codes(0), None]:
        out = {"codes.audio": stack, "meta.nvc_logical_prompt_len": 5}
        _check(policy.build(out, req, False, 0), ref.talker2code2wav_full_payload(None, out, req))
    req.additional_information = {"codes": {"audio": _codes(7)}}
    req.additional_information_cpu = None
    out = {"codes.audio": _codes(2), "meta.nvc_logical_prompt_len": 6}
    _check(policy.build(out, req, True, 0), ref.talker2code2wav_full_payload(None, out, req))
    req.model_intermediate_buffer = {}
    _check(policy.build(out, req, True, 0), ref.talker2code2wav_full_payload(None, out, req))
    with pytest.raises(ValueError, match="nvc_logical_prompt_len"):
        policy.build({}, req, True, 0)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("width", [1, 3, None])
def test_waveform_cursor_and_separate_eof(native, causal, width):
    tm = _fake_transfer_manager(width)
    policy = _policy(native, WAVE, tm.connector.config["extra"])
    req = _streaming_request(2, [], {"meta": {"num_processed_tokens": 2}})
    stream = []
    counts = [1, 2, 3, 3, 4, 6, 6, 7, 9, 10, 14, 15, 16]
    for index, rows in enumerate(counts):
        out = {"codes": {"audio": _codes(rows)}}
        if index == 0:
            out["meta"] = {"codec_streaming": torch.tensor([causal])}
        done = causal and index % 2 == 0
        got = _check(policy.build(out, req, done, index), ref.talker2code2wav_async_chunk(tm, out, req, done))
        if causal:
            assert got["meta"]["finished"].item() is False
            audio = got["codes"]["audio"]
            if audio.numel():
                assert got["meta"]["left_context_size"] == 0
                stream.append(audio)
    req.additional_information = {"nvc_logical_prompt_len": 12}
    eof = _check(policy.build(None, req, True, len(counts)), ref.talker2code2wav_async_chunk(tm, None, req, True))
    if causal:
        combined = torch.cat(stream)
        torch.testing.assert_close(combined, _codes(16)[1 : len(combined) + 1].long())
        assert len(combined) > (15 - (width or 13))
        assert not eof["meta"]["finished"]
    else:
        assert eof["meta"]["finished"]
        if width is None:
            torch.testing.assert_close(eof["codes"]["audio"], _codes(16)[1:].long())


def test_waveform_rejects_bad_metadata_and_retains_previous_pending(native):
    policy = _policy(native, WAVE, {"codec_chunk_frames": 3})
    req = _streaming_request(2, [], {})
    with pytest.raises(ValueError, match="nvc_logical_prompt_len"):
        policy.build({"codes.audio": _codes(2)}, req, False, 0)
    out = {"codes.audio": _codes(3), "meta.nvc_logical_prompt_len": 2, "codec_streaming": True}
    assert policy.build(out, req, True, 0)["codes"]["audio"].numel() == 0
    with pytest.raises(ValueError, match="scalar boolean"):
        policy.build({"codes.audio": _codes(5), "codec_streaming": torch.tensor([1, 1])}, req, False, 1)
    with pytest.raises(ValueError, match="shrank"):
        policy.build({"codes.audio": _codes(2)}, req, False, 1)
    packet = policy.build({"codes.audio": _codes(4)}, req, True, 1)
    torch.testing.assert_close(packet["codes"]["audio"], _codes(4)[1:].long())
    policy.clear(req.external_req_id)
    assert policy.build({"codes.audio": _codes(1), "nvc_logical_prompt_len": 1}, req, False, 0) is None


def _deploy(kind, atomic=False):
    name = "nemotron_labs_voicechat" + kind + ".yaml"
    stages, transfer = _stages("nemotron_voicechat", file=name)
    for edge in transfer.connectors.values():
        edge.extra["atomic_chunk_shm"] = atomic
    configs = _project(stages, transfer)
    options = configs[1].model_config
    options.hf_config = SimpleNamespace(**options.hf_overrides)
    return stages, configs


@pytest.mark.asyncio
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("kind", ["_streaming", "_duplex"])
async def test_mismatched_talker_flags_fail_before_serving(native, kind, side):
    stages, configs = _deploy(kind)
    with ExitStack() as stack:
        _, pools = _open(stages, configs, stack)
        extra = configs[side].model_config.stage_connector_config["extra"]
        if kind == "_duplex":
            extra.pop("native_talker")
        else:
            extra["native_talker"] = True
        with pytest.raises(ValueError, match="native_talker"):
            await verify_rust_full_stages(pools, local_stages=stages)


@pytest.mark.parametrize("value", [None, 36])
def test_duplex_prewarm_must_match_resolved_speaker_length(native, value):
    stages, configs = _deploy("_duplex")
    configs[1].model_config.hf_config.async_chunk_prewarm_prompt_len = value
    with ExitStack() as stack, pytest.raises(ValueError, match="async_chunk_prewarm_prompt_len"):
        _open(stages, configs, stack)


def _post(plane, ids, row=None):
    out = _output(2)
    out.inter_stage_outputs = out.pooler_output = [row] if row is not None else None
    out.sampled_token_ids = [ids]
    plane.reserve_output(out)
    plane.publish_output(out)
    plane.drain_outputs()
    assert plane.coverage()["producer"]["request_errors"] == 0


def _read(plane, index, full=False):
    _until(lambda: plane.coverage()["endpoint"]["received"] >= index)
    if full:
        assert plane.recv_full_payload_inputs(None) is not None
    signals = plane.get_omni_connector_output()
    assert not signals.permanent_recv_failures
    return plane.pop_local_stage_payload("r"), signals


def _reject(*args, **kwargs):
    raise AssertionError("legacy VoiceChat payload processor ran")


def _live(kind, atomic, monkeypatch):
    for name in ref.__all__:
        monkeypatch.setattr(ref, name, _reject)
    return _deploy(kind, atomic)


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_full_live_engine_prompt_and_single_prefix(native, monkeypatch, atomic):
    from tests.model_executor.stage_input_processors.test_nemotron_voicechat import _bare_code2wav
    from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase

    with ExitStack() as stack:
        stages, configs = _live("", atomic, monkeypatch)
        configs[1].model_config.hf_config.talker_init_len = 19
        (source, talker, codec), pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        assert source.report()[2:] == (None, None)
        call = StageEngineCoreClientBase._call_custom_process_input
        (row,) = call(pools[1].stage_client, configs[1], [_thinker_output(3, [1, 2, 3])], None, None)
        assert row["prompt_token_ids"] == [0] * 19
        assert row["additional_information"]["nvc_text_timeline"] == [12] * 3 + [1, 2, 3]
        (audio,) = call(pools[2].stage_client, configs[2], [_thinker_output(4, [7, 8])], None, None)
        assert audio["prompt_token_ids"] == [0, 0]
        codec.set_omni_connector_output_sink(None)
        codec.register_receivers([OmniChunkRecvHandle("r", "s")])
        request = _request()
        request.prompt_token_ids = row["prompt_token_ids"]
        request.additional_information = serialize_additional_information(row["additional_information"])
        talker.register_request(request)
        for n in [3, 6]:
            _post(talker, [3], {"codes.audio": _codes(n), "meta.nvc_logical_prompt_len": torch.tensor(2)})
        talker.request_terminal({"r"})
        talker.drain_outputs()
        assert talker.coverage()["endpoint"]["sent"] == 1
        data, signals = _read(codec, 1, True)
        assert signals.stage_recv_req_ids == {"r"}
        torch.testing.assert_close(data["codes"]["audio"], _codes(6)[2:].long())
        model = _bare_code2wav(False)
        model.forward(runtime_additional_information=[data], request_ids=["r"])
        assert model.audio_codec.calls == [(4, False)]
        codec.abort_requests({"r"})


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("kind", ["_streaming", "_duplex"])
async def test_live_streaming_transports_and_warm_prompt(native, monkeypatch, atomic, kind):
    from vllm import SamplingParams

    from tests.model_executor.stage_input_processors.test_nemotron_voicechat import _bare_code2wav
    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.request import OmniRequest

    duplex = kind == "_duplex"
    stages, configs = _live(kind, atomic, monkeypatch)
    hf = configs[1].model_config.hf_config
    if duplex:
        hf.talker_init_len = hf.async_chunk_prewarm_prompt_len = 17
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        source, talker, codec = planes
        for plane in (talker, codec):
            plane.set_omni_connector_output_sink(None)
            plane.register_receivers([OmniChunkRecvHandle("r", "s")])
        req = _request()
        req.prompt_token_ids = [1, 1, 1, 1]
        req.resumable = duplex
        req.sampling_params.max_tokens = 7
        req.additional_information = serialize_additional_information({"duplex": {"data_plane": duplex}})
        source.register_request(req)
        target = OmniRequest(
            "r", [0] * 17, SamplingParams(max_tokens=1024), pooling_params=None, external_req_id="s", resumable=True
        )
        coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
        logical = 1 if duplex else 3
        timelines = []
        for step, sampled in enumerate(([7, 8], [9]), start=1):
            _post(source, sampled)
            first, signals = _read(talker, step)
            timelines.append(first)
            assert first["meta"]["num_processed_tokens"] == logical
            assert first["ids"]["all"] == [12] * logical + [7, 8, 9][: (step if duplex else step + 1)]
            if duplex:
                assert first["meta"]["request_id"] == "s"
                assert "next_stage_prompt_len" not in first["meta"]
                assert not signals.request_metadata.get("r")
            else:
                assert first["meta"]["expected_total_tokens"] == 10
                assert signals.request_metadata["r"].resize_prompt_to == 1
            coordinator.update_request_metadata({"r": target}, signals.request_metadata)
            assert target.num_prompt_tokens == (17 if duplex else 1)
            if duplex:
                target.num_computed_tokens = 7
        speak = _request()
        speak.resumable = duplex
        talker.register_request(speak)
        consumer = _bare_code2wav(duplex)
        rows = (
            _model_rows(native, monkeypatch, timelines, 17)
            if duplex
            else (
                {"codes.audio": _codes(logical - 1 + frames), "meta.nvc_logical_prompt_len": torch.tensor(logical)}
                for frames in (5, 7)
            )
        )
        for step, row in enumerate(rows, start=1):
            _post(talker, [8], row)
            if not duplex and step == 2:
                assert talker.coverage()["endpoint"]["sent"] == 1
                talker.request_terminal({"r"})
                talker.drain_outputs()
            data, signals = _read(codec, step)
            assert signals.chunk_ready_req_ids == {"r"}
            assert data["meta"]["left_context_size"] == (0 if duplex or step == 1 else 5)
            if duplex:
                torch.testing.assert_close(data["codes"]["audio"], _codes(step)[-1:].long())
            consumer.forward(runtime_additional_information=[data], request_ids=["s"])
        assert consumer.audio_codec.calls == ([(1, True), (1, True)] if duplex else [(5, False), (7, False)])
        for plane in planes:
            plane.abort_requests({"r"})
        _until(lambda: all(plane.coverage()["quiescent"] for plane in planes))


@pytest.mark.parametrize("kind", ["", "_streaming", "_duplex"])
def test_voicechat_cannot_bind_another_talker_or_skip_a_stage(native, kind):
    from copy import deepcopy

    from vllm_omni.distributed.omni_connectors.utils.topology import worker_graph

    _, configs = _deploy(kind)
    graph = worker_graph(configs[1].model_config)
    for field, value in (
        ("processor", graph[1]["processor"].replace("nemotron_voicechat", "qwen3_omni")),
        ("input", ROOT + "talker2code2wav_token_only"),
        ("sources", []),
    ):
        broken = deepcopy(graph)
        broken[1][field] = value
        with pytest.raises(ValueError):
            native.StageRoute(
                0, "thinker", "ar", bool(kind), graph[0]["processor"], graph=broken, session=graph[0]["session"]
            )


@pytest.mark.parametrize("backlog", range(9))
@pytest.mark.parametrize("atomic", [False, True])
def test_duplex_scheduler_eof_drips_backlog_without_fabricating_tokens(native, backlog, atomic):
    stages, configs = _deploy("_duplex", atomic)
    samples = list(range(7, 8 + backlog))
    with ExitStack() as stack:
        (source, talker, _), _ = _open(stages, configs, stack)
        packets = []
        talker.set_omni_connector_output_sink(lambda _: packets.append(talker.pop_local_stage_payload("r")))
        talker.register_receivers([OmniChunkRecvHandle("r", "s")])
        req = _request()
        req.resumable = True
        req.additional_information = {"duplex": {"data_plane": True}}
        source.register_request(req)
        _post(source, samples)
        assert source.coverage()["endpoint"]["sent"] == 1
        if not backlog:
            _post(source, [])
            assert source.coverage()["endpoint"]["sent"] == 1
        for _ in range(2):
            source.request_terminal({"r"})
            source.drain_outputs()
            assert source.coverage()["endpoint"]["sent"] == max(2, len(samples))
        _until(lambda: len(packets) == max(2, len(samples)))
        for i, data in enumerate(packets):
            assert data["ids"]["all"] == [12, *samples[: i + 1]]
            assert not data["meta"]["finished"]
        talker.abort_requests({"r"})


def test_native_talker_requires_duplex_or_full_mode(native):
    stages, configs = _deploy("_streaming")
    configs[1].model_config.hf_config = SimpleNamespace(use_native_talker=True)
    for item in configs:
        item.model_config.stage_connector_config["extra"]["native_talker"] = True
    with ExitStack() as stack, pytest.raises(ValueError, match="duplex"):
        _open(stages, configs, stack)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["", "_duplex", "_streaming"])
async def test_actual_talker_config_and_asymmetric_edge_options(native, tmp_path, monkeypatch, kind):
    import json

    from vllm_omni.engine import stage_init_utils as init
    from vllm_omni.engine.arg_utils import OmniEngineArgs
    from vllm_omni.model_executor.models.nemotron_voicechat.configuration_nemotron_voicechat import (
        NemotronVoiceChatConfig,
    )

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "nemotron_voicechat",
                "architectures": ["NemotronVoiceChatThinkerForConditionalGeneration"],
                "thinker_text_config": {"model_type": "llama", "max_position_embeddings": 65536},
            }
        )
    )
    monkeypatch.setattr(
        init.current_omni_platform, "get_omni_ar_worker_cls", lambda: "vllm_omni.worker.gpu_ar_worker.GPUARWorker"
    )
    stages, transfer = _stages("nemotron_voicechat", file=f"nemotron_labs_voicechat{kind}.yaml")
    if kind:
        transfer.connectors["0", "1"].extra["codec_chunk_frames"] = 3
        transfer.connectors["1", "2"].extra.update(native_talker=kind != "_duplex", codec_chunk_frames=8)
    stage = stages[1]
    spec = init.get_stage_connector_spec(transfer, 1, bool(kind), stage_config=stage, local_stages=stages)
    args = init.build_engine_args_dict_from_omni_stage_config(stage, str(tmp_path), stage_connector_spec=spec)
    model = OmniEngineArgs(**init.filter_dataclass_kwargs(OmniEngineArgs, args)).create_model_config()
    hf = model.hf_config
    assert isinstance(hf, NemotronVoiceChatConfig)
    assert bool(getattr(hf, "use_native_talker", False)) is (kind != "_streaming")
    if kind == "_duplex":
        assert (
            hf.talker_init_len
            == hf.async_chunk_prewarm_prompt_len
            == stage.model_config.hf_overrides["talker_init_len"]
        )
    configs = _project(stages, transfer)
    configs[1].model_config = model
    with ExitStack() as stack:
        (_, talker, receiver), pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        if not kind:
            return
        receiver.set_omni_connector_output_sink(None)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        talker.register_request(_request())
        for n in (2, 3):
            _post(talker, [1], {"codes.audio": _codes(n), "meta.nvc_logical_prompt_len": 1})
            assert talker.coverage()["endpoint"]["sent"] == int(n == 3)
        row, _ = _read(receiver, 1)
        torch.testing.assert_close(row["codes"]["audio"], _codes(3).long())
        talker.abort_requests({"r"})
        receiver.abort_requests({"r"})


def _model_rows(native, monkeypatch, timelines, speaker_length):
    """Exercise the real native talker's metadata production and Rust row splitter."""
    from tests.model_executor.stage_input_processors.test_nemotron_voicechat import _bare_talker
    from vllm_omni.model_executor.models.nemotron_voicechat import talker_native

    model = _bare_talker()
    model._use_native_backbone = True
    model._native_guidance = False
    model.tts.cfg = {"inference_force_speech_silence_on_eos": False}
    model.tts.text_eos_id = 42
    model.tts.get_init_inputs = lambda **kw: {
        "code": torch.zeros(1, speaker_length, 31, dtype=torch.long),
        "subword_ids": None,
        "subword_mask": None,
        "audio_mask": None,
    }
    # Only embedding and acoustic prediction need real checkpoints.
    model._encode_cas_rows = lambda ids: torch.zeros(len(ids), model._hidden)
    monkeypatch.setattr(
        talker_native, "build_prefill_embeds", lambda *a, **kw: torch.zeros(1, speaker_length, model._hidden)
    )
    monkeypatch.setattr(talker_native, "build_decode_embeds", lambda *a, **kw: torch.zeros(1, 1, model._hidden))
    predictions = iter(_codes(len(timelines)))
    model._mog_graph = SimpleNamespace(run=lambda _: next(predictions).view(1, 1, -1))
    model.preprocess(torch.zeros(speaker_length, dtype=torch.long), None, **timelines[0])
    for index, info in enumerate(timelines):
        _, embeds, _ = model.preprocess(
            torch.zeros(1, dtype=torch.long), None, _omni_num_computed_tokens=speaker_length + index, **info
        )
        outputs = model.make_omni_output(embeds, model_intermediate_buffer=[info], request_token_spans=[(0, 1)])
        rows, _ = native.partition_output(
            outputs.multimodal_outputs, [0, 1], [1], 1, 1, None, ["r"], "latent", async_chunk=True
        )
        yield rows[0]


def test_backlog_rejects_single_reply_and_stops_on_first_terminal_failure(native, monkeypatch):
    import threading

    stages, configs = _deploy("_duplex")
    with ExitStack() as stack:
        (source, talker, _), _ = _open(stages, configs, stack)
        source.set_omni_connector_output_sink(None)
        request = _request()
        request.resumable = True
        request.additional_information = {"duplex": {"data_plane": True}, "omni_return_stage_payload": True}
        with pytest.raises(ValueError, match="inline"):
            source.register_request(request)
        del request.additional_information["omni_return_stage_payload"]
        source.register_request(request)
        talker.register_receivers([OmniChunkRecvHandle("r", "s")])
        _post(source, [1, 2, 3, 4, 5])
        make_tensor = torch.tensor
        calls = 0

        def fail_third(*args, **kwargs):
            nonlocal calls
            if threading.current_thread().name == "omni-rust-full-send-0":
                calls += 1
                if calls == 2:
                    raise ValueError("broken timeline")
            return make_tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", fail_third)
        source.request_terminal({"r"})
        source.drain_outputs()
        assert calls == 2
        assert source.coverage()["endpoint"]["sent"] == 2
        assert source.coverage()["producer"]["request_errors"] == 1
        assert "broken timeline" in source.get_omni_connector_output().permanent_send_failures["r"][1]
        talker.abort_requests({"r"})


def _pair(stages, configs, stack):
    (source, talker, _), _ = _open(stages, configs, stack)
    packets = []

    def handoff(events):
        for key in events.chunk_ready_req_ids:
            packets.append((key, talker.pop_local_stage_payload(key)["ids"]["all"]))

    talker.set_omni_connector_output_sink(handoff)
    source.set_omni_connector_output_sink(None)
    return source, talker, packets


def _admit(source, talker, key="r", stream="s"):
    req = _request()
    req.req_id, req.external_req_id = key, stream
    req.resumable = True
    req.additional_information = {"duplex": {"data_plane": True}}
    source.register_request(req)
    talker.register_receivers([OmniChunkRecvHandle(key, stream)])


def _output_tokens(source, items):
    out = _output(1)
    out.req_ids = list(items)
    out.sampled_token_ids = list(items.values())
    out.inter_stage_outputs = out.pooler_output = None
    source.reserve_output(out)
    return out


@pytest.mark.parametrize("delta,final", [(None, [12]), ([7], [12, 7, 7]), ([8, 9], [12, 7, 8, 9])])
def test_live_eof_empty_or_repeated_or_after_checkpoint(native, delta, final):
    with ExitStack() as stack:
        stages, configs = _deploy("_duplex")
        source, talker, packets = _pair(stages, configs, stack)
        _admit(source, talker)
        if delta is not None:
            _post(source, [7])
            source.reset_request_checkpoint("r", 0)
            _post(source, delta)
        source.request_terminal({"r"})
        source.drain_outputs()
        total = source.coverage()["endpoint"]["sent"]
        assert total == (1 if delta is None else 3)
        _until(lambda: len(packets) == total)
        assert packets[-1] == ("r", final)
        talker.abort_requests({"r"})


def test_live_eof_waits_behind_retryable_publication(native):
    import fcntl
    from pathlib import Path

    stages, configs = _deploy("_duplex")
    opts = configs[0].model_config.stage_connector_config["extra"]
    opts["max_send_retries"] = 4096
    with ExitStack() as stack:
        source, talker, packets = _pair(stages, configs, stack)
        _admit(source, talker)
        shm = native.ShmBackend(opts["wakeup_scope"], 1, False)
        stack.callback(shm.close)
        lock = Path("/dev/shm", f"shm_{shm.name('s_0_0')}_lockfile.lock")
        with lock.open("xb+") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            source.publish_output(_output_tokens(source, {"r": [7, 8, 9]}))
            _until(lambda: source.coverage()["endpoint"]["submitted"] == 1)
            source.request_terminal({"r"})
            assert source.coverage()["endpoint"]["sent"] == 0
        source.drain_outputs()
        _until(lambda: len(packets) == 3)
        assert packets == [("r", [12, 7]), ("r", [12, 7, 8]), ("r", [12, 7, 8, 9])]
        talker.abort_requests({"r"})


def test_terminal_timeout_includes_earlier_reserved_materializer(native):
    import time

    stages, configs = _deploy("_duplex")
    configs[0].model_config.stage_connector_config["extra"]["delivery_timeout_s"] = 0.35
    with ExitStack() as stack:
        source, talker, packets = _pair(stages, configs, stack)
        _admit(source, talker)
        output = _output_tokens(source, {"r": [7, 8, 9]})
        source.request_terminal({"r"})
        time.sleep(0.45)
        source.request_terminal({"r"})
        source.publish_output(output)
        source.drain_outputs()
        assert "r" in source.get_omni_connector_output().permanent_send_failures
        assert source.coverage()["endpoint"]["sent"] == 1
        # A committed publication can precede the receiver callback. Let
        # the test sink consume this frame before abort discards its payload.
        _until(lambda: packets == [("r", [12, 7])])
        talker.abort_requests({"r"})


@pytest.mark.parametrize("action", ["abort", "replace"])
def test_short_terminal_finishes_before_long_drain_and_old_epoch_stops(native, monkeypatch, action):
    import threading

    with ExitStack() as stack:
        stages, configs = _deploy("_duplex")
        opts = configs[0].model_config.stage_connector_config["extra"]
        opts.update(max_send_retries=100000, rust_send_slots=2)
        source, talker, packets = _pair(stages, configs, stack)
        # Completions on different slots need not follow submission order.
        # Hold a3 until b3 is delivered to isolate the race while building a4.
        delay = _gate(native, stack, opts, "long_0_2")
        _admit(source, talker, "a", "long")
        _admit(source, talker, "b", "short")
        source.publish_output(_output_tokens(source, {"a": [7, 8, 9, 10, 11, 12], "b": [3, 4, 5]}))
        source.drain_outputs()
        entered, release = threading.Event(), threading.Event()
        tensor = torch.tensor
        calls = 0

        def hold(*args, **kwargs):
            nonlocal calls
            if threading.current_thread().name == "omni-rust-full-send-0":
                calls += 1
                if calls == 5:  # a4 after a2,a3,b2,b3 in either legal order
                    entered.set()
                    assert release.wait(5)
            return tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", hold)
        source.request_terminal({"a", "b"})
        try:
            _until(lambda: ("b", [12, 3, 4, 5]) in packets)
            _until(lambda: source._endpoint.counters()["submitted"] == 6 and source._endpoint.counters()["sent"] == 5)
            _until(lambda: len(packets) == 5)
            assert not entered.is_set()
            assert [ids for key, ids in packets if key == "a"] == [[12, 7], [12, 7, 8]]
            delay.close()
            assert entered.wait(5)
            _until(lambda: len(packets) == 6)
            assert ("b", [12, 3, 4, 5]) in packets
            # Visibility precedes the producer observing the final ACK.
            assert source.coverage()["endpoint"]["submitted"] == 6
            talker.abort_requests({"a", "b"})
            if action == "abort":
                source.abort_requests({"a"})
            _admit(source, talker, "a", "fresh")
        finally:
            release.set()
        source.publish_output(_output_tokens(source, {"a": [44]}))
        source.drain_outputs()
        _until(lambda: ("a", [12, 44]) in packets)
        assert source.coverage()["endpoint"]["sent"] == 7
        assert not source.get_omni_connector_output().permanent_send_failures
        source.abort_requests({"a"})
        talker.abort_requests({"a"})


def test_eof_accepts_the_already_reserved_final_step_but_no_later_frame(native):
    with ExitStack() as stack:
        stages, configs = _deploy("_duplex")
        source, talker, packets = _pair(stages, configs, stack)
        _admit(source, talker)
        _post(source, [7])
        last = _output_tokens(source, {"r": [8, 9]})
        source.request_terminal({"r"})
        assert source._producer.reserve_outputs(["r"]) == 0
        source.publish_output(last)
        source.drain_outputs()
        _until(lambda: len(packets) == 3)
        assert packets == [("r", [12, 7]), ("r", [12, 7, 8]), ("r", [12, 7, 8, 9])]
        talker.abort_requests({"r"})
    # A direct caller may also supply the last token and finish together.
    req = _streaming_request(1, [], {"duplex": {"data_plane": True}})
    worker = _policy(native, SPEECH, {"native_talker": True})
    snapshot = worker.build(None, req, True, 0, new_token_ids=[9])
    assert snapshot["ids"]["all"] == [12, 9]


def _blocked_cohort(native, stack, slots=2, position=1):
    stages, configs = _deploy("_duplex")
    opts = configs[0].model_config.stage_connector_config["extra"]
    opts.update(max_send_retries=10000, delivery_timeout_s=0.8, rust_send_slots=slots)
    source, talker, packets = _pair(stages, configs, stack)
    _admit(source, talker, "a", "a")
    _admit(source, talker, "b", "b")
    source.publish_output(_output_tokens(source, {"a": [7, 8, 9, 10], "b": [3, 4, 5]}))
    source.drain_outputs()
    _until(lambda: len(packets) == 2)
    return source, talker, packets, _gate(native, stack, opts, f"a_0_{position}")


@pytest.mark.parametrize("position", [1, 2, 3])
@pytest.mark.parametrize("arrival", ["together", "separate", "late", "register", "retire"])
def test_stalled_terminal_one_stream_cannot_expire_a_peer(native, position, arrival):
    with ExitStack() as stack:
        source, talker, packets, _ = _blocked_cohort(native, stack, position=position)
        if arrival == "together":
            source.request_terminal({"a", "b"})
        else:
            source.request_terminal({"a"})
            if arrival != "separate":
                _until(lambda: source._endpoint.counters()["submitted"] == 2 + position)
            if arrival in {"register", "retire"}:
                _admit(source, talker, "c", "c")
                if arrival == "retire":
                    source.abort_requests({"c"})
            source.request_terminal({"b"})
        _until(lambda: ("b", [12, 3, 4, 5]) in packets)
        _until(lambda: source._endpoint.counters()["active"] == (2 if arrival == "register" else 1))
        assert not source._endpoint.counters()["send_errors"]
        source.drain_outputs()
        failures = source.get_omni_connector_output().permanent_send_failures
        assert set(failures) == {"a"} and "expired" in failures["a"][1].lower()
        assert [ids for key, ids in packets if key == "a"] == [[12, 7, 8, 9][: i + 2] for i in range(position)]
        source.abort_requests({"c"})
        talker.abort_requests({"a", "b", "c"})


@pytest.mark.parametrize("unlock", [True, False])
def test_one_slot_never_builds_or_admits_a_blocked_successor(native, unlock):
    with ExitStack() as stack:
        source, talker, packets, held = _blocked_cohort(native, stack, slots=1)
        source.request_terminal({"a", "b"})
        _until(lambda: source._endpoint.counters()["submitted"] == 3)
        if unlock:
            held.close()
        source.drain_outputs()
        failures = source.get_omni_connector_output().permanent_send_failures
        stats = source.coverage()
        assert stats["endpoint"]["active"] == stats["endpoint"]["retiring"] == 0
        if unlock:
            _until(lambda: len(packets) == 7)
            assert not failures
            assert stats["endpoint"]["sent"] == 7
            assert packets[-1] == ("a", [12, 7, 8, 9, 10])
        else:
            assert set(failures) == {"a", "b"}
            assert "admission expired" in failures["b"][1]
            assert stats["endpoint"]["send_errors"] == 1
            assert stats["endpoint"]["submitted"] == stats["producer"]["encoded"] == 3
            assert len(packets) == 2
        talker.abort_requests({"a", "b"})


@pytest.mark.parametrize("fault", ["encode", "memory", "cancel", "replace"])
def test_terminal_fault_with_a_live_peer_settles_every_publication(native, monkeypatch, fault):
    import threading

    with ExitStack() as stack:
        source, talker, packets, held = _blocked_cohort(native, stack)
        entered, resume = threading.Event(), threading.Event()
        tensor = torch.tensor
        calls = 0

        def gate(*args, **kwargs):
            nonlocal calls
            if threading.current_thread().name == "omni-rust-full-send-0":
                calls += 1
                if calls == 2:  # a's accepted op holds its lock. b is still being built.
                    entered.set()
                    assert resume.wait(5)
                    if fault == "memory":
                        raise MemoryError("forced terminal fault")
                    if fault == "encode":
                        return object()
            return tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", gate)
        source.request_terminal({"a", "b"})
        try:
            assert entered.wait(5)
            assert source._endpoint.counters()["submitted"] == 3
            if fault == "memory":
                # A sender ACK does not imply a remote claim. Ensure this
                # claim precedes the endpoint cleanup on a fatal error.
                held.close()
                _until(lambda: len(packets) == 3)
            if fault in {"replace", "cancel"}:
                talker.abort_requests({"a"})
                if fault == "cancel":
                    source.abort_requests({"a"})
                _admit(source, talker, "a", "next")
        finally:
            resume.set()
            held.close()
        if fault == "memory":
            with pytest.raises(RuntimeError, match="forced terminal fault"):
                source.drain_outputs()
            _until(lambda: not source._producer.stats()["running"])
            stats = source._endpoint.counters()
            assert stats["submitted"] == stats["sent"] == 3
            assert stats["quarantined"] and not stats["active"]
            with pytest.raises(RuntimeError, match="forced terminal fault"):
                source.close()
        elif fault == "encode":
            source.drain_outputs()
            _until(lambda: len(packets) == 5)
            assert set(source.get_omni_connector_output().permanent_send_failures) == {"b"}
            assert packets[-1] == ("a", [12, 7, 8, 9, 10])
        else:
            source.publish_output(_output_tokens(source, {"a": [44]}))
            source.drain_outputs()
            _until(lambda: len(packets) == 5)
            assert [ids for key, ids in packets if key == "a"] == [[12, 7], [12, 44]]
            assert not source.get_omni_connector_output().permanent_send_failures
            source.abort_requests({"a"})
        assert not source._endpoint.counters()["retiring"]
        talker.abort_requests({"a", "b"})


@pytest.mark.parametrize("quarantine", [False, True])
def test_terminal_stop_with_one_in_flight_retires_the_owner(native, quarantine):
    with ExitStack() as stack:
        source, talker, packets, _ = _blocked_cohort(native, stack)
        source.request_terminal({"a", "b"})
        _until(lambda: ("b", [12, 3, 4, 5]) in packets)
        _until(lambda: source._endpoint.counters()["active"] == 1)
        if quarantine:
            source._endpoint.quarantine("external failure")
        else:
            source._producer.close()
        _until(lambda: source._endpoint.counters()["active"] == 0)
        with pytest.raises(RuntimeError, match="quarantined|closed"):
            source.close()
        assert not source.pumps_alive()
        stats = source._endpoint.counters()
        assert not stats["retiring"] and stats["closed"]
        assert bool(stats["quarantined"]) is quarantine
        assert stats["submitted"] == 5 and stats["sent"] == 4
        talker.abort_requests({"a", "b"})


def test_only_the_frame_locked_native_timeline_drains_accepted_backlog(native):
    stages, configs = _deploy("_streaming")
    with ExitStack() as stack:
        (src, _, _), _ = _open(stages, configs, stack)
        src.set_omni_connector_output_sink(None)
        request = _request()
        request.additional_information = {"omni_return_stage_payload": True}
        src.register_request(request)
        _post(src, [7])
        assert set(src._producer.drain_stage_payloads()) == {"r"}
        src.request_terminal({"r"})
        src.drain_outputs()
        assert set(src._producer.drain_stage_payloads()) == {"r"}
        assert not src._endpoint.counters()["submitted"]
    stages, configs = _deploy("_duplex")
    with ExitStack() as stack:
        (src, _, _), _ = _open(stages, configs, stack)
        # Test the producer's own guard even when bypassing topology validation.
        cfg, model = configs[0], configs[0].model_config
        model.session_mode, model.supports_resumable_speech = "turn", True
        with pytest.raises(ValueError, match="frame-locked"):
            native.Producer(src._endpoint, cfg, model, model.stage_connector_config["extra"], src._route.processor)


def _gate(native, stack, opts, key):
    import fcntl
    from pathlib import Path

    shm = native.ShmBackend(opts["wakeup_scope"], 1, False)
    stack.callback(shm.close)
    lock = Path("/dev/shm", f"shm_{shm.name(key)}_lockfile.lock")
    held = lock.open("xb+")
    stack.callback(lock.unlink, missing_ok=True)
    stack.callback(held.close)
    fcntl.flock(held, fcntl.LOCK_EX)
    return held


def _blocked_first(native, stack, *, timeout=2.0):
    stages, configs = _deploy("_duplex")
    opts = configs[0].model_config.stage_connector_config["extra"]
    opts.update(max_send_retries=100000, delivery_timeout_s=timeout, rust_send_slots=2)
    source, talker, packets = _pair(stages, configs, stack)
    _admit(source, talker, "a", "a")
    _admit(source, talker, "b", "b")
    held = _gate(native, stack, opts, "a_0_0")
    source.publish_output(_output_tokens(source, {"a": [7], "b": [1]}))
    _until(lambda: packets == [("b", [12, 1])])
    return source, talker, packets, held, opts


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("expire", [True, False])
def test_later_mixed_host_copies_release_by_batch_and_progress_by_stream(native, mixed, expire):
    with ExitStack() as stack:
        tx, rx, packets, held, _ = _blocked_first(native, stack, timeout=0.8)
        if mixed:
            tx.publish_output(_output_tokens(tx, {"a": [8], "b": [2]}))
        else:
            tx.publish_output(_output_tokens(tx, {"a": [8]}))
            tx.publish_output(_output_tokens(tx, {"b": [2]}))
        tx.publish_output(_output_tokens(tx, {"a": [9]}))
        tx.request_terminal({"a"})
        tx.request_terminal({"b"})
        _until(lambda: tx._producer.stats()["active"] == 1)
        _until(lambda: len(packets) == 3)
        # The final frame repeats the cumulative timeline as in the reference.
        assert packets == [("b", [12, 1]), ("b", [12, 1, 2]), ("b", [12, 1, 2])]
        assert tx._producer.stats()["reserved"] == 3
        assert not tx._endpoint.counters()["send_errors"]
        if not expire:
            held.close()
        tx.drain_outputs()
        errors = tx.get_omni_connector_output().permanent_send_failures
        if expire:
            assert set(errors) == {"a"} and "expired" in errors["a"][1].lower()
            assert tx._endpoint.counters()["submitted"] == 4
        else:
            assert not errors
            _until(lambda: len(packets) == 7)
            assert [ids for key, ids in packets if key == "a"] == [
                [12, 7],
                [12, 7, 8],
                [12, 7, 8, 9],
                [12, 7, 8, 9],
            ]
        assert tx.coverage()["quiescent"]
        rx.abort_requests({"a", "b"})


@pytest.mark.parametrize("cancel_copy", [True, False])
def test_materializer_barrier_in_live_window_is_released_by_commit_or_abort(native, cancel_copy):
    with ExitStack() as stack:
        tx, rx, packets, held, opts = _blocked_first(native, stack)
        c = _gate(native, stack, opts, "c_0_0")
        _admit(tx, rx, "c", "c")
        reserved = _output_tokens(tx, {"c": [4]})
        tx.publish_output(_output_tokens(tx, {"b": [2]}))
        _until(lambda: tx._producer.stats()["queued"] == 2)
        assert tx._endpoint.counters()["submitted"] == 2
        if cancel_copy:
            tx.abort_requests({"c"})
            _until(lambda: ("b", [12, 1, 2]) in packets)
            tx.publish_output(reserved)  # late callback cannot revive the aborted grant
        else:
            tx.publish_output(reserved)
            _until(lambda: tx._endpoint.counters()["submitted"] == 3)
            # Both slots are held. b must still be pending behind c.
            assert tx._producer.stats()["reserved"] == 3
            assert packets == [("b", [12, 1])]
            c.close()
            _until(lambda: ("c", [12, 4]) in packets and ("b", [12, 1, 2]) in packets)
        held.close()
        tx.drain_outputs()
        _until(lambda: ("a", [12, 7]) in packets)
        assert tx._endpoint.counters()["submitted"] == (3 if cancel_copy else 4)
        assert tx._producer.stats()["reserved"] == 0
        tx.abort_requests({"a", "b", "c"})
        rx.abort_requests({"a", "b", "c"})


def test_queued_eof_cannot_escape_old_epoch_or_reopen_the_same_stream(native):
    with ExitStack() as stack:
        tx, rx, packets, held, _ = _blocked_first(native, stack)
        tx.publish_output(_output_tokens(tx, {"a": [8], "b": [2]}))
        tx.request_terminal({"a"})
        tx.request_terminal({"b"})
        _until(lambda: tx._producer.stats()["active"] == 1 and len(packets) == 3)
        with pytest.raises(RuntimeError, match="terminal already claimed"):
            _admit(tx, rx, "a", "a")
        rx.abort_requests({"a"})
        _admit(tx, rx, "a", "new")
        tx.publish_output(_output_tokens(tx, {"a": [44]}))
        tx.drain_outputs()
        held.close()
        _until(lambda: len(packets) == 4)
        assert [ids for key, ids in packets if key == "a"] == [[12, 44]]
        assert not tx._endpoint.counters()["retiring"]
        assert not tx._producer.stats()["reserved"]
        assert not tx.get_omni_connector_output().permanent_send_failures
        tx.abort_requests({"a"})
        rx.abort_requests({"a", "b"})


def test_capacity_counts_split_batches_until_the_last_acked_row(native):
    from concurrent.futures import ThreadPoolExecutor

    with ExitStack() as stack:
        tx, rx, packets, held, _ = _blocked_first(native, stack, timeout=4)
        # Default capacity is eight batches, even though only the first
        # a frame owns a publication slot. Later rows are still charged.
        for token in range(8, 15):
            tx.publish_output(_output_tokens(tx, {"a": [token]}))
        _until(lambda: tx._producer.stats()["queued"] == 0)
        assert tx._producer.stats()["reserved"] == 8
        with ThreadPoolExecutor(1) as pool:
            blocked = pool.submit(_output_tokens, tx, {"b": [2]})
            try:
                _until(lambda: tx._producer.stats()["waiters"] == 1)
                assert not blocked.done()
                tx.abort_requests({"a"})
                tx.publish_output(blocked.result(3))
            finally:
                held.close()
        tx.drain_outputs()
        _until(lambda: len(packets) == 2)
        assert packets == [("b", [12, 1]), ("b", [12, 1, 2])]
        assert not tx._producer.stats()["reserved"]
        tx.abort_requests({"b"})
        rx.abort_requests({"a", "b"})


def test_late_terminal_cannot_renew_an_earlier_deadline_or_inherit_its_expiry(native):
    import time

    stages, configs = _deploy("_duplex")
    configs[0].model_config.stage_connector_config["extra"].update(delivery_timeout_s=0.4, rust_send_slots=1)
    with ExitStack() as stack:
        tx, rx, packets = _pair(stages, configs, stack)
        for key in "ab":
            _admit(tx, rx, key, key)
        # b gets the first build permit. a's terminal expires behind a
        # still unresolved copy. Neither command can consume the other's budget.
        output = _output_tokens(tx, {"b": [1, 2], "a": [7, 8]})
        tx.request_terminal({"a"})
        time.sleep(0.5)
        tx.request_terminal({"b"})
        tx.publish_output(output)
        tx.drain_outputs()
        _until(lambda: len(packets) == 3)
        assert set(tx.get_omni_connector_output().permanent_send_failures) == {"a"}
        assert [ids for key, ids in packets if key == "a"] == [[12, 7]]
        assert [ids for key, ids in packets if key == "b"] == [[12, 1], [12, 1, 2]]
        assert tx.coverage()["quiescent"]
        rx.abort_requests({"a", "b"})


def test_shutdown_discards_queued_rows_only_after_pending_owner_settles(native):
    with ExitStack() as stack:
        tx, rx, packets, held, _ = _blocked_first(native, stack)
        tx.publish_output(_output_tokens(tx, {"a": [8], "b": [2]}))
        tx.request_terminal({"a"})
        tx.request_terminal({"b"})
        _until(lambda: tx._producer.stats()["active"] == 1 and len(packets) == 3)
        assert tx._producer.stats()["reserved"] == 2
        tx._producer.close()
        _until(lambda: not tx._producer.stats()["running"])
        _until(lambda: not tx._endpoint.counters()["active"])
        assert tx._producer.stats()["reserved"] == 0
        held.close()
        with pytest.raises(RuntimeError, match="closed"):
            tx.close()
        assert not tx.pumps_alive()
        assert all(key == "b" for key, _ in packets)
        rx.abort_requests({"a", "b"})


def test_held_eof_blocks_a_different_request_on_the_same_external_stream(native):
    with ExitStack() as stack:
        source, talker, packets, held = _blocked_cohort(native, stack)
        source.request_terminal({"a"})
        _until(lambda: source._endpoint.counters()["submitted"] == 3)
        with pytest.raises(RuntimeError, match="wire stream already belongs"):
            _admit(source, talker, "other", "a")
        assert source._producer.reserve_outputs(["other"]) == 0
        held.close()
        source.drain_outputs()
        _until(lambda: ("a", [12, 7, 8, 9, 10]) in packets)
        talker.abort_requests({"a"})
        source._endpoint.release("a")
        # The original claim and sender retirement have both completed.
        # There must be no policy prefix left under the old stream key.
        _admit(source, talker, "other", "a")
        source.publish_output(_output_tokens(source, {"other": [44]}))
        source.drain_outputs()
        _until(lambda: ("other", [12, 44]) in packets)
        assert not source.get_omni_connector_output().permanent_send_failures
        source.abort_requests({"other", "b"})
        talker.abort_requests({"other", "b"})
