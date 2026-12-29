# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GLM speech prefixes and Ming latent patches across both handoff modes."""

import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _configuration, _hook, _manager, _request_info
from tests.worker.test_rust_full import _output, _plane, _until
from tests.worker.test_rust_qwen3_tts import _equal
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import serialize_payload, to_dict
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.outputs.mm_outputs import MultimodalPayload
from vllm_omni.worker.rust_full import verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
GLM = "glm_tts"
MING = "ming_tts"
MOE = "ming_tts_moe"
PROFILES = [GLM, MING, MOE]
PATTERN = {"codec_chunk_frames": [2, 3, 4], "codec_left_context_frames": 0, "crossfade_sec": 0.04}
PATCH = {"latent_chunk_size": 4, "initial_latent_chunk_size": 2, "latent_left_context": 0}


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _request(stream="s", info=None):
    request = _request_info(stream)
    request.additional_information = info
    return request


def _voice(base=4):
    return dict(
        prompt_token=torch.tensor([[base, base + 1]]),
        prompt_feat=torch.arange(8, dtype=torch.bfloat16).reshape(1, 4, 2) + base,
        embedding=torch.full((1, 3), float(base)),
    )


def _frame(key, index):
    if key == GLM:
        return {"speech_tokens": torch.tensor([-1, index])}
    return {
        "ming_latent_patch": torch.full((1, 2, 3), index, dtype=torch.float16),
        "ming_has_patch": torch.tensor([1]),
        "ming_stop_reason": torch.tensor([index % 3]),
    }


def _wire(packet):
    return OmniSerializer.deserialize(OmniSerializer.serialize(packet))


def _step(native, builder, reference, manager, request, row, last):
    stream = request.external_req_id
    index = manager.put_req_chunk[stream]
    expected = reference(manager, row, request, last)
    actual = builder.build(row, request, last, index)
    if expected is None:
        assert actual is None
        return None
    manager.put_req_chunk[stream] += 1
    _equal(actual, to_dict(expected))
    _equal(native.decode_payload(native.encode_payload(actual)), _wire(to_dict(expected)))
    return actual


@pytest.mark.parametrize("key", PROFILES)
@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14])
def test_progressive_windows_and_boundaries(native, key, length):
    settings = PATTERN if key == GLM else PATCH
    builder, reference = _codec(native, key, settings)
    req = _request(info=serialize_payload(_voice()))
    manager = _manager(settings)
    packets: list = []
    for index in range(length):
        item = _step(native, builder, reference, manager, req, _frame(key, index), False)
        if item:
            packets.append(item)
    final = _step(native, builder, reference, manager, req, None, True)
    packets.append(final)
    assert _step(native, builder, reference, manager, req, None, True) is None
    assert all(not p["meta"]["finished"] for p in packets[:-1]) and final["meta"]["finished"]
    if key == GLM:
        assert "embed" in packets[0] and all("embed" not in x for x in packets[1:])
        assert sum(final["kv_metadata"]["glm_tts"]["chunk_sizes_history"]) == length
    else:
        assert sum(p["kv_metadata"]["ming_emit_patch_count"] for p in packets) == length
        assert [p["kv_metadata"]["ming_chunk_id"] for p in packets] == list(range(len(packets)))
    builder.clear("s")
    _step(native, builder, reference, _manager(settings), req, None, True)


@pytest.mark.parametrize("kind", ["request", "serialized", "fallback", "mixed", "empty"])
def test_glm_reference_source_and_alias_priority(native, kind):
    builder, reference = _codec(native, GLM, PATTERN)
    values = _voice()
    info = None
    first = {"speech_tokens": torch.tensor([-1])}
    if kind == "request":
        info = {name: [value] for name, value in values.items()}
    elif kind == "serialized":
        info = serialize_payload(values)
    elif kind == "fallback":
        first.update(values)
    elif kind == "mixed":
        first.update(_voice(99))
        info = {"prompt_speech_token": values["prompt_token"], "prompt_token": torch.tensor([90])}
    req = _request(info=info)
    manager = _manager(PATTERN)
    assert _step(native, builder, reference, manager, req, first, False) is None
    item = _step(native, builder, reference, manager, req, _frame(GLM, 9), True)
    if kind == "empty":
        assert "embed" not in item
    else:
        assert torch.equal(item["embed"]["speech_token"], values["prompt_token"])


def test_private_storage_for_voice_and_patch_views(native):
    for key, cfg in [(GLM, PATTERN), (MING, PATCH)]:
        builder, _ = _codec(native, key, cfg)
        req = _request(info=_voice())
        first = _frame(key, 5)
        if key == MING:
            first["ming_latent_patch"] = first["ming_latent_patch"].float()
        assert builder.build(first, req, False, 0) is None
        for tensor in [*first.values(), *req.additional_information.values()]:
            tensor.zero_()
        item = builder.build(_frame(key, 7), req, False, 0)
        if key == GLM:
            assert item["codes"]["audio"].tolist() == [5, 7]
            assert item["embed"]["speech_token"].tolist() == [[4, 5]]
        else:
            assert item["latent"][:, 0, 0].tolist() == [5.0, 7.0]


@pytest.mark.parametrize("mask", [[0, 0, 0], [0, 1, 0], [1, 0, 1], None])
@pytest.mark.parametrize("reasons", [torch.tensor([0, 1, 2]), [1], ("a", "b", "c"), "done", 9, None])
def test_ming_full_all_active_rows_stream_last_active(native, mask, reasons):
    row = {
        "ming_latent_patch": torch.arange(18, dtype=torch.bfloat16).reshape(3, 2, 3),
        "ming_stop_reason": reasons,
        "ming_has_patch": None if mask is None else torch.tensor(mask),
    }
    builder, reference = _codec(native, MING, PATCH)
    item = _step(native, builder, reference, _manager(PATCH), _request(), row, True)
    config = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(MING), cli_overrides={"async_chunk": False})
    hook = extract_stage_metadata_from_omni_stage_config(config.stage_by_id(1)).custom_process_input_func
    sources = [
        SimpleNamespace(request_id="s", outputs=[SimpleNamespace(multimodal_output=row)]),
        SimpleNamespace(finished=False),
    ]
    result = hook(sources)
    expected = _hook(hook.path)(sources)
    assert len(result) == len(expected) == 1
    _equal(result[0], expected[0])
    info = result[0]["additional_information"]
    if mask is not None and not any(mask):
        assert "ming_latent_patches" not in info and "latent" not in item
    else:
        assert torch.equal(item["latent"][0], info["ming_latent_patches"][-1])


@pytest.mark.parametrize(
    "key,settings",
    [
        (GLM, {"codec_chunk_frames": []}),
        (GLM, {"codec_chunk_frames": [1, 0]}),
        (GLM, {"codec_left_context_frames": -1}),
        (MING, {"latent_chunk_size": 0}),
        (MING, {"initial_latent_chunk_size": -1}),
        (MING, {"latent_left_context": 1}),
    ],
)
def test_invalid_schedule_rejected(native, key, settings):
    with pytest.raises((ValueError, OverflowError)):
        _codec(native, key, settings)


@pytest.mark.parametrize("key", PROFILES)
def test_invalid_input_isolated_from_sibling(native, key):
    cfg = PATTERN if key == GLM else PATCH
    req = _request()
    builder, ref = _codec(native, key, cfg)
    if key == GLM:
        req.external_req_id = None
        reason = "missing request id"
    else:
        reason = "Invalid Ming"
    with pytest.raises(ValueError, match=reason):
        builder.build({"ming_latent_patch": torch.ones((4,))}, req, False, 0)
    _step(native, builder, ref, _manager(cfg), _request("other"), _frame(key, 6), True)


async def _stages(key, streaming, atomic, stack):
    settings = PATTERN if key == GLM else PATCH
    stages = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(key), cli_overrides={"async_chunk": streaming})
    scope = uuid.uuid4().hex
    pools = []
    for index in (0, 1):
        cfg = _configuration(key, index, streaming, settings, scope=scope, atomic=atomic)
        declared = stages.stage_by_id(index)
        cfg.model_config.has_downstream_stages = declared.model_config.has_downstream_stages
        cfg.model_config.requires_full_payload_input = declared.model_config.requires_full_payload_input
        if not streaming:
            del cfg.model_config.stage_connector_config
        plane = _plane(cfg, stack)
        signals: list = []
        plane.set_omni_connector_output_sink(signals.append)
        pools.append(
            SimpleNamespace(
                stage_type="llm",
                stage_client=extract_stage_metadata_from_omni_stage_config(declared),
                stage_vllm_config=cfg,
                live_replica_ids=lambda: [0],
                collective_rpc=AsyncMock(return_value=[plane.coverage()]),
                plane=plane,
                signals=signals,
            )
        )
    await verify_rust_full_stages(pools)
    return pools


def _source(mm, finished=True):
    return SimpleNamespace(request_id="r", finished=finished, outputs=[SimpleNamespace(multimodal_output=mm)])


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
@pytest.mark.parametrize("structured", [True, False])
async def test_native_engine_input_and_no_transport(native, key, structured, monkeypatch):
    with ExitStack() as stack:
        sender, receiver = await _stages(key, False, False, stack)
        for pool in (sender, receiver):
            assert pool.plane.coverage()["endpoint"] is None
            assert not pool.plane.pumps_alive()
        hook = receiver.stage_client.custom_process_input_func
        assert hook.engine_only
        if key == GLM:
            values = [
                {"speech_tokens": torch.tensor([[-1, 3, -2, 7]]), **_voice()},
                {"speech_tokens": torch.empty(0), "prompt_speech_token": torch.tensor([[99]])},
                {"speech_tokens": [-1, 3, 7]},
                {},
            ]
        else:
            values = [_frame(MING, 2), {"ming_latent_patch": torch.ones(4, 6)}, {"ming_has_patch": torch.tensor([0])}]
        sources = [
            _source((MultimodalPayload.from_dict(data) or MultimodalPayload()) if structured else data)
            for data in values
        ]
        sources.append(_source(_frame(key, 1), False))
        expected = _hook(hook.path)(sources)
        monkeypatch.setattr(hook.path, lambda *args: pytest.fail("Python input hook reached"))
        before = native.engine_edge_counts()[hook.path]
        actual = StageEngineCoreClientBase.process_engine_inputs(
            receiver.stage_client, receiver.stage_vllm_config, sources
        )
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            _equal(a, b)
        if key == GLM:
            assert actual[0]["prompt_token_ids"] == [3, 7]
            assert actual[1]["prompt_token_ids"] == [0] and actual[1]["additional_information"]["speech_tokens"] == []
        after = native.engine_edge_counts()[hook.path]
        assert after["attempts"] == before["attempts"] + 1 and after["succeeded"] == before["succeeded"] + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("count", [0, 2, 7])
async def test_live_stream_marker_and_tail(native, key, atomic, count, monkeypatch):
    config = PATTERN if key == GLM else PATCH
    _, reference = _codec(native, key, config)
    manager = _manager(config)
    req = _request(info=serialize_payload(_voice()))
    expected: list = []
    for i in range(count + 1):
        row = None if i == count else _frame(key, i)
        packet = reference(manager, row, req, i == count)
        if packet:
            expected.append(_wire(to_dict(packet)))
            manager.put_req_chunk["s"] += 1
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        sender, receiver = await _stages(key, True, atomic, stack)
        tx, rx = sender.plane, receiver.plane
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request(info=serialize_payload(_voice())))
        for index in range(count):
            output = _output(index)
            output.inter_stage_outputs = output.pooler_output = [_frame(key, index)]
            tx.reserve_output(output)
            tx.publish_output(output)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not sender.signals
        assert tx.coverage()["execution"]["outbound"]["sent"] == len(expected)
        for index, packet in enumerate(expected):
            _until(lambda: len(receiver.signals) > index)
            signals = receiver.signals[index]
            assert not signals.permanent_recv_failures
            assert bool(signals.chunk_finished_req_ids) == (index == len(expected) - 1)
            assert signals.request_metadata["r"].prompt_token_ids == tuple(packet["codes"]["audio"].tolist())
            _equal(rx.pop_local_stage_payload("r"), packet)
        assert rx.coverage()["execution"]["inbound"]["received"] == len(expected)
        for plane in tx, rx:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("key", [GLM, MING])
@pytest.mark.parametrize("deployed", [False, True])
def test_default_and_deployed_interleaved_schedules(native, key, deployed):
    import yaml

    from tests.helpers.stage_config import get_deploy_config_path

    settings = {}
    if deployed:
        config = yaml.safe_load(Path(get_deploy_config_path(f"{key}.yaml")).read_text(encoding="utf-8"))
        settings = next(iter(config["connectors"].values()))["extra"]
    builder, reference = _codec(native, key, settings)
    manager = _manager(settings)
    active = [_request(f"voice-{index}", _voice(index + 1)) for index in (1, 2)]
    for index in range(303 if key == GLM else 63):
        for i, req in enumerate(active):
            if i == 0 and index % 3 == 0:
                continue
            _step(native, builder, reference, manager, req, _frame(key, index + i), False)
    for req in reversed(active):
        _step(native, builder, reference, manager, req, None, True)


def test_ming_shape_failure_does_not_advance_the_window(native):
    builder, _ = _codec(native, MING, PATCH)
    req = _request()
    assert builder.build(_frame(MING, 1), req, False, 0) is None
    with pytest.raises(RuntimeError, match="stack"):
        builder.build({"ming_latent_patch": torch.ones(4, 3)}, req, False, 0)
    # Only a replay can retry the same stream. Production retires the failed
    # epoch. The pending state must still describe the original first patch.
    item = builder.build(_frame(MING, 2), req, False, 0)
    assert item["latent"][:, 0, 0].tolist() == [1, 2]
