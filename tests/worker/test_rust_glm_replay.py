# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""GLM source normalization, in-flight ownership and public handoff replay."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from PIL import Image
from transformers.models.glm_image.image_processing_glm_image import GlmImageImageProcessor

from tests.worker import test_rust_request_handoff as bridge
from vllm_omni.diffusion.models.glm_image.pipeline_glm_image import get_glm_image_pre_process_func
from vllm_omni.model_executor.models.glm_image.glm_image_ar import GlmImageDataParser
from vllm_omni.worker.rust_full import verify_rust_full_stages

native = bridge.native
pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


def _ar_pixels(source):
    items = GlmImageDataParser().parse_mm_data({"image": source})["image"]
    (item,) = items.get_processor_data()["images"]
    return GlmImageImageProcessor().process_image(item, do_convert_rgb=True)


def _vae(request, tmp_path):
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae/config.json").write_text("{}")
    cfg = SimpleNamespace(
        model=str(tmp_path), _native_request_graph=bridge._resolved("glm_image")[1][1][bridge.TOPOLOGY]
    )
    prepared = get_glm_image_pre_process_func(cfg)(request)
    (row,) = prepared.prompt["additional_information"]["preprocessed_image"]
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("alpha", [False, True])
async def test_non_square_exif_matches_ar_parser_without_a_second_rotation(
    native, monkeypatch, tmp_path, orientation, alpha
):
    source = Image.new("RGBA", (96, 64), (255, 0, 0, 127 if alpha else 255))
    source.paste((0, 0, 255, 255), (48, 0, 96, 64))
    if not alpha:
        source = source.convert("RGB")
    source.getexif()[274] = orientation
    pixels = _ar_pixels(source)
    h, w = (96, 64) if orientation >= 5 else (64, 96)
    assert pixels.shape == (3, h, w)
    request = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": source},
        producer=partial(bridge._produce, grids=(("a", h // 32, w // 32, 0),)),
        yielded=True,
    )
    row = _vae(request, tmp_path)
    assert row.shape == (1, 3, h, w)
    torch.testing.assert_close(row[0], pixels.float() / 127.5 - 1)
    assert source.getexif()[274] == orientation


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["hwc", "chw", "tensor"])
@pytest.mark.parametrize("channels", [1, 3, 4])
async def test_array_pixels_reach_vae_with_same_rgb_scale_as_ar(native, monkeypatch, tmp_path, layout, channels):
    red = np.zeros((128, 128, channels), dtype=np.uint8)
    red[..., 0] = 255
    if channels == 4:
        red[..., 3] = 127
    source = red if layout == "hwc" else red.transpose(2, 0, 1)
    if layout == "tensor":
        # A standalone CHW tensor is routed as embeddings by vLLM.
        source = [torch.from_numpy(source)]
    pixels = _ar_pixels(source)
    request = await bridge._submit_media(native, "glm_image", monkeypatch, {"image": source}, yielded=True)
    row = _vae(request, tmp_path)
    assert row.shape == (1, 3, 128, 128)
    torch.testing.assert_close(row[0], pixels.float() / 127.5 - 1)


@pytest.mark.parametrize("problem", ["floats", "over", "embedding", "embedding_list", "La", "alias"])
def test_invalid_image_shapes_and_types_fail_before_dispatch(native, monkeypatch, problem):
    source = {
        "floats": np.zeros((128, 128, 3), dtype=np.float32),
        "over": np.full((128, 128, 4), 256, dtype=np.int64),
        "embedding": torch.zeros((3, 128, 128), dtype=torch.uint8),
        "embedding_list": [torch.zeros((128, 128))],
        "La": Image.new("La", (128, 128)),
        "alias": np.zeros((128, 128, 3), dtype=np.float32),
    }[problem]
    edge = native.RequestEdge.resolve(bridge._resolved("glm_image")[1][0][bridge.TOPOLOGY])
    with pytest.raises(ValueError, match="uint8|embedding|conversion"):
        edge.snapshot_prompt({"multi_modal_data": {"images" if problem == "alias" else "image": source}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem", ["pair", "all", "missing", "short", "oversized", "version", "admission", "prior", "route"]
)
async def test_independent_record_fences_the_entire_conditioning_set(native, monkeypatch, problem):
    def corrupt(msg):
        row = msg.requests[0]["extra"]
        record = msg.native_source_record
        assert type(record) is bytes and len(record) == 65
        if problem == "pair":
            row["prior_token_image_ids"].reverse()
            row["prior_image_fingerprints"].reverse()
        elif problem == "all":
            for key in ("prior_token_image_ids", "prior_image_fingerprints", "source_image_fingerprints"):
                row[key].reverse()
        elif problem == "missing":
            msg.native_source_record = None
        elif problem == "short":
            msg.native_source_record = record[:-1]
        elif problem == "oversized":
            msg.native_source_record = record + b"x"
        elif problem == "version":
            msg.native_source_record = b"\xff" + record[1:]
        elif problem == "admission":
            row["_glm_source"] = b"x" * 32
        elif problem == "prior":
            row["prior_token_ids"][0] += 1
        else:
            msg.source_stage_id = 1

    failure = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": [Image.new("RGB", (64, 64), key) for key in ("red", "blue")]},
        producer=partial(bridge._produce, grids=(("a", 2, 2, 0), ("b", 2, 2, 100))),
        yielded=True,
        edit=corrupt,
    )
    assert failure.request_id == "resumed" and not failure.fatal and failure.status_code == 400


@pytest.mark.asyncio
async def test_snapshot_precedes_ar_ownership_and_caller_edits(native, monkeypatch):
    from tests.engine import test_async_omni_engine_input as frontend

    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        engine = object.__new__(frontend.AsyncOmniEngine)
        engine.stage_pools = d.orch.stage_pools
        engine.stage_metadata = [
            frontend.StageRuntimeInfo(final_output=False, final_output_type=None, stage_type="llm")
        ]
        engine.default_sampling_params_list = [
            frontend.SamplingParams(max_tokens=8),
            frontend.OmniDiffusionSamplingParams(),
        ]
        engine.supported_tasks = ("generate",)
        engine.input_processor = MagicMock()
        engine.input_processor.process_inputs.return_value = frontend._make_engine_core_request()
        source = Image.new("RGB", (64, 64), "red")
        raw: dict[str, Any] = {
            "prompt": "first",
            "modalities": ["img2img"],
            "multi_modal_data": {"image": source},
            "mm_processor_kwargs": {"target_h": 128},
        }
        message = engine._build_add_request_message(request_id="req-1", prompt=raw, final_stage_id=1)
        source.paste("blue", (0, 0, 64, 64))
        raw["modalities"].clear()
        raw["mm_processor_kwargs"]["target_h"] = 512
        for snapshot in [engine.input_processor.process_inputs.call_args.kwargs["prompt"], message.original_prompt]:
            assert snapshot["multi_modal_data"]["image"].getpixel((0, 0)) == (255, 0, 0)
            assert snapshot["modalities"] == ["img2img"]
            assert snapshot["mm_processor_kwargs"]["target_h"] == 128
        with pytest.raises(ValueError, match="uint8"):
            engine._build_add_request_message(
                request_id="bad",
                prompt={"multi_modal_data": {"image": np.zeros((64, 64, 3), dtype=np.float32)}},
                final_stage_id=1,
            )
        engine.input_processor.process_inputs.assert_called_once()


SETTINGS = {"seed": 61, "num_inference_steps": 31, "guidance_scale": 2.5, "negative_prompt": "dark"}
EDITS = {"seed": 0, "num_inference_steps": 4, "guidance_scale": 0.0, "negative_prompt": ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("yielded", [False, True])
async def test_prompt_forwards_generation_settings_and_preserves_cfg(native, monkeypatch, yielded):
    req = await bridge._submit_media(
        native, "glm_image", monkeypatch, {"image": Image.new("RGB", (128, 128))}, options=SETTINGS, yielded=yielded
    )
    assert {key: req.prompt[key] for key in SETTINGS} == SETTINGS
    assert req.sampling_params.do_classifier_free_guidance is True


@pytest.mark.asyncio
@pytest.mark.parametrize("editing", [True, False])
async def test_public_run_replay_rebuilds_in_new_engine_with_explicit_intent(native, monkeypatch, editing):
    import vllm_omni.model_executor.stage_input_processors.glm_image as baseline
    from vllm_omni.entrypoints.openai.serving_run import decode_stage_input, encode_payload

    monkeypatch.setattr(baseline, "ar2diffusion", bridge.mixed.stages._blocked)
    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        state = bridge.mixed._state(d, yielded=True)
        state.prompt.update(SETTINGS)
        output = bridge._output("glm_image")
        if editing:
            state.prompt["multi_modal_data"] = {"image": Image.new("RGB", (128, 128), "red")}
            output.multimodal_output = bridge._produce(native, d.source[0].model_runner, state.shm_stream_ids[0].wire)
        await d.orch._forward_to_next_stage_unguarded("r", 0, output, state, src_replica_id=0)
        msg = d.orch.output_async_queue.get_nowait()
        assert len(msg.native_source_record) == 65
        data = encode_payload(msg)
    for index in range(2):
        with ExitStack() as stack:
            d = bridge._deploy("glm_image", monkeypatch, stack)
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
            captured = bridge.mixed._capture(d.clients[1])
            rebuilt = decode_stage_input(data, ["llm", "diffusion"])
            expected = SETTINGS if index == 0 else EDITS
            if index:
                rebuilt.requests[0].update(EDITS)
            rebuilt.request_id = f"new-{index}"
            await d.orch._handle_next_stage_input(rebuilt)
            captured.assert_awaited_once()
            value = captured.call_args.args[1]
            assert ("multi_modal_data" in value) == editing
            assert "_glm_source" not in value["extra"]
            assert value is not rebuilt.requests[0]
            assert {key: value[key] for key in SETTINGS} == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["source", "request", "sampling", "in_place"])
async def test_inflight_resume_uses_only_its_verified_snapshot(native, monkeypatch, change):
    from vllm_omni.worker import rust_diffusion

    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        source = bridge.mixed._state(d, yielded=True)
        original = Image.new("RGB", (128, 128), "red")
        source.prompt["multi_modal_data"] = {"image": original}
        output = bridge._output("glm_image")
        output.multimodal_output = bridge._produce(native, d.source[0].model_runner, source.shm_stream_ids[0].wire)
        await d.orch._forward_to_next_stage_unguarded("r", 0, output, source, src_replica_id=0)
        msg = d.orch.output_async_queue.get_nowait()
        msg.request_id = "resumed"
        captured = bridge.mixed._capture(d.clients[1])
        run = rust_diffusion._prepare_offloop

        async def mutate(*args):
            result = await run(*args)
            if change == "source":
                msg.prompt = dict(msg.prompt)
            elif change == "request":
                msg.requests[0] = dict(msg.requests[0])
            elif change == "sampling":
                msg.sampling_params_list[1] = bridge.mixed._state(d).sampling_params_list[1]
            else:
                msg.requests[0]["multi_modal_data"]["image"].paste("blue", (0, 0, 128, 128))
                msg.requests[0]["extra"]["prior_token_image_ids"][0].fill_(42)
            return result

        monkeypatch.setattr(rust_diffusion, "_prepare_offloop", mutate)
        await d.orch._handle_next_stage_input(msg)
        assert not d.orch._preparing_worker_frames
        if change == "in_place":
            captured.assert_awaited_once()
            staged = captured.call_args.args[1]
            assert staged["multi_modal_data"]["image"].getpixel((0, 0)) == (255, 0, 0)
            assert staged["extra"]["prior_token_image_ids"][0][0] == 0
        else:
            captured.assert_not_awaited()
            assert "resumed" not in d.orch.request_states
            assert d.orch.output_async_queue.get_nowait().status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["truncated", "corrupt", "unknown", "extra"])
async def test_invalid_replay_fails_before_dispatch_and_releases_admission(native, monkeypatch, problem, tmp_path):
    import asyncio
    from copy import copy
    from io import BytesIO

    from PIL import ImageFile

    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)
        source = bridge.mixed._state(d, yielded=True)
        source.prompt["multi_modal_data"] = {"image": Image.new("RGB", (128, 128), "red")}
        output = bridge._output("glm_image")
        output.multimodal_output = bridge._produce(native, d.source[0].model_runner, source.shm_stream_ids[0].wire)
        await d.orch._forward_to_next_stage_unguarded("r", 0, output, source, src_replica_id=0)
        msg = d.orch.output_async_queue.get_nowait()
        msg.request_id = "resumed"
        captured = bridge.mixed._capture(d.clients[1])
        valid = msg.requests[0]
        path = tmp_path / "valid.png"
        with monkeypatch.context() as patch:
            # Force several IDAT chunks even for a small image.
            patch.setattr(ImageFile, "MAXBLOCK", 4096)
            valid["multi_modal_data"]["image"].save(path, compress_level=0)
        good = copy(msg)
        good.request_id = "valid"
        good.requests = [{**valid, "multi_modal_data": {"image": stack.enter_context(Image.open(path))}}]
        if problem in ("truncated", "corrupt"):
            body = bytearray(path.read_bytes())
            if problem == "corrupt":
                index = body.index(b"IDAT", body.index(b"IDAT") + 4)
                body[index : index + 4] = bytes(4)
            else:
                del body[len(body) // 2 :]
            with Image.open(BytesIO(body)) as probe, pytest.raises(SyntaxError if problem == "corrupt" else OSError):
                probe.load()
            lazy = stack.enter_context(Image.open(BytesIO(body)))
            msg.requests[0] = {**valid, "multi_modal_data": {"image": lazy}}
        elif problem == "unknown":
            msg.requests[0] = {**valid, "unknown_option": 42}
        else:
            msg.requests[0] = {**valid, "extra": {**valid["extra"], "unknown_option": 42}}
        submitted = asyncio.Event()
        captured.side_effect = lambda *_args, **_kwargs: submitted.set()
        handler = asyncio.create_task(d.orch._request_handler())
        try:
            await d.orch.request_async_queue.put(msg)
            await d.orch.request_async_queue.put(good)
            await asyncio.wait_for(submitted.wait(), 5)
            failure = d.orch.output_async_queue.get_nowait()
            assert failure.request_id == "resumed" and failure.status_code == 400 and not failure.fatal
            assert not d.orch._preparing_worker_frames and "resumed" not in d.orch.request_states
            captured.assert_awaited_once()
            assert captured.await_args.args[0] == "valid"
            assert captured.await_args.args[1]["multi_modal_data"]["image"].getpixel((0, 0)) == (255, 0, 0)
            assert not handler.done() and d.orch.output_async_queue.empty()
        finally:
            handler.cancel()
            await asyncio.gather(handler, return_exceptions=True)
