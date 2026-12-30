# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""GLM image editing, from real V2 encoder grouping to the diffusion VAE."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import torch
from PIL import Image
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from tests.worker import test_rust_request_handoff as bridge
from vllm_omni.diffusion.models.glm_image.pipeline_glm_image import GlmImagePipeline, get_glm_image_pre_process_func
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.engine.errors import NativeKVHandoffError
from vllm_omni.worker.rust_full import verify_rust_full_stages

native = bridge.native
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _PreparedError(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("yielded", [False, True])
async def test_image_order_to_the_real_vae(native, monkeypatch, tmp_path, reverse, yielded):
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL

    rows = [("red", 2, 3, 0), ("blue", 3, 2, 100)]
    if reverse:
        rows.reverse()
    images = [Image.new("RGB", (w * 50, h * 50), key) for key, h, w, _ in rows]
    request = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": images},
        producer=partial(bridge._produce, grids=rows),
        yielded=yielded,
    )
    config = SimpleNamespace(
        model=str(tmp_path), _native_request_graph=bridge._resolved("glm_image")[1][1][bridge.TOPOLOGY]
    )
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae/config.json").write_text("{}")
    pre = get_glm_image_pre_process_func(config)
    req = pre(request)
    model = object.__new__(GlmImagePipeline)
    torch.nn.Module.__init__(model)
    model.od_config = config
    model.vae_scale_factor, model._patch_size = 8, 2
    model.device = torch.device("cpu")
    model.transformer = MagicMock(dtype=torch.float32)
    model.encode_prompt = MagicMock(return_value=(torch.ones(1, 2, 3), None))
    model.prepare_latents = MagicMock(side_effect=_PreparedError)
    model.vae = AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(8, 8, 8, 8),
        norm_num_groups=4,
        latent_channels=4,
        mid_block_add_attention=False,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    )
    condition_inputs = []
    real = model.vae.encode

    def encode(value):
        condition_inputs.append(value)
        return real(value)

    monkeypatch.setattr(model.vae, "encode", encode)
    with pytest.raises(_PreparedError):
        model.forward(DiffusionRequestBatch([req]))
    assert len(condition_inputs) == len(model.transformer.call_args_list) == 2
    for (key, h, w, base), image, call in zip(rows, condition_inputs, model.transformer.call_args_list, strict=True):
        assert image.shape == (1, 3, h * 32, w * 32)
        color = [1.0, -1.0, -1.0] if key == "red" else [-1.0, -1.0, 1.0]
        assert image[0, :, 0, 0].tolist() == color
        latent = call.kwargs["hidden_states"]
        assert latent.shape == (1, 4, h * 4, w * 4)
        expected = (torch.arange(h * w) + base).reshape(h, w).repeat_interleave(2, 0).repeat_interleave(2, 1)
        torch.testing.assert_close(call.kwargs["prior_token_id"], expected.reshape(1, -1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "extra",
        "bad_size",
        "override",
        "malformed",
        "replaced",
        "pixels",
        "reshape",
        "remove_all",
        "original",
    ],
)
async def test_yield_must_keep_both_halves_of_every_pair(monkeypatch, native, problem):
    def corrupt(msg):
        prompt = msg.requests[0]
        if problem == "missing":
            del prompt["multi_modal_data"]
        elif problem == "extra":
            prompt["extra"]["prior_token_image_ids"] *= 2
        elif problem == "bad_size":
            prompt["extra"]["prior_token_image_ids"][0] = torch.zeros(1)
        elif problem == "malformed":
            prompt["extra"]["prior_token_image_ids"][0] = 1
        elif problem == "replaced":
            prompt["extra"]["prior_token_image_ids"][0] += 1
        elif problem == "pixels":
            prompt["multi_modal_data"]["image"] = Image.new("RGB", (128, 128), "blue")
        elif problem == "reshape":
            prompt["extra"]["prior_image_grids"] = [[2, 8]]
        elif problem == "remove_all":
            del prompt["multi_modal_data"]
            for name in (
                "prior_token_image_ids",
                "prior_image_grids",
                "prior_image_fingerprints",
                "source_image_fingerprints",
            ):
                del prompt["extra"][name]
        elif problem == "original":
            msg.prompt["multi_modal_data"] = {"image": Image.new("RGB", (128, 128), "red")}
        else:
            msg.sampling_params_list[1].extra_args["prior_token_ids"] = torch.ones(1)

    failure = await bridge._submit_media(
        native, "glm_image", monkeypatch, {"image": Image.new("RGB", (128, 128))}, yielded=True, edit=corrupt
    )
    assert failure.request_id == "resumed" and failure.status_code == 400 and not failure.fatal


def test_cached_features_keep_exact_ownership_across_aborts(native, monkeypatch):
    stages, specs = bridge._resolved("glm_image")
    _, workers, _ = bridge._source(stages[0], specs[0], monkeypatch)
    ar = workers[0].model_runner
    cache = EncoderCache()
    first = bridge._produce(native, ar, uuid4().hex, cache=cache)
    cached = cache.encoder_outputs["a"]
    step = ar._native_glm_images
    step.step(SimpleNamespace(scheduled_new_reqs=[], finished_req_ids={"r"}, discarded_req_ids={"r"}))
    cache.remove_request("r")
    wire = uuid4().hex
    second = bridge._produce(native, ar, wire, cache=cache)
    assert cache.encoder_outputs["a"] is cached
    assert not torch.equal(first["ids"]["prior_frames"], second["ids"]["prior_frames"])
    torch.testing.assert_close(first["ids"]["prior_image"], second["ids"]["prior_image"])
    batch = SimpleNamespace(req_ids=["r"], num_scheduled_tokens=[1], num_computed_tokens_np=[30])
    assert step.collect(cache, batch, {}) is None
    # An untracked conversion must never borrow a different step's tag.
    cache.encoder_outputs["a"] = cached.to(torch.float64)
    batch.num_computed_tokens_np = [1]
    bad = step.collect(cache, batch, {})
    assert "prior_image" not in bad["ids"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["old_epoch", "swapped", "truncated", "unknown"])
async def test_unverified_encoder_rows_cannot_hide_as_text(native, monkeypatch, fault):
    def corrupt(native, ar, wire):
        row = bridge._produce(
            native, ar, uuid4().hex if fault == "old_epoch" else wire, grids=(("a", 2, 3, 0), ("b", 3, 2, 100))
        )
        tokens = row["ids"]["prior_image"]
        if fault == "swapped":
            row["ids"]["prior_image"] = tokens.roll(24)
        elif fault == "truncated":
            row["ids"]["prior_image"] = tokens[:-1]
        elif fault == "unknown":
            del row["ids"]["prior_frames"]
        return row

    with pytest.raises(NativeKVHandoffError):
        await bridge._submit_media(
            native,
            "glm_image",
            monkeypatch,
            {"image": [Image.new("RGB", (64, 96)), Image.new("RGB", (96, 64))]},
            producer=corrupt,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [0, 1])
async def test_multi_request_overrides_fail_at_startup(native, monkeypatch, stage):
    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        d.stages[stage].scheduler_config.max_num_seqs = 2
        with pytest.raises(ValueError, match="max_num_seqs|request edge"):
            await verify_rust_full_stages(d.orch.stage_pools, local_stages=d.stages)


def test_image_cache_preserves_repeated_reference_and_decoding_neighbour(native, monkeypatch):
    stages, specs = bridge._resolved("glm_image")
    _, workers, _ = bridge._source(stages[0], specs[0], monkeypatch)
    ar = workers[0].model_runner
    cache = EncoderCache()
    wire = uuid4().hex
    batch = SimpleNamespace(req_ids=["r"], num_computed_tokens_np=[0], num_scheduled_tokens=[50])
    rows = ar._native_glm_images
    cache.add_request("r", [])
    rows.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=wire)]))
    assert rows.collect(cache, batch, {}) is None
    slots = (("a", 2, 2, 5), ("a", 2, 2, 5))
    item = bridge._produce(native, ar, uuid4().hex, cache=cache, grids=slots)
    assert item["ids"]["prior_frames"][:, 0].tolist() == [0, 1]
    assert item["ids"]["prior_image"].numel() == 32
    rows.step(SimpleNamespace(finished_req_ids={"r"}, scheduled_new_reqs=[]))
    cache.remove_request("r")
    cache.add_request("text", [])
    batch.req_ids = ["text"]
    rows.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="text", external_req_id=uuid4().hex)]))
    assert rows.collect(cache, batch, {}) is None


@pytest.mark.asyncio
async def test_ambiguous_source_fails_locally_and_next_text_request_succeeds(native, monkeypatch):
    with ExitStack() as stack:
        d = bridge._deploy("glm_image", monkeypatch, stack)
        orch = d.orch
        await verify_rust_full_stages(orch.stage_pools, local_stages=d.stages)
        capture = bridge.mixed._capture(d.clients[1])
        state = bridge.mixed._state(d)
        state.prompt["multi_modal_data"] = {"image": Image.new("RGB", (128, 128))}
        output = bridge._output("glm_image")
        await orch._forward_to_next_stage("r", 0, output, state, src_replica_id=0)
        failure = orch.output_async_queue.get_nowait()
        assert failure.request_id == "r" and not failure.fatal and failure.error_type == "NativeKVHandoffError"
        assert "r" not in orch.request_states
        capture.assert_not_awaited()
        next_state = bridge.mixed._state(d)
        await orch._forward_to_next_stage("r", 0, bridge._output("glm_image"), next_state, src_replica_id=0)
        capture.assert_awaited_once()
        assert "multi_modal_data" not in capture.call_args.args[1]


@pytest.mark.asyncio
async def test_yield_rejects_exchanged_pixels_even_for_identical_grids(monkeypatch, native):
    def swap(msg):
        msg.requests[0]["multi_modal_data"]["image"].reverse()

    rows = [("red", 2, 2, 0), ("blue", 2, 2, 100)]
    failure = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": [Image.new("RGB", (64, 64), key) for key, *_ in rows]},
        producer=partial(bridge._produce, grids=rows),
        yielded=True,
        edit=swap,
    )
    assert failure.request_id == "resumed" and failure.status_code == 400 and not failure.fatal


@pytest.mark.asyncio
async def test_source_rejects_conflicting_aliases(monkeypatch, native):
    with pytest.raises(NativeKVHandoffError):
        await bridge._submit_media(
            native,
            "glm_image",
            monkeypatch,
            {"image": Image.new("RGB", (128, 128), "blue"), "images": [Image.new("RGB", (128, 128), "red")]},
        )


def _check_device_prior(native, device):
    stage, specs = bridge._resolved("glm_image")
    edge = native.RequestEdge.resolve(specs[0][bridge.TOPOLOGY])
    images = edge.new_image_priors()
    wire = uuid4().hex
    images.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=wire)]))
    source = torch.zeros((6, 2), device=device)
    tokens = torch.arange(24, device=device)
    (stored,) = images.attach([source], [tokens], torch.tensor([[1, 2, 3]], device=device))
    assert stored.device == source.device and not hasattr(source, "_omni_glm_prior")
    if tokens.is_cuda:
        tokens.fill_(-1)
    cache = EncoderCache()
    cache.add_request(
        "r",
        [SimpleNamespace(identifier="a", modality="image", mm_position=SimpleNamespace(offset=0, length=6), data=None)],
    )
    cache.encoder_outputs["a"] = stored
    batch = SimpleNamespace(req_ids=["r"], num_scheduled_tokens=[6], num_computed_tokens_np=[0])
    output = images.collect(cache, batch, {})["ids"]
    assert output["prior_frames"][0, 3:19].tolist() == list(bytes.fromhex(wire))
    torch.testing.assert_close(output["prior_image"], torch.arange(24))


def test_glm_device_prior_cpu(native):
    _check_device_prior(native, "cpu")


@pytest.mark.parametrize("fault", ["missing", "changed", "wrong_grid"])
def test_recomputed_image_conflict_fails_locally(native, monkeypatch, fault):
    stages, specs = bridge._resolved("glm_image")
    _, workers, _ = bridge._source(stages[0], specs[0], monkeypatch)
    ar = workers[0].model_runner
    cache = EncoderCache()
    wire = uuid4().hex
    bridge._produce(native, ar, wire, cache=cache)
    images = ar._native_glm_images
    images.step(SimpleNamespace(scheduled_new_reqs=[], preempted_req_ids={"r"}))
    if fault == "missing":
        cache.encoder_outputs.clear()
    else:
        rows = (("a", 2, 8, 0),) if fault == "wrong_grid" else (("a", 4, 4, 42),)
        cache, _ = bridge._encode(ar, rows, None)
    images.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=wire)]))
    batch = SimpleNamespace(req_ids=["r"], num_scheduled_tokens=[17], num_computed_tokens_np=[0])
    assert "prior_image" not in images.collect(cache, batch, {})["ids"]


@pytest.mark.parametrize("discard_first", [True, False])
def test_recomputed_image_reaches_the_consumer_once_and_bad_epoch_fails_locally(native, monkeypatch, discard_first):
    stages, specs = bridge._resolved("glm_image")
    _, workers, _ = bridge._source(stages[0], specs[0], monkeypatch)
    ar = workers[0].model_runner
    cache = EncoderCache()
    wire = uuid4().hex
    first = bridge._produce(native, ar, wire, cache=cache)
    assert first["ids"]["prior_frames"].shape == (1, 51)
    images = ar._native_glm_images
    batch = SimpleNamespace(req_ids=["r"], num_scheduled_tokens=[17], num_computed_tokens_np=[0])
    images.step(SimpleNamespace(scheduled_new_reqs=[], preempted_req_ids={"r"}))
    images.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=wire)]))
    replay = images.collect(cache, batch, {})["ids"]
    retained = [replay] if discard_first else [first["ids"], replay]
    source = {"multi_modal_data": {"image": Image.new("RGB", (128, 128))}}
    staged = {
        "extra": {
            "prior_token_image_ids": [torch.cat([row["prior_image"] for row in retained])],
            "_prior_frames": torch.cat([row["prior_frames"] for row in retained]),
        }
    }
    ar._native_request_edge.prepare_prompt(staged, source, wire, None)
    (actual,) = staged["extra"]["prior_token_image_ids"]
    torch.testing.assert_close(actual, first["ids"]["prior_image"])
    images.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id="invalid")]))
    assert "prior_image" not in images.collect(cache, batch, {})["ids"]
    images.step(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="r", external_req_id=uuid4().hex)]))
    assert images.collect(cache, batch, {})["ids"]["prior_image"].numel() == 64


def _palette_image(mode, color, *, transparent=False):
    image = Image.new("P", (64, 64), 0)
    image.putpalette([*color, *([0] * 765)])
    if transparent:
        image.info["transparency"] = 0
    return image.convert(mode) if mode != "P" else image


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["P", "PA", "transparency"])
@pytest.mark.parametrize("swap", [False, True])
async def test_glm_yield_binds_visible_palette_pixels(native, monkeypatch, mode, swap):
    def edit(msg):
        rows = msg.requests[0]["multi_modal_data"]["image"]
        assert all(img.mode == "RGB" for img in rows)
        if swap:
            rows.reverse()

    palette = "P" if mode == "transparency" else mode
    red, blue, white = (255, 0, 0), (0, 0, 255), (255, 255, 255)
    first = _palette_image(palette, red)
    second = _palette_image("P", red, transparent=True) if mode == "transparency" else _palette_image(palette, blue)
    assert first.tobytes() == second.tobytes()
    request = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": [first, second]},
        producer=partial(bridge._produce, grids=(("a", 2, 2, 0), ("b", 2, 2, 100))),
        yielded=True,
        edit=edit,
    )
    if swap:
        assert request.status_code == 400 and not request.fatal
    else:
        images = request.prompt["multi_modal_data"]["image"]
        assert [img.getpixel((0, 0)) for img in images] == [red, white if mode == "transparency" else blue]
        assert first.mode == second.mode == palette


@pytest.mark.asyncio
async def test_glm_resume_rejects_added_transparency_on_rgb(native, monkeypatch):
    def edit(msg):
        msg.requests[0]["multi_modal_data"]["image"].info["transparency"] = (255, 0, 0)

    failure = await bridge._submit_media(
        native,
        "glm_image",
        monkeypatch,
        {"image": Image.new("RGB", (128, 128), "red")},
        yielded=True,
        edit=edit,
    )
    assert failure.status_code == 400 and not failure.fatal
