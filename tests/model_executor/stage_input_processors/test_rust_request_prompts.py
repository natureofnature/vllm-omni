# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise the registered Rust request prompts at their Python ABI."""

from __future__ import annotations

import inspect
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.glm_image.prompt import grid_token_layout
from vllm_omni.model_executor.stage_input_processors import (
    alpamayo2,
    auk,
    glm_image,
    hunyuan_image3,
    mammoth_moda2,
    ming_flash_omni,
    ming_image,
)
from vllm_omni.worker.rust_full import resolve_input_processor

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Prompt(NamedTuple):
    additional_information: dict[str, Any]
    multi_modal_data: dict[str, Any]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _check(actual, expected):
    if actual is expected:
        return
    assert type(actual) is type(expected)
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)
        assert actual.requires_grad == expected.requires_grad
    elif isinstance(actual, dict):
        assert list(actual) == list(expected)
        for key in actual:
            _check(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _check(a, b)
    else:
        assert actual == expected


def _compare(native, fn, sources, prompt=None, *, error=None, **kw):
    path = fn.__module__ + "." + fn.__name__
    processor = resolve_input_processor(path)
    assert processor.engine_only
    assert ("sampling_params" in inspect.signature(fn).parameters) == (
        "sampling_params" in inspect.signature(processor).parameters
    )
    before = native.engine_edge_counts()[path]

    def forbidden(*args, **kwargs):
        pytest.fail(f"Python input processor {path} was called")

    if error:
        with pytest.raises(error):
            fn(sources, prompt, **kw)
        with pytest.MonkeyPatch.context() as patch, pytest.raises(error):
            patch.setattr(sys.modules[fn.__module__], fn.__name__, forbidden)
            processor(sources, prompt, **kw)
        assert native.engine_edge_counts()[path]["errors"] == before["errors"] + 1
        return None
    expected = fn(sources, prompt, **kw)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys.modules[fn.__module__], fn.__name__, forbidden)
        actual = processor(sources, prompt, **kw)
    _check(actual, expected)
    assert native.engine_edge_counts()[path]["succeeded"] == before["succeeded"] + 1
    return actual


def test_reasoning_expert_omits_original_images(native):
    fn = alpamayo2.reasoning2expert
    assert _compare(native, fn, [], {"multi_modal_data": {"image": object()}}) == {"prompt": ""}


@pytest.mark.parametrize("location", ["direct", "flat", "nested", "struct"])
@pytest.mark.parametrize("owner", ["parent", "completion"])
def test_audio_condition_and_controls(native, owner, location):
    parts = [torch.randn(2, 3, requires_grad=True), [np.ones((1, 3), dtype=np.float32)]]
    candidates: dict[str, dict[str, Any]] = {
        "direct": {"text_cond": parts},
        "flat": {"hidden_states.output": parts},
        "nested": {"hidden_states": {"output": parts}, "text_cond": "ignored"},
        "struct": {"hidden_states": SimpleNamespace(output=parts)},
    }
    completion = SimpleNamespace()
    parent = SimpleNamespace(outputs=[completion])
    holder = parent if owner == "parent" else completion
    holder.multimodal_output = MappingProxyType(candidates[location])
    audio = {"audio": object()}
    info = {"auk": {"gen_seconds": 2, "sway": 0.25, "has_audio": False, "seed": 42}}
    prompt = _Prompt(info, audio)
    result = _compare(native, auk.encoder2dit, [parent], [prompt], requires_multimodal_data=False)
    assert result["multi_modal_data"] is audio
    assert result["prompt_embeds"].shape == (3, 3)
    assert not result["additional_information"]["auk"]["has_audio"]


@pytest.mark.parametrize("condition", [None, [], torch.empty(1), torch.zeros(3, 2, 1)])
def test_audio_condition_errors(native, condition):
    assert _compare(native, auk.encoder2dit, []) is None
    _compare(native, auk.encoder2dit, [SimpleNamespace(multimodal_output={"text_cond": condition})], error=ValueError)


@pytest.mark.parametrize("problem", [None, "missing", "wrong", "multiple"])
def test_mammoth_lengths_and_eos(native, problem):
    rows = 5 if problem == "wrong" else 4
    mm = {} if problem == "missing" else {"latent": torch.randn(2, rows, dtype=torch.bfloat16).T}
    output = SimpleNamespace(multimodal_output=mm, cumulative_token_ids=[5, 6, 7])
    parent = SimpleNamespace(outputs=[output], prompt_token_ids=[3, 4])
    prompt = SimpleNamespace(
        additional_information={"image_height": ["512"], "cfg_range": [1, 6], "num_inference_steps": None},
        mm_processor_kwargs={"target_h": -5, "target_w": "448"},
    )
    sources = [parent] * (2 if problem == "multiple" else 1)
    _compare(native, mammoth_moda2.ar2diffusion, sources, prompt, error=ValueError if problem else None)


@pytest.mark.parametrize("size", [(256, 256), (512, 768), (1024, 1024), (1280, 768)])
@pytest.mark.parametrize("style", ["text", "text-short", "image", "image-long", "prior", "fallback"])
def test_glm_grid_tokens_and_media(native, size, style):
    h, w = size
    grid = grid_token_layout(h, w)
    total = grid.large_tokens + (grid.small_tokens if style in {"text", "image-long", "fallback"} else 0)
    tokens = list(range(total)) + [16385]
    output = SimpleNamespace(cumulative_token_ids=tokens)
    parent = SimpleNamespace(outputs=[output])
    params = SimpleNamespace(height=h, width=w)
    prompt: dict[str, Any] = {
        "prompt": "森",
        "seed": 19,
        "height": h,
        "mm_processor_kwargs": {"target_h": 0, "target_w": str(w)},
    }
    if style == "image":
        prompt["multi_modal_data"] = {"image": []}
    elif style == "image-long":
        prompt["multi_modal_data"] = {"img2img": [object()], "images": [object()]}
    elif style in {"prior", "fallback"}:
        target = parent if style == "prior" else output
        target.multimodal_output = {"ids": {"prior_image": [[9, 10], [11, 12]]}}
    _compare(
        native,
        glm_image.ar2diffusion,
        [parent, object()],
        "rain" if style == "text" else prompt,
        sampling_params=params,
        requires_multimodal_data=True,
    )


@pytest.mark.parametrize("base", [512, 1000, 1024])
def test_hunyuan_ratio_ids_and_system_conditioning(native, base):
    original = {"images": [object(), object()]}
    prompt = {
        "prompt": "望",
        "image_base_size": base,
        "height": 608,
        "width": 832,
        "use_system_prompt": "custom",
        "system_prompt": "system",
        "multi_modal_data": original,
        "guidance_scale": 2.1,
    }
    for id_ in [*range(128044, 128077), *range(130103, 130107), None]:
        ids = [1] if id_ is None else [128045, id_, 0]
        output = SimpleNamespace(
            cumulative_token_ids=ids,
            text="fallback</think>tail",
            cumulative_text="语</think>more</recaption>tail" if id_ else None,
        )
        parent = SimpleNamespace(outputs=[output], prompt_token_ids=(9, 10), multimodal_output={"tokens": ids})
        _compare(native, hunyuan_image3.ar2diffusion, [parent, object()], [prompt], requires_multimodal_data=False)


def _ming_row(rid="r", *, batched=True, valid=True):
    ids = [1, 157157, 157159, 7, 157156] + [157157] * 256 + [157159]
    if not valid:
        ids[-3] = 0
    hidden = torch.randn(len(ids), 7, requires_grad=True)
    if batched:
        hidden = hidden[None]
    mm = {"final_hidden_states": hidden}
    for i in (5, 12, 20):
        mm[f"hidden_states_{i}"] = hidden + i
    return SimpleNamespace(
        request_id=rid, prompt_token_ids=SimpleNamespace(_x=ids), outputs=[SimpleNamespace(multimodal_output=mm)]
    )


@pytest.mark.parametrize(
    "problem", [None, "suffix", "empty", "num_layers", "negative", "missing", "batch", "length", "extra"]
)
def test_ming_image_queries_and_direct_conditioning(native, problem):
    args = {"num_layers": 2}
    prompt: dict[str, Any] = {"multi_modal_data": {"image": [object()], "img2img": [object()]}}
    row = _ming_row(valid=problem != "suffix")
    rows = [row]
    mm = row.outputs[0].multimodal_output
    error = OmniClientError if problem else None
    if problem == "empty":
        row.prompt_token_ids = []
    elif problem == "num_layers":
        args["num_layers"] = True
    elif problem == "negative":
        prompt["negative_prompt"] = "cloud"
    elif problem == "missing":
        del mm["hidden_states_12"]
        error = ValueError
    elif problem == "batch":
        mm["final_hidden_states"] = torch.zeros(2, 261, 2)
        error = ValueError
    elif problem == "length":
        mm["hidden_states_20"] = torch.zeros(25, 7)
        error = ValueError
    elif problem == "extra":
        rows.append(row)
        error = ValueError
    result = _compare(
        native, ming_image.thinker2image, rows, prompt, error=error, sampling_params=SimpleNamespace(extra_args=args)
    )
    if not problem:
        assert result[0]["extra"]["query_hidden_states"].shape == (256, 7)
        assert result[0]["extra"]["direct_hidden_states"].shape == (4, 21)


@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize(
    "text",
    [
        'a "street" and “light”',
        "remove 'sign'",
        "say 'hello' again",
        '‘城市’ ... "last ascii"',
        "erase the words “苍山”",
        "it's 'late'",
        "'门前大桥下面鱼'",
        "“unmatched\nline”",
    ],
)
def test_ming_flash_glyphs_and_cfg(native, valid, text):
    rows = [_ming_row("r__cfg_text", batched=False), _ming_row(valid=valid), _ming_row("other__cfg_text")]
    prompt = {"multi_modal_data": {"image": [None], "img2img": [object()]}, "prompt": text}
    out = _compare(native, ming_flash_omni.thinker2imagegen, rows, prompt)
    assert out[0]["extra"]["thinker_hidden_states"].shape == (256, 7)


@pytest.mark.parametrize("texts", ["river", ["dog", None, "Text bird"], [], [None], None])
def test_ming_flash_explicit_prompt_and_no_parent(native, texts):
    params = SimpleNamespace(extra_args={"byte5_text": texts})
    output = _ming_row()
    for prompt in [None, {"prompt": 'write "river"'}]:
        _compare(native, ming_flash_omni.thinker2imagegen, [output], prompt, sampling_params=params)
    assert _compare(native, ming_flash_omni.thinker2imagegen, [_ming_row("r__cfg_text")]) == []
    output.outputs[0].multimodal_output = {}
    assert _compare(native, ming_flash_omni.thinker2imagegen, [output]) == []


@pytest.mark.parametrize("prompt", [[], [None], _Prompt({"auk": {"vae_sample": True}}, {"audio": object()})])
def test_audio_prompt_is_not_a_tuple_batch(native, prompt):
    parent = SimpleNamespace(multimodal_output={"text_cond": torch.zeros(1, 2)})
    _compare(native, auk.encoder2dit, [parent], prompt)


@pytest.mark.parametrize("owner", ["parent", "completion"])
@pytest.mark.parametrize("prior", [torch.tensor([1, 2]), [], [torch.tensor([3, 4])]])
def test_glm_prior_with_no_eos(native, owner, prior):
    output = SimpleNamespace(cumulative_token_ids=list(range(320)))
    parent = SimpleNamespace(outputs=[output])
    holder = parent if owner == "parent" else output
    holder.multimodal_output = {"ids": {"prior_image": prior}}
    _compare(native, glm_image.ar2diffusion, [parent], {"height": 256, "width": 256})


def test_glm_zero_token_grid_error(native):
    output = SimpleNamespace(cumulative_token_ids=list(range(256)))
    parent = SimpleNamespace(outputs=[output])
    _compare(native, glm_image.ar2diffusion, [parent], {"height": 16, "width": 16}, error=RuntimeError)


def test_native_input_diagnostics(native, caplog):
    def run(fn, sources, prompt):
        return resolve_input_processor(fn.__module__ + "." + fn.__name__)(sources, prompt)

    output = SimpleNamespace(cumulative_token_ids=list(range(63)) + [16385])
    parent = SimpleNamespace(outputs=[output])
    assert run(glm_image.ar2diffusion, [parent], {"height": 256, "width": 256, "modalities": ["img2img"]}) is None
    assert run(ming_flash_omni.thinker2imagegen, [_ming_row(valid=False)], {})
    assert "target=256x256 mode=i2i raw_tokens=64" in caplog.text
    assert "Falling back to all patch positions" in caplog.text
