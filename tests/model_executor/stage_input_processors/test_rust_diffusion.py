# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare compiled full-payload policies with the public model adapters."""

from __future__ import annotations

from collections import namedtuple
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.model_executor.stage_input_processors.test_minimax_h3 import (
    _encoder_output,
    _full_encoder_output,
    _runner_payload,
    _source_output,
)
from tests.model_executor.stage_input_processors.test_minimax_h3_decoder_handoff import _format_denoise_output
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.data_entry_keys import flatten_payload, to_struct
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MINIMAX_H3_ENCODER_LAYOUT_KEY,
    MiniMaxH3EncoderConditioning,
)
from vllm_omni.model_executor.stage_input_processors import diffusion_disagg, minimax_h3
from vllm_omni.worker.rust_full import NativeInputProcessor, resolve_input_processor

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
PREFIX = "vllm_omni.model_executor.stage_input_processors."
WAN = PREFIX + "diffusion_disagg.diffusion_stage_handoff"
ENCODER = PREFIX + "minimax_h3.encoder2diffusion"
BUILDER = ENCODER + "_full_payload"
DECODER = PREFIX + "minimax_h3.diffusion2decoder"


@pytest.fixture
def native(monkeypatch):
    module = pytest.importorskip("_omni_shm")
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return module


def _builder(native):
    return native.StagePolicy(
        BUILDER, None, SimpleNamespace(stage_id=0, model_stage="encoder", worker_type="ar", async_chunk=False), {}
    )


def _blocked(*args, **kwargs):
    pytest.fail("A native diffusion stage called the Python model policy")


def _edits():
    return MiniMaxH3EncoderConditioning(
        hidden_states=torch.randn(2, 5120, dtype=torch.bfloat16),
        token_tags=torch.tensor([1, 0]),
        task="fl2va",
        height=64,
        width=96,
        num_frames=5,
        latent_t=2,
        audio_t=5,
        video_edit_clean_rows=torch.arange(12 * 96, dtype=torch.float32).reshape(12, 96),
        video_edit_mask=torch.ones(2, 4, 6),
        audio_edit_clean_rows=torch.arange(10 * 32, dtype=torch.float32).reshape(10, 32),
        audio_edit_mask=torch.ones(2, 5),
        audio_edit_source_t=3,
    ).to_omni_payload()


@pytest.mark.parametrize("representation", ["nested", "flat", "struct", "runner"])
@pytest.mark.parametrize("make_payload", [_encoder_output, _full_encoder_output, _edits])
def test_h3_tensor_layout_and_engine_prompt(native, monkeypatch, make_payload, representation):
    original = make_payload()
    payload = {
        "nested": original,
        "flat": flatten_payload(original),
        "struct": to_struct(original),
        "runner": _runner_payload(original),
    }[representation]
    prompt: dict[str, Any] = {
        "prompt": "hello",
        "additional_information": {
            "global_request_id": ["request-1"],
            "hidden_states": {"layers": [1], "other": 5},
            "meta": {"minimax_h3_encoder_request": 1},
        },
        "multi_modal_data": {"source_video": 1, "audio_noise_mask": 7, "other": 5},
        "model_intermediate_buffer": 1,
    }
    source = _source_output(payload)
    expected = minimax_h3.encoder2diffusion_full_payload(pooling_output=payload)
    prompt_expected = minimax_h3.encoder2diffusion([source], prompt)
    monkeypatch.setattr(minimax_h3, "encoder2diffusion", _blocked)
    monkeypatch.setattr(minimax_h3, "encoder2diffusion_full_payload", _blocked)
    monkeypatch.setattr(MiniMaxH3EncoderConditioning, "from_omni_payload", _blocked)
    actual = _builder(native).build(payload, SimpleNamespace(), True, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
    assert actual["encoder_output"]["hidden_states"]["output"] is original["hidden_states"]["output"]
    if make_payload is _full_encoder_output:
        for key in ("embedding", "speech_feat"):
            assert actual["encoder_output"]["embed"][key].data_ptr() == original["embed"][key].data_ptr()
    prompt_actual = resolve_input_processor(ENCODER)([source], prompt)
    assert isinstance(prompt_actual, dict)
    for key in ("prompt", "multi_modal_data"):
        assert prompt_actual[key] == prompt_expected[key]
    assert "model_intermediate_buffer" not in prompt_actual
    assert "layers" in prompt["additional_information"]["hidden_states"]
    actual_info = prompt_actual["additional_information"]
    expected_info = prompt_expected["additional_information"]
    torch.testing.assert_close(actual_info.pop("encoder_output"), expected_info.pop("encoder_output"))
    assert actual_info == expected_info


@pytest.mark.parametrize(
    "issue",
    [
        "schema",
        "truncated",
        "negative",
        "large",
        "odd",
        "length",
        "reference",
        "rows",
        "mask",
        "audio",
        "dtype",
        "token",
        "value",
        "hidden",
        "sparse",
        "layout",
        "optional",
    ],
)
def test_h3_invalid_contract_is_terminal_in_both_adapters(native, issue):
    payload = _edits() if issue in {"mask", "audio"} else _full_encoder_output()
    info = payload["kv_metadata"]
    layout = info[MINIMAX_H3_ENCODER_LAYOUT_KEY]
    if issue == "schema":
        layout[1] = 0
    elif issue == "truncated":
        info[MINIMAX_H3_ENCODER_LAYOUT_KEY] = layout[:13]
    elif issue == "negative":
        layout[8] = -1
    elif issue == "large":
        layout[8] = 2**63 - 1
    elif issue == "odd":
        layout[16] = 7
    elif issue == "length":
        layout[21] = 0
    elif issue == "reference":
        layout[23] = 7
    elif issue == "rows":
        payload["embed"]["speech_feat"] = payload["embed"]["speech_feat"][:-1]
    elif issue == "mask":
        layout[12] += 1
    elif issue == "audio":
        layout[14] = 50
    elif issue == "dtype":
        payload["meta"]["token_role_ids"] = torch.arange(4, dtype=torch.int32)
    elif issue == "token":
        payload["meta"]["token_role_ids"] = torch.arange(3)
    elif issue == "value":
        payload["meta"]["token_role_ids"][0] = 3
    elif issue == "hidden":
        payload["hidden_states"]["output"] = torch.empty(5120, 4, dtype=torch.bfloat16).t()
    elif issue == "sparse":
        payload["hidden_states"]["output"] = torch.empty(4, 5120, dtype=torch.bfloat16, layout=torch.sparse_coo)
    elif issue == "layout":
        info[MINIMAX_H3_ENCODER_LAYOUT_KEY] = layout.to(torch.float32)
    else:
        del payload["embed"]["embedding"]
    with pytest.raises(RuntimeError):
        minimax_h3.encoder2diffusion_full_payload(pooling_output=payload)
    policy = _builder(native)
    with pytest.raises(RuntimeError):
        policy.build(payload, SimpleNamespace(), True, 0)
    assert policy.stats()["build_errors"] == 1
    with pytest.raises(RuntimeError):
        resolve_input_processor(ENCODER)([_source_output(payload)], "text")


def test_h3_canonical_layout_mask_padding_and_optional_presentations(native):
    payload = _edits()
    payload["base_hidden_states"] = torch.ones(2, 5120, dtype=torch.bfloat16)
    payload["base_token_tags"] = torch.tensor([0, 1])
    payload["kv_metadata"][MINIMAX_H3_ENCODER_LAYOUT_KEY] = payload["kv_metadata"][MINIMAX_H3_ENCODER_LAYOUT_KEY].int()
    for value in payload["embed"].values():
        value[-1, -1] = 42
    expected = minimax_h3.encoder2diffusion_full_payload(pooling_output=payload)
    actual = _builder(native).build(payload, SimpleNamespace(), True, 0)
    torch.testing.assert_close(actual, expected, check_stride=True)
    for value in payload["embed"].values():
        assert value[-1, -1] == 42
    assert _builder(native).build(None, SimpleNamespace(), True, 0) is None


@pytest.mark.parametrize("kind", [ENCODER, DECODER])
def test_h3_prompt_source_identity_and_completion(native, kind):
    hook = resolve_input_processor(kind)
    source = _source_output(None)
    assert hook([], "text") is None
    assert hook([SimpleNamespace(finished=False)], "text") is None
    with pytest.raises(RuntimeError, match="exactly one"):
        hook([source, source], "text")
    with pytest.raises(RuntimeError, match="request ID"):
        hook([source], {"additional_information": {"global_request_id": ["wrong"]}})
    with pytest.raises(RuntimeError):
        hook([SimpleNamespace(finished=True, outputs=[], latents=None, multimodal_output={})], "text")
    with pytest.raises(TypeError, match="prompt"):
        hook([source], 123)


def test_h3_decoder_after_serialization_preserves_only_latents_options_and_id(native, monkeypatch):
    source = _format_denoise_output([torch.arange(7)], [torch.arange(3)], {"minimax_h3_decode": {"width": 448}})
    prompt = {
        "prompt": "snow",
        "additional_information": {"global_request_id": ("decode-request",), "encoder_output": "old"},
        "model_intermediate_buffer": 1,
        "multi_modal_data": {"source_video": "v"},
    }
    expected = minimax_h3.diffusion2decoder([source], [prompt])
    monkeypatch.setattr(minimax_h3, "diffusion2decoder", _blocked)
    actual = resolve_input_processor(DECODER)([source], [prompt])
    assert isinstance(actual, dict)
    assert (
        actual["prompt"] == "snow" and actual["multi_modal_data"] is None and "model_intermediate_buffer" not in actual
    )
    assert actual["additional_information"].keys() == expected["additional_information"].keys()
    assert actual["additional_information"]["global_request_id"] == "decode-request"
    payload = actual["additional_information"]["minimax_h3_decode"]
    torch.testing.assert_close(payload, expected["additional_information"]["minimax_h3_decode"])
    assert payload["video_latents"] is source.latents["video"]


def test_wan_handoff_preserves_per_prompt_options_and_bound_handles(native, monkeypatch):
    Pair = namedtuple("Pair", "prompt seed")
    prompts = [
        {"prompt": "snow", "width": 512, "guidance_scale": 0, "additional_information": {"latents": "stale"}},
        SimpleNamespace(prompt="rain", height=600),
        Pair("sun", 42),
    ]
    sources = [
        SimpleNamespace(custom_output={"prompt_embeds": torch.ones(4), "_private": 99, "absent": None}),
        SimpleNamespace(_custom_output={"_stage_payload_transfer": {"key": "a"}}, custom_output={"other": 2}),
        SimpleNamespace(custom_output={"seed": 9, "_stage_receipt_transfer": "typed"}),
        SimpleNamespace(custom_output={"latents": torch.zeros(1)}),
    ]
    expected = diffusion_disagg.diffusion_stage_handoff(sources, prompts)
    monkeypatch.setattr(diffusion_disagg, "diffusion_stage_handoff", _blocked)
    hook = resolve_input_processor(WAN)
    actual = hook(sources, prompts)
    assert isinstance(actual, list)
    assert actual == expected
    assert actual[0]["prompt_embeds"] is sources[0].custom_output["prompt_embeds"]
    assert not hook([], None)
    with pytest.raises(ValueError):
        hook(sources, prompts, streaming_context=SimpleNamespace(enabled=True))


@pytest.mark.parametrize(
    "profile,inputs",
    [
        ("wan2_2_eg", [None, WAN]),
        ("wan2_2_egd", [None, WAN, WAN]),
        ("minimax_h3_disaggregated", [None, ENCODER]),
        ("minimax_h3_disaggregated_decode", [None, ENCODER, DECODER]),
    ],
)
def test_real_diffusion_profiles_resolve_typed_edges(native, profile, inputs):
    pipeline = resolve_pipeline_config(profile)
    config = VllmOmniConfig.from_pipeline_config(pipeline, cli_overrides={"async_chunk": False})
    routes = []
    sources = []
    for idx, path in enumerate(inputs):
        stage = config.stage_by_id(idx)
        metadata = extract_stage_metadata_from_omni_stage_config(stage)
        if path is not None:
            assert type(metadata.custom_process_input_func) is NativeInputProcessor
            assert metadata.custom_process_input_func.path == path
        sources.append(list(metadata.engine_input_source))
        worker = metadata.stage_type if metadata.stage_type == "diffusion" else "ar"
        routes.append(
            native.StageRoute(
                idx,
                metadata.model_stage,
                worker,
                False,
                stage.custom_process_next_stage_input_func,
                requires_full_payload_input=path is not None and not metadata.custom_process_input_func.engine_only,
                has_downstream_stages=idx + 1 < len(inputs),
            )
        )
    native.check_topology(routes, sources, inputs)
    wrong = list(inputs)
    wrong[1] = WAN if inputs[1] == ENCODER else ENCODER
    with pytest.raises(ValueError):
        native.check_topology(routes, sources, wrong)
    with pytest.raises(ValueError):
        native.StagePolicy(
            BUILDER, None, SimpleNamespace(stage_id=0, model_stage="encoder", worker_type="ar", async_chunk=True), {}
        )
    with pytest.raises(ValueError):
        resolve_input_processor("foreign.encoder2diffusion")


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_real_h3_producer_to_diffusion_session(native, monkeypatch, atomic, ordered):
    import uuid
    from contextlib import ExitStack

    from tests.diffusion.test_native_stage_payload import config
    from tests.worker.test_rust_full import _config, _plane, _request
    from tests.worker.test_rust_producer import _output
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    scope = uuid.uuid4().hex
    sender_config = _config(0, scope, atomic=atomic, streaming=False)
    model = sender_config.model_config
    model.model_stage = "encoder"
    model.custom_process_next_stage_input_func = BUILDER
    model.supports_resumable_speech = False
    receiver_config = config(1, scope, atomic=atomic, inputs=("encoder_output",))
    payload = _full_encoder_output()
    expected = minimax_h3.encoder2diffusion_full_payload(pooling_output=payload)
    rows = _runner_payload(payload)
    monkeypatch.setattr(minimax_h3, "encoder2diffusion_full_payload", _blocked)
    monkeypatch.setattr(minimax_h3, "encoder2diffusion", _blocked)
    monkeypatch.setattr(MiniMaxH3EncoderConditioning, "from_omni_payload", _blocked)
    with ExitStack() as stack:
        endpoint = native.NativeEndpoint(
            "SharedMemoryConnector", dict(stage_id=1, wakeup_scope=scope, atomic_chunk_shm=atomic)
        )
        manager = native.KVTransfer(receiver_config.omni_kv_config, endpoint, {})
        stack.callback(manager.close)
        receiver = manager.stage_transfer(receiver_config, {})
        sender = _plane(sender_config, stack)
        request = _request()
        if ordered:
            request.external_req_id = uuid.uuid4().hex
            origin = receiver.authorize_worker(
                (0, 1, 0), ("SharedMemoryConnector", scope), sender._endpoint.worker_source()
            )
        sender.register_request(request)
        # Token-aligned text arrives in two model steps. Only the
        # sample-eligible step carries the packed media and layout.
        for start, end in [(0, 2), (2, 4)]:
            part = {
                k: v[start:end] if k in {"hidden_states.output", "meta.token_role_ids"} else v
                for k, v in rows.items()
                if end == 4 or k in {"hidden_states.output", "meta.token_role_ids"}
            }
            output = _output([part], tokens=[[77]] if end == 4 else [[]], full_payload_token_ranges={"r": (start, end)})
            sender.reserve_output(output)
            sender.publish_output(output)
        sender.request_terminal({"r"})
        sender._producer.drain_outputs(timeout=5)
        assert sender._producer.drain_failures() == {}
        assert sender.coverage()["producer"]["encoded"] == 1
        original = {"prompt": "snow", "additional_information": {"encoder_output": "old"}}
        prompt = resolve_input_processor(ENCODER)([_source_output(None)], original)
        receipt = None
        if ordered:
            prompt, receipt = native.StageTransfer._worker_input(
                prompt, "r", request.external_req_id, (0, 1, 0, 0), origin
            )
        req = OmniDiffusionRequest._from_stage_message(
            prompt=prompt,
            sampling_params=OmniDiffusionSamplingParams(),
            request_id="r" if ordered else "s",
            stage_payload_receipt=receipt,
        )
        receiver.receive(req, torch.device("cpu"), retry_seconds=0.2)
        torch.testing.assert_close(req.prompt["additional_information"], expected)
        assert receiver.stats()["claimed"] == 1


@pytest.mark.parametrize("flat_first", [False, True])
@pytest.mark.parametrize("conflict", ["different", "null_flat", "null_nested", "bad_flat", "bad_nested"])
def test_h3_conflicting_representations_resolve_in_source_order(native, flat_first, conflict):
    from copy import deepcopy

    base = _full_encoder_output()

    def payload():
        value = deepcopy(base)
        if conflict.startswith("bad"):
            section, field = "kv_metadata", MINIMAX_H3_ENCODER_LAYOUT_KEY
            valid = value[section][field]
            invalid = valid.clone()
            invalid[0] = 0
            flat = invalid if conflict == "bad_flat" else valid
            value[section][field] = invalid if conflict == "bad_nested" else valid
        else:
            section, field = "hidden_states", "output"
            template = value[section][field]
            flat = None if conflict == "null_flat" else torch.zeros_like(template)
            value[section][field] = None if conflict == "null_nested" else torch.ones_like(template)
        dotted = {f"{section}.{field}": flat}
        return {**dotted, **value} if flat_first else {**value, **dotted}

    # The reference unflattener writes through mutable nested aliases.
    # Give each call fresh input and require the native calls to preserve it.
    model = _builder(native)
    adapter = resolve_input_processor(ENCODER)
    try:
        expected = minimax_h3.encoder2diffusion_full_payload(pooling_output=payload())
    except RuntimeError:
        with pytest.raises(RuntimeError):
            minimax_h3.encoder2diffusion([_source_output(payload())], "text")
        with pytest.raises(RuntimeError):
            model.build(payload(), SimpleNamespace(), True, 0)
        with pytest.raises(RuntimeError):
            adapter([_source_output(payload())], "text")
        return
    source = payload()
    previous = source["hidden_states"]["output"]
    built = model.build(source, SimpleNamespace(), True, 0)
    inline = adapter([_source_output(source)], "text")
    assert source["hidden_states"]["output"] is previous
    assert isinstance(inline, dict)
    torch.testing.assert_close(built, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        inline["additional_information"]["encoder_output"], expected["encoder_output"], rtol=0, atol=0
    )


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("layer_first", [True, False])
@pytest.mark.parametrize("inline", [True, False])
def test_h3_layer_assignments_never_write_through_source_aliases(native, nested, layer_first, inline):
    payload = _full_encoder_output()
    layers = {4: "old"}
    layer = {"hidden_states.layer_4": "new"}
    if nested:
        payload["hidden_states"]["layers"] = layers
    else:
        payload["hidden_states.layers"] = layers
    source = {**layer, **payload} if layer_first else {**payload, **layer}
    if inline:
        result = resolve_input_processor(ENCODER)([_source_output(source)], "text")
    else:
        result = _builder(native).build(source, SimpleNamespace(), True, 0)
    assert result is not None
    assert layers == {4: "old"}
