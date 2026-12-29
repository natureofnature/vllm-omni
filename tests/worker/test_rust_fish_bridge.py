# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real Fish Realtime model handoffs and non-adjacent engine ownership."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from tests.worker.test_rust_audio_codecs import _frame
from tests.worker.test_rust_full import _output, _request, _until
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY, physical_edges
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.model_executor.stage_input_processors import fish_realtime as fish
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
HOOKS = {"s2_pro": "thinker2s2pro", "qwen3_tts": "thinker2qwen3tts", "drama3": "thinker2drama3"}


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr(fish, "_default_tts_model_paths", dict.fromkeys(HOOKS))
    monkeypatch.setattr(fish, "_tokenizer_cache", {})
    monkeypatch.setattr(fish, "_qwen3_tts_prompt_len_cache", {})
    return pytest.importorskip("_omni_shm")


class _Tokenizer:
    unk_token_id = 0

    def __init__(self, offset=0):
        self.offset = offset

    def convert_tokens_to_ids(self, token):
        return {
            "<|im_start|>": 100,
            "<|im_end|>": 101,
            "<|voice|>": 102,
            "<|audio_start|>": 103,
            "<|audio_end|>": 104,
        }.get(token, 0)

    def encode(self, text, add_special_tokens=False):
        return [ord(x) + self.offset for x in text]

    def __call__(self, text, padding=False):
        return {"input_ids": list(range(len(text) + 8 + self.offset))}


def _source(text="raw</think>\nSpeak<tool_call>{}</tool_call>\n now.", request="r", **opts):
    return SimpleNamespace(request_id=request, outputs=[SimpleNamespace(text=text)], **opts)


def _path(backend):
    return f"{fish.__name__}.{HOOKS[backend]}"


def _reject(*args, **kwargs):
    pytest.fail("legacy Fish bridge or router called")


def _fence(monkeypatch):
    for name in (
        *HOOKS.values(),
        "_resolve_tts_model_path",
        "_load_cached_tokenizer",
        "_load_qwen3_tts_prompt_len_tools",
        "_extract_spoken_text",
        "_sanitize_fish_speech_text",
        "_source_additional_info",
        "_unwrap_scalar",
        "_extract_ref_audio_wav_sr",
        "_is_close_only",
        "_estimate_qwen3_tts_prompt_len",
        "FishRealtimeOutputRouter",
    ):
        monkeypatch.setattr(fish, name, _reject)


def _compare(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _compare(actual[key], value)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _compare(left, right)
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize("backend", HOOKS)
@pytest.mark.parametrize(
    "case", ["simple", "skip", "partial", "control", "clone", "alias", "null", "codes", "close", "max", "match"]
)
def test_native_prompt_matches_reference_without_python_dispatch(native, monkeypatch, backend, case):
    info: dict[str, Any] = {"_tts_tokenizer": _Tokenizer()}
    sources = [_source()]
    prompt: Any = {"additional_information": info}
    if case == "skip":
        sources = [_source("<think>never speak"), _source(""), _source("<tool_call>call"), {}, _source("\x1f")]
    elif case == "partial":
        sources = [_source(" Keep </think>\n <tool_call>here", from_partial_router=True)]
    elif case == "control":
        sources = [
            {"text": "\x1c  <|speaker:１２|><|remove|>Hi<|phoneme_start|>sea<|phoneme_end|> \x1f"},
            _source("tool</think>hello<tool_call>skip</tool_call>there<tool_call>"),
            _source("A <think>hidden"),
        ]
    elif case == "clone":
        info.update(
            ref_audio_wav=np.arange(513, dtype=np.float32),
            ref_audio_sr="44100",
            ref_text="hello",
            voice_name=["Voice"],
            voice_created_at=[0],
            tts_max_new_tokens=4,
        )
    elif case == "alias":
        info.update(tts_ref_audio=[(torch.arange(71).reshape(1, 71), 16000)], tts_ref_text="reference")
    elif case == "null":
        info.update(
            ref_text=None,
            tts_ref_text="fallback",
            ref_audio_wav=None,
            tts_ref_audio_wav=[torch.ones(4)],
            ref_audio_sr=16000,
        )
    elif case == "codes":
        info.update(ref_codes=[torch.arange(4, dtype=torch.int16).view(2, 2)], ref_text=["ref"])
    elif case == "close":
        sources = [_source(close_only=True), {"text": "invisible", "close_only": True}]
    elif case == "max":
        info.update(tts_max_new_tokens="32", tts_language="English", tts_instruct=None, tts_speaker="Arthur")
    elif case == "match":
        sources = [_source(request="other"), _source(request="r")]
        prompt = [
            None,
            {"request_id": "r", "additional_information": info},
            {"request_id": "other", "additional_information": dict(info, fish_tts_close_only=[True])},
        ]
    path = _path(backend)
    expected = getattr(fish, HOOKS[backend])(sources, prompt)
    _fence(monkeypatch)
    bridge = resolve_input_processor(path)
    before = native.engine_edge_counts()[path]
    context = SimpleNamespace(enabled=True, bridge_states={}, new_prompt_len_snapshot=0)
    metadata = SimpleNamespace(custom_process_input_func=bridge, requires_multimodal_data=False)
    actual = StageEngineCoreClientBase.process_engine_inputs(metadata, None, sources, prompt, context)
    _compare(actual, expected)
    assert context.bridge_states == {}
    assert bridge.__name__ == HOOKS[backend]
    after = native.engine_edge_counts()[path]
    assert after["succeeded"] == before["succeeded"] + 1 and after["errors"] == before["errors"]
    assert not fish._tokenizer_cache and not fish._qwen3_tts_prompt_len_cache


@pytest.mark.parametrize("backend", HOOKS)
def test_tools_per_bridge_and_live_paths_without_reference_cache(native, backend, monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    first, second = tmp_path / "first", tmp_path / "second"
    for directory in (first, second):
        directory.mkdir()
        (directory / "config.json").write_text('{"talker_config":{"codec_language_id":{"english":1}}}')
    calls = []

    def load(path, **opts):
        calls.append((path, opts))
        return _Tokenizer(len(calls))

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    _fence(monkeypatch)
    path = _path(backend)
    one, two = resolve_input_processor(path), resolve_input_processor(path)
    expected_options: dict[str, Any] = {"trust_remote_code": backend != "drama3"}
    if backend == "qwen3_tts":
        expected_options["padding_side"] = "left"
    source = [_source()]
    assert one([_source("<think>")]) == []
    with pytest.raises(RuntimeError, match="requires a real"):
        one([_source(close_only=True)])
    assert not calls
    fish.set_default_tts_model_path(backend, str(first))
    first_prompt = one(source)
    assert one(source) == first_prompt
    assert calls == [(str(first), expected_options)]
    fish.set_default_tts_model_path(backend, str(second))
    assert one(source) and two(source)
    assert (
        one(source, {"additional_information": {"tts_tokenizer": [f" {first} "], "tts_model": "ignored"}})
        == first_prompt
    )
    assert one(source, {"additional_information": {"_tts_tokenizer": _Tokenizer(), "tts_model": "/must-not-load"}})
    assert calls == [(str(first), expected_options), (str(second), expected_options), (str(second), expected_options)]
    # The extension object and any resident tools stay process-local.
    constructor, args = one.__reduce__()
    assert constructor is type(one) and args == (path, True)
    restored = constructor(*args)
    assert restored == one and "_engine_policy" not in vars(restored)
    assert restored(source) and len(calls) == 4
    assert not fish._tokenizer_cache and not fish._qwen3_tts_prompt_len_cache


@pytest.mark.parametrize("backend", HOOKS)
@pytest.mark.parametrize("primed", [False, True])
def test_concurrent_cold_load_and_reentrant_calls_hold_no_python_or_cache_lock(
    native, backend, tmp_path, monkeypatch, primed
):
    from transformers import AutoTokenizer

    (tmp_path / "config.json").write_text("{}")
    fish.set_default_tts_model_path(backend, str(tmp_path))
    barrier = threading.Barrier(2)
    calls = []
    bridge = resolve_input_processor(_path(backend))
    prompt = {"additional_information": {"_tts_tokenizer": _Tokenizer()}}
    expected = getattr(fish, HOOKS[backend])([_source()], prompt)
    if primed:
        assert bridge([_source()], prompt) == expected

    def load(path, **opts):
        calls.append(path)
        # Both calls reenter the very same PyO3 object during construction.
        assert bridge([_source()], prompt) == expected
        barrier.wait(timeout=5)
        return _Tokenizer()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    _fence(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: bridge([_source()]), range(2)))
    assert results == [expected, expected]
    assert bridge([_source()]) == expected and len(calls) == 2


@pytest.mark.parametrize("backend", HOOKS)
def test_failed_batch_is_request_local_and_cannot_fill_an_incomplete_cache(native, backend, monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    attempts = []

    def load(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("bad checkpoint")
        return _Tokenizer()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    (tmp_path / "config.json").write_text("{}")
    prompt = [
        {"request_id": "a", "additional_information": {"_tts_tokenizer": _Tokenizer()}},
        {"request_id": "b", "additional_information": {"tts_model": str(tmp_path)}},
    ]
    sources = [_source(request="a"), _source(request="b")]
    path = _path(backend)
    before = native.engine_edge_counts()[path]
    bridge = resolve_input_processor(path)
    with pytest.raises(OSError, match="bad checkpoint"):
        bridge(sources, prompt)
    assert len(bridge(sources, prompt)) == 2 and len(attempts) == 2
    after = native.engine_edge_counts()[path]
    assert after["errors"] == before["errors"] + 1
    assert after["succeeded"] == before["succeeded"] + 1


@pytest.mark.parametrize("backend", HOOKS)
def test_request_id_match_error_branches_and_explicit_none(native, backend):
    path = _path(backend)
    first = getattr(fish, HOOKS[backend])
    bridge = resolve_input_processor(path)
    for invalid in [
        {"tts_max_new_tokens": "bad"},
        {"ref_audio_wav": torch.ones(13), "ref_audio_sr": "bad"},
        {"ref_audio": (np.array([], dtype=np.float32), 24000), "ref_text": "no audio"},
        {"tts_task_type": "Base", "tts_x_vector_only_mode": True, "tts_ref_text": "hello"},
        {"tts_task_type": "VoiceDesign", "_tts_talker_config": None},
        {"tts_ref_audio_wav": torch.arange(3, dtype=torch.float64), "tts_ref_audio_sr": -1, "ref_text": "text"},
    ]:
        prompt = {"additional_information": {"_tts_tokenizer": _Tokenizer(), **invalid}}
        try:
            expected = first([_source()], prompt)
        except (ValueError, TypeError, RuntimeError) as err:
            with pytest.raises(type(err)):
                bridge([_source()], prompt)
        else:
            _compare(bridge([_source()], prompt), expected)


FAMILIES = {
    "s2_pro": "fish_realtime_duplex",
    "drama3": "fish_realtime_duplex_drama3",
    "qwen3_tts": "fish_realtime_duplex_qwen3_tts",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("backend,streaming", [(b, True) for b in FAMILIES] + [("qwen3_tts", False)])
@pytest.mark.parametrize("atomic", [False, True])
async def test_actual_four_stage_model_input_and_real_worker_edge(native, monkeypatch, backend, streaming, atomic):
    stages, transfer = _stages(FAMILIES[backend], streaming)
    assert physical_edges(stages).workers == ((2, 3, streaming),)
    assert set(transfer.connectors) == {("2", "3")}
    transfer.connectors[("2", "3")].extra["atomic_chunk_shm"] = atomic
    configs = _project(stages, transfer)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        tx, rx = planes[2:]
        for plane in planes[:2]:
            assert plane.coverage()["endpoint"] is None
            assert not plane.pumps_alive()
        roles = [plane.coverage()["topology"] for plane in planes]
        assert [role["role"] for role in roles] == ["none", "none", "sender", "receiver"]
        assert roles[1]["incoming"] is roles[1]["outgoing"] is None
        assert roles[0]["outgoing"] == roles[2]["incoming"]
        assert roles[0]["outgoing"]["carrier"] == "engine"
        assert roles[0]["outgoing"]["target"] == 2
        assert "name" not in configs[1].model_config.stage_connector_config
        _fence(monkeypatch)
        prompts = StageEngineCoreClientBase.process_engine_inputs(
            pools[2].stage_client, configs[2], [_source()], {"additional_information": {"_tts_tokenizer": _Tokenizer()}}
        )
        assert len(prompts) == 1 and len(prompts[0]["prompt_token_ids"]) > 0
        rx.set_omni_connector_output_sink(None)
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        request = _request()
        request.prompt_token_ids = prompts[0]["prompt_token_ids"]
        tx.register_request(request)
        output = _output(4)
        if backend == "qwen3_tts":
            output.inter_stage_outputs[0]["meta.codec_frame_valid"] = torch.tensor([True])
        else:
            output.inter_stage_outputs[0]["codes.audio"] = _frame("fish_omni" if backend == "drama3" else "arktts", 4)
        tx.reserve_output(output)
        tx.publish_output(output)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        assert tx.coverage()["execution"]["outbound"]["sent"] >= 1
        _until(lambda: rx.coverage()["endpoint"]["received"] >= 1)
        if not streaming:
            assert rx.recv_full_payload_inputs(None)
        assert not rx.get_omni_connector_output().permanent_recv_failures
        payload = rx.pop_local_stage_payload("r")
        assert torch.as_tensor(payload["codes"]["audio"]).numel() > 0
        assert all(not any(plane.coverage()["tripwires"]["counts"].values()) for plane in planes)
        rx.abort_requests({"r"})
        _until(lambda: all(plane.coverage()["quiescent"] for plane in planes))


@pytest.mark.parametrize(
    "index,field,bad",
    [
        (0, "multimodal", False),
        (1, "model_stage", "not_a_controller"),
        (1, "multimodal", False),
        (1, "sources", [0]),
        (1, "downstream", True),
        (2, "sources", [1]),
        (2, "multimodal", True),
        (2, "input", None),
        (2, "async_chunk", False),
        (3, "sources", [0]),
        (3, "session", "turn"),
    ],
)
def test_skip_requires_verified_controller_ownership_and_hook(native, index, field, bad):
    stages, transfer = _stages("fish_realtime_duplex", True)
    graph = _project(stages, transfer)[2].model_config.stage_connector_config[TOPOLOGY]
    graph[index][field] = bad
    with pytest.raises(ValueError):
        native.StageRoute.physical_edges(graph)


@pytest.mark.parametrize("backend", ["s2_pro", "drama3"])
def test_undeclared_full_decoders_remain_disabled(native, backend):
    with pytest.raises(ValueError, match="unsupported rust_full"):
        _stages(FAMILIES[backend], False)


def test_reentrant_engine_invocations_keep_single_and_batch_results_separate(native):
    from tests.model_executor.stage_input_processors.test_minimax_h3_decoder_handoff import _format_denoise_output

    h3 = resolve_input_processor("vllm_omni.model_executor.stage_input_processors.minimax_h3.diffusion2decoder")
    speech = resolve_input_processor(_path("s2_pro"))
    payload = _format_denoise_output([torch.arange(7)], [torch.arange(3)], {"minimax_h3_decode": {"width": 448}})
    calls = []

    class Utterance:
        @property
        def outputs(self):
            # The same H3 binding is already in a call on this stack.
            assert h3([], "inner") is None
            return [SimpleNamespace(text="nested text")]

    class Completed:
        @property
        def finished(self):
            prompt = {"additional_information": {"_tts_tokenizer": _Tokenizer()}}
            calls.append(speech([Utterance()], prompt))
            return True

        def __getattr__(self, key):
            return getattr(payload, key)

    assert speech([_source("")]) == []
    result = h3([Completed()], "outer")
    assert isinstance(result, dict) and result["prompt"] == "outer"
    assert result["additional_information"]["minimax_h3_decode"]["video_latents"] is payload.latents["video"]
    assert len(calls) == 1 and isinstance(calls[0], list)
    assert calls[0][0]["additional_information"]["text"] == ["nested text"]
    assert h3([SimpleNamespace(finished=False)], "last") is None


def _tag_cases(seed, count):
    import random

    rng = random.Random(seed)
    yield from [
        "<|<|speaker:2|>hi",
        "<|end<|phoneme_start|>hi",
        "<|speaker:२٣２|>Hi<|speaker:\u200b1|>",
        "<|phoneme_start|><|<|phoneme_end|>end",
        "Hi <tool_ca",
        "Hi</tool_call>there",
        "x</think>a</think>b",
        "<think>a<tool_call>b</think>c",
        "</think>\n\n<tool_call>x</tool_call>\n\nHi",
        "<think>hidden</think><tool_call>hidden</tool_call>spoken",
    ]
    tags = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|speaker:2|>", "<|phoneme_start|>", "<|end|>"]
    pieces = [
        "hello",
        "你好",
        "Ǻ",
        "\x1e",
        "\u2003",
        "🌿",
        "\n",
        "\n\n",
        "\r\n",
        "<",
        ">",
        "  ",
        "<|",
        "<|end",
        "<|sp",
        "<|phoneme_",
        "<to",
        "</thi",
        "\u200b",
        "१२",
        "２",
        "٢",
        *tags,
    ]
    for _ in range(count):
        pieces_now = rng.choices(pieces, k=rng.randrange(1, 16))
        if rng.random() < 0.75:
            tag = rng.choice(tags)
            pieces_now.append(tag[: rng.randrange(1, len(tag))])
        yield "".join(pieces_now)


@pytest.mark.parametrize("backend", HOOKS)
def test_final_flush_matches_real_router_for_nested_malformed_and_unicode_tags(native, monkeypatch, backend):
    prompt = {"additional_information": {"_tts_tokenizer": _Tokenizer()}}
    examples = list(_tag_cases(20261229, 256))
    legacy = getattr(fish, HOOKS[backend])
    # Legacy processing feeds FishRealtimeOutputRouter(raw, is_final=True).
    # Preserve input positions even when an entire clause is silently dropped.
    expected = [legacy([_source(text)], prompt) for text in examples]
    _fence(monkeypatch)
    bridge = resolve_input_processor(_path(backend))
    for text, want in zip(examples, expected, strict=True):
        _compare(bridge([_source(text)], prompt), want)


def test_qwen_remote_config_branch_keeps_language_and_dialect_maps_per_bridge(native, monkeypatch, tmp_path):
    from transformers import AutoConfig, AutoTokenizer

    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder

    calls = []
    opts = []

    def config(path, **kwargs):
        calls.append((path, kwargs))
        return SimpleNamespace(
            talker_config=SimpleNamespace(codec_language_id={"english": 3}, spk_is_dialect={"vivian": "english"})
        )

    original = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information

    def observe(*args, **kwargs):
        opts.append((kwargs["codec_language_id"], kwargs["spk_is_dialect"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_, **kwargs: _Tokenizer())
    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(
        Qwen3TTSPromptEmbedsBuilder, "estimate_prompt_len_from_additional_information", staticmethod(observe)
    )
    prompt = {"additional_information": {"tts_model": str(tmp_path)}}
    expected = fish.thinker2qwen3tts([_source()], prompt)
    _fence(monkeypatch)
    processor = resolve_input_processor(_path("qwen3_tts"))
    for _ in range(2):
        _compare(processor([_source()], prompt), expected)
    assert calls == [(str(tmp_path), {"trust_remote_code": True})] * 2
    assert opts == [({"english": 3}, {"vivian": "english"})] * 3


@pytest.mark.parametrize("mapping", [False, True])
def test_injected_qwen_talker_config_follows_attribute_semantics(native, monkeypatch, mapping):
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import Qwen3TTSPromptEmbedsBuilder

    original = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information
    observations = []

    def observe(**kwargs):
        observations.append((kwargs["codec_language_id"], kwargs["spk_is_dialect"]))
        return original(**kwargs)

    monkeypatch.setattr(
        Qwen3TTSPromptEmbedsBuilder, "estimate_prompt_len_from_additional_information", staticmethod(observe)
    )
    settings = {"codec_language_id": {"english": 1}, "spk_is_dialect": {"vivian": "english"}}
    info = {"_tts_tokenizer": _Tokenizer(), "_tts_talker_config": settings if mapping else SimpleNamespace(**settings)}
    prompt = {"additional_information": info}
    expected = fish.thinker2qwen3tts([_source()], prompt)
    _fence(monkeypatch)
    _compare(resolve_input_processor(_path("qwen3_tts"))([_source()], prompt), expected)
    assert (
        observations == [(None, None) if mapping else (settings["codec_language_id"], settings["spk_is_dialect"])] * 2
    )


@pytest.mark.parametrize("backend", HOOKS)
def test_utterance_rejects_undeclared_modalities_and_invalid_utf8(native, backend):
    processor = resolve_input_processor(_path(backend))
    prompt = {"additional_information": {"_tts_tokenizer": _Tokenizer()}}
    with pytest.raises(ValueError, match="multimodal"):
        processor([_source()], prompt, True)
    # A lone surrogate cannot be emitted on a UTF-8 model/connector wire.
    with pytest.raises(UnicodeEncodeError):
        processor([_source("\ud800")], prompt)
    assert processor([_source()], prompt)


@pytest.mark.parametrize("key", FAMILIES.values())
def test_no_fish_route_can_collapse_to_a_one_stage_handoff(native, key):
    stages, transfer = _stages(key, True)
    graph = _project(stages, transfer)[2].model_config.stage_connector_config[TOPOLOGY]
    assert native.StageRoute.physical_edges(graph) == [(2, 3, True)]
    # Removing the controller and compacting indices keeps the roles,
    # hook names and codec peer intact but removes the required gap.
    graph.pop(1)
    graph[1].update(stage=1)
    graph[2].update(stage=2, sources=[1])
    with pytest.raises(ValueError):
        native.StageRoute.physical_edges(graph)
