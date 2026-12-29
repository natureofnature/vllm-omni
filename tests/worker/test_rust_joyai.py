# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""JoyAI multimodal budgets and sentence handoffs on native engine edges."""

import copy
import inspect
import random
import uuid
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_aura_bridge import _prompt, _source
from tests.worker.test_rust_full import _plane, _request
from tests.worker.test_rust_qwen3_tts import _configuration
from tests.worker.test_rust_receiver import _claim
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY, physical_edges
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.joyai_vl_interaction.duplex import sentence_tts as sentence
from vllm_omni.model_executor.stage_input_processors import joyai_vl_interaction as ref
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ASR = ref.__name__ + ".asr_to_joyai"
TALKER = ref.__name__ + ".joyai_action_to_tts"
FINISH = sentence.JOYAI_TTS_FINISH_ON_NEXT_STOP_KEY


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _fence(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("legacy JoyAI processor called")

    for name, fn in vars(ref).items():
        if inspect.isfunction(fn) and fn.__module__ == ref.__name__:
            monkeypatch.setattr(ref, name, reject)


def _model():
    talker = SimpleNamespace(spk_id={"vivian": 1, "ryan": 2}, codec_language_id={"chinese": 1}, spk_is_dialect={})
    return SimpleNamespace(hf_config=SimpleNamespace(talker_config=talker))


class _Tokenizer:
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is True
        return list(range(len(text) + 8))


def _tokenizer(monkeypatch, tok):
    monkeypatch.setattr(ref, "cached_tokenizer_from_config", lambda config: tok)
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda config: tok)


@pytest.mark.asyncio
@pytest.mark.parametrize("asr", [False, True])
@pytest.mark.parametrize("duplex", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_joyai_deploy_and_native_input_callbacks(native, monkeypatch, asr, duplex, streaming):
    family = "joyai_vl_interaction" + ("_asr" if asr else "")
    file = family + ("_duplex" if duplex else "") + ".yaml"
    stages, transfer = _stages(family, streaming, file)
    talker = 2 if asr else 1
    assert physical_edges(stages).workers == ((talker, talker + 1, streaming),)
    _tokenizer(monkeypatch, _Tokenizer())
    configs = _project(stages, transfer)
    configs[talker].model_config.hf_config = _model().hf_config
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        assert all(plane.coverage()["endpoint"] is None for plane in planes[:talker])
        _fence(monkeypatch)
        context = SimpleNamespace(enabled=streaming, bridge_states={})
        edges = [(talker, TALKER)] + ([(1, ASR)] if asr else [])
        for stage, path in edges:
            metadata = pools[stage].stage_client
            op = metadata.custom_process_input_func
            assert op.__name__ == path.rsplit(".", 1)[-1]
            before = native.engine_edge_counts()[path]
            output = StageEngineCoreClientBase.process_engine_inputs(
                metadata, configs[stage], [_source("</response> yes")], None, context
            )
            assert output and context.bridge_states == {}
            assert native.engine_edge_counts()[path]["succeeded"] == before["succeeded"] + 1


@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("mm", [False, True])
def test_plain_prompt_headers_visual_order_and_broadcast(native, monkeypatch, scalar, mm):
    sources = [_source("unused", cumulative_text="language EN<asr_text>x<asr_text> a\x1cb </asr_text>c"), _source("  ")]
    item = _prompt(
        joyai_system_prompt=["override"],
        joyai_delegation_context="not in bare visual prompt",
        deferred_multi_modal_data={"image": [object(), object()], "video": [object()], "audio": [1]},
    )
    item.update(cache_salt="", mm_processor_kwargs={"fps": 12})
    prompt = item if scalar else [item]
    expected = ref.asr_to_joyai(sources, prompt, mm)
    _fence(monkeypatch)
    actual = resolve_input_processor(ASR)(sources, prompt, mm)
    assert actual == expected
    assert "a b c" in actual[0]["prompt"]
    assert "not in bare visual prompt" not in actual[0]["prompt"]


class _Processor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        self.calls.append(copy.deepcopy(messages))
        return repr(messages)

    def tokenizer(self, *, text):
        return {"input_ids": [list(text[0])]}


def _processor(monkeypatch, processor):
    monkeypatch.setattr(ref, "cached_processor_from_config", lambda config: processor)
    monkeypatch.setattr("vllm.transformers_utils.processor.cached_processor_from_config", lambda config: processor)


def _context(budget, working=False):
    context = {
        "system": "pinned system",
        "history": [
            {"role": "user", "content": "old", "_item_key": "u"},
            {"role": "assistant", "content": "answer", "_item_key": "a"},
            {"role": "user", "content": "recent", "_item_key": "r"},
        ],
        "summary": "summary to drop " * 24,
        "instruction": "standing",
        "visual_summaries": ["first scene " * 17, "second scene " * 9],
    }
    if working:
        context["working_messages"] = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "<1.0 seconds>"}, {"type": "image"}],
                "_query_key": "u",
                "_history_anchors": ["u"],
            },
            {"role": "assistant", "content": "response", "_response_item_id": "a"},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}], "_current": True},
        ]
    item = _prompt(
        joyai_prompt_context=context,
        joyai_prompt_budget=budget,
        joyai_image_token_counts=[43, 33, 27],
        joyai_delegation_context="pinned delegation",
        deferred_multi_modal_data={"image": ["first", "second", "last"], "video": ["discard"]},
    )
    return item


def _attempt(op, source, prompt):
    try:
        return op([source], prompt, True)
    except OmniClientError as exc:
        return exc.status_code, str(exc)


@pytest.mark.parametrize("working", [True, False])
def test_exact_eviction_trace_rebudgets_history_without_mutating_inputs(native, monkeypatch, working):
    source = _source("language Chinese<asr_text>this question")
    rng = random.Random(741)
    budgets = [1, 200, 260, 315, 460, 530, 645, 890, 1100, 2000, 10**60] + [rng.randint(255, 1750) for _ in range(40)]
    cases = []
    for limit in budgets:
        item = _context(limit, working)
        original = copy.deepcopy(item)
        processor = _Processor()
        _processor(monkeypatch, processor)
        result = _attempt(ref.asr_to_joyai, source, item)
        assert item == original
        cases.append((item, result, processor.calls))
    op = resolve_input_processor(ASR)
    sizes = set()
    restores = 0
    _fence(monkeypatch)
    for item, expected, trace in cases:
        processor = _Processor()
        _processor(monkeypatch, processor)
        original = copy.deepcopy(item)
        actual = _attempt(op, source, item)
        assert actual == expected and processor.calls == trace and original == item
        if isinstance(actual, tuple):
            assert actual[0] == 400 and "budget" in actual[1]
            sizes.add(0)
            continue
        body = actual[0]["prompt"]
        assert all(value in body for value in ["pinned system", "standing", "pinned delegation", "this question"])
        visuals = actual[0]["multi_modal_data"]
        assert set(visuals) == {"image"} and visuals["image"][-1] == "last"
        sizes.add(len(visuals["image"]))
        if any("recent" not in repr(snapshot) for snapshot in trace) and "recent" in body:
            restores += 1
    assert {0, 1, 2, 3}.issubset(sizes)
    assert restores


@pytest.mark.parametrize(
    "bad",
    [
        {"joyai_prompt_context": None},
        {"joyai_prompt_context": {}},
        {"joyai_prompt_context": {"system": "s", "history": [None]}},
        {"joyai_prompt_context": {"system": "s", "history": [], "working_messages": []}},
        {"joyai_prompt_context": {"system": "s", "history": [], "visual_summaries": [2]}},
        {"joyai_prompt_context": {"system": "s", "history": [{"content": "text", "role": "other"}]}},
        {"joyai_prompt_context": {"system": "s", "history": [], "instruction": None}},
        {"joyai_prompt_budget": 0},
        {"joyai_prompt_budget": True},
        {"joyai_prompt_budget": "512"},
        {"joyai_image_token_counts": [1, True, 3]},
        {"joyai_image_token_counts": [1, -1, 3]},
        {"joyai_image_token_counts": [2]},
        {"joyai_image_token_counts": None},
        {"joyai_delegation_context": 3},
    ],
)
def test_invalid_context_is_client_error_before_processor_lookup(native, monkeypatch, bad):
    request = _context(600)
    request["additional_information"].update(bad)
    source = _source()
    expected = _attempt(ref.asr_to_joyai, source, request)
    _fence(monkeypatch)
    monkeypatch.setattr(
        "vllm.transformers_utils.processor.cached_processor_from_config", lambda *a: pytest.fail("unexpected processor")
    )
    assert _attempt(resolve_input_processor(ASR), source, request) == expected
    assert expected[0] == 400


@pytest.mark.parametrize(
    "action",
    [
        "</response> hello",
        "</silence>",
        "",
        " raw   text  ",
        "</response> working. </delegation>hidden prompt",
        "</response> 你好\n</silence>",
        "</delegation>ask",
        "</response> x <1.0 seconds>",
    ],
)
@pytest.mark.parametrize(
    "partial,close,finish", [(False, False, False), (True, False, False), (True, False, True), (True, True, True)]
)
def test_speech_and_close_match_reference_metadata_and_model_layout(
    native, monkeypatch, action, partial, close, finish
):
    _tokenizer(monkeypatch, _Tokenizer())
    model = _model()
    prompt = _prompt(
        speaker=["Ryan"],
        tts_speaker=["  ViviAn  "],
        language="Chinese",
        tts_language=[],
        tts_instruct="read slowly",
        tts_task_type="Base",
    )
    if partial:
        sentence.mark_talker_prompt_flags(SimpleNamespace(prompt=prompt), close_only=close, finish_on_next_stop=finish)
    outputs = [_source("unused", cumulative_text=action)] if action else [_source("")]
    expected = ref.joyai_action_to_tts(outputs, prompt, target_model_config=model)
    _fence(monkeypatch)
    actual = resolve_input_processor(TALKER)(outputs, prompt, target_model_config=model)
    assert actual == expected
    if not actual:
        return
    row = actual[0]
    info = row["additional_information"]
    assert row["model_intermediate_buffer"] is not info
    assert all(row["model_intermediate_buffer"][key] is value for key, value in info.items())
    assert info["task_type"] == ["CustomVoice"]
    if partial and not close:
        assert info["meta"].get(FINISH, False) is finish
        assert info["embed"]["prefill"] == [] and info["hidden_states"]["trailing_text"] == []
    else:
        assert not {"meta", "embed", "hidden_states"}.intersection(info)


@pytest.mark.parametrize(
    "issue,error",
    [
        ("speaker", OmniClientError),
        ("talker", ValueError),
        ("tokenizer", ValueError),
        ("blank", OmniClientError),
    ],
)
def test_talker_client_and_deployment_errors_preserve_type(native, monkeypatch, issue, error):
    _tokenizer(monkeypatch, None if issue == "tokenizer" else _Tokenizer())
    prompt = _prompt(tts_speaker={"speaker": "other", "blank": " "}.get(issue, "Vivian"))
    config = _model()
    if issue == "talker":
        config.hf_config.talker_config = None
    before = native.engine_edge_counts()[TALKER]
    with pytest.raises(error) as expected:
        ref.joyai_action_to_tts([_source()], prompt, target_model_config=config)
    _fence(monkeypatch)
    with pytest.raises(error) as actual:
        resolve_input_processor(TALKER)([_source()], prompt, target_model_config=config)
    assert str(actual.value) == str(expected.value)
    assert native.engine_edge_counts()[TALKER]["errors"] == before["errors"] + 1


def test_late_callback_must_not_publish_a_replaced_sentence(native, monkeypatch):
    request = SimpleNamespace(prompt=_prompt())
    sentence.mark_talker_prompt_flags(request, close_only=False)

    class Reenter:
        def encode(self, text, **kw):
            sentence.mark_talker_prompt_flags(request, close_only=True)
            return list(range(32))

    _tokenizer(monkeypatch, Reenter())
    op = resolve_input_processor(TALKER)
    with pytest.raises(RuntimeError, match="stale JoyAI"):
        op([_source("first")], request.prompt, target_model_config=_model())
    assert op([object()], request.prompt, target_model_config=_model())[0]["prompt_token_ids"] == [0]


def test_codec_and_receiver_keep_explicit_empty_sentence_resets(native, monkeypatch):
    # JoyAI's first handoff is engine-owned. Also verify these exact buffers
    # survive native wire encoding and AR accumulation when replayed.
    _tokenizer(monkeypatch, _Tokenizer())
    request = SimpleNamespace(prompt=_prompt())
    sentence.mark_talker_prompt_flags(request, close_only=False, finish_on_next_stop=True)
    row = resolve_input_processor(TALKER)(
        [sentence.SentenceTtsOutput("r", "second")], request.prompt, target_model_config=_model()
    )[0]
    decoded = native.decode_payload(native.encode_payload(row["model_intermediate_buffer"]))
    rx = native.Receiver(1, True, "ar", False, False)
    rx.register("r", "s")
    prior = {"embed": {"prefill": torch.ones(2, 2)}, "hidden_states": {"trailing_text": torch.ones(2, 2)}}
    rx.finish(*_claim(rx, 0), prior)
    rx.drain()
    rx.pop("r")
    rx.finish(*_claim(rx, 1), decoded)
    assert not rx.drain()[-1]
    handoff = rx.pop("r")
    assert handoff["embed"]["prefill"] == []
    assert handoff["hidden_states"]["trailing_text"] == []
    assert handoff["meta"][FINISH]

    # The actual next edge is the Talker worker's code2wav signal.
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        peer = native.ShmBackend(scope, 1, True)
        stack.callback(peer.close)
        plane = _plane(_configuration(0, scope), stack)
        work = _request()
        work.model_intermediate_buffer = row["model_intermediate_buffer"]
        plane.register_request(work)
        plane.request_terminal({"r"})
        plane.drain_outputs()
        status, data, error = peer.claim("s_0_0")
        assert status == "claimed", error
        packet = native.decode_payload(data)
        assert packet["meta"]["finished"] and packet["meta"][FINISH]


@pytest.mark.parametrize("path", [TALKER, ASR])
@pytest.mark.parametrize("mutation", ["epoch", "turn", "metadata", "speaker_or_budget"])
def test_real_model_callbacks_invalidate_old_prompt_ownership(native, monkeypatch, path, mutation):
    prompt = _context(2000)
    info = prompt["additional_information"]
    info["tts_speaker"] = ["Vivian"]
    duplex = {"epoch": 1, "turn_id": 2}
    context = SimpleNamespace(enabled=True, bridge_states={"duplex": duplex})

    def change():
        if mutation == "epoch":
            duplex["epoch"] = 2
        elif mutation == "turn":
            duplex["turn_id"] = 3
        elif mutation == "metadata":
            prompt["additional_information"] = info.copy()
        elif path == TALKER:
            info["tts_speaker"][0] = "Ryan"
        else:
            info["joyai_prompt_budget"] = 1

    class Tokenizer(_Tokenizer):
        def encode(self, text, add_special_tokens):
            change()
            return super().encode(text, add_special_tokens)

    class Processor(_Processor):
        def apply_chat_template(self, *args, **kwargs):
            change()
            return super().apply_chat_template(*args, **kwargs)

    _processor(monkeypatch, Processor())
    _tokenizer(monkeypatch, Tokenizer())
    with pytest.raises(RuntimeError, match="stale"):
        resolve_input_processor(path)([_source("answer")], prompt, path == ASR, context, target_model_config=_model())


def test_spoken_batch_preserves_prompts_on_both_sides_of_silence(native, monkeypatch):
    _tokenizer(monkeypatch, _Tokenizer())
    prompts = [_prompt(tts_speaker=s) for s in ("Vivian", "invalid", "Ryan")]
    sources = [_source(text, request=str(i)) for i, text in enumerate(["first", "</silence>", "second"])]
    actual = resolve_input_processor(TALKER)(sources, prompts, target_model_config=_model())
    assert [(x["additional_information"]["speaker"], x["additional_information"]["text"]) for x in actual] == [
        (["Vivian"], ["first"]),
        (["Ryan"], ["second"]),
    ]


@pytest.mark.parametrize("field,bad", [("multimodal", False), ("session", "turn")])
def test_joyai_source_requires_visual_role_and_shared_session(native, field, bad):
    family = "joyai_vl_interaction"
    stages, transfer = _stages(family, True, family + "_duplex.yaml")
    graph = _project(stages, transfer)[0].model_config.stage_connector_config[TOPOLOGY]
    graph[0][field] = bad
    with pytest.raises(ValueError):
        native.StageRoute.physical_edges(graph)


@pytest.mark.parametrize("field,remove", [("tts_speaker", False), ("tts_instruct", False), ("tts_instruct", True)])
def test_model_callback_distinguishes_missing_override_from_explicit_none(native, monkeypatch, field, remove):
    # The first list item is an actual override even when it is None.
    prompt = _prompt(speaker="Ryan")
    info = prompt["additional_information"]
    if remove:
        info[field] = [None]

    class Tokenizer(_Tokenizer):
        def encode(self, text, add_special_tokens):
            if remove:
                info.pop(field, None)
            else:
                info[field] = [None]
            return super().encode(text, add_special_tokens)

    submit = resolve_input_processor(TALKER)
    _tokenizer(monkeypatch, Tokenizer())
    with pytest.raises(RuntimeError, match="stale JoyAI"):
        submit([_source("yes")], prompt, target_model_config=_model())

    _tokenizer(monkeypatch, _Tokenizer())
    if field == "tts_speaker":
        with pytest.raises(ValueError, match="speaker"):
            submit([_source("yes")], prompt, target_model_config=_model())
    else:
        row = submit([_source("yes")], prompt, target_model_config=_model())[0]
        assert row["additional_information"]["instruct"] == ["" if remove else "None"]
