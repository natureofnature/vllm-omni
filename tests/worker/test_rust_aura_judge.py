# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real request memo and native prompt/verdict parity for both AURA judges."""

import gc
import weakref
from contextlib import ExitStack
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch

from tests.engine.duplex.test_response_judge import (
    _asr,
    _ChatTokenizer,
    _judge_pooled,
    _judge_text,
    _LayaTokenizer,
    _model_config,
    _owner,
)
from tests.model_executor.models.aura_omni.duplex.test_response_judge_stage import _judged_plugin
from tests.worker.test_rust_aura_bridge import _duplex, _model, _prompt
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.distributed.omni_connectors.utils.topology import physical_edges
from vllm_omni.engine.duplex import response_judge as rj
from vllm_omni.model_executor.models.aura_omni.duplex import history, tools_utils
from vllm_omni.model_executor.stage_input_processors import aura_omni as ref
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
BEFORE = ref.__name__ + ".asr2judge"
AFTER = ref.__name__ + ".judge2aura"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr(history, "_STORE", {})
    return pytest.importorskip("_omni_shm")


def _fence(monkeypatch):
    def reject(*a, **kw):
        pytest.fail("legacy judge called")

    for name in ("asr2judge", "judge2aura", "asr2aura", "_judge_transcript"):
        monkeypatch.setattr(ref, name, reject)
    for fmt in rj._FORMATS:
        monkeypatch.setitem(rj._FORMATS, fmt, (reject, reject))


@pytest.mark.asyncio
@pytest.mark.parametrize("file", ["aura_omni_judged.yaml", "aura_omni_judged_laya.yaml"])
@pytest.mark.parametrize("streaming", [False, True])
async def test_judge_deploy_has_three_native_engine_edges(native, monkeypatch, file, streaming):
    stages, transfer = _stages("aura_omni_judged", streaming, file)
    assert physical_edges(stages).workers == ((3, 4, streaming),)
    with ExitStack() as stack:
        planes, pools = _open(stages, _project(stages, transfer), stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        for plane in planes[:3]:
            assert plane.coverage()["endpoint"] is None and not plane.pumps_alive()
        for i, path in ((1, BEFORE), (2, AFTER)):
            assert pools[i].stage_client.custom_process_input_func.path == path


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"system_prompt": "rules", "user_template": "u: {{x}} {transcript!r}"},
        {"format": "laya"},
        {
            "format": "laya",
            "question_type": "score",
            "max_len": 34,
            "head_max_len": 11,
            "instructions": "a [MASK] b " * 41,
            "options": {"a": "x [MASK] y " * 23, "b": "", "c": None},
        },
        {"format": "laya", "question_type": "noul", "max_len": 4, "state_template": "[MASK]{transcript}"},
    ],
)
def test_prompt_layout_mapping_views_and_decoder_preservation(native, monkeypatch, options):
    tokenizer = _LayaTokenizer() if options.get("format") == "laya" else _ChatTokenizer()
    config = _model_config(options, tokenizer, monkeypatch)
    prompts = [MappingProxyType(_prompt(is_speech=True)), _prompt(is_speech=False)]
    sources = [_asr("r", "language EN<asr_text> answer [MASK] me"), _asr("s", "ignored")]
    expected = ref.asr2judge(sources, prompts, False, _owner(), target_model_config=config)
    _fence(monkeypatch)
    owner = _owner()
    owner.source_token_decoder = object()
    actual = resolve_input_processor(BEFORE)(sources, prompts, False, owner, target_model_config=config)
    assert actual == expected
    turn = rj._owned_turn("r", owner)
    assert turn.evaluate is native.aura_judge_verdict
    assert turn.transcript == "answer [MASK] me" and turn.source_output is sources[0]
    assert turn.source_token_decoder is owner.source_token_decoder
    assert not rj._owned_turn("s", owner).transcript


@pytest.mark.parametrize(
    "text,label",
    [
        ("NO", "NO"),
        ("no。", "NO"),
        (" NO! ", "NO"),
        ("NO$", "NO"),
        ("NO+", "NO"),
        ("NO way", "NO"),
        ("", "NO"),
        ("\x1cNo\x1e", "no"),
        ("否！", "否"),
        ("Ä", ""),
        ("“no”", "no"),
        ("ß。", "SS"),
    ],
)
def test_chat_verdict_uses_exact_label_and_unicode_punctuation(native, monkeypatch, text, label):
    spec = rj.JudgeSpec("chat_yes_no", {"reject_label": label})
    answer = _judge_text("r", text)
    expected = rj._chat_rejects(spec, answer)
    _fence(monkeypatch)
    assert native.aura_judge_verdict(spec, answer) is expected
    answer.outputs[0].cumulative_text = "  "
    assert not native.aura_judge_verdict(spec, answer)


@pytest.mark.parametrize(
    "values",
    [
        torch.tensor([1.0, 1.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([[0.0, 1.0]]),
        torch.zeros(3),
        torch.tensor([[1.0], [8.0]]),
        torch.tensor([[[0.0, 1.0]]]),
        torch.tensor([float("nan"), 7]),
        torch.tensor([-float("inf"), 7]),
        torch.tensor([0.0, 1e100], dtype=torch.float64),
        torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        torch.tensor([-1, 2]),
        torch.tensor([False, True]),
        torch.tensor([1 + 2j, 3j]),
        np.array([-0.00001, 0.0]),
    ],
)
@pytest.mark.parametrize("carrier", ["data", "pooled", "nested", "mm", "nested_mm", "ambiguous"])
def test_laya_exact_float32_softmax_and_all_carriers(native, monkeypatch, values, carrier):
    answer = _judge_text("r", "NO")
    row = answer.outputs[0]
    if carrier == "data":
        answer.outputs = SimpleNamespace(data=values)
    elif carrier == "pooled":
        answer.pooling_output = values
    elif carrier == "nested":
        row.pooling_output = values
    elif carrier == "ambiguous":
        row.multimodal_output = {"a": values, "b": values}
    else:
        dest = answer if carrier == "mm" else row
        dest.multimodal_output = MappingProxyType({"class": values, "metadata": "ignored"})
    spec = rj.JudgeSpec("laya", {})
    expected = rj._option_scores_reject(spec, answer)
    _fence(monkeypatch)
    assert native.aura_judge_verdict(spec, answer) is expected


@pytest.mark.parametrize("keys", [["a", "b"], ["b", "b"], "c"])
def test_order_and_duplicate_reply_keys_at_threshold(native, keys):
    answer = _judge_pooled("r", [0.2, 0.2, 0.7])
    probs = answer.outputs.data.float().softmax(-1).tolist()
    threshold = sum(probs["abc".index(k)] for k in keys)
    for target in [threshold, np.nextafter(threshold, 1.0)]:
        spec = rj.JudgeSpec("laya", {"options": dict.fromkeys("abc"), "reply_option": keys, "threshold": target})
        assert native.aura_judge_verdict(spec, answer) is rj._option_scores_reject(spec, answer)


def _run(config, owner, sources, prompts=None):
    return resolve_input_processor(BEFORE)(sources, prompts, False, owner, target_model_config=config)


def _forward(owner, answers, prompts=None):
    return resolve_input_processor(AFTER)(answers, prompts, True, owner, target_model_config=_model(1))


def test_single_memo_across_plugin_and_forwarder_and_late_outputs(native, monkeypatch):
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    owner = _owner()
    _fence(monkeypatch)
    _run(config, owner, [_asr("r", "question")])
    plugin = _judged_plugin()
    before = native.aura_judge_counts()
    no, yes = _judge_text("r", "NO"), _judge_text("r", "YES")
    kw = dict(stage_id=1, segment_finished=True, streaming_context=owner, output=no)
    assert plugin.release_concurrent_turn_requests(context=None, **kw)
    no.outputs[0].text = "YES"
    decision = plugin.decide_output(final_stage_id=4, segment_token_ids=(), segment_output_metadata={}, **kw)
    assert decision.metadata["listen_source"] == "response_judge"
    for _ in range(2):
        assert _forward(owner, [no]) == []
    assert native.aura_judge_counts()["attempts"] == before["attempts"] + 1
    for answer in (yes, no):
        assert "question" in _forward(owner, [answer])[0]["prompt"]
    delta = {k: v - before[k] for k, v in native.aura_judge_counts().items()}
    assert delta == {"attempts": 3, "rejected": 1, "errors": 0}


def test_judged_rows_keep_their_own_prompt_after_leading_rejection(native, monkeypatch):
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    owner = _owner()
    prompts = [_duplex("left"), _duplex("right")]
    left, right = (np.ones(3), {"fps": 1}), (np.ones(4), {"fps": 2})
    for prompt, clip in zip(prompts, (left, right), strict=True):
        prompt["multi_modal_data"] = {"video": [clip]}
    sources = [_asr("x", "reject"), _asr("y", "correct")]
    expected = ref.asr2aura(sources[1:], prompts[1:], True, target_model_config=_model(1))
    history.drop_session_history("right")
    _fence(monkeypatch)
    _run(config, owner, sources, prompts)
    actual = _forward(owner, [_judge_text("x", "NO"), _judge_text("y", "YES")], prompts)
    assert actual == expected
    assert actual[0]["multi_modal_data"]["video"][0] is right
    assert list(history._STORE) == ["right"] and history._STORE["right"].pending_user == "correct"


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_control_turns_never_cross_into_native_even_after_memo_hit(native, monkeypatch, backend):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", backend)
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    owner = _owner()
    ref.asr2judge([_asr("r", "question")], None, False, owner, target_model_config=config)
    turn = rj._owned_turn("r", owner)
    assert turn.evaluate is None
    output = _judge_text("r", "NO")
    assert rj.judge_rejects(output, owner)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    for evaluate in (None, lambda s, o: False):
        turn.evaluate = evaluate
        with pytest.raises(RuntimeError, match="native response judge"):
            rj.judge_rejects(output, owner)
        with pytest.raises(RuntimeError, match="native response judge"):
            _forward(owner, [output])


def test_broken_answer_is_logged_counted_and_memoized(native, monkeypatch):
    class Error:
        request_id = "r"

        @property
        def outputs(self):
            raise ValueError("broken")

    _fence(monkeypatch)
    owner = _owner()
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    _run(config, owner, [_asr("r", "question")])
    before = native.aura_judge_counts()
    logs = []
    monkeypatch.setattr(rj.logger, "exception", lambda *msg: logs.append(msg))
    answer = Error()
    assert not rj.judge_rejects(answer, owner)
    assert len(_forward(owner, [answer])) == 1
    after = native.aura_judge_counts()
    assert after["errors"] == before["errors"] + 1 and len(logs) == 1


def test_failed_batch_rollback_replacement_and_weak_lifetime(native, monkeypatch):
    class Tokenizer(_ChatTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if "bad" in messages[1]["content"]:
                raise ValueError("bad prompt")
            return super().apply_chat_template(messages, **kwargs)

    owner = _owner()
    config = _model_config({}, Tokenizer(), monkeypatch)
    _fence(monkeypatch)
    with pytest.raises(ValueError, match="bad prompt"):
        _run(config, owner, [_asr("r", "ok"), _asr("s", "bad")])
    assert owner.bridge_states == {}
    with pytest.raises(RuntimeError, match="request-owned"):
        _run(config, None, [_asr("r", "x")])
    _run(config, owner, [_asr("r", "first")])
    old = weakref.ref(rj._owned_turn("r", owner))
    with pytest.raises(ValueError, match="bad prompt"):
        _run(config, owner, [_asr("r", "bad")])
    assert rj._owned_turn("r", owner) is old()
    _run(config, owner, [_asr("r", "second")])
    gc.collect()
    assert old() is None
    current = weakref.ref(rj._owned_turn("r", owner))
    owner.bridge_states.clear()
    gc.collect()
    assert current() is None
    with pytest.raises(RuntimeError, match="no ASR output"):
        _forward(owner, [_judge_text("r", "YES")])


@pytest.mark.parametrize("action", ["prompt", "render", "fail", "swap", "clear"])
def test_reentrant_turn_change_or_model_error_fences_work(native, monkeypatch, action):
    owner = _owner()
    owner.source_token_decoder = object()
    original = owner.source_token_decoder
    calls = []

    def replace():
        calls.append(1)
        if len(calls) == 1:
            _run(config, owner, [_asr("r", "new")])

    class Tokenizer(_ChatTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            if action == "prompt":
                replace()
            return super().apply_chat_template(messages, **kwargs)

    config = _model_config({}, Tokenizer(), monkeypatch)
    if action == "prompt":
        with pytest.raises(RuntimeError, match="stale"):
            _run(config, owner, [_asr("r", "old")])
        assert rj._owned_turn("r", owner).transcript == "new"
        return
    _run(config, owner, [_asr("r", "old")])
    assert rj._owned_turn("r", owner).source_token_decoder is original
    decoder = owner.source_token_decoder = object()

    def render(*args):
        assert owner.source_token_decoder is decoder
        if action == "fail":
            raise RuntimeError("render failed")
        if action == "swap":
            owner.bridge_states["response_judge"] = owner.bridge_states["response_judge"].copy()
        elif action == "clear":
            owner.bridge_states.pop("response_judge")
        else:
            replace()
        return ""

    monkeypatch.setattr(tools_utils, "build_tools_block", render)
    with pytest.raises(RuntimeError, match="stale|render failed"):
        _forward(owner, [_judge_text("r", "YES")], _duplex())
    assert owner.source_token_decoder is decoder and not history._STORE


@pytest.mark.parametrize("singleton", [False, True])
def test_vision_only_prompt_broadcast_avoids_judging_asr_noise(native, monkeypatch, singleton):
    owner = _owner()
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    _fence(monkeypatch)
    before = native.aura_judge_counts()
    prompt = _prompt(is_speech=False, aura_system_prompt="scene")
    item = [prompt] if singleton else prompt
    _run(config, owner, [_asr("r", "NOISE-A"), _asr("s", "NOISE-B")], item)
    answers = [_judge_text(key, "NO") for key in ("r", "s")]
    assert not rj.judge_rejects(answers[1], owner)
    actual = _forward(owner, answers, item)
    assert len(actual) == 2
    assert all("NOISE-" not in row["prompt"] and "scene" in row["prompt"] for row in actual)
    assert native.aura_judge_counts() == before


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("reject_heard", [False, True])
def test_judge_forwards_only_the_recorded_transcript_and_matching_prompt(native, monkeypatch, reverse, reject_heard):
    owner = _owner()
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    _fence(monkeypatch)
    vision = _asr("v", "NOISE")
    heard = _asr("h", "language English<asr_text>first question")
    items = [
        (vision, _duplex("visual", is_speech=False), "NO"),
        (heard, _duplex("heard"), "NO" if reject_heard else "YES"),
    ]
    if reverse:
        items.reverse()
    prompts = [p for _, p, _ in items]
    _run(config, owner, [source for source, _, _ in items], prompts)
    heard.outputs[0].text = "changed question"
    vision.outputs[0].text = "changed noise"
    prompts[1 if reverse else 0]["additional_information"]["is_speech"] = True
    outputs = [_judge_text(source.request_id, label) for source, _, label in items]
    rows = _forward(owner, outputs, prompts)
    requests = [row["additional_information"]["session_id"] for row in rows]
    expected = ["visual", "heard"] if not reject_heard else ["visual"]
    assert requests == (expected[::-1] if reverse else expected)
    assert all("changed" not in row["prompt"] for row in rows)
    assert history._STORE["visual"].pending_user == ""
    if reject_heard:
        assert "heard" not in history._STORE
    else:
        assert history._STORE["heard"].pending_user == "first question"


def test_accepted_transcript_survives_reused_completion_object(native, monkeypatch):
    owner = _owner()
    config = _model_config({}, _ChatTokenizer(), monkeypatch)
    source = _asr("r", "first question")
    _run(config, owner, [source])
    source.outputs[0].text = "changed question"
    response = _forward(owner, [_judge_text("r", "YES")])[0]["prompt"]
    assert "first question" in response and "changed question" not in response
