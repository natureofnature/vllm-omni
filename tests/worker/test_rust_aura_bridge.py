# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""AURA engine edges keep model primitives and duplex history ownership."""

import gc
import inspect
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from tests.worker.test_rust_fish_bridge import _Tokenizer
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.distributed.omni_connectors.utils.topology import physical_edges
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.model_executor.models.aura_omni import control_tokens as tokens
from vllm_omni.model_executor.models.aura_omni.duplex import history, tools_utils
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.model_executor.stage_input_processors import aura_omni as ref
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ASR = f"{ref.__name__}.asr2aura"
SPEECH = f"{ref.__name__}.aura2tts"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    monkeypatch.setattr(history, "_STORE", {})
    monkeypatch.setattr(ref, "_qwen3_tts_prompt_len_cache", None)
    return pytest.importorskip("_omni_shm")


def _source(text="Hello", request="r", ids=None, **attrs):
    row = SimpleNamespace(text=text, cumulative_token_ids=ids, **attrs)
    return SimpleNamespace(request_id=request, outputs=[row])


def _prompt(**info):
    return {"additional_information": info}


def _duplex(sid="s", **info):
    return _prompt(session_id=sid, aura_duplex=True, **info)


def _model(limit=None, *, language_only=False):
    return SimpleNamespace(
        multimodal_config=SimpleNamespace(
            limit_per_prompt={"video": SimpleNamespace(count=limit)},
            language_model_only=language_only,
            get_limit_per_prompt=lambda _: 0 if language_only else limit,
        )
    )


def _fence(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("legacy AURA processor called")

    for name, func in vars(ref).items():
        if inspect.isfunction(func) and func.__module__ == ref.__name__:
            monkeypatch.setattr(ref, name, reject)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file,override,modes",
    [
        ("aura_omni.yaml", True, (True,) * 4),
        ("aura_omni.yaml", False, (False,) * 4),
        ("aura_omni_v2.yaml", None, (False, False, True, True)),
    ],
)
async def test_real_metadata_projects_model_config_and_native_engine_edges(native, monkeypatch, file, override, modes):
    stages, transfer = _stages("aura_omni", override, file)
    assert tuple(stage.connector_config.async_chunk for stage in stages) == modes
    assert physical_edges(stages).workers == ((2, 3, modes[-1]),)
    configs = _project(stages, transfer)
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools, local_stages=stages)
        assert all(p.coverage()["endpoint"] is None and not p.pumps_alive() for p in planes[:2])
        assert [p.coverage()["topology"]["role"] for p in planes] == ["none", "none", "sender", "receiver"]
        for stage, path in [(1, ASR), (2, SPEECH)]:
            callback = pools[stage].stage_client.custom_process_input_func
            assert callback.__name__ == path.rsplit(".", 1)[1]
            assert ("target_model_config" in inspect.signature(callback).parameters) == (stage == 1)
        configs[1].model_config.multimodal_config = _model(1).multimodal_config
        _fence(monkeypatch)
        context = SimpleNamespace(enabled=True, bridge_states={"duplex": {"session_id": "s", "turn_id": 17}})
        before = native.engine_edge_counts()
        prompts = StageEngineCoreClientBase.process_engine_inputs(
            pools[1].stage_client,
            configs[1],
            [_source("language en<asr_text>ready")],
            _duplex(tts_task_type="CustomVoice", tts_pass_token_ids=True),
            context,
        )
        owner = history.get_or_create_session_history("s")
        assert owner.max_video_rounds == 1 and owner.pending_user == "ready"
        inputs = StageEngineCoreClientBase.process_engine_inputs(
            pools[2].stage_client, configs[2], [_source("<|respond|>done", ids=[12])], prompts, context
        )
        assert inputs[0]["additional_information"][PRECOMPUTED_TEXT_IDS_KEY][0][3] == 12
        assert context.bridge_states == {"duplex": {"session_id": "s", "turn_id": 17}}
        assert owner.pending_user == "ready" and not owner.messages
        after = native.engine_edge_counts()
        for path in [ASR, SPEECH]:
            assert after[path]["succeeded"] == before[path]["succeeded"] + 1
            assert after[path]["errors"] == before[path]["errors"]


@pytest.mark.parametrize("limit", [None, 0, 1, 44, 45, 50])
@pytest.mark.parametrize("current,follow", [(True, False), (False, False), (False, True)])
def test_history_and_clips_match_python_multimodal_prompt(native, monkeypatch, limit, current, follow):
    clips = [(np.arange(3) + index, {"fps": 5}) for index in range(46)]

    def seed():
        history.drop_session_history("s")
        original = history.get_or_create_session_history("s")
        for index, video in enumerate(clips[:-1]):
            original.begin_user_turn("read" if index % 2 else "", video=video)
            original.commit_turn("<|respond|>answer" if index % 2 else "<|silent|>")
        if follow:
            original.append_tool_response("result")
        return original

    prompt = _duplex(
        aura_two_token=True,
        aura_tool_followup=follow,
        aura_tools=[{"name": "image"}],
        aura_system_prompt=["系统"],
        deferred_multi_modal_data={"video": clips[-1:]} if current else {},
    )
    prompt.update(multi_modal_data={"image": "picture", "audio": "ignored"}, mm_processor_kwargs={"fps": 5})
    sources = [_source("language Chinese<asr_text>请回答")]
    model = _model(limit)
    expected = seed()
    compare = ref.asr2aura(sources, prompt, True, target_model_config=model)
    original = seed()
    _fence(monkeypatch)
    actual = resolve_input_processor(ASR)(sources, prompt, True, target_model_config=model)
    assert actual == compare
    assert history.get_or_create_session_history("s") is original
    assert original.messages == expected.messages and original.pending_user == expected.pending_user
    assert original.pending_video is expected.pending_video
    assert original.max_video_rounds == expected.max_video_rounds
    assert original.video_rounds_to_remove == expected.video_rounds_to_remove
    assert actual[0]["mm_processor_kwargs"] is prompt["mm_processor_kwargs"]
    for a, b in zip(
        actual[0]["multi_modal_data"].get("video", []), compare[0]["multi_modal_data"].get("video", []), strict=True
    ):
        assert a is b


def test_legacy_pairing_shared_owners_and_chatml_variants(native, monkeypatch):
    sources = [
        _source("ignored", request="a", cumulative_text="language EN abc def"),
        _source("", request="b", cumulative_text=" hello"),
        _source(None, request="c", multimodal_output={"asr_text": ["Third"]}),
        SimpleNamespace(text="raw"),
        _source("again", request="a"),
    ]
    prompts = [
        _duplex("unused"),
        _prompt(aura_session_id="s", aura_duplex=True, aura_system_prompt=[None]),
        _duplex("s"),
        _prompt(is_speech=False),
        _prompt(is_speech=0),
    ]
    expected = ref.asr2aura(sources, prompts, False, target_model_config=_model(50, language_only=True))
    history.drop_session_history("s")
    _fence(monkeypatch)
    actual = resolve_input_processor(ASR)(sources, prompts, False, target_model_config=_model(50, language_only=True))
    assert actual == expected
    assert history._STORE["s"].pending_user == "Third"
    assert history._STORE["s"].max_video_rounds == 0
    assert "unused" not in history._STORE
    assert "abc def" in actual[0]["prompt"] and "raw" not in actual[3]["prompt"]


def test_prunes_to_999_pairs_on_staged_copy(native):
    owner = history.get_or_create_session_history("s")
    owner.messages = [{"role": role, "content": str(index)} for index in range(1000) for role in ("user", "assistant")]
    resolve_input_processor(ASR)([_source()], _duplex(), True, target_model_config=_model())
    assert len(owner.messages) == 1998 and owner.messages[0]["content"] == "1"


def test_bad_last_row_cannot_publish_partial_history(native):
    owner = history.get_or_create_session_history("s")
    owner.pending_user = "old"
    with pytest.raises(TypeError):
        resolve_input_processor(ASR)(
            [_source("new"), _source(request="b")], [_duplex(), _duplex("new", aura_tools=[object()])], True
        )
    assert owner.pending_user == "old" and "new" not in history._STORE


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("reopen", [False, True])
def test_explicit_drop_fences_first_and_later_turns(native, monkeypatch, existing, reopen):
    if existing:
        history.get_or_create_session_history("s").pending_user = "old"
    calls = []

    def drop(tools):
        calls.append(1)
        history.drop_session_history("s")
        if reopen:
            history.get_or_create_session_history("s").pending_user = "unrelated"
        return ""

    monkeypatch.setattr(tools_utils, "build_tools_block", drop)
    with pytest.raises(history.StaleSessionHistoryError):
        resolve_input_processor(ASR)([_source("late")], _duplex(), True)
    assert len(calls) == 1
    if reopen:
        assert history._STORE["s"].pending_user == "unrelated"
    else:
        assert not history._STORE


@pytest.mark.parametrize("action", ["prune", "again", "drop", "reenter"])
def test_retry_only_once_with_original_epoch(native, monkeypatch, action):
    bridge = resolve_input_processor(ASR)
    owner = history.get_or_create_session_history("s")
    owner.begin_user_turn("prior", video=(np.ones(3), {}))
    owner.commit_turn("answer")
    calls = []

    def change(tools):
        calls.append(1)
        if len(calls) == 1:
            owner.messages[0]["video"] = None
            if action == "reenter":
                bridge([_source("inner")], _duplex(), True)
        elif action == "again":
            owner.append_tool_response("raced")
        return ""

    monkeypatch.setattr(tools_utils, "build_tools_block", change)
    if action == "drop":
        original = history.commit_histories

        def race(snapshots):
            try:
                original(snapshots)
            except history.HistoryConflictError:
                history.drop_session_history("s")
                raise

        monkeypatch.setattr(history, "commit_histories", race)
        with pytest.raises(history.StaleSessionHistoryError):
            bridge([_source()], _duplex(), True)
        assert len(calls) == 1 and "s" not in history._STORE
    elif action == "again":
        with pytest.raises(history.HistoryConflictError):
            bridge([_source()], _duplex(), True)
        assert len(calls) == 2 and owner.pending_user is None
    else:
        output = bridge([_source("outer")], _duplex(), True)
        assert "video" not in output[0]["multi_modal_data"]
        assert owner.pending_user == "outer"
        assert len(calls) == (3 if action == "reenter" else 2)


@pytest.mark.parametrize("phase", ["admit", "turn", "owner", "session", "replace", "source"])
def test_turn_guard_prevents_commit_and_replay(native, monkeypatch, phase):
    state = {"turn_id": 1, "session_id": "s"}
    context = SimpleNamespace(enabled=True, bridge_states={"duplex": state})
    source = [_source()]
    prompt = _duplex()

    def invalidate(*args):
        if phase == "owner":
            context.bridge_states = {"duplex": state}
        elif phase == "replace":
            context.bridge_states["duplex"] = state.copy()
        elif phase == "source":
            source[0].request_id = "other"
        elif phase == "session":
            prompt["additional_information"]["session_id"] = "other"
        else:
            state["turn_id"] = 2
        return ""

    if phase == "admit":
        acquire = history.acquire_epoch

        def raced(sid):
            token = acquire(sid)
            invalidate()
            return token

        monkeypatch.setattr(history, "acquire_epoch", raced)
    else:
        monkeypatch.setattr(tools_utils, "build_tools_block", invalidate)
    with pytest.raises(RuntimeError, match="stale|changed sessions"):
        resolve_input_processor(ASR)(source, prompt, True, context)
    assert not history._STORE


def test_owner_tokens_are_weak_and_shared_until_close(native):
    first = history.acquire_epoch("s")
    assert history.acquire_epoch("s") is first
    one = history.snapshot_history("s", first)
    two = history.snapshot_history("s", first)
    one.working.pending_user = "first"
    history.commit_histories([one])
    with pytest.raises(history.HistoryConflictError):
        history.commit_histories([two])
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(history.StaleSessionHistoryError):
        pool.submit(history.snapshot_history, "s", first).result(timeout=3)
    history.drop_session_history("s")
    replacement = history.acquire_epoch("s")
    assert replacement is not first
    for snapshot in [one, two]:
        with pytest.raises(history.StaleSessionHistoryError):
            history.commit_histories([snapshot])
    del snapshot, one, two, first
    gc.collect()
    assert history.acquire_epoch("s") is replacement
    bridge = resolve_input_processor(ASR)
    for i in range(40):
        bridge([_source()], _duplex(str(i)), True)
    assert all(str(i) not in history._EPOCHS for i in range(40))


def test_reentrant_clip_finalizers_can_drop_after_retirement(native):
    script = """
import weakref
from vllm_omni.model_executor.models.aura_omni.duplex import history as h
class Clip: pass
for action in ["drop", "commit"]:
    clip=Clip()
    owner=h.get_or_create_session_history("session")
    h.get_or_create_session_history("other")
    done=weakref.finalize(clip,h.drop_session_history,"other")
    owner.pending_video=clip
    del clip,owner
    if action=="drop":
        h.drop_session_history("session")
    else:
        s=h.snapshot_history("session",h.acquire_epoch("session"))
        s.working.begin_user_turn("updated")
        h.commit_histories([s])
        del s
    assert not done.alive and "other" not in h._STORE
"""
    subprocess.run([sys.executable, "-c", script], timeout=45, check=True, capture_output=True)


@pytest.mark.parametrize("control", [tokens.AURA_V1, tokens.AURA_V2])
@pytest.mark.parametrize("task", ["Base", "CustomVoice", "VoiceDesign", "unknown"])
@pytest.mark.parametrize("close", [False, True])
def test_trim_completion_ids_and_match_instruct_length(native, monkeypatch, control, task, close):
    ids = tokens.chatml_prefix(control)
    body = [False, 7, "skip", np.int32(8), tokens.AURA_V1.im_end_id, 9, tokens.QWEN_NEWLINE_ID]
    ids += ([control.respond_id] if control.respond_id else []) + body + tokens.chatml_suffix(control)
    source = [_source("<|respond|>Hello<tool_call>unsaid", ids=ids)]
    prompt = _duplex(
        tts_task_type=[task],
        tts_pass_token_ids=[" yes "],
        tts_non_streaming_mode=True,
        tts_language="AUTO",
        tts_instruct=" \x1dTake\n a slow breath…\n 语音，区分𠕁！　㐆ａ",
        tts_max_new_tokens=["bad" if close else "48"],
        tts_ref_audio=[([0] * 1921, 24000)],
        tts_ref_text="ref",
        tts_speaker=" MiXeD ",
        aura_tts_close_only=close,
    )
    expected = ref.aura2tts(source, prompt)
    _fence(monkeypatch)
    actual = resolve_input_processor(SPEECH)(source, prompt)
    assert actual == expected
    row = actual[0]
    info = row["additional_information"]
    assert (9 in info[PRECOMPUTED_TEXT_IDS_KEY][0]) == (control == tokens.AURA_V2)
    assert row["model_intermediate_buffer"] is not info
    assert all(row["model_intermediate_buffer"][k] is v for k, v in info.items())
    assert not history._STORE


@pytest.mark.parametrize("mode", ["standard", "json", "no_config", "tokenizer", "estimator", "mapping"])
def test_prompt_tools_load_isolated_per_bridge_and_fallback_matches_reference(native, monkeypatch, tmp_path, mode):
    import transformers

    calls = []
    maps = {"codec_language_id": {"auto": 4, "chinese": 3}, "spk_is_dialect": {"foo_bar": "Chinese"}}
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"talker_config": maps}) if mode == "json" else "{}")
    if mode == "no_config":
        (path / "config.json").unlink()

    def tokenizer(model, **kwargs):
        assert kwargs == {"trust_remote_code": True, "padding_side": "left"}
        calls.append(("tokenizer", model))
        if mode == "tokenizer":
            raise RuntimeError("missing")
        return _Tokenizer()

    def config(model, **kwargs):
        assert kwargs == {"trust_remote_code": True}
        calls.append(("config", model))
        if mode in ("json", "no_config"):
            raise RuntimeError("local")
        return SimpleNamespace(talker_config=SimpleNamespace(**maps) if mode != "mapping" else maps)

    estimates = []
    original = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information

    def estimate(**kwargs):
        estimates.append((kwargs["codec_language_id"], kwargs["spk_is_dialect"]))
        if mode == "estimator":
            raise RuntimeError("layout")
        return original(**kwargs)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(
        Qwen3TTSPromptEmbedsBuilder, "estimate_prompt_len_from_additional_information", staticmethod(estimate)
    )
    monkeypatch.setenv("VLLM_AURA_TTS_TOKENIZER", "/ignore")
    source = [_source("<think>h</think>hello 世界！")]
    prompt = _prompt(
        tts_task_type="CustomVoice",
        tts_language="Chinese",
        tts_instruct="steady",
        tts_speaker=" FoO_Bar ",
        tts_model=[" " + str(path) + " "],
        tts_tokenizer=[" "],
    )
    expected = ref.aura2tts(source, prompt)
    expected_load = calls[:]
    expected_options = estimates[:]
    _fence(monkeypatch)
    bridge = resolve_input_processor(SPEECH)
    for _ in range(2):
        assert bridge(source, prompt) == expected
    assert calls == expected_load * (3 if mode == "tokenizer" else 2)
    assert estimates == expected_options * 3
    assert calls[0] == ("tokenizer", str(path))
    if mode in ("standard", "json"):
        assert estimates[0] == (maps["codec_language_id"], maps["spk_is_dialect"])
    if mode in ("mapping", "no_config"):
        assert estimates[0] == (None, None)
    bridge(source, _prompt(tts_task_type="VoiceDesign"))
    assert ("tokenizer", "/ignore") in calls


@pytest.mark.parametrize(
    "audio,length,mode",
    [
        ([[([0] * 1921, 24000)]], None, False),
        (([1], 0), False, False),
        (([0] * 2600, 16000), True, False),
        ((SimpleNamespace(shape=(1, 5000)), 24000), np.int64(64), False),
        ("file.wav", None, False),
        ("bad.wav", None, False),
        ("missing.mp3", None, True),
    ],
)
def test_base_audio_shape_list_and_probe(native, monkeypatch, tmp_path, audio, length, mode):
    if audio in ("file.wav", "bad.wav"):
        import soundfile as sf

        path = tmp_path / audio
        if audio == "file.wav":
            sf.write(path, np.zeros(4801), 24000)
        else:
            path.write_bytes(b"incomplete")
        audio = str(path)
    prompt = _prompt(
        tts_pass_token_ids=True,
        tts_ref_audio=[audio],
        tts_ref_text=["test"],
        tts_ref_code_length=length,
        tts_x_vector_only_mode=mode,
    )
    sources = [_source(ids=[9])]
    expected = ref.aura2tts(sources, prompt)
    _fence(monkeypatch)
    assert resolve_input_processor(SPEECH)(sources, prompt) == expected


def _tag_cases(seed=966, count=800):
    pieces = [
        "<think>",
        "</think>",
        "<THİNK>",
        "<thınk>",
        "</thinK>",
        "<th",
        "ink>",
        "</think",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|box_start|",
        "<|box",
        "<|box_start",
        "<|box\n",
        "<tool_call>",
        "</tool_call>",
        "<tool_ca",
        "<|respond|>",
        "<|silent|>",
        "<|",
        "hello",
        "汉字",
        "\u200d",
        "\n",
        "\x1d",
        "\n\n",
        "·",
        "＜",
        "\t",
        "🦉",
    ]
    yield from pieces
    yield from (
        "<|respond|>before<tool_call>secret",
        "name<|box_start|>(1,2)\n(3,4)<|box_end|>, again",
        "<|respond|><|respond|>",
        "<|im_<|im_end|>start|>",
        "a<|box_start|tail\nb",
        "a<|box_start|tail\n",
    )
    rng = random.Random(seed)
    for _ in range(count):
        yield "".join(rng.choices(pieces, k=rng.randint(0, 15)))


def test_tag_silence_finalization_and_unicode(native, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _Tokenizer())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    prompts = [
        _prompt(tts_task_type="CustomVoice", tts_tokenizer="offline", tts_max_new_tokens=i)
        for i, _ in enumerate(_tag_cases())
    ]
    sources = [_source(text, request=str(i)) for i, text in enumerate(_tag_cases())]
    expected = ref.aura2tts(sources, prompts)
    _fence(monkeypatch)
    bridge = resolve_input_processor(SPEECH)
    assert bridge(sources, prompts) == expected
    with pytest.raises(UnicodeEncodeError):
        bridge([_source("\ud800")], prompts[0])


@pytest.mark.parametrize(
    "info,error",
    [
        ({"tts_ref_text": "missing audio"}, ValueError),
        ({"tts_ref_audio": ([0], 20), "aura_tts_close_only": True, "tts_x_vector_only_mode": True}, ValueError),
        ({"tts_ref_audio": np.ones(3), "tts_ref_text": "text"}, ValueError),
        ({"tts_task_type": "CustomVoice", "tts_max_new_tokens": [None]}, TypeError),
    ],
)
def test_error_and_skip_publish_no_history(native, info, error):
    prompt = _duplex(**info)
    bridge = resolve_input_processor(SPEECH)
    for operation in [ref.aura2tts, bridge]:
        with pytest.raises(error):
            operation([_source()], prompt)
    assert not history._STORE
    history.get_or_create_session_history("s").begin_user_turn("original")
    history.drop_session_history("s")
    assert not bridge([_source("<tool_call>ignored")], _duplex())
    assert not bridge([_source("<|silent|>")], _duplex())
    assert not history._STORE


def test_wrong_owner_or_closed_row_does_not_publish_an_untagged_batch(native, monkeypatch):
    bridge = resolve_input_processor(ASR)
    context = SimpleNamespace(enabled=True, bridge_states={"duplex": {"session_id": "other"}})
    with pytest.raises(RuntimeError, match="different duplex session"):
        bridge([_source()], _duplex(), True, context)
    assert not history._STORE
    owner = history.get_or_create_session_history("healthy")
    owner.pending_user = "old"
    with monkeypatch.context() as m:

        def close(tools):
            history.drop_session_history("s")
            return ""

        m.setattr(tools_utils, "build_tools_block", close)
        with pytest.raises(history.StaleSessionHistoryError):
            bridge([_source("first"), _source("second", request="b")], [_duplex(), _duplex("healthy")], True)
    assert owner.pending_user == "old" and "s" not in history._STORE
    bridge([_source("next")], _duplex("healthy"), True)
    assert owner.pending_user == "next"
