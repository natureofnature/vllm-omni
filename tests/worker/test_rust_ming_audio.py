# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare completed and streaming Ming handoffs with the frozen processor."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.stage_input_processors import test_ming3_async_metadata as ref
from tests.worker.test_rust_full import _output, _plane, _until
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from tests.worker.test_rust_token_routes import _request
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.ming_flash_omni import omni_voice
from vllm_omni.model_executor.stage_input_processors import ming3_audio as m3
from vllm_omni.model_executor.stage_input_processors import ming_talker
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
COMPLETED = m3.__name__ + ".thinker2talker_token_only"
STREAM = m3.__name__ + ".thinker2talker_async_chunk"


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _text(text):
    return SimpleNamespace(outputs=[SimpleNamespace(text=text)])


def _equal(first, second):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
    elif isinstance(first, dict):
        assert list(first) == list(second)
        for name, value in first.items():
            _equal(value, second[name])
    elif isinstance(first, (list, tuple)):
        assert type(first) is type(second)
        for left, right in zip(first, second, strict=True):
            _equal(left, right)
    else:
        assert first == second


def _forbidden(*args, **kwargs):
    raise AssertionError("legacy Ming payload path")


@pytest.mark.parametrize(
    "message",
    [
        "",
        "\t中文",
        "English\tHello",
        "\u001cChinese\t您好！",
        "English\t中文\tTail",
        "英语\tHello",
        "English Hello",
        "x" * 16 + "\tA",
        "x" * 17 + "\tB",
        "中文\t",
        "あ",
        "😀",
        "\U000323af",
        "\U000323b0",
        None,
    ],
)
def test_completed_language_tag_and_text_prompt_ownership(native, monkeypatch, message):
    sources = [_text(message), _text("English\tB"), _text("Ｃ")]
    prompts = [
        {"prompt": "thinker prompt", "instruction": "ignored"},
        SimpleNamespace(additional_information={"prompt": "speaker"}),
    ]
    expected = m3.thinker2talker_token_only(sources, prompts)
    for obj, key in [
        (m3, "build_ming_talker_inputs"),
        (ming_talker, "build_ming_talker_additional_info"),
        (ming_talker, "strip_language_tag"),
        (omni_voice, "resolve_omni_voice"),
    ]:
        monkeypatch.setattr(obj, key, _forbidden)
    result = resolve_input_processor(COMPLETED)(sources, prompts)
    _equal(result, expected)


@pytest.mark.parametrize(
    "controls",
    [
        {
            "voice_name": "  灵小柔  ",
            "reference_audio": [1],
            "prompt_text": "ignore",
            "prompt_audio_mode": "none",
            "prompt_wav_lat": [5],
        },
        {
            "voice_name": "a saved speaker",
            "instruction": "ignore",
            "prompt_text": "go",
            "prompt": "keep",
            "cfg": 0,
            "use_static_cache": False,
        },
        {"spk_emb": [[0.0] * 192, [1.0] * 192], "prompt_wav_lat": [0], "max_text_length": None},
        {"spk_emb": [torch.ones(1, 192)], "voice_mode": "reference"},
        {"reference_audio": [{"wave": [0.5]}], "max_steps": 3, "prompt_audio_mode": "speaker_only"},
        {
            "reference_audio_samples": torch.tensor([]),
            "reference_audio_sample_rates": [24000],
            "reference_audio_lengths": [0],
        },
        {"prompt_wav": "a.wav", "prompt_text": "spoken", "speaker_conditioning": "mute", "stream_decode": True},
    ],
)
def test_completed_voice_precedence_and_speaker_shape(native, controls):
    sources = [_text("hello"), _text("中文")]
    prompt = {"additional_information": controls}
    expected = m3.thinker2talker_token_only(sources, prompt)
    _equal(resolve_input_processor(COMPLETED)(sources, prompt), expected)


@pytest.mark.parametrize(
    "controls",
    [
        {"voice_mode": "ip"},
        {"ip_name": "old"},
        {"voice_mode": "reference"},
        {"voice_name": "speaker", "prompt_audio_mode": "invalid"},
        {"spk_emb": [1, 2, 3]},
    ],
)
def test_completed_invalid_voice_and_speaker(native, controls):
    sources = [_text("hello")]
    prompt = {"additional_information": controls}
    with pytest.raises((ValueError, RuntimeError)) as expected:
        m3.thinker2talker_token_only(sources, prompt)
    with pytest.raises(type(expected.value)) as actual:
        resolve_input_processor(COMPLETED)(sources, prompt)
    assert str(expected.value) == str(actual.value)


@pytest.mark.asyncio
async def test_completed_real_ming3_profile_is_engine_only(native):
    stages, transfer = _stages("bailing_moe_v3_audio", False)
    configs = _project(stages, transfer)
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        assert all(not plane._route.needs_transport for plane in planes)
        assert pools[1].stage_client.custom_process_input_func.path == COMPLETED


def _processor(native, monkeypatch, tokenizer=None):
    model = SimpleNamespace(stage_id=0, model_stage="thinker", worker_type="ar", async_chunk=True)
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: tokenizer or ref._Tokenizer())
    return native.StagePolicy(STREAM, SimpleNamespace(model_config=model), model, {})


def _compare_stream(proc, manager, request, last=False):
    expected = m3.thinker2talker_async_chunk(manager, None, request, is_finished=last)
    actual = proc.build(None, request, last, 0)
    if expected is None:
        assert actual is None
        return None
    _equal(
        actual,
        {
            "codes": {"audio": expected.codes.audio},
            "meta": {"finished": expected.meta.finished, "replace_runtime_additional_information": True},
            "additional_information": expected.additional_information,
        },
    )
    return actual


TEXT_CASES = [
    "",
    " \t\r\n!？",
    "中文",
    " \u001cChinese\t你好。",
    "123.45",
    "-.５。",
    "1,000.55",
    "Dr. Smith gave e.g. 日期2026.10.16，金额12.5元，IP 192.168.1.1，https://example.com/path?a=1 这个例子!",
    "Hi! this is a long enough sentence that contains a URL HTTPS://name/path?!? 真的？",
    "Chinese\t这里是一段超过十二个字的正常回答。然后紧接着第二句话？最后也应当保留。",
    "1,٢3 ٤,Ⅵ ㊿ \u00a0é\t２ \u001f 漢字。\n测试\n＄\n",
    "English\t<b>Read</b><!-- hide -->now <script>never say this</script> done!",
    " <svg>...</svg>你好，参考 ```python\nx=100\n``` 再见！",
    "This is ordinary text, **markdown** and `inline` as well as $x+y$ and $30.",
    "\nAA BB CC DD EE FF GG. HH, II! JJ\nHello? With an unfinished <tag",
    "a\n\na\n\n\n foo\n\n\n\n\n\n\n😀\n2025 上半年\n\n \n",
    "XYZ\thttps://example.net?q=@@!, 账号123,456.98 and a test! <i>never finished",
    "甲" * 11 + "！" + "乙" * 7 + "？" + "丙" * 8 + "，" + "丁" * 12 + "，" + "纪" * 11 + "\n尾",
]


@pytest.mark.parametrize("text", TEXT_CASES)
@pytest.mark.parametrize("scrub", [False, True])
def test_stream_matches_frozen_frontend_at_every_split(native, monkeypatch, text, scrub):
    proc = _processor(native, monkeypatch)
    manager = ref._manager()
    config = serialize_additional_information({"scrub_markup": scrub, "max_text_length": 17})
    for offset in range(len(text) + 1):
        _compare_stream(proc, manager, ref._request(text[:offset], config))
        _compare_stream(proc, manager, ref._request(text, config), True)
    for offset in range(len(text)):
        _compare_stream(proc, manager, ref._request(text[: offset + 1], config))
    _compare_stream(proc, manager, ref._request(text, config), True)
    stats = proc.stats()
    assert stats["ming_tool_calls"] > 0 and stats["ming_tool_ns"] > 0
    assert stats["build_errors"] == 0


@pytest.mark.parametrize(
    "controls",
    [
        {"voice_name": "Us_Stella", "use_static_cache": False, "sigma": 0.5, "seed": 42},
        {
            "reference_audio_samples": torch.linspace(0, 1, 20),
            "reference_audio_lengths": [20],
            "reference_audio_sample_rates": [16000],
        },
        {"spk_emb": [[0.5] * 192, [-0.5] * 192], "max_steps": 20},
        {"voice_name": "saved", "prompt": "a custom prompt"},
    ],
)
def test_stream_locks_controls_on_first_spoken_fragment_only(native, monkeypatch, controls):
    proc = _processor(native, monkeypatch)
    manager = ref._manager()
    text = "English\tThis is a long enough answer with many ordinary English words for speech!"
    prior = serialize_additional_information({"voice_mode": "reference"})
    assert _compare_stream(proc, manager, ref._request(text[:3], prior)) is None
    first = _compare_stream(proc, manager, ref._request(text, serialize_additional_information(controls)))
    final = _compare_stream(proc, manager, ref._request(text + "接下来换成中文。", prior), True)
    assert final["additional_information"]["prompt"] == first["additional_information"]["prompt"]


@pytest.mark.parametrize(
    "controls,kind",
    [
        ({"scrub_markup": False}, ValueError),
        ({"scrub_markup": 0}, ValueError),
        ({"max_text_length": 4}, ValueError),
        ({"voice_mode": "reference"}, ValueError),
        ({"spk_emb": [1]}, RuntimeError),
    ],
)
def test_replay_rolls_back_each_incomplete_markup_and_tokenizer_window(native, monkeypatch, controls, kind):
    proc = _processor(native, monkeypatch)
    manager = ref._manager()
    text = "English\tFirst <scr"
    request = ref._request(text)
    _compare_stream(proc, manager, request)
    with pytest.raises(RuntimeError, match="history shrank"):
        proc.build(None, ref._request("Eng"), False, 0)
    longer = text + "ipt>erase!</script> then keep what remains."
    with pytest.raises(kind):
        proc.build(None, ref._request(longer, serialize_additional_information(controls)), True, 0)
    result = _compare_stream(proc, manager, ref._request(longer), True)
    assert "erase!" not in result["additional_information"]["text"]
    assert proc.stats()["build_errors"] == 2


def test_tokenizer_only_receives_new_id_and_rebased_window(native, monkeypatch):
    from vllm.tokenizers import detokenizer_utils

    original = detokenizer_utils.detokenize_incrementally
    seen = []

    def decode(tokenizer, ids, prior, prefix, read, *args, **kwargs):
        seen.extend(ids)
        assert len(ids) == 1
        assert prior is None or len(prior) <= 1
        assert prefix == 0 and read <= 1
        return original(tokenizer, ids, prior, prefix, read, *args, **kwargs)

    monkeypatch.setattr(detokenizer_utils, "detokenize_incrementally", decode)
    proc = _processor(native, monkeypatch)
    text = "Counting-token windows " * 128
    for offset in range(0, len(text), 32):
        proc.build(None, ref._request(text[: offset + 32]), False, 0)
    proc.build(None, ref._request(text), True, 0)
    assert seen == list(map(ord, text))


def test_split_utf8_exact_deltas_using_real_tokenizer(native, monkeypatch):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    text = "Chinese\t您好，世界👋！这是一段完整的普通中文回答。Élaborez."
    backend.train_from_iterator(
        [text], trainers.BpeTrainer(vocab_size=256, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    proc = _processor(native, monkeypatch, tokenizer)
    manager = SimpleNamespace(_ming3_text_tokenizer=tokenizer, _ming3_chunk_state={})
    ids = tokenizer.encode(text, add_special_tokens=False)
    fragments = []
    for length in range(1, len(ids) + 1):
        request = SimpleNamespace(
            external_req_id="r", prompt_token_ids=[99], all_token_ids=[99, *ids[:length]], additional_information=None
        )
        item = _compare_stream(proc, manager, request, length == len(ids))
        if item:
            fragments.extend(item["additional_information"]["ming_text_fragments"])
    assert "�" not in "".join(fragments)
    assert "您好" in "".join(fragments)


def _push(plane, text):
    output = _output(0)
    output.sampled_token_ids = [list(map(ord, text))]
    output.inter_stage_outputs = output.pooler_output = None
    plane.reserve_output(output)
    plane.publish_output(output)


def _deployment(atomic):
    stages, transfer = _stages("bailing_moe_v3_audio", True)
    transfer.connectors[("0", "1")].extra["atomic_chunk_shm"] = atomic
    return stages, _project(stages, transfer)


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
async def test_live_text_only_snapshot_and_voice_reach_real_talker_plane(native, monkeypatch, atomic):
    manager = ref._manager()
    first = "Chinese\t这里是一段超过十二个字的正常回答。"
    last = "Now in English"
    wire = serialize_additional_information({"voice_name": "us_stella", "seed": 42})
    expected = [
        m3.thinker2talker_async_chunk(manager, None, ref._request(first, wire)),
        m3.thinker2talker_async_chunk(manager, None, ref._request(first + last, wire), True),
    ]
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: ref._Tokenizer())
    stages, configs = _deployment(atomic)
    monkeypatch.setattr(m3, "thinker2talker_async_chunk", _forbidden)
    monkeypatch.setattr(m3.NativeMingTextFrontend, "feed", _forbidden)
    monkeypatch.setattr(m3, "build_ming_talker_additional_info", _forbidden)
    monkeypatch.setattr(m3, "deserialize_additional_information", _forbidden)
    with ExitStack() as stack:
        (sender, receiver), pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        ready: list = []
        receiver.set_omni_connector_output_sink(ready.append)
        receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        sender.register_request(_request(information=wire))
        _push(sender, first[:3])
        _push(sender, first[3:])
        _push(sender, last)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert sender.coverage()["endpoint"]["sent"] == 2
        for i, row in enumerate(expected):
            _until(lambda: len(ready) > i)
            assert not ready[i].permanent_recv_failures
            assert ready[i].request_metadata["r"].prompt_token_ids == (0,)
            packet = receiver.pop_local_stage_payload("r")
            assert packet["meta"]["replace_runtime_additional_information"] is True
            assert bool(packet["meta"]["finished"]) == bool(i)
            _equal(packet["codes"]["audio"], row.codes.audio)
            _equal(packet["additional_information"], row.additional_information)
            receiver.update_pending_generation_recv_hold(["r"], set())
        report = sender.coverage()["producer"]
        assert report["emitted"] == report["encoded"] == 2 and report["buffered"] == 2
        assert report["request_errors"] == 0 and report["ming_tool_ns"] > 0
        for plane in sender, receiver:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        receiver.abort_requests({"r"})


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("fault", ["build", "encode", "publish"])
def test_failed_live_output_is_terminal_without_refeeding_the_generation(native, monkeypatch, atomic, fault):
    from pathlib import Path

    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: ref._Tokenizer())
    _, configs = _deployment(atomic)
    text = "这里是一段超过十二个字的正常回答。"
    with ExitStack() as stack:
        sender = _plane(configs[0], stack)
        peer = native.ShmBackend(sender.report()[2], 1, atomic)
        stack.callback(peer.close)
        controls = {"voice_mode": "reference"} if fault == "build" else {}
        sender.register_request(_request(information=serialize_additional_information(controls)))
        with ExitStack() as inject:
            if fault == "encode":

                def broken(*args, **kwargs):
                    raise ValueError("injected encode failure")

                inject.enter_context(monkeypatch.context()).setattr(torch.Tensor, "numpy", broken)
            if fault == "publish":
                name = peer.name("s_0_0")
                path = Path("/dev/shm", name if atomic else f"shm_{name}_lockfile.lock")
                path.mkdir()
                inject.callback(path.rmdir)
            _push(sender, text)
            sender.drain_outputs()
        failures = sender.get_omni_connector_output().permanent_send_failures
        assert set(failures) == {"r"}
        first = sender.coverage()
        assert first["producer"]["request_errors"] == 1
        assert first["producer"]["built"] == 1
        assert first["endpoint"]["send_errors"] == int(fault == "publish")
        _push(sender, text)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert sender.coverage()["producer"]["built"] == 1
        assert not sender.get_omni_connector_output().permanent_send_failures
        assert peer.claim("s_0_0")[0] == "miss"
        sender.register_request(_request(stream="fresh"))
        _push(sender, text)
        sender.request_terminal({"r"})
        sender.drain_outputs()
        assert not sender.get_omni_connector_output().permanent_send_failures
        packet = native.decode_payload(peer.claim("fresh_0_0")[1])
        assert packet["additional_information"]["text"] == text
        assert sender.coverage()["endpoint"]["quarantined"] == 0


@pytest.mark.parametrize("atomic", [False, True])
def test_late_tokenizer_result_after_abort_cannot_seed_a_new_epoch(native, monkeypatch, atomic):
    import threading

    entered, resume = threading.Event(), threading.Event()

    class Held(ref._Tokenizer):
        def convert_ids_to_tokens(self, token_ids, *, skip_special_tokens):
            if token_ids and not entered.is_set():
                entered.set()
                assert resume.wait(5)
            return super().convert_ids_to_tokens(token_ids, skip_special_tokens=skip_special_tokens)

    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: Held())
    _, configs = _deployment(atomic)
    with ExitStack() as stack:
        sender = _plane(configs[0], stack)
        peer = native.ShmBackend(sender.report()[2], 1, atomic)
        stack.callback(peer.close)
        sender.register_request(_request(information=serialize_additional_information({"voice_name": "US_Stella"})))
        _push(sender, "English\tAn interrupted request should never be delivered to its replacement!")
        try:
            assert entered.wait(5)
            sender.abort_requests({"r"})
            sender.register_request(_request(stream="fresh"))
            _push(sender, "Chinese\t您好。")
            sender.request_terminal({"r"})
        finally:
            resume.set()
        sender.drain_outputs()
        assert peer.claim("s_0_0")[0] == "miss"
        packet = native.decode_payload(peer.claim("fresh_0_0")[1])
        assert packet["additional_information"]["text"] == "您好。"
        assert packet["additional_information"]["ip_name"] == omni_voice.DEFAULT_IP_VOICE
        assert bool(packet["meta"]["finished"])
        assert sender.coverage()["producer"]["request_errors"] == 0


def test_materialization_failure_quarantines_before_existing_text_can_be_refed(native, monkeypatch):
    monkeypatch.setattr("vllm.tokenizers.cached_tokenizer_from_config", lambda cfg: ref._Tokenizer())
    _, configs = _deployment(True)
    with ExitStack() as stack:
        sender = _plane(configs[0], stack)
        sender.register_request(_request())
        _push(sender, "<script>")
        sender.drain_outputs()
        output = _output(1)
        sender.reserve_output(output)
        ticket = sender.cohort(output)
        ticket.fail("copy failed")
        _until(lambda: sender._producer.fault() is not None)
        with pytest.raises(RuntimeError):
            _push(sender, "cannot revive the prior epoch")
        assert sender._producer.stats()["built"] == 1
        assert sender._endpoint.counters()["sent"] == 0
        with pytest.raises(RuntimeError):
            sender.close()
        assert not sender.pumps_alive()


@pytest.mark.parametrize("budget", [1, 2, 5, 12, 50])
def test_semantic_cut_is_rust_owned_at_boundary_and_uses_exact_short_tails(native, monkeypatch, budget):
    from vllm_omni.model_executor.models.ming_flash_omni import native_text_frontend as legacy
    from vllm_omni.model_executor.models.ming_flash_omni import native_text_segment_cut as cutter
    from vllm_omni.model_executor.models.ming_flash_omni import text_processing as lengths

    plain = "汉" * budget
    texts = [
        plain[:-1],
        plain,
        plain + "语",
        plain * 4 + "，甲；丙",
        " ".join(["word"] * (budget + 1)),
        "橘；🍒，apple，字。小尾巴。",
        " · • - 段落" + plain * 2,
        "中文一二三。abc!尾",
        "x.y. " + plain + ".123.45.六.",
        "i.e. U.S.A. 和 http://x.y/a?z=1! 结尾。",
        "MINGPROTECTEDTOKENX Dr. A.B.C.D. " + plain,
        "Ｘ##DOT## · 3.14! " + plain,
        ("😄 Dr. https://a.example/c?x! " * 11) + "尾",
    ]
    config = serialize_additional_information({"max_text_length": budget, "scrub_markup": False})
    expected = [m3.thinker2talker_async_chunk(ref._manager(), None, ref._request(text, config), True) for text in texts]
    for obj, names in [
        (m3, ["thinker2talker_async_chunk"]),
        (legacy, ["cut_text_by_semantic_length"]),
        (
            cutter,
            [
                "cut_text_by_semantic_length",
                "split_long_fragment",
                "_split_by_char_word",
                "append_text_fragment",
                "get_semantic_length",
                "has_valid_content",
            ],
        ),
        (lengths, ["get_semantic_length", "has_valid_content", "append_text_fragment", "split_long_fragment"]),
    ]:
        for name in names:
            monkeypatch.setattr(obj, name, _forbidden)
    proc = _processor(native, monkeypatch)
    for text, want in zip(texts, expected, strict=True):
        actual = proc.build(None, ref._request(text, config), True, 0)
        _equal(actual["additional_information"], want.additional_information)


def test_worker_accounts_each_external_text_operation(native, monkeypatch):
    proc = _processor(native, monkeypatch)
    _compare_stream(proc, ref._manager(), ref._request("中文"), True)
    expected = {
        "ming_tokenizer_loads": 1,
        "ming_detokenize_calls": 2,
        "ming_scrubber_creations": 1,
        "ming_scrubber_feeds": 1,
        "ming_scrubber_copies": 0,
        "ming_lexeme_scans": 1,
        "ming_word_scans": 0,
        "ming_markdown_calls": 1,
        "ming_number_checks": 1,
        "ming_period_calls": 1,
        "ming_caption_calls": 1,
    }
    stats = proc.stats()
    assert {k: stats[k] for k in expected} == expected
    assert stats["ming_tool_calls"] == sum(expected.values())
    assert stats["ming_tool_ns"] > 0


def test_failed_lexical_primitive_keeps_replay_window_and_prior_scrubber(native, monkeypatch):
    from vllm_omni.model_executor.models.ming_flash_omni import front_toolkit

    proc = _processor(native, monkeypatch)
    manager = ref._manager()
    initial = "Chinese\t保留<script>"
    full = initial + "禁止朗读</script>余下的文字。"
    _compare_stream(proc, manager, ref._request(initial))

    def fail(_):
        raise RuntimeError("model lexer failed")

    with monkeypatch.context() as patched:
        patched.setattr(front_toolkit, "strip_markdown_code", fail)
        with pytest.raises(RuntimeError, match="model lexer failed"):
            proc.build(None, ref._request(full), True, 0)
    result = _compare_stream(proc, manager, ref._request(full), True)
    assert result["additional_information"]["text"] == "保留 余下的文字。"
    stats = proc.stats()
    assert stats["build_errors"] == 1
    assert stats["ming_markdown_calls"] == 2 and stats["ming_scrubber_copies"] == 2


@pytest.mark.parametrize("message", ["", "English\tHello", "中文\t普通话", "日本語", None])
def test_ming_flash_engine_reuses_the_native_completed_talker(native, monkeypatch, message):
    from vllm_omni.model_executor.stage_input_processors import ming_flash_omni as flash

    path = flash.__name__ + ".thinker2talker_token_only"
    rows = [_text(message), _text("English\tB")]
    controls = [{"prompt": "ignored", "voice_name": "灵小柔"}, {"prompt": "prompt", "speaker": "speaker"}]
    expected = flash.thinker2talker_token_only(rows, controls)
    monkeypatch.setattr(flash, "build_ming_talker_inputs", _forbidden)
    monkeypatch.setattr(flash, "thinker2talker_token_only", _forbidden)
    monkeypatch.setattr(ming_talker, "build_ming_talker_additional_info", _forbidden)
    proc = resolve_input_processor(path)
    assert proc.engine_only
    _equal(proc(rows, controls), expected)
