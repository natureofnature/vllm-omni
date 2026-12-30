# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen2.5-Omni full-payload and scheduler handoffs across both edges."""

from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from tests.worker.test_rust_full import _output, _request, _until
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.stage_input_processors import qwen2_5_omni as ref
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ROOT = ref.__name__ + "."
THINKER = ROOT + "thinker2talker"
TALKER = ROOT + "talker2code2wav"
PAD, START, END = 8292, 8293, 8294


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _equal(got, want):
    if isinstance(want, dict):
        assert list(got) == list(want)
        for name, value in want.items():
            _equal(got[name], value)
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want)
        for left, right in zip(got, want, strict=True):
            _equal(left, right)
    elif isinstance(want, torch.Tensor):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    else:
        assert got == want


def _payload(native, path):
    model = SimpleNamespace(
        stage_id=int(path == TALKER),
        model_stage="thinker" if path == THINKER else "talker",
        worker_type="ar",
        async_chunk=False,
    )
    return native.StagePolicy(path + "_full_payload", SimpleNamespace(model_config=model), model, {})


def _wire(speaker="Ethan"):
    return serialize_additional_information({"speaker": [speaker]}) if speaker is not None else None


def _thinker(tokens=(5, 6, 7), status=None):
    return SimpleNamespace(
        request_id="r",
        external_req_id="s",
        prompt_token_ids=[1, 2, 3],
        output_token_ids=list(tokens),
        all_token_ids=[1, 2, 3, *tokens],
        status=status,
        additional_information=_wire("\u001cEtHaN  "),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("rows", [0, 2, 3, 4, 5, 6, 9])
@pytest.mark.parametrize(
    "status", [None, "RequestStatus.FINISHED_STOPPED", SimpleNamespace(name="FINISHED_LENGTH_CAPPED"), "OTHER"]
)
def test_thinker_alignment_owns_only_represented_rows(native, dtype, rows, status):
    worker = _payload(native, THINKER)
    request = _thinker(status=status)
    hidden = torch.arange(rows * 8).reshape(rows, 8).to(dtype)[:, ::2]
    request.sampling_params = SimpleNamespace(stop_token_ids=[7])
    payload = {"hidden": hidden}
    before = hidden.clone()
    want = ref.thinker2talker_full_payload(None, payload, request)
    got = worker.build(payload, request, True, 0)
    _equal(got, want)
    assert torch.equal(hidden, before)
    if got:
        assert got["speaker"] == "ethan"
        assert "meta" not in got
        assert len(got["ids"]["output"]) == len(got["hidden_states"]["output"])
        assert got["embed"]["prefill"].dtype == torch.float32
        _equal(native.decode_payload(native.encode_payload(got)), want)


@pytest.mark.parametrize(
    "settings",
    [
        {"ignore_eos": True, "eos_token_id": 7},
        {"eos_token_id": 7},
        {"_eos_token_id": 7},
        {"stop_token_ids": ["7", 7], "ignore_eos": True},
        {"_all_stop_token_ids": [7]},
        {"all_stop_token_ids": [], "_all_stop_token_ids": {7}},
        {"all_stop_token_ids": {5}, "_all_stop_token_ids": {7}},
        {"all_stop_token_ids": [7], "ignore_eos": True},
        {"stop_token_ids": [None, "7"]},
    ],
)
@pytest.mark.parametrize("combined", [[], [1, 2, 3, 5], None])
def test_worker_without_status_checks_explicit_stop_then_eos(native, settings, combined):
    worker = _payload(native, THINKER)
    request = _thinker()
    request.prompt_token_ids = SimpleNamespace(_x=request.prompt_token_ids)
    request.output_token_ids = SimpleNamespace(_x=request.output_token_ids)
    request.all_token_ids = combined
    request.sampling_params = SimpleNamespace(**settings)
    packet = {"hidden": torch.ones(6, 4)}
    _equal(worker.build(packet, request, True, 0), ref.thinker2talker_full_payload(None, packet, request))


@pytest.mark.parametrize("payload", [None, {}, {"hidden": None}, {"hidden": []}, {"hidden": torch.ones(0, 4)}])
def test_absent_thinker_conditions_are_withheld(native, payload):
    request = _thinker()
    worker = _payload(native, THINKER)
    assert worker.build(payload, request, True, 0) is ref.thinker2talker_full_payload(None, payload, request) is None


def _source(req="r", prompt=(1, 2, 3), tokens=(START, 7, 8, END)):
    return SimpleNamespace(
        request_id=req, prompt_token_ids=list(prompt), outputs=[SimpleNamespace(cumulative_token_ids=list(tokens))]
    )


@pytest.mark.parametrize(
    "tokens",
    [
        [],
        [-1],
        [START, END],
        [PAD, START, END, -1],
        [START, 0, 8291, END],
        [START, 8295, -2, 33, END, -1, -1],
        [97, -1, 43, -1],
        [-1, 0, -1],
        [42] * 100,
    ],
)
@pytest.mark.parametrize("speaker", [None, " Ethan ", "CHELSIE"])
def test_codec_slots_equal_wire_tokens(native, tokens, speaker):
    prompt = {"additional_information": {"speaker": [speaker]}} if speaker else None
    request = _thinker(tokens)
    request.additional_information = _wire(speaker)
    source = _source(tokens=tokens)
    worker = _payload(native, TALKER)
    codec = worker.build(None, request, True, 0)
    rows = resolve_input_processor(TALKER + "_token_only")([source], prompt)
    _equal(rows, ref.talker2code2wav_token_only([source], prompt))
    _equal(codec, ref.talker2code2wav_full_payload(None, None, request))
    assert bool(rows) == bool(codec)
    if rows:
        assert rows[0]["prompt_token_ids"] == [0] * len(codec["codes"]["audio"])
        assert "speaker" not in codec or codec["speaker"] == speaker.strip().lower()


@pytest.mark.parametrize("path", [THINKER, TALKER])
@pytest.mark.parametrize("enabled", [True, False])
def test_media_speaker_order_and_independent_invocations(native, path, enabled):
    reference = ref.thinker2talker_token_only if path == THINKER else ref.talker2code2wav_token_only
    proc = resolve_input_processor(path + "_token_only")
    sources = [_source("second", [1]), _source("first", [5, 6, 7]), _source("third", [])]
    prompts = [
        {"additional_information": {"speaker": [name]}, "multi_modal_data": {kind: torch.tensor([i])}}
        for i, (kind, name) in enumerate([("image", "Ethan"), ("video", "Chelsie"), ("audio", "ETHAN")])
    ]
    before = deepcopy(prompts)
    for order in (sources, sources[::-1], sources):
        rows = proc(order, prompts, enabled)
        _equal(rows, reference(order, prompts, enabled))
        if path == THINKER:
            for i, (source, row) in enumerate(zip(order, rows, strict=True)):
                assert row["multi_modal_data"] is (prompts[i]["multi_modal_data"] if enabled else None)
                assert row["prompt_token_ids"] == [START, *([PAD] * len(source.prompt_token_ids)), END]
    _equal(prompts, before)


@pytest.mark.parametrize("path", [THINKER, TALKER])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "prompt", [None, {}, [], [None], [{}], {"additional_information": {"speaker": "ethan"}}, [{}, {}], ["bad", {}]]
)
def test_malformed_missing_or_short_prompt_matches_declared_edge(native, path, prompt, enabled):
    reference = ref.thinker2talker_token_only if path == THINKER else ref.talker2code2wav_token_only
    proc = resolve_input_processor(path + "_token_only")
    sources = [_source("a"), _source("b")]
    try:
        expected = reference(sources, prompt, enabled)
    except (KeyError, TypeError, AttributeError) as error:
        with pytest.raises(type(error)):
            proc(sources, prompt, enabled)
    else:
        _equal(proc(sources, prompt, enabled), expected)
    if prompt is None:
        if path == THINKER:
            with pytest.raises(AttributeError):
                proc(sources)
        else:
            _equal(proc(sources), reference(sources))


def _deployment(atomic):
    stages, transfer = _stages("qwen2_5_omni", False)
    for edge in transfer.connectors.values():
        edge.extra["atomic_chunk_shm"] = atomic
    return stages, _project(stages, transfer)


@pytest.mark.parametrize("where", ["first", "second", "input", "removed", "mode", "wrong_role"])
def test_wrong_or_mixed_models_cannot_start(native, where):
    from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY

    _, configs = _deployment(False)
    graph = configs[0].model_config.stage_connector_config[TOPOLOGY]
    assert len(native.StageRoute.physical_edges(graph)) == 2
    q3 = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."
    if where == "first":
        graph[0]["processor"] = q3 + "thinker2talker_full_payload"
        graph[1]["input"] = q3 + "thinker2talker_token_only"
    elif where == "second":
        graph[1]["processor"] = q3 + "talker2code2wav_full_payload"
        graph[2]["input"] = None
    elif where == "input":
        graph[1]["input"] = TALKER + "_token_only"
    elif where == "mode":
        graph[0]["async_chunk"] = True
    elif where == "wrong_role":
        graph[1]["model_stage"] = "thinker"
    else:
        graph.pop()
    with pytest.raises(ValueError):
        native.StageRoute.physical_edges(graph)


def _send(plane, tokens, hidden=None):
    out = _output(0)
    out.sampled_token_ids = [tokens]
    out.inter_stage_outputs = out.pooler_output = None if hidden is None else [{"hidden": hidden}]
    plane.reserve_output(out)
    plane.publish_output(out)


def _finish(sender, receiver):
    sender.request_terminal({"r"})
    sender.drain_outputs()
    assert sender.coverage()["producer"]["request_errors"] == 0
    assert sender.coverage()["endpoint"]["sent"] == 1
    _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
    assert receiver.recv_full_payload_inputs(None) is not None
    return receiver.pop_local_stage_payload("r")


def _reject(*args, **kwargs):
    raise AssertionError("legacy Qwen payload hook")


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("with_media", [False, True])
async def test_full_thinker_talker_codec_with_real_model_consumers(native, monkeypatch, atomic, with_media):
    from tests.model_executor.models.qwen2_5_omni.test_qwen2_5_omni_speaker import _bare_model
    from tests.model_executor.models.qwen2_5_omni.test_qwen2_5_omni_talker_conditioning import _bare_talker_model

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    stages, configs = _deployment(atomic)
    prompt_ids = [1, 50, 51, 52] if with_media else [1, 2, 3, 4]
    media = {key: torch.ones(2) for key in ("audio", "video", "image")} if with_media else None
    prompt = {"additional_information": {"speaker": [" EtHaN "]}, "multi_modal_data": media}
    tokens = [5, 6, 7]
    for hook in [THINKER, TALKER]:
        for suffix in ["_full_payload", "_token_only"]:
            monkeypatch.setattr(hook + suffix, _reject)

    with ExitStack() as stack:
        (source, talker, audio), pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        to_talker = pools[1].stage_client.custom_process_input_func
        to_audio = pools[2].stage_client.custom_process_input_func
        with pytest.raises(AttributeError):
            to_talker([_source()], None)
        for plane in source, talker, audio:
            assert plane.coverage()["quiescent"]
        (row,) = to_talker([_source(prompt=prompt_ids)], prompt, with_media)
        assert row["multi_modal_data"] is media
        assert row["additional_information"] == {"speaker": [" EtHaN "]}
        for receiver in talker, audio:
            receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        request = _request()
        request.prompt_token_ids = prompt_ids
        request.additional_information = _wire(" EtHaN ")
        source.register_request(request)
        hidden = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        for i, token in enumerate(tokens):
            _send(source, [token], hidden[:4] if not i else hidden[i + 3 : i + 4])
        packet = _finish(source, talker)
        assert packet["ids"] == {"prompt": prompt_ids, "output": [5, 6]}
        assert packet["speaker"] == "ethan"
        assert torch.equal(packet["embed"]["prefill"], hidden[:4])
        assert torch.equal(packet["hidden_states"]["output"], hidden[4:])
        consumer = _bare_talker_model()
        consumer.embed_text_spk_tokens["Ethan"] = torch.tensor([[310.0, 311.0]])
        ids = torch.tensor(row["prompt_token_ids"])
        _, embeds, _ = consumer.talker_preprocess(
            ids, torch.zeros(len(ids), 2), _omni_num_computed_tokens=0, _omni_prompt_len=len(ids), **packet
        )
        assert len(embeds) == len(prompt_ids) + 2
        assert torch.equal(embeds[-2], torch.tensor([410.0, 412.0]))
        if with_media:
            assert torch.equal(embeds[1:4], hidden[1:4])
        else:
            assert torch.equal(embeds[1:4], hidden[1:4] + consumer.thinker_embedding(torch.tensor([2, 3, 4])))
        request = _request()
        request.prompt_token_ids = row["prompt_token_ids"]
        request.additional_information = serialize_additional_information(row["additional_information"])
        talker.register_request(request)
        speech = [START, PAD, 42, 0, 43, END]
        (codec_row,) = to_audio([_source(tokens=speech)], prompt)
        _send(talker, speech)
        rendered = _finish(talker, audio)
        assert rendered["codes"]["audio"] == [42, 0, 43]
        assert rendered["speaker"] == "ethan"
        assert codec_row["prompt_token_ids"] == [0, 0, 0]
        decoder = _bare_model("code2wav")
        calls: list = []

        def record(codes, voice):
            calls.append((codes.tolist(), voice))
            return torch.zeros(2)

        monkeypatch.setattr(decoder, "generate_audio", record)
        decoder.forward(
            torch.tensor(codec_row["prompt_token_ids"]), torch.arange(3), model_intermediate_buffer=[rendered]
        )
        assert calls == [([42, 0, 43], "Ethan")]
        for sending, receiving in ((source, talker), (talker, audio)):
            assert sending.coverage()["producer"]["emitted"] == 1
            assert receiving.coverage()["endpoint"]["decoded"] == 1
        for plane in source, talker, audio:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        audio.abort_requests({"r"})


def test_only_complete_pairs_match_without_local_projection(native):
    route = native.StageRoute
    q3 = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."
    for first in (ROOT, q3):
        for second in (ROOT, q3):
            chain = [
                route(0, "thinker", "ar", False, first + "thinker2talker_full_payload"),
                route(1, "talker", "ar", False, second + "talker2code2wav_full_payload"),
                route(2, "code2wav", "generation", False, None),
            ]
            hooks = [None, first + "thinker2talker_token_only", TALKER + "_token_only" if second == ROOT else None]
            if first == second:
                native.check_topology(chain, [[], [0], [1]], hooks)
            else:
                with pytest.raises(ValueError, match="incompatible"):
                    native.check_topology(chain, [[], [0], [1]], hooks)


@pytest.mark.asyncio
async def test_cannot_bind_python_for_one_of_the_two_edges(native):
    stages, configs = _deployment(True)
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        for stage, callback in [(1, ref.thinker2talker_token_only), (2, ref.talker2code2wav_token_only)]:
            client = pools[stage].stage_client
            previous = client.custom_process_input_func
            client.custom_process_input_func = callback
            with pytest.raises(ValueError, match="engine metadata disagrees with the worker projection"):
                await verify_rust_full_stages(pools)
            client.custom_process_input_func = previous
        await verify_rust_full_stages(pools)
        assert all(p.coverage()["quiescent"] for p in planes)


def test_standalone_empty_decode_matches_reference_and_documents_consumer_boundary(native):
    from tests.model_executor.models.qwen2_5_omni.test_qwen2_5_omni_talker_conditioning import _bare_talker_model

    talker = _bare_talker_model()
    request = _thinker(tokens=[5])
    request.additional_information = None
    rows = {"hidden": torch.ones(3, 2)}
    expected = ref.thinker2talker_full_payload(None, rows, request)
    packet = _payload(native, THINKER).build(rows, request, True, 0)
    _equal(packet, expected)
    assert packet["ids"]["output"] == []
    assert packet["hidden_states"]["output"].shape == (0, 2)
    # Frozen full-payload construction can succeed even when the shipped
    # Talker cannot build embeddings. Live publication rejects this case.
    with pytest.raises(IndexError):
        talker.talker_preprocess(
            torch.zeros(5, dtype=torch.long),
            torch.zeros(5, 2),
            _omni_num_computed_tokens=0,
            _omni_prompt_len=5,
            **packet,
        )


async def _cancel_failed_receiver(receiver, signals, expected_reason):
    import asyncio
    from typing import Any

    from vllm.v1.engine import FinishReason

    from tests.core.sched.test_omni_scheduler_mixin_timeouts import _PermanentSendScheduler
    from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
    from vllm_omni.engine.worker_stream import WorkerStream

    # The producer request is already gone when the terminal flush fails.
    sched = _PermanentSendScheduler({})
    sched._latest_omni_connector_output = signals
    sched._process_pending_omni_inputs("ar")
    outputs: dict[int, Any] = {}
    sched._attach_finished_request_sets(outputs, synthesize_abort_outputs=False)
    assert list(outputs) == [2]
    (failure,) = outputs[2].outputs
    assert failure.request_id == "bad" and failure.finish_reason == FinishReason.ERROR
    assert expected_reason in failure.stop_reason
    aborts = []

    async def abort(ids):
        aborts.append(ids)
        receiver.abort_requests(set(ids))
        receiver.drain_outputs()

    class Pool:
        abort_requests = staticmethod(abort)

        def release_bindings(self, ids):
            pass

        def schedule_release_request_resources(self, ids):
            receiver.release_shm_resources(ids)

    queue: asyncio.Queue = asyncio.Queue()
    engine: Any = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[],
        stage_metadata=[],
    )
    engine.stage_pools = [Pool()]
    engine.request_states["bad"] = OrchestratorRequestState(
        request_id="bad", final_stage_id=2, shm_stream_ids=(WorkerStream("bad"),)
    )
    await engine._handle_stage_error(0, failure, error=failure.stop_reason)
    message = queue.get_nowait()
    assert message.request_id == "bad" and message.error == failure.stop_reason
    assert not message.fatal and queue.empty()
    assert aborts == [["bad"]] and not engine.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("category", ["empty_decode", "missing", "incomplete"])
async def test_incomplete_speech_only_fails_its_live_handoff_before_publication(native, atomic, category):
    from tests.worker.test_rust_full import _plane

    _, configs = _deployment(atomic)
    with ExitStack() as stack:
        sender, receiver = (_plane(cfg, stack) for cfg in configs[:2])
        peer = native.ShmBackend(sender.report()[2], 1, atomic)
        stack.callback(peer.close)
        for name in ("bad", "good", "text_only"):
            request = _request()
            request.req_id = request.external_req_id = name
            request.prompt_token_ids = [1, 2, 3]
            if name == "text_only":
                request.additional_information = serialize_additional_information({"omni_final_stage_id": 0})
            else:
                receiver.register_receivers([OmniChunkRecvHandle(name, name)])
            sender.register_request(request)
        output = _output(0)
        output.req_ids = ["bad", "good", "text_only"]
        output.sampled_token_ids = [[5], [5], [5]]
        output.pooler_output = output.inter_stage_outputs = [{"hidden": torch.ones(3, 2)} for _ in output.req_ids]
        if category == "missing":
            output.inter_stage_outputs[0] = {}
        elif category == "incomplete":
            output.inter_stage_outputs[0] = {"hidden": torch.ones(2, 2)}
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.drain_outputs()
        assert sender.coverage()["producer"]["built"] == 0
        assert not sender.get_omni_connector_output().permanent_send_failures

        more = _output(0)
        more.req_ids = ["good"]
        more.sampled_token_ids = [[6]]
        more.inter_stage_outputs = more.pooler_output = [{"hidden": torch.ones(1, 2)}]
        sender.reserve_output(more)
        sender.publish_output(more)
        sender.request_terminal({"bad", "good", "text_only"})
        sender.drain_outputs()
        signals = sender.get_omni_connector_output()
        assert set(signals.permanent_send_failures) == {"bad"}
        assert not sender.get_omni_connector_output().permanent_send_failures
        stats = sender.coverage()
        assert stats["producer"].get("qwen25_empty_decode", 0) == int(category == "empty_decode")
        assert stats["producer"]["request_errors"] == 1
        assert stats["producer"]["built"] == 2 and stats["producer"]["emitted"] == 1
        assert stats["endpoint"]["sent"] == stats["endpoint"]["submitted"] == 1
        assert stats["quiescent"]
        await _cancel_failed_receiver(
            receiver, signals, "represented decode row" if category == "empty_decode" else "complete Thinker prefill"
        )
        assert peer.claim("bad_0_0")[0] == peer.claim("text_only_0_0")[0] == "miss"
        _until(lambda: receiver.coverage()["endpoint"]["received"] == 1)
        assert receiver.recv_full_payload_inputs(None) is not None
        assert receiver.pop_local_stage_payload("bad") is None
        assert receiver.pop_local_stage_payload("good")["ids"]["output"] == [5]
        receiver.abort_requests({"good"})
        receiver.drain_outputs()
        _until(lambda: receiver.coverage()["quiescent"])
        assert receiver.coverage()["endpoint"]["quarantined"] == 0


def test_scalar_speaker_is_positional_only_for_the_thinker(native):
    prompt = {"additional_information": {"speaker": ["Ethan"]}}
    sources = [_source("A"), _source("B")]
    for path, reference in ((THINKER, ref.thinker2talker_token_only), (TALKER, ref.talker2code2wav_token_only)):
        rows = resolve_input_processor(path + "_token_only")(sources, prompt)
        _equal(rows, reference(sources, prompt))
        assert rows[0]["additional_information"] == prompt["additional_information"]
        assert bool(rows[1]["additional_information"]) == (path == TALKER)


def test_qwen3_stateful_adapter_keeps_offsets_between_independent_stateless_calls(native):
    from tests.worker.test_rust_full import PROMPT, TOKEN_ONLY

    state = SimpleNamespace(enabled=True, bridge_states={}, new_prompt_len_snapshot=0)
    source = _source(prompt=PROMPT, tokens=[1, 2])
    source.finished = False
    adapter = resolve_input_processor(TOKEN_ONLY)
    (before,) = adapter([source], {}, streaming_context=state)
    assert before["prompt_token_ids"]
    resolve_input_processor(THINKER + "_token_only")([source], {}, streaming_context=state)
    (after,) = adapter([source], {}, streaming_context=state)
    assert after["prompt_token_ids"] == []
    fresh = SimpleNamespace(enabled=True, bridge_states={}, new_prompt_len_snapshot=0)
    assert adapter([source], {}, streaming_context=fresh) == [before]


def _schedule(prompt, tokens, params):
    from vllm.v1.request import Request

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler

    scheduler = object.__new__(OmniARScheduler)
    scheduler.max_model_len = 8192
    scheduler.num_spec_tokens = 0
    request = Request("r", prompt, params, None)
    request.num_computed_tokens = len(prompt) + len(tokens) - 1
    accepted, stopped = scheduler._update_request_with_output(request, list(tokens))
    assert stopped and accepted == list(request.output_token_ids)
    return accepted


@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("separate", [True, False])
def test_live_overshoot_is_fenced_before_alignment_and_scheduler_sizing(native, atomic, separate):
    from vllm import SamplingParams

    from tests.worker.test_rust_full import _plane

    _, configs = _deployment(atomic)
    with ExitStack() as stack:
        source, talker, audio = (_plane(cfg, stack) for cfg in configs)
        for receiver in talker, audio:
            receiver.register_receivers([OmniChunkRecvHandle("r", "s")])
        thinker = _request()
        thinker.prompt_token_ids = [1, 2, 3]
        eos = 57
        thinker.sampling_params = SamplingParams(max_tokens=32)
        thinker.sampling_params.update_from_generation_config({}, eos)
        sampled = [5, 6, eos, 55]
        assert _schedule(thinker.prompt_token_ids, sampled, thinker.sampling_params) == [5, 6, eos]
        source.register_request(thinker)
        # Include a captured EOS row explicitly, so row alignment cannot
        # accidentally hide a token history that ran past the sampled stop.
        hidden = torch.arange(12).reshape(6, 2)
        _send(source, sampled[:3] if separate else sampled, hidden)
        if separate:
            _send(source, [55], torch.tensor([[70, 71]]))
        data = _finish(source, talker)
        assert data["ids"]["output"] == [5, 6]
        assert torch.equal(data["hidden_states"]["output"], hidden[3:5].float())
        voice = _request()
        voice.prompt_token_ids = [START, PAD, PAD, PAD, END]
        voice.sampling_params = SamplingParams(stop_token_ids=[END], max_tokens=32)
        sampled = [START, 42, END, 77]
        accepted = _schedule(voice.prompt_token_ids, sampled, voice.sampling_params)
        assert accepted == [START, 42, END]
        (row,) = resolve_input_processor(TALKER + "_token_only")([_source(tokens=accepted)])
        talker.register_request(voice)
        _send(talker, sampled[:3] if separate else sampled)
        if separate:
            _send(talker, [77])
        rendered = _finish(talker, audio)
        assert rendered["codes"]["audio"] == [42]
        assert row["prompt_token_ids"] == [0]
        audio.abort_requests({"r"})
