# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare MiniCPM-o engine handoffs, including the asynchronous submit boundary."""

import base64
import subprocess
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.stage_input_processors.test_minicpmo_4_5_omni import _ledger_output, _output
from tests.worker.test_rust_qwen3_tts import _equal
from tests.worker.test_rust_stage_topology import _open, _project, _stages
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import pack_duplex_prompt_ids
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import unpack_handoff_tensor
from vllm_omni.model_executor.stage_input_processors import minicpmo_4_5_omni as m4
from vllm_omni.model_executor.stage_input_processors import minicpmo_5_5 as m5
from vllm_omni.worker.rust_full import resolve_input_processor, verify_rust_full_stages

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
FOUR = m4.__name__ + ".llm2tts"
FIVE = m5.__name__ + ".llm2tts"
KEY = "minicpmo45_tts_handoff"
SPECIAL = {
    "tts_bos_token_id": 9301,
    "tts_eos_token_id": 9302,
    "listen_token_id": 9303,
    "speak_token_id": 9304,
    "chunk_eos_token_id": 9308,
    "chunk_tts_eos_token_id": 9309,
    "turn_eos_token_id": 9310,
    "duplex_tools_enabled": 0,
}


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _context(decoder=None, **owner):
    duplex = {"session_id": "work", "epoch": 1, "turn_id": 3, "model_turn_id": 3, **owner}
    return SimpleNamespace(enabled=True, bridge_states={"duplex": duplex}, source_token_decoder=decoder)


def _unit(ids, *, ledger=None, positions=None, special=None, request="r", prefix=(), packed=False):
    if ledger is None:
        ledger = ids
    if positions is None:
        positions = list(range(len(ledger)))
    prompt = [101, 102]
    source = _output(
        prompt_ids=prompt,
        output_ids=list(ids),
        latent=torch.arange(len(ledger) * 3, dtype=torch.float32).reshape(-1, 3),
        multimodal_output={
            "duplex_prompt_token_ids": pack_duplex_prompt_ids(prompt) if packed else prompt,
            "latent_input_ids": torch.tensor(ledger),
            "latent_positions": torch.tensor(positions),
            "meta": dict(SPECIAL, **(special or {})),
        },
        request_id=request,
    )
    source.outputs[0].cumulative_token_ids = [*prefix, *ids]
    return source


def _compare(path, sources, prompt=None, contexts=(None, None), multimodal=False):
    ref = m5.llm2tts if path == FIVE else m4.llm2tts
    want = ref(sources, prompt, multimodal, contexts[0])
    got = resolve_input_processor(path)(sources, prompt, multimodal, contexts[1])
    assert len(got) == len(want)
    for actual, expected in zip(got, want, strict=True):
        _equal(actual, expected)
    if contexts[0] is not None:
        assert contexts[0].bridge_states["duplex"] == contexts[1].bridge_states["duplex"]
    return got


@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("case", ["prefix", "draft", "mismatch", "gap", "empty", "ordinary", "length"])
def test_turn_uses_only_the_latest_matching_forwarded_prefix(native, path, case):
    markers = (248100, 248101) if path == FIVE else (151703, 151704)
    prompt = [101, markers[0]]
    ids = [41, 42, 43, markers[1]]
    rows = [(41, 2), (42, 3), (43, 4)]
    if case == "draft":
        rows.insert(0, (999, 2))
    if case == "mismatch":
        rows.append((999, 3))
    if case == "gap":
        rows.pop(1)
    source = _ledger_output(prompt, ids, rows)
    mm = source.outputs[0].multimodal_output
    if case in {"ordinary", "length", "empty"}:
        mm["latent"] = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    if case == "ordinary":
        mm.pop("latent_input_ids")
    if case == "empty":
        for key in ("latent", "latent_positions", "latent_input_ids"):
            mm[key] = mm[key][:0]
    source.outputs[0].cumulative_text = "complete"
    source.outputs[0].cumulative_token_ids = ids
    source.outputs[0].token_ids = ids[-1:]
    (row,) = _compare(path, [source])
    buffer = row["model_intermediate_buffer"]
    assert buffer["ids"]["tts"] == ([] if case == "empty" else [41] if case in {"mismatch", "gap"} else [41, 42, 43])
    assert buffer["llm_output_token_ids"] == ids and buffer["llm_output_token_ids"] is not ids
    assert buffer["llm_output_token_ids"] is buffer["ids"]["output"]
    assert buffer["llm_output_text"] == ["complete"]


@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("packed", [False, True])
def test_latest_duplex_span_wins_even_without_forwarded_terminator(native, path, packed):
    ids = [9304, 31, 32, 9308]
    ledger = [*ids, 99, *ids[:-1], 77]
    source = _unit(ids, ledger=ledger, positions=[10, 11, 12, 13, 22, 30, 31, 32, 61], packed=packed)
    (row,) = _compare(path, [source], contexts=(_context(), _context()))
    buffer = row["model_intermediate_buffer"]
    assert buffer["ids"]["tts"] == [31, 32]
    _equal(unpack_handoff_tensor(buffer["hidden_states"]["tts"]), torch.arange(18, 24).float().view(2, 3))


@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("fault", ["missing", "length", "gap", "snapshot", "after_decode", "after_ledger"])
def test_failed_ledger_and_conditioning_do_not_consume_the_earlier_segment(native, path, fault, monkeypatch):
    prefix = [9304, 4, 9308]

    def decoder(ids):
        return "".join(str(i) for i in ids if i < 100)

    context = _context(decoder)
    proc = resolve_input_processor(path)
    proc([_unit(prefix)], None, False, context)
    prior = context.bridge_states[KEY]
    ids = [9304, 41, 42, 9310, 9308]
    bad = _unit(ids, prefix=prefix)
    row = bad.outputs[0].multimodal_output
    if fault == "missing":
        row.pop("latent_input_ids")
    if fault == "length":
        row["latent_positions"] = torch.arange(2)
    if fault == "gap":
        row["latent_positions"][2] = 99
    if fault == "snapshot":
        row["duplex_prompt_token_ids"] = b"\x00"
    if fault == "after_decode":
        row["latent_input_ids"][2] = 0
    with monkeypatch.context() as patch:
        if fault == "after_ledger":

            def fail(*args):
                raise ValueError("injected conditioning failure")

            patch.setattr(torch.Tensor, "contiguous", fail)
        with pytest.raises(ValueError):
            proc([bad], None, False, context)
    assert context.bridge_states[KEY] is prior
    assert context.bridge_states["duplex"]["model_turn_id"] == 3
    (got,) = proc([_unit(ids, prefix=prefix)], None, False, context)
    info = got["model_intermediate_buffer"]
    assert info["meta"]["streaming_condition_seq"] == 1 and info["ids"]["tts"] == [41, 42, 9310]
    assert context.bridge_states["duplex"]["model_turn_id"] == 4


@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("explicit", [False, True])
def test_reference_precedence_and_invalid_runtime_config_are_atomic(native, path, explicit):
    source = _unit([9304, 42, 9308])
    audio = torch.tensor([0.25, 0.5]).numpy().tobytes()
    runtime = {"ref_audio_data": base64.b64encode(audio).decode(), "ref_audio_sample_rate_hz": 16000}
    contexts = (_context(runtime_config=runtime), _context(runtime_config=runtime))
    prompt = {"_minicpmo45_reference_audio": ([0.75], 22050)} if explicit else None
    (row,) = _compare(path, [source], prompt, contexts)
    buffer = row["model_intermediate_buffer"]
    assert buffer["meta"]["ref_audio_sr"] == (22050 if explicit else 16000)
    assert native.unpack_minicpm_handoff(buffer["codes"]["ref"]).tolist() == ([0.75] if explicit else [0.25, 0.5])
    for malformed in [
        {"ref_audio_path": "bad-path"},
        {"tts_ref_audio_path": True},
        {"ref_audio_data": "!!"},
        {"ref_audio_data": 1},
        {"ref_audio_data": "YQ=="},
        {"ref_audio_data": "AA==", "ref_audio_format": "wav"},
    ]:
        context = _context(runtime_config=malformed)
        ref = m4.llm2tts if path == FOUR else m5.llm2tts
        with pytest.raises((ValueError, TypeError)) as error:
            ref([source], None, False, _context(runtime_config=malformed))
        with pytest.raises(type(error.value)):
            resolve_input_processor(path)([source], None, False, context)
        assert KEY not in context.bridge_states


@pytest.mark.parametrize("path", [FOUR, FIVE])
def test_reentrant_turn_change_and_generation_fence_reject_late_decoder(native, path):
    context = _context()
    processor = resolve_input_processor(path)
    source = _unit([9304, 4, 9308])
    source.segment_generation = 3

    def decode(ids, **kwargs):
        context.bridge_states["duplex"]["turn_id"] = 4
        return "stale"

    context.source_token_decoder = decode
    with pytest.raises(RuntimeError, match="stale"):
        processor([source], None, False, context)
    assert KEY not in context.bridge_states
    context.source_token_decoder = lambda ids: "text"
    processor([source], None, False, context)
    prior = context.bridge_states[KEY]
    source.segment_generation = 2
    with pytest.raises(RuntimeError, match="stale"):
        processor([source], None, False, context)
    assert context.bridge_states[KEY] is prior


@pytest.mark.parametrize("path", [FOUR, FIVE])
def test_current_unit_listens_stop_at_chunk_and_retain_turn_eos(native, path):
    from tests.model_executor.stage_input_processors import test_minicpmo_4_5_live as live

    marker = live.MARKER
    for ids in [
        [marker["listen"]],
        [22, marker["chunk_eos"]],
        [11, 12, marker["chunk_eos"], marker["listen"], 13, 14, marker["turn_eos"], marker["chunk_tts_eos"]],
    ]:
        source = live._output(ids, live._ledger(ids))
        _compare(path, [source], {"minicpmo_live": marker})


def _tokenizer(text):
    from tokenizers import Tokenizer, decoders, models

    vocab = {f"<0x{i:02X}>": i for i in text.encode()}
    tokenizer = Tokenizer(models.WordLevel(vocab))
    tokenizer.decoder = decoders.ByteFallback()
    return tokenizer


@pytest.mark.parametrize("text", ["中文。", "salut!", "é🎶"])
def test_incremental_decoding_matches_every_utf8_split(native, text):
    tokenizer = _tokenizer(text)
    ids = list(text.encode())
    for split in range(1, len(ids)):
        first = [9304, *ids[:split], 9308]
        second = [9304, *ids[split:], 9308]
        contexts = (_context(tokenizer.decode), _context(tokenizer.decode))
        spoken = ""
        for source in (_unit(first), _unit(second, prefix=first)):
            (row,) = _compare(FIVE, [source], None, contexts)
            spoken += row["model_intermediate_buffer"]["meta"]["native_duplex_segment_text"]
        assert spoken == text


def test_55_tools_never_decode_omitted_slots_and_malformed_slotted_outputs_fail(native):
    calls = []

    def decode(ids, **kwargs):
        calls.extend(ids)
        return "".join(chr(i) for i in ids if i < 128)

    options = {"spoken_end_token_id": 9, "non_spoken_end_token_id": 8, "duplex_tools_enabled": 1}
    source = _unit([9304, 65, 9308, 9, 222, 223, 8], special=options)
    (got,) = _compare(FIVE, [source], None, (_context(decode), _context(decode)))
    assert got["model_intermediate_buffer"]["ids"]["tts"] == [65]
    assert calls and set(calls) <= {9304, 65, 9308}
    with pytest.raises(ValueError, match="spoken slot"):
        resolve_input_processor(FIVE)([_unit([9304, 65, 9, 222], special=options)], None, False, _context())


def test_delegate_units_flush_once_retain_protocol_text_and_restart_speech(native):
    tags = {"delegate_open_token_id": 21, "delegate_close_token_id": 22}

    def decode(ids, **kwargs):
        return "".join({3: "yes", 4: "secret", 5: "new."}.get(i, "") for i in ids)

    contexts = (_context(decode), _context(decode))
    prefix: list[int] = []
    results = []
    for ids in ([9304, 3, 9308], [21, 4, 9308], [9304, 4, 9308], [22, 5, 9310, 9308]):
        source = _unit(ids, prefix=prefix, special=tags)
        (row,) = _compare(FOUR, [source], None, contexts)
        prefix.extend(ids)
        results.append(row["model_intermediate_buffer"])
    assert [b["ids"]["tts"] for b in results] == [[3], [], [], [5, 9310]]
    assert [b["meta"]["speech_flush"] for b in results] == [False, True, False, False]
    assert results[1]["llm_output_text"] == ["<delegate>secret"]
    assert results[-1]["meta"]["replace_streaming_prompt"] and results[-1]["meta"]["turn_text_ends_sentence"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["turn", "duplex"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", [FOUR, FIVE])
async def test_shipped_profiles_use_one_physical_edge_and_require_prewarm_binding(
    native, monkeypatch, path, mode, stream
):
    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", mode)
    key = "minicpmo_4_5" if path == FOUR else "minicpmo_5_5"
    stages, transfer = _stages(key, stream, file="minicpmo_4_5_turn.yaml" if mode == "turn" and path == FOUR else None)
    configs = _project(stages, transfer)
    with ExitStack() as stack:
        planes, pools = _open(stages, configs, stack)
        await verify_rust_full_stages(pools)
        assert not planes[0]._route.needs_transport
        if mode != "duplex" or not stream:
            with pytest.raises(RuntimeError, match="resumable"):
                planes[0].register_request(_duplex_admission("r", "wire"))
        assert planes[1]._route.inbound is None
        assert planes[1]._route.outbound == planes[2]._route.inbound == (1, 2)
        assert pools[1].stage_client.custom_process_input_func.path == path
        assert type(pools[2].stage_client.async_chunk_prewarm_payload_func) is native.PrewarmPolicy
        pools[2].stage_client.async_chunk_prewarm_payload_func = None
        with pytest.raises(ValueError, match="Missing declared"):
            await verify_rust_full_stages(pools)


def _forbidden(*args, **kwargs):
    pytest.fail("native bridge called a Python payload processor")


def _engine(path, tokenizer):
    from tests.engine import test_orchestrator_stage_input_bridge as ref
    from vllm_omni.engine.worker_stream import WorkerStream

    client = ref.FakeStageClient(final_output=True, custom_process_input_func=resolve_input_processor(path))
    pools = [
        ref.StagePool(
            stage,
            [worker],
            output_processor=ref.FakeOutputProcessor(tokenizer=tokenizer if stage == 0 else None),
            stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=128)),
        )
        for stage, worker in enumerate([ref.FakeStageClient(final_output=True), client])
    ]
    engine = ref.Orchestrator(
        request_async_queue=ref.janus.Queue().async_q,
        output_async_queue=ref.janus.Queue().async_q,
        rpc_async_queue=ref.janus.Queue().async_q,
        stage_pools=pools,
        stage_metadata=[ref.stage_metadata_for_client(i, pool.stage_client) for i, pool in enumerate(pools)],
        async_chunk=False,
    )
    request = ref.OrchestratorRequestState(
        request_id="r",
        prompt={},
        sampling_params_list=[ref.SamplingParams(max_tokens=4) for _ in pools],
        final_stage_id=1,
        shm_stream_ids=(WorkerStream("r"),),
    )
    request.streaming.enabled = True
    request.streaming.bridge_states.update(_context().bridge_states)
    engine.request_states["r"] = request
    return engine, request, pools[1], client


async def _forward(engine, state, source):
    return await engine._forward_to_next_stage_unguarded("r", 0, source, state, is_streaming_session=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [FOUR, FIVE])
async def test_receipt_commits_only_after_real_replica_submit_and_rechecks_turn(native, monkeypatch, path):
    engine, state, pool, client = _engine(path, _tokenizer("ABC"))
    states = state.streaming.bridge_states
    monkeypatch.setattr(m4, "llm2tts", _forbidden)
    monkeypatch.setattr(m5, "llm2tts", _forbidden)
    monkeypatch.setattr(OmniSerializer, "serialize", _forbidden)
    first = [9304, 65, 9308]
    second = [9304, 66, 9310, 9308]
    submit = pool.submit_initial

    async def during(*args, **kwargs):
        assert KEY not in states
        result = await submit(*args, **kwargs)
        states["duplex"].update(turn_id=4, model_turn_id=4)
        return result

    monkeypatch.setattr(pool, "submit_initial", during)
    await _forward(engine, state, _unit(first))
    assert 1 in state.stage_submit_ts
    assert states[KEY].condition_seq == 0
    assert states["duplex"]["model_turn_id"] == 4
    assert state.streaming.source_token_decoder is None
    await _forward(engine, state, _unit(second, prefix=first))
    assert len(client.add_request_calls) == 2
    info = client.add_request_calls[-1][0].model_intermediate_buffer
    assert info["llm_output_text"] == ["B"]
    assert info["meta"]["turn_start"] and info["meta"]["streaming_condition_seq"] == 1
    assert info["duplex"]["turn_id"] == 4 and states["duplex"]["model_turn_id"] == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["build", "submit", "replay"])
async def test_late_or_failed_forward_cannot_commit_to_the_next_owner(native, monkeypatch, when):
    engine, state, pool, client = _engine(FIVE, _tokenizer("B"))
    states = state.streaming.bridge_states
    data = _unit([9304, 66, 9308])
    if when == "build":
        build = engine._build_next_stage_request

        async def advance(*args, **kwargs):
            request = await build(*args, **kwargs)
            states["duplex"].update(turn_id=4, model_turn_id=4)
            return request

        monkeypatch.setattr(engine, "_build_next_stage_request", advance)
        await _forward(engine, state, data)
        assert not client.add_request_calls
        assert states[KEY].condition_seq == -1 and states[KEY].turn_id is None
        return
    elif when == "submit":

        async def fail(*args, **kwargs):
            raise RuntimeError("worker rejected")

        monkeypatch.setattr(pool, "submit_initial", fail)
        with pytest.raises(RuntimeError, match="worker rejected"):
            await _forward(engine, state, data)
    else:
        submit = pool.submit_initial

        async def replace(*args, **kwargs):
            result = await submit(*args, **kwargs)
            engine.request_states["r"] = _engine(FIVE, None)[1]
            return result

        monkeypatch.setattr(pool, "submit_initial", replace)
        await _forward(engine, state, data)
        assert KEY not in engine.request_states["r"].streaming.bridge_states
    assert KEY not in states


def test_failed_utf8_continuation_discards_only_the_prepared_decoder(native, monkeypatch):
    tokenizer = _tokenizer("é")
    context = _context(tokenizer.decode)
    proc = resolve_input_processor(FIVE)
    first = [9304, 0xC3, 9308]
    proc([_unit(first)], None, False, context)
    before = context.bridge_states[KEY]
    # Consumption of the continuation byte precedes voice validation.
    # A failed handoff must leave the committed decoder usable.
    owner = context.bridge_states["duplex"]
    owner["runtime_config"] = {"ref_audio_data": "*"}
    last = _unit([9304, 0xA9, 9308], prefix=first)
    with pytest.raises(ValueError, match="ref_audio_data"):
        proc([last], None, False, context)
    assert context.bridge_states[KEY] is before
    owner.pop("runtime_config")
    (got,) = proc([last], None, False, context)
    assert got["model_intermediate_buffer"]["llm_output_text"] == ["é"]


def test_uncloneable_tokenizer_does_not_step_committed_state(native, monkeypatch):
    from tokenizers import decoders

    class NoCopy:
        def __init__(self, **kwargs):
            self.calls = 0

        def step(self, backend, token):
            self.calls += 1
            assert self.calls == 1
            return "x"

        def __copy__(self):
            return self

    monkeypatch.setattr(decoders, "DecodeStream", NoCopy)
    proc = resolve_input_processor(FIVE)
    context = _context(_tokenizer("A").decode)
    first = [9304, 65, 9308]
    proc([_unit(first)], None, False, context)
    before = context.bridge_states[KEY]
    with pytest.raises(RuntimeError, match="independent DecodeStream"):
        proc([_unit(first, prefix=first)], None, False, context)
    assert before is context.bridge_states[KEY]


def test_reentrant_decoder_cannot_override_nested_success(native):
    context = _context()
    proc = resolve_input_processor(FOUR)

    def callback(ids, **kwargs):
        context.source_token_decoder = None
        proc([_unit([9304, 101, 9308], request="fresh")], None, False, context)
        return "stale"

    context.source_token_decoder = callback
    with pytest.raises(RuntimeError, match="stale"):
        proc([_unit([9304, 42, 9308], request="old")], None, False, context)
    assert context.bridge_states[KEY].request_id == "fresh"


def test_native_language_launch_excludes_all_legacy_processor_modules(native):
    code = """
import sys

class Guard:
    def find_spec(self,name,path=None,target=None):
        if name.rsplit('.',1)[-1] in {"minicpmo_4_5_omni","minicpmo_5_5"} and ".stage_input_processors." in name:
            raise AssertionError(name)

sys.meta_path.insert(0,Guard())
from types import SimpleNamespace as S
import torch
from vllm_omni.worker.rust_full import resolve_input_processor
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
def deny(*args):
    raise AssertionError("legacy serializer")
OmniSerializer.serialize=OmniSerializer.deserialize=deny
source=S(request_id="r",prompt_token_ids=[1],outputs=[S(token_ids=[2],text="ok",hidden_states=torch.ones(2,3))])
for module in ("minicpmo_4_5_omni","minicpmo_5_5"):
    proc=resolve_input_processor("vllm_omni.model_executor.stage_input_processors."+module+".llm2tts")
    assert proc([source])[0]["model_intermediate_buffer"]["ids"]["tts"]==[2]
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=60)
    assert not result.returncode, result.stderr[-1500:]


@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("same_turn", [False, True])
def test_same_talker_survives_epoch_and_detects_actual_prefix_restart(native, path, restart, same_turn):
    contexts = tuple(_context(_tokenizer("AB").decode) for _ in range(2))
    first = [9304, 65, 9308]
    second = [9304, 66, 9308]
    _compare(path, [_unit(first)], contexts=contexts)
    for ctx in contexts:
        turn = 3 if same_turn else 0
        ctx.bridge_states["duplex"].update(epoch=2, turn_id=turn, model_turn_id=turn)
    prefix = [] if restart else first
    (row,) = _compare(path, [_unit(second, prefix=prefix, ledger=prefix + second)], contexts=contexts)
    info = row["model_intermediate_buffer"]
    assert info["ids"]["tts"] == [66]
    assert info["meta"]["streaming_condition_seq"] == 1


def _talker_accepts(buffers):
    from vllm.v1.request import RequestStatus

    from tests.core.sched.test_omni_ar_scheduler_streaming import _make_talker_update, _native_talker_session

    scheduler, session = _native_talker_session("full_attention", buffers[0]["meta"]["next_stage_prompt_len"])
    scheduler._streaming_context_overflow = {}
    session.model_intermediate_buffer = buffers[0]
    for seq, buffer in enumerate(buffers[1:], 1):
        update = _make_talker_update(buffer["meta"]["next_stage_prompt_len"], reserve=26, condition_seq=seq)
        update.model_intermediate_buffer = buffer
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        scheduler.num_waiting_for_streaming_input = 1
        assert scheduler._update_request_as_session(session, update)
        assert session.model_intermediate_buffer["meta"]["streaming_condition_seq"] == seq
        session.append_output_token_ids([7, 8, 9, 6561])
        session.num_computed_tokens = session.num_tokens - 1
    scheduler.finish_requests.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("when", ["before", "submit"])
async def test_interrupted_submit_keeps_the_accepted_cursor_and_identity_only(native, monkeypatch, path, when):
    import asyncio

    engine, state, pool, client = _engine(path, _tokenizer("ABC"))
    states = state.streaming.bridge_states
    first, second, third = ([9304, n, 9308] for n in (65, 66, 67))
    await _forward(engine, state, _unit(first))
    prior = states[KEY]
    entered = asyncio.Event()
    hold = asyncio.Event()
    submit = pool.submit_update

    async def parked(*args, **kwargs):
        result = await submit(*args, **kwargs)
        entered.set()
        await hold.wait()
        return result

    monkeypatch.setattr(pool, "submit_update", parked)
    if when == "before":
        states["duplex"].update(epoch=2, turn_id=0, model_turn_id=0)
    pending = asyncio.create_task(_forward(engine, state, _unit(second, prefix=first, ledger=first + second)))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert states[KEY] is prior
        if when == "submit":
            states["duplex"].update(epoch=2, turn_id=0, model_turn_id=0)
    finally:
        hold.set()
        await asyncio.wait_for(pending, 5)
    assert states[KEY].condition_seq == 1 and states["duplex"]["model_turn_id"] == 0
    await _forward(engine, state, _unit(third, prefix=first + second, ledger=first + second + third))
    buffers = [call[0].model_intermediate_buffer for call in client.add_request_calls]
    assert [b["ids"]["tts"] for b in buffers] == [[65], [66], [67]]
    assert [b["meta"]["streaming_condition_seq"] for b in buffers] == [0, 1, 2]
    assert [b["meta"]["turn_start"] for b in buffers] == [True, when == "before", when == "submit"]
    assert buffers[2]["duplex"]["epoch"] == 2 and buffers[2]["duplex"]["turn_id"] == 0
    _talker_accepts(buffers)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [FOUR, FIVE])
@pytest.mark.parametrize("when", ["build", "submit"])
@pytest.mark.parametrize("change", [False, True])
@pytest.mark.parametrize("ends", [False, True])
async def test_sync_during_handoff_compares_identities_by_value_and_snapshots_config(
    native, monkeypatch, path, when, change, ends
):
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator

    engine, state, pool, client = _engine(path, _tokenizer("ABC"))

    def refresh(value):
        # Real append synchronization replaces both dicts, fence and equal
        # integers. The prepared row owns its config until the next unit.
        owner = SimpleNamespace(
            session_id="work",
            fence=DuplexFence("work", int("1001"), int("2001")),
            session_config={"session": value},
            runtime_config={"runtime": value},
        )
        DuplexOrchestrator._sync_bridge_state(state, owner)

    refresh(1)
    first = [9304, 65, 9308]
    second = [9304, 66, 9310, 9308] if ends else [9304, 66, 9308]
    third = [9304, 67, 9308]
    await _forward(engine, state, _unit(first))
    hook, method = (engine, "_build_next_stage_request") if when == "build" else (pool, "submit_update")
    original = getattr(hook, method)

    async def during(*args, **kwargs):
        result = await original(*args, **kwargs)
        refresh(2 if change else 1)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(hook, method, during)
        await _forward(engine, state, _unit(second, prefix=first, ledger=first + second))
    await _forward(engine, state, _unit(third, prefix=first + second, ledger=first + second + third))
    buffers = [call[0].model_intermediate_buffer for call in client.add_request_calls]
    assert [b["meta"]["streaming_condition_seq"] for b in buffers] == [0, 1, 2]
    assert [b["ids"]["tts"] for b in buffers] == [[65], [66, 9310] if ends else [66], [67]]
    assert buffers[1]["duplex"]["runtime_config"] == {"runtime": 1}
    assert buffers[2]["duplex"]["runtime_config"] == {"runtime": 2 if change else 1}
    assert buffers[2]["duplex"]["turn_id"] == 2001 + int(ends)
    assert buffers[2]["meta"]["turn_start"] == ends
    assert bool(buffers[2]["meta"].get("replace_streaming_prompt")) == ends


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [FOUR, FIVE])
async def test_stale_build_skips_only_abandoned_prefix(native, monkeypatch, path):
    engine, state, _, client = _engine(path, _tokenizer("ABC"))
    first, second, third = ([9304, n, 9308] for n in (65, 66, 67))
    await _forward(engine, state, _unit(first))
    original = engine._build_next_stage_request

    async def during(*args, **kwargs):
        result = await original(*args, **kwargs)
        state.streaming.bridge_states["duplex"].update(epoch=2, turn_id=0, model_turn_id=0)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_build_next_stage_request", during)
        await _forward(engine, state, _unit(second, prefix=first, ledger=first + second))
    await _forward(engine, state, _unit(third, prefix=first + second, ledger=first + second + third))
    buffers = [call[0].model_intermediate_buffer for call in client.add_request_calls]
    assert [b["ids"]["tts"] for b in buffers] == [[65], [67]]
    assert [b["meta"]["streaming_condition_seq"] for b in buffers] == [0, 1]
    _talker_accepts(buffers)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_unknown_outcome_blocks_reissue_on_same_request(native, monkeypatch, cancel):
    import asyncio

    engine, state, pool, client = _engine(FIVE, _tokenizer("A"))
    source = _unit([9304, 65, 9308])
    submit = pool.submit_initial
    error = asyncio.CancelledError if cancel else RuntimeError

    async def ambiguous(*args, **kwargs):
        await submit(*args, **kwargs)
        raise error("submit outcome unknown")

    with monkeypatch.context() as patch:
        patch.setattr(pool, "submit_initial", ambiguous)
        with pytest.raises(error, match="outcome unknown"):
            await _forward(engine, state, source)
    assert KEY not in state.streaming.bridge_states
    with pytest.raises(RuntimeError, match="unresolved MiniCPM-o"):
        resolve_input_processor(FIVE)([source], None, False, state.streaming)
    assert len(client.add_request_calls) == 1
    fresh = _context(_tokenizer("A").decode)
    assert len(resolve_input_processor(FIVE)([source], None, False, fresh)) == 1


def test_duplex_55_requires_independent_decoder_at_deployment(native, monkeypatch):
    from tokenizers import decoders

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "duplex")
    monkeypatch.setattr(decoders, "DecodeStream", object)
    with pytest.raises(RuntimeError, match="independent DecodeStream"):
        stages, transfer = _stages("minicpmo_5_5", True)
        _project(stages, transfer)


@pytest.mark.parametrize("path", [FOUR, FIVE])
def test_processor_must_match_generation_profile_and_input_stage(native, path):
    key = "minicpmo_4_5" if path == FOUR else "minicpmo_5_5_audio"
    stages, transfer = _stages(key, True)
    from vllm_omni.distributed.omni_connectors.utils.topology import TOPOLOGY

    graph = _project(stages, transfer)[1].model_config.stage_connector_config[TOPOLOGY]
    graph[1]["processor"] = m5.__name__ + ".tts2code2wav" if path == FOUR else m4.__name__ + ".tts2code2wav_async_chunk"
    with pytest.raises(ValueError, match="MiniCPM-o"):
        native.StageRoute.physical_edges(graph)


@pytest.mark.asyncio
async def test_config_swap_does_not_reset_committed_utf8_decoder(native, monkeypatch):
    engine, state, pool, client = _engine(FIVE, _tokenizer("é"))
    submit = pool.submit_initial

    async def refresh(*args, **kwargs):
        result = await submit(*args, **kwargs)
        state.streaming.bridge_states["duplex"].update(runtime_config={"new": True}, session_config={})
        return result

    monkeypatch.setattr(pool, "submit_initial", refresh)
    head, tail = "é".encode()
    first = [9304, head, 9308]
    await _forward(engine, state, _unit(first))
    await _forward(engine, state, _unit([9304, tail, 9308], prefix=first))
    buffers = [call[0].model_intermediate_buffer for call in client.add_request_calls]
    assert [b["meta"]["native_duplex_segment_text"] for b in buffers] == ["", "é"]
    assert not buffers[1]["meta"]["turn_start"]


def test_late_duplicate_acceptance_cannot_consume_newer_admission(native):
    proc = resolve_input_processor(FIVE)
    context = _context(_tokenizer("AB").decode)
    states = context.bridge_states
    first = [9304, 65, 9308]
    a = proc._engine_policy.begin_submission(context)
    proc([_unit(first)], None, False, a)
    assert a.begin_submit()
    states["duplex"].update(epoch=2, turn_id=0, model_turn_id=0)
    a.accepted()
    prior = states[KEY]
    b = proc._engine_policy.begin_submission(context)
    proc([_unit([9304, 66, 9308], prefix=first)], None, False, b)
    assert b.begin_submit()
    a.accepted()
    assert states[KEY] is prior
    with pytest.raises(RuntimeError, match="unresolved MiniCPM-o"):
        proc([_unit(first)], None, False, context)
    b.accepted()
    accepted = states[KEY]
    b.accepted()
    a.accepted()
    assert accepted is states[KEY] and accepted.condition_seq == 1
    assert set(states) == {KEY, "duplex"}


def _duplex_admission(rid, stream, seq=None):
    from vllm import SamplingParams

    from vllm_omni.core.sched.output import OmniNewRequestData
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt
    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
    from vllm_omni.request import OmniRequest

    tokens = [1, 2, 3, 4]
    prompt = (
        {"prompt_token_ids": tokens}
        if seq is None
        else build_duplex_append_prompt(
            request_id=rid,
            fence=DuplexFence("session", 3, 7),
            seq=seq,
            turn_seq=seq,
            payload={"type": "text", "text_token_ids": [seq]},
            final=False,
            session_config={},
            runtime_config={},
            prompt_token_ids=tokens,
            model_fields={},
        )
    )
    wire = build_engine_core_request_from_tokens(rid, prompt, SamplingParams(stop_token_ids=[9]), resumable=True)
    wire.external_req_id = stream
    request = OmniRequest.from_engine_core_request(wire, block_hasher=None)
    data = OmniNewRequestData.from_request(request, (), tokens)
    assert data.resumable and data.external_req_id == stream
    return data


@pytest.mark.parametrize("profile", ["minicpmo_4_5", "minicpmo_5_5_audio"])
def test_duplex_language_admits_repeated_segments_without_codec_ownership(native, monkeypatch, profile):
    from uuid import uuid4

    from tests.worker import test_rust_minicpm as codec
    from vllm_omni.core.sched.output import OmniChunkRecvHandle

    monkeypatch.setenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", "duplex")
    stages, transfer = _stages(profile, True)
    configs = _project(stages, transfer)
    with ExitStack() as stack:
        (source, sender, receiver), _ = _open(stages, configs, stack)
        sid = uuid4().hex
        for value in (2, 5):
            source.register_request(_duplex_admission("r", sid, value))
            row = {"latent": torch.tensor([value])}
            output = codec._output([row])
            source.reserve_output(output)
            source.publish_output(output)
            assert output.inter_stage_outputs is None and output.pooler_output == [row]
        final = _duplex_admission("r", sid)
        final.resumable = False
        source.register_request(final)
        assert source.request_terminal({"r"}) == 0
        source.abort_requests({"r"})
        assert source.coverage()["endpoint"] is source.coverage()["producer"] is None
        assert not source.pumps_alive()
        with pytest.raises(ValueError, match="no engine-only resumable commits"):
            source.commit_resumable_outputs([object()])

        stream = uuid4().hex
        ready: list = []
        receiver.set_omni_connector_output_sink(ready.append)
        sender.register_request(_duplex_admission("r", stream))
        receiver.register_receivers([OmniChunkRecvHandle("decoder", stream)])
        output = codec._output([codec._duplex_delta(15, 16, turn_end=True)], tokens=[[9]])
        sender.reserve_output(output)
        sender.publish_output(output)
        sender.drain_outputs()
        codec.endpoint_tests._until(lambda: bool(ready))
        assert not ready[0].permanent_recv_failures
        packet = receiver.pop_local_stage_payload("decoder")
        assert packet["codes"]["audio"].flatten().tolist()[-2:] == [15, 16]
        assert packet["meta"]["stream_finished"] and packet["meta"]["turn_end"]
        assert sender.coverage()["endpoint"]["sent"] == 1
        assert not packet["meta"]["finished"]
        receiver.update_pending_generation_recv_hold(["decoder"], set())
        sender.request_terminal({"r"})
        sender.drain_outputs()
        codec.endpoint_tests._until(lambda: len(ready) == 2)
        assert ready[-1].chunk_finished_req_ids == {"decoder"}
        assert sender.coverage()["endpoint"]["sent"] == receiver.coverage()["endpoint"]["received"] == 2
        receiver.abort_requests({"decoder"})


def test_duplex_language_rechecks_late_worker_ownership_and_stop(native):
    from collections import UserDict

    from vllm_omni.core.sched.output import OmniChunkRecvHandle
    from vllm_omni.data_entry_keys import ASYNC_CHUNK_PREWARM_NS, RETURN_STAGE_PAYLOAD_KEY
    from vllm_omni.engine.serialization import serialize_additional_information

    local, transfer = _stages("minicpmo_4_5", True)
    with ExitStack() as stack:
        (source, *_), _ = _open(local, _project(local, transfer), stack)
        row = _duplex_admission("r", "wire", 1)
        source.register_request(row)
        for invalid in (0, 1, None, "true"):
            row.resumable = invalid
            with pytest.raises(RuntimeError, match="invalid resumable"):
                source.register_request(row)
        for flag in (True, False):
            row = _duplex_admission("r", "wire", 2)
            row.resumable = flag
            tags: object
            for tags in (
                {RETURN_STAGE_PAYLOAD_KEY: True},
                serialize_additional_information({RETURN_STAGE_PAYLOAD_KEY: True}),
                {ASYNC_CHUNK_PREWARM_NS + ".ref_audio": torch.ones(1)},
                {"_stage_payload_transfer": {}},
            ):
                row.additional_information = tags
                with pytest.raises(RuntimeError, match="worker payloads"):
                    source.register_request(row)
            row.additional_information = None
            row.payload_sender_info = {"stage": 0}
            with pytest.raises(RuntimeError, match="worker payloads"):
                source.register_request(row)
            row.payload_sender_info = None
            malformed: object
            for malformed in ([("_stage_payload_transfer", {})], UserDict({"_stage_payload_transfer": {}})):
                row.additional_information = malformed
                with pytest.raises(RuntimeError, match="invalid duplex language additional information"):
                    source.register_request(row)
            row.additional_information = {}
            row.model_intermediate_buffer = {"codes": {"audio": torch.ones(1)}}
            with pytest.raises(RuntimeError, match="worker payloads"):
                source.register_request(row)
        with pytest.raises(ValueError, match="no incoming"):
            source.register_receivers([OmniChunkRecvHandle("r", "wire")])
        source.close()
        with pytest.raises(RuntimeError, match="stopping"):
            source.register_request(_duplex_admission("r", "wire", 3))


def test_duplex_language_requires_current_route_descriptor(native, monkeypatch):
    from vllm_omni.worker import rust_full

    monkeypatch.setattr(native, "StageRoute", object)
    with pytest.raises(RuntimeError, match="duplex language admission"):
        rust_full._extension()
