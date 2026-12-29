# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax Music 3 acoustic spans and the terminal/conditioning boundary."""

import uuid
from contextlib import ExitStack

import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _configuration, _hook, _manager
from tests.worker.test_rust_full import _output, _plane, _runner, _until
from tests.worker.test_rust_qwen3_tts import _equal
from tests.worker.test_rust_receiver import _claim
from tests.worker.test_rust_speech_frames import _request, _source, _stages, _wire
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.model_executor.models.minimax_music3.constants import AR_CHUNK_HOP_FRAMES, AR_HIDDEN_SIZE, NUM_CODEBOOKS
from vllm_omni.model_executor.models.minimax_music3.prompt import SPECIAL_TOKEN_IDS
from vllm_omni.outputs.mm_outputs import MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
KEY = "minimax_music3"
STOP = SPECIAL_TOKEN_IDS["<|audio_end|>"]


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _span(n, *, codes=True, start=0, last=False, seed=5):
    result = {
        "latent": torch.ones(n, AR_HIDDEN_SIZE, dtype=torch.bfloat16),
        "meta": {"num_processed_tokens": start, "last_chunk": last, "audio_seed": seed},
    }
    if codes:
        result["codes"] = {"audio": torch.arange(n * NUM_CODEBOOKS, dtype=torch.int64).reshape(n, NUM_CODEBOOKS)}
    return result


def _send(tx, *, n=1, codes=True, last=True):
    span = _span(n, codes=codes, last=last)
    row = {"latent": span["latent"], **{"meta." + k: v for k, v in span["meta"].items()}}
    if codes:
        row["codes.audio"] = span["codes"]["audio"]
    output = _output(STOP if last else 7)
    output.inter_stage_outputs = output.pooler_output = [row]
    tx.reserve_output(output)
    tx.publish_output(output)
    tx.drain_outputs()


@pytest.mark.parametrize("atomic", [False, True])
def test_single_send_for_early_terminal_span(native, atomic, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        tx, rx = (_plane(_configuration(KEY, i, True, {}, scope=scope, atomic=atomic), stack) for i in (0, 1))
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        _send(tx)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        signals = rx.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        assert signals.chunk_finished_req_ids == {"r"}
        payload = rx.pop_local_stage_payload("r")
        assert payload["meta"]["finished"] and payload["meta"]["stream_finished"]
        assert tx.coverage()["endpoint"]["sent"] == 1
        assert tx.release_shm_resources(["s"]) == 0
        assert not any(tx.coverage()["tripwires"]["counts"].values())
        assert not any(rx.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("atomic", [False, True])
def test_latent_only_readiness_blocks_next_claim_until_pop(native, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        tx, rx = (_plane(_configuration(KEY, i, True, {}, scope=scope, atomic=atomic), stack) for i in (0, 1))
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        _send(tx, codes=False, last=False)
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        signals = rx.get_omni_connector_output()
        assert "r" in signals.request_metadata
        assert signals.request_metadata["r"].prompt_token_ids == (0,)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert rx.coverage()["endpoint"]["authorized"] == 1
        payload = rx.pop_local_stage_payload("r")
        assert "codes" not in payload and payload["latent"].shape == (1, AR_HIDDEN_SIZE)
        _until(lambda: rx.coverage()["endpoint"]["received"] == 2)
        done = rx.get_omni_connector_output()
        assert done.chunk_finished_req_ids == {"r"}
        assert done.request_metadata["r"].prompt_token_ids is None
        end = rx.pop_local_stage_payload("r")
        assert "latent" not in end and end["meta"]["finished"]
        rx.abort_requests({"r"})


@pytest.mark.parametrize("codes", [True, False])
@pytest.mark.parametrize("n", [1, 99, 100, 101, 201])
@pytest.mark.parametrize("streaming", [True, False])
def test_span_shapes_precision_seed_and_step_boundaries(native, codes, n, streaming):
    builder, hook = _codec(native, KEY, {})
    req = _request()
    req.sampling_params.seed = 71
    req.sampled_token_ids = [STOP] if streaming else []
    manager = _manager({})
    rows = [None, _span(3, codes=False), _span(n, codes=codes, last=streaming), None]
    rows[1]["meta"] = {}
    active = rows[2]
    active["hidden_states"] = {"output": active.pop("latent").float().unsqueeze(0)}
    active["meta"].pop("num_processed_tokens")
    if codes:
        active["codes"]["audio"] = active["codes"]["audio"].flatten().to(torch.int16)
    for i, row in enumerate(rows):
        last = i == len(rows) - 1
        expected = hook(manager, row, req, last)
        result = builder.build(row, req, last, i)
        if expected is None:
            assert result is None
        else:
            _equal(result, to_dict(expected))
            _equal(native.decode_payload(native.encode_payload(result)), _wire(to_dict(expected)))
        if i == 1:
            assert result["meta"]["audio_seed"] == 71
        if i == 2:
            assert result["meta"]["audio_seed"] == 5
            assert result["meta"]["num_processed_tokens"] == AR_CHUNK_HOP_FRAMES
            assert result["latent"].dtype == torch.bfloat16 and result["latent"].is_contiguous()
            assert result["latent"].shape == (n, AR_HIDDEN_SIZE)
            assert bool(result["meta"]["stream_finished"]) == streaming
    assert builder.stats()["emitted"] == (2 if streaming else 3)
    assert builder.build(_span(1), req, False, 4) is None
    assert builder.stats()["rejected_audio"] == 1
    builder.clear("s")
    assert builder.build(_span(1), req, True, 0)["meta"]["chunk_seq"] == 0


@pytest.mark.parametrize("case", ["latent_width", "latent_dim", "batch", "code_width", "flat_width", "count"])
def test_malformed_worker_windows_never_advance(native, case):
    builder, hook = _codec(native, KEY, {})
    req = _request()
    value = _span(2)
    if case == "latent_width":
        value["latent"] = torch.ones(1, 7)
    elif case == "latent_dim":
        value["latent"] = torch.ones(7)
    elif case == "batch":
        value["latent"] = torch.ones(2, 2, AR_HIDDEN_SIZE)
    elif case == "code_width":
        value["codes"]["audio"] = torch.ones(2, 3)
    elif case == "flat_width":
        value["codes"]["audio"] = torch.ones(7)
    else:
        value["codes"]["audio"] = torch.ones(3, NUM_CODEBOOKS)
    with pytest.raises(ValueError):
        hook(_manager({}), value, req, False)
    with pytest.raises(ValueError):
        builder.build(value, req, False, 0)
    assert builder.build(_span(1), req, True, 0)["meta"]["chunk_seq"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("seed", [9, torch.tensor(9)])
async def test_typed_engine_handoff_and_malformed_prompt(native, structured, seed, monkeypatch):
    with ExitStack() as stack:
        tx, rx = await _stages(KEY, False, False, stack)
        assert tx.plane.coverage()["endpoint"] is rx.plane.coverage()["endpoint"] is None
        hook = rx.stage_client.custom_process_input_func
        values = [_span(201, seed=seed), _span(100, seed=seed, codes=False), {}, {"latent": torch.ones(2, 7)}]
        sources = [
            _source((MultimodalPayload.from_dict(x) or MultimodalPayload()) if structured else x) for x in values
        ]
        sources.append(_source(_span(1), finished=False))
        expected = _hook(hook.path)(sources)
        monkeypatch.setattr(hook.path, lambda *args: pytest.fail("legacy input"))
        actual = StageEngineCoreClientBase.process_engine_inputs(rx.stage_client, rx.stage_vllm_config, sources)
        for item, want in zip(actual, expected, strict=True):
            _equal(item, want)
        assert [len(p["prompt_token_ids"]) for p in actual] == [3, 1, 0, 0]
        assert actual[0]["additional_information"]["meta"]["audio_seed"] == 9


def _receiver(native):
    route = native.StageRoute(1, "minimax_music3_acoustic", "generation", True, None)
    rx = native.Receiver(1, True, "generation", False, False, route=route)
    rx.register("r", "s", client=7)
    return rx


@pytest.mark.parametrize("size", [AR_CHUNK_HOP_FRAMES - 1, AR_CHUNK_HOP_FRAMES, AR_CHUNK_HOP_FRAMES + 1])
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("kind", ["latent", "codes", "explicit"])
def test_receiver_scheduling_precedence_and_actual_metadata(native, size, last, kind):
    rx = _receiver(native)
    packet = _span(size, codes=kind != "latent", last=last)
    packet["meta"].update(finished=last, codec_chunk_frames=size)
    if kind == "explicit":
        packet["meta"]["next_stage_prompt_ids"] = [17, 19]
    assert rx.finish(*_claim(rx, 0), packet) == "r"
    ready, done, metadata, _, errors = rx.drain()
    assert not errors and ready == {"r"} and bool(done) == last
    expected = (
        (17, 19)
        if kind == "explicit"
        else tuple(range(size * NUM_CODEBOOKS))
        if kind == "codes"
        else (0,) * (1 + (size - 1) // AR_CHUNK_HOP_FRAMES)
    )
    assert metadata["r"].prompt_token_ids == expected
    assert rx.credit("r") is None
    assert rx.pop("r")["latent"].shape == (size, AR_HIDDEN_SIZE)
    assert (rx.credit("r") is None) == last


@pytest.mark.parametrize("case", ["missing", "shape", "empty", "code_shape", "code_empty", "mismatched", "frame_count"])
def test_bad_latent_claim_terminal_request_failure(native, case):
    rx = _receiver(native)
    packet = _span(2)
    if case == "missing":
        packet.pop("latent")
    elif case == "shape":
        packet["latent"] = torch.ones(1, 2, AR_HIDDEN_SIZE)
    elif case == "empty":
        packet["latent"] = torch.empty(0, AR_HIDDEN_SIZE)
    elif case == "code_shape":
        packet["codes"]["audio"] = torch.ones(2, 1)
    elif case == "code_empty":
        packet["codes"]["audio"] = torch.empty(0, NUM_CODEBOOKS)
    elif case == "mismatched":
        packet["codes"]["audio"] = torch.ones(1, NUM_CODEBOOKS)
    else:
        packet["meta"]["codec_chunk_frames"] = 17
    assert rx.finish(*_claim(rx, 0), packet) == "r"
    ready, _, metadata, _, errors = rx.drain()
    assert not ready and not metadata and errors["r"][0] == 7
    assert "MiniMax" in errors["r"][1]
    assert not rx.credit("r") and not rx.pop("r")


def test_latent_policy_is_route_specific(native):
    rx = native.Receiver(1, True, "generation", False, False)
    rx.register("r", "s")
    assert rx.finish(*_claim(rx, 0), _span(1, codes=False)) == "r"
    assert not rx.has_output()
    assert rx.credit("r")[:2] == ("s", "s_0_1")
    route = native.StageRoute(1, "minimax_music3_acoustic", "generation", True, None)
    with pytest.raises(ValueError, match="route"):
        native.Receiver(1, True, "ar", False, False, route=route)


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("action", ["error", "abort", "untouched", "marker_only"])
def test_early_terminal_epoch_release_abort_and_send_failure(native, atomic, action):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        tx = _plane(_configuration(KEY, 0, True, {}, scope=scope, atomic=atomic), stack)
        peer = native.ShmBackend(scope, 1, atomic)
        stack.callback(peer.close)
        tx.register_request(_request())
        if action == "error":
            assert peer.publish(1, "s_0_0", b"occupied")[0] == "published"
        if action != "marker_only":
            _send(tx)
        if action == "abort":
            tx.abort_requests({"r"})
        else:
            tx.request_terminal({"r"})
        tx.drain_outputs()
        failures = tx.get_omni_connector_output().permanent_send_failures
        assert bool(failures) == (action == "error")
        assert not tx.get_omni_connector_output().permanent_send_failures
        assert tx.coverage()["producer"]["active"] == 0
        assert tx.coverage()["producer"]["request_errors"] == int(action == "error")
        status, data, _ = peer.claim("s_0_0")
        if action == "error":
            assert status == "claimed" and data == b"occupied"
        elif action != "abort" or status == "claimed":
            assert status == "claimed"
            payload = native.decode_payload(data)
            assert payload["meta"]["finished"] and ("latent" in payload) == (action != "marker_only")
        assert peer.claim("s_0_1")[0] == "miss"
        tx.register_request(_request("fresh"))
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert native.decode_payload(peer.claim("fresh_0_0")[1])["meta"]["finished"]
        assert not tx.get_omni_connector_output().permanent_send_failures


@pytest.mark.parametrize("retained", [True, False])
@pytest.mark.parametrize("atomic", [False, True])
def test_talker_materializer_and_real_span_contract(native, retained, atomic, monkeypatch):
    from tests.worker.test_rust_row_snapshots import _submit
    from vllm_omni.model_executor.models.minimax_music3.acoustic import MiniMaxMusic3AcousticForConditionalGeneration
    from vllm_omni.model_executor.models.minimax_music3.frame_state import RequestARState
    from vllm_omni.model_executor.models.minimax_music3.talker import MiniMaxMusic3TalkerForConditionalGeneration

    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    talker = object.__new__(MiniMaxMusic3TalkerForConditionalGeneration)
    acoustic = object.__new__(MiniMaxMusic3AcousticForConditionalGeneration)
    n = AR_CHUNK_HOP_FRAMES + 1
    state = RequestARState(seed=33, max_frames=n)
    original = _span(n)
    if retained:
        state.codes.extend(original["codes"]["audio"].split(1))
    released = talker._span_payload(state, original["latent"], start_frame=0, is_final=True)
    assert ("codes" in released) == retained
    if retained:
        assert released["codes"]["audio"].shape == (n, NUM_CODEBOOKS)
    batch = talker.make_omni_output(torch.ones(1, 1), model_intermediate_buffer=[released]).multimodal_outputs
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        tx, rx = (_plane(_configuration(KEY, i, True, {}, scope=scope, atomic=atomic), stack) for i in (0, 1))
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        pending = _submit(native, batch, 1)
        pending.sampled_token_ids_np[0, 0] = STOP
        runner = _runner(tx)
        runner._reserve_native_data_plane_outputs(pending.model_runner_output)
        task = runner._materialize_native_output(pending)
        stack.callback(runner._native_output_materializer.close)
        task.get_output()
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        assert tx.coverage()["endpoint"]["sent"] == 1
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        signals = rx.get_omni_connector_output()
        assert not signals.permanent_recv_failures
        ids = signals.request_metadata["r"].prompt_token_ids
        assert ids == (tuple(range(n * NUM_CODEBOOKS)) if retained else (0, 0))
        payload = rx.pop_local_stage_payload("r")
        assert payload["meta"]["audio_seed"] == 33 and payload["meta"]["stream_finished"]
        torch.testing.assert_close(acoustic._span_from_info(payload, "s"), original["latent"])
        rx.abort_requests({"r"})


@pytest.mark.parametrize("sampled", [[], [STOP]])
def test_sampled_stop_lag_and_unconditioned_twin(native, caplog, sampled):
    builder, _ = _codec(native, KEY, {})
    req = _request()
    req.sampled_token_ids = sampled
    with caplog.at_level("WARNING", logger="vllm_omni.rust_full.audio"):
        is_final = builder.build(_span(4, last=True), req, False, 0)
        assert is_final["meta"]["finished"]
        assert ("flagged a terminal span" in caplog.text) == (not sampled)
        caplog.clear()
        twin = _request("s__cfg_uncond")
        payload = builder.build(None, twin, True, 0)
        assert payload["meta"]["req_id"] == ["s__cfg_uncond"]
        assert "produced no audio" not in caplog.text


def test_back_to_back_codes_then_latent_do_not_merge(native):
    rx = _receiver(native)
    first = _span(2)
    rx.finish(*_claim(rx, 0), first)
    assert rx.drain()[2]["r"].prompt_token_ids == tuple(range(NUM_CODEBOOKS * 2))
    assert rx.credit("r") is None
    assert "codes" in rx.pop("r")
    second = _span(1, codes=False, start=100)
    rx.finish(*_claim(rx, 1), second)
    assert rx.drain()[2]["r"].prompt_token_ids == (0,)
    actual = rx.pop("r")
    assert "codes" not in actual
    assert actual["meta"]["num_processed_tokens"] == 100


@pytest.mark.parametrize("atomic", [False, True])
def test_bad_claim_is_consumed_once_and_sibling_remains_live(native, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        rx = _plane(_configuration(KEY, 1, True, {}, scope=scope, atomic=atomic), stack)
        peer = native.ShmBackend(scope, 0, atomic)
        stack.callback(peer.close)
        rx.register_receivers([OmniChunkRecvHandle("r", "s"), OmniChunkRecvHandle("b", "other")])
        malformed = _span(1)
        malformed["meta"]["codec_chunk_frames"] = 2
        assert peer.publish(1, "s_0_0", native.encode_payload(malformed))[0] == "published"
        assert peer.publish(1, "other_0_0", native.encode_payload(_span(2, codes=False)))[0] == "published"
        _until(lambda: rx.coverage()["endpoint"]["recv_errors"] == 1)
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert rx.coverage()["endpoint"]["decoded"] == 2
        signals = rx.get_omni_connector_output()
        assert set(signals.permanent_recv_failures) == {"r"}
        assert signals.request_metadata["b"].prompt_token_ids == (0,)
        assert rx.pop_local_stage_payload("r") is None
        assert rx.pop_local_stage_payload("b")["latent"].shape == (2, AR_HIDDEN_SIZE)
        assert peer.claim("s_0_0")[0] == "miss"
        assert not rx.get_omni_connector_output().permanent_recv_failures
        rx.abort_requests({"r", "b"})
