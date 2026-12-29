# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MOSS cumulative delay grids, raw deltas and engine-side full prompts."""

import uuid
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.worker.test_rust_audio_codecs import _codec, _configuration, _hook, _manager
from tests.worker.test_rust_full import _output, _plane, _runner, _until
from tests.worker.test_rust_output_snapshot import _blocked
from tests.worker.test_rust_qwen3_tts import _equal
from tests.worker.test_rust_row_snapshots import _submit
from tests.worker.test_rust_speech_frames import _request, _source, _stages, _wire
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.data_entry_keys import serialize_payload, to_dict
from vllm_omni.engine.stage_engine_core_client import StageEngineCoreClientBase
from vllm_omni.model_executor.models.moss_tts.local_model_state import _CodeRowsSnapshot
from vllm_omni.model_executor.stage_input_processors import moss_tts
from vllm_omni.outputs.mm_outputs import MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DELAY = "moss_tts_delay"
RAW = ["moss_tts_local", "moss_tts_realtime"]
PROFILES = [DELAY, *RAW]
PAD = 1024


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", "rust_full")
    return pytest.importorskip("_omni_shm")


def _voice(length=2, width=4):
    return {"meta": {"ref_code_len": length}, "codes": {"ref": torch.arange(4 * width).reshape(4, width) + 500}}


def _row(audio, early=None):
    return {"codes": {"audio": audio}, "meta": {"first_audio": early}}


def _assert_packet(native, manager, stream, actual, expected):
    if expected is None:
        assert actual is None
        return
    manager.put_req_chunk[stream] += 1
    if hasattr(manager, "ramp_chunk_count"):
        manager.ramp_chunk_count[stream] += 1
    _equal(actual, to_dict(expected))
    _equal(native.decode_payload(native.encode_payload(actual)), _wire(to_dict(expected)))


def _step(native, builder, manager, hook, req, row, last):
    stream = req.external_req_id
    index = manager.put_req_chunk[stream]
    expected = hook(manager, row, req, last)
    actual = builder.build(row, req, last, index)
    _assert_packet(native, manager, stream, actual, expected)
    return actual


@pytest.mark.parametrize("key", RAW)
@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"codec_chunk_frames": 0, "initial_codec_chunk_frames": None},
        {"codec_chunk_frames": 4, "initial_codec_chunk_frames": 1},
        {"codec_chunk_frames": 3, "initial_codec_chunk_frames": 5},
        {"codec_chunk_frames": 4, "initial_codec_chunk_frames": 1, "codec_chunk_ramp": "2, 3, 5"},
        {"codec_chunk_frames": 3, "codec_chunk_ramp": [3, 1, 3]},
        {"codec_chunk_frames": 3, "codec_chunk_ramp": [0, 1]},
        {"codec_chunk_frames": 3, "codec_chunk_ramp": "bad"},
    ],
)
def test_scalar_matches_raw_chunking_native_rows_and_first_audio(native, key, early, settings):
    manager = _manager(settings)
    builder, hook = _codec(native, key, settings)
    req = _request(info=serialize_payload(_voice()))
    batches = [
        _row(torch.empty(0, 4, dtype=torch.int32), torch.tensor([])),
        _row(np.full((1, 4), PAD, dtype=np.int32)),
        _row(np.arange(4, dtype=np.int32), torch.tensor([not early, early])),
        _row(torch.tensor([[PAD, 1, 2, 3], [PAD] * 4], dtype=torch.int32)),
        _row(np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::-1]),
        _row(torch.arange(88, dtype=torch.int16).reshape(4, 22).T),
        None,
        _row(np.empty((0, 4), dtype=np.int64)),
    ]
    emitted = []
    for i, row in enumerate(batches):
        item = _step(native, builder, manager, hook, req, row, i + 1 == len(batches))
        if item:
            emitted.append(item)
    assert emitted[0]["meta"]["left_context_size"] == 2
    assert all(v["meta"]["left_context_size"] == 0 for v in emitted[1:])
    assert emitted[-1]["meta"]["finished"]
    assert builder.stats()["placeholder_frames"] == 2


@pytest.mark.parametrize("length", [0, 1, 4, 5, 6, 11])
@pytest.mark.parametrize("only_pad", [True, False])
@pytest.mark.parametrize("flush_last", [True, False])
def test_delay_uses_unseen_cumulative_tail_and_strict_diagonals(native, length, only_pad, flush_last):
    builder, hook = _codec(native, DELAY, {"codec_chunk_frames": 1})
    manager = _manager({})
    req = _request()
    req.request_id = "local"
    grid = torch.arange(length * 4).reshape(length, 4)
    if only_pad:
        grid.fill_(PAD)
    elif length >= 5:
        grid[range(4), range(4)] = PAD
    for i in range(1, length + 1):
        snapshot = grid[:i].clone()
        snapshot[:-1].fill_(500)
        if flush_last and i == length:
            break
        assert _step(native, builder, manager, hook, req, _row(snapshot), False) is None
        assert _step(native, builder, manager, hook, req, _row(snapshot[:1]), False) is None
    result = _step(native, builder, manager, hook, req, _row(grid) if flush_last else None, True)
    if length:
        assert result["codes"]["audio"] == (
            [] if only_pad or length <= 4 else [int(grid[t + q, q]) for q in range(4) for t in range(1, length - 3)]
        )
    else:
        assert result is None


@pytest.mark.parametrize(
    "settings", [{"codec_chunk_frames": 2}, {"codec_chunk_frames": 3, "codec_chunk_ramp": [1, 2, 3]}]
)
def test_mixed_cohort_matches_vectorized_builder(native, settings):
    manager = _manager(settings)
    builder, _ = _codec(native, RAW[0], settings)
    requests = [_request("x"), _request("y", _voice([1])), _request("z")]
    for i in range(9):
        data = [
            _row(torch.tensor([i] * 4) if i % 2 else np.full((1, 4), i)),
            None if i % 3 == 0 else _row(torch.tensor([[i] * 4, [PAD] * 4])),
            _row(np.ones((2, 4), dtype=np.int32), torch.tensor(i == 1)),
        ]
        last = [i == 8] * 3
        expected = moss_tts.talker2codec_raw_async_chunk_batch(manager, data, requests, last)
        for req, row, end, packet in zip(requests, data, last, expected, strict=True):
            stream = req.external_req_id
            result = builder.build(row, req, end, manager.put_req_chunk[stream])
            _assert_packet(native, manager, stream, result, packet)


@pytest.mark.parametrize("key", RAW)
def test_explicit_empty_eof_prefix_ownership_and_clear(native, key):
    builder, _ = _codec(native, key, {"codec_chunk_frames": 2})
    voice = _voice()
    req = _request(info=voice)
    row = np.arange(4, dtype=np.int64)
    assert builder.build(_row(row), req, False, 0) is None
    row.fill(0)
    voice["codes"]["ref"].fill_(-1)
    result = builder.build(_row(torch.arange(4) + 10), req, False, 0)
    full = torch.cat((_voice()["codes"]["ref"][-2:], torch.arange(4)[None, :], torch.arange(4)[None, :] + 10))
    torch.testing.assert_close(result["codes"]["audio"], full.T.flatten())
    end = builder.build(None, req, True, 1)
    assert end["codes"]["audio"].numel() == 0 and end["meta"]["finished"]
    assert end["meta"]["codec_chunk_frames"] == 0
    assert "code_flat_numel" not in end["meta"]
    assert builder.build(_row(row), req, False, 0) is None
    builder.clear("s")
    assert builder.build(None, _request(), True, 0)["codes"]["audio"].numel() == 0


@pytest.mark.parametrize("length", [-1, 5, 100])
def test_invalid_continuation_and_shape_preserve_siblings(native, length):
    builder, _ = _codec(native, RAW[0], {"codec_chunk_frames": 1})
    with pytest.raises(ValueError, match="MOSS continuation"):
        builder.build(_row(torch.ones(4)), _request(info=_voice(length)), False, 0)
    with pytest.raises(ValueError, match="2-D"):
        builder.build(_row(torch.ones(2, 2, 4)), _request(), False, 0)
    result = builder.build(_row(torch.arange(4)), _request("other"), True, 0)
    assert result["codes"]["audio"].tolist() == list(range(4))


@pytest.mark.parametrize("field", ["initial_codec_chunk_frames", "codec_chunk_frames"])
def test_invalid_chunk_size_rejected(native, field):
    with pytest.raises(ValueError, match=field):
        _codec(native, RAW[0], {field: -1})


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
@pytest.mark.parametrize("structured", [False, True])
async def test_engine_prompts_keep_reference_tail_and_silence(native, key, structured, monkeypatch):
    with ExitStack() as stack:
        sender, receiver = await _stages(key, False, False, stack)
        assert sender.plane.coverage()["endpoint"] is None and receiver.plane.coverage()["endpoint"] is None
        hook = receiver.stage_client.custom_process_input_func
        rows = [_row(torch.tensor([[1, 2, 3, 4], [PAD] * 4, [PAD, 2, 3, 4]])), _row(torch.full((1, 4), PAD)), {}]
        sources = [
            _source((MultimodalPayload.from_dict(row) or MultimodalPayload()) if structured else row) for row in rows
        ]
        sources.append(SimpleNamespace(outputs=[], finished=False))
        prompt = {"additional_information": serialize_payload(_voice([2])) if structured else _voice()}
        expected = _hook(hook.path)(sources, prompt)
        monkeypatch.setattr(hook.path, lambda *args: pytest.fail("Python input hook reached"))
        before = native.engine_edge_counts()[hook.path]
        actual = StageEngineCoreClientBase.process_engine_inputs(
            receiver.stage_client, receiver.stage_vllm_config, sources, prompt
        )
        for x, y in zip(actual, expected, strict=True):
            _equal(x, y)
        assert actual[0]["additional_information"]["meta"]["left_context_size"] == 2
        assert all(not item["prompt_token_ids"] for item in actual[1:])
        assert native.engine_edge_counts()[hook.path]["succeeded"] == before["succeeded"] + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", PROFILES)
async def test_live_streaming_topology_and_pumps(native, key):
    with ExitStack() as stack:
        sender, receiver = await _stages(key, True, False, stack)
        assert sender.plane._can_send and receiver.plane.coverage()["endpoint"] is not None
        assert sender.plane.pumps_alive() and receiver.plane.pumps_alive()


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("ramp", [True, False])
def test_local_numpy_snapshot_with_first_audio_through_shm(native, monkeypatch, atomic, early, ramp):
    settings: dict[str, int | list[int]] = {"initial_codec_chunk_frames": 1, "codec_chunk_frames": 15}
    if ramp:
        settings["codec_chunk_ramp"] = [3, 6, 15]
    _, hook = _codec(native, RAW[0], settings)
    req = _request(info=serialize_payload(_voice()))
    manager = _manager(settings)
    expected = []
    for i in range(16):
        row = _row(np.arange(4, dtype=np.int32) + i, torch.tensor(early)) if i < 15 else None
        item = hook(manager, row, req, i == 15)
        if item is not None:
            manager.put_req_chunk["s"] += 1
            manager.ramp_chunk_count["s"] += 1
            expected.append(_wire(to_dict(item)))
    scope = uuid.uuid4().hex
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    monkeypatch.setattr(_CodeRowsSnapshot, "copy_to_cpu", _blocked)
    with ExitStack() as stack:
        tx, rx = (
            _plane(_configuration(RAW[0], stage, True, settings, scope=scope, atomic=atomic), stack) for stage in (0, 1)
        )
        runner = _runner(tx)
        signals: list = []
        rx.set_omni_connector_output_sink(signals.append)
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request(info=serialize_payload(_voice())))
        for i in range(15):
            codes = torch.arange(4, dtype=torch.int32).reshape(1, 4) + i
            packed = _CodeRowsSnapshot(codes, [0], 1, torch.tensor([early]), partitioned=True)
            pending = _submit(native, packed, 1)
            codes.fill_(PAD)
            runner._reserve_native_data_plane_outputs(pending.model_runner_output)
            task = runner._materialize_native_output(pending)
            if not i:
                stack.callback(runner._native_output_materializer.close)
            task.get_output()
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        assert tx.coverage()["execution"]["outbound"]["sent"] == len(expected)
        for index, item in enumerate(expected):
            _until(lambda: len(signals) > index)
            assert not signals[index].permanent_recv_failures
            assert signals[index].request_metadata["r"].prompt_token_ids == tuple(item["codes"]["audio"].tolist())
            received = rx.pop_local_stage_payload("r")
            _equal(received, item)
            assert bool(signals[index].chunk_finished_req_ids) == (index == len(expected) - 1)
        assert rx.coverage()["execution"]["inbound"]["decoded"] == len(expected)
        for plane in tx, rx:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("key", [DELAY, RAW[1]])
def test_builder_sends_one_final_flush_through_shm(native, monkeypatch, key, atomic):
    scope = uuid.uuid4().hex
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", "1")
    with ExitStack() as stack:
        tx, rx = (_plane(_configuration(key, stage, True, {}, scope=scope, atomic=atomic), stack) for stage in (0, 1))
        rx.register_receivers([OmniChunkRecvHandle("r", "s")])
        tx.register_request(_request())
        grid = torch.arange(28).reshape(7, 4)
        for i in range(7):
            output = _output(5)
            codes = grid[: i + 1] if key == DELAY else grid[i : i + 1]
            output.inter_stage_outputs = output.pooler_output = [{"codes.audio": codes}]
            tx.reserve_output(output)
            tx.publish_output(output)
        tx.request_terminal({"r"})
        tx.drain_outputs()
        assert not tx.get_omni_connector_output().permanent_send_failures
        _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
        assert not rx.get_omni_connector_output().permanent_recv_failures
        item = rx.pop_local_stage_payload("r")
        codes = item["codes"]["audio"]
        actual = codes.tolist() if torch.is_tensor(codes) else codes
        assert actual == (
            [int(grid[i + q, q]) for q in range(4) for i in range(4)] if key == DELAY else grid.T.flatten().tolist()
        )
        assert tx.coverage()["execution"]["outbound"]["sent"] == 1
        for plane in tx, rx:
            assert not any(plane.coverage()["tripwires"]["counts"].values())
        rx.abort_requests({"r"})


@pytest.mark.parametrize("value", [None, [None]])
def test_explicit_null_reference_length(native, value):
    builder, hook = _codec(native, RAW[0], {})
    req = _request(info=_voice(value))
    with pytest.raises(TypeError):
        hook(_manager({}), None, req, True)
    with pytest.raises(TypeError):
        builder.build(None, req, True, 0)


def test_plain_dotted_prompt_keys_are_not_enginecore_entries(native):
    builder, hook = _codec(native, RAW[0], {})
    req = _request(info={"meta.ref_code_len": 2, "codes.ref": torch.arange(8).reshape(2, 4)})
    packet = _step(native, builder, _manager({}), hook, req, _row(torch.arange(4)), True)
    assert packet["meta"]["left_context_size"] == 0


def test_delay_abort_drops_previous_grid_and_rejects_mixed_widths(native):
    builder, _ = _codec(native, DELAY, {})
    req = _request()
    assert builder.build(_row(torch.zeros(5, 4, dtype=torch.long)), req, False, 0) is None
    with pytest.raises(ValueError, match="width"):
        builder.build(_row(torch.ones(6, 2, dtype=torch.long)), req, False, 0)
    builder.clear("s")
    assert builder.build(None, req, True, 0) is None
    fresh = builder.build(_row(torch.ones(6, 2, dtype=torch.long)), req, True, 0)
    assert fresh["codes"]["audio"] == [1] * 10


@pytest.mark.parametrize("length", [torch.tensor(2), torch.tensor([2.0]), np.int64(2), [np.int32(2)]])
def test_continuation_scalar_length_matches_python(native, length):
    builder, hook = _codec(native, RAW[0], {})
    result = _step(native, builder, _manager({}), hook, _request(info=_voice(length)), _row(torch.arange(4)), True)
    assert result["meta"]["left_context_size"] == 2


def test_reset_only_restarts_ramp_until_terminal_flush(native):
    settings = {"codec_chunk_frames": 4, "codec_chunk_ramp": [2, 4]}
    builder, hook = _codec(native, RAW[0], settings)
    req = _request(info=_voice())
    manager = _manager(settings)
    item = _step(native, builder, manager, hook, req, _row(torch.arange(12).reshape(3, 4), True), False)
    assert item["meta"]["left_context_size"] == 2
    builder.reset_segment("s")
    manager.ramp_chunk_count["s"] = 0
    item = _step(native, builder, manager, hook, req, _row(torch.arange(12, 16)), False)
    assert item["meta"]["left_context_size"] == 0
    assert item["meta"]["first_audio"]
    _step(native, builder, manager, hook, req, None, True)
    builder.reset_segment("s")
    manager.ramp_chunk_count["s"] = 0
    item = _step(native, builder, manager, hook, req, _row(torch.arange(8).reshape(2, 4)), False)
    assert item["meta"]["left_context_size"] == 2
    assert "first_audio" not in item["meta"]


def test_delay_reset_without_terminal_preserves_grid(native):
    builder, hook = _codec(native, DELAY, {})
    manager = _manager({})
    req = _request()
    req.request_id = "r"
    row = _row(torch.arange(24).reshape(6, 4))
    assert _step(native, builder, manager, hook, req, row, False) is None
    builder.reset_segment("s")
    assert _step(native, builder, manager, hook, req, None, True)["codes"]["audio"]


def test_first_audio_stamp_is_not_read_after_acceptance(native):
    class UnexpectedRead:
        def __bool__(self):
            raise AssertionError("re-read accepted first audio")

    settings = {"codec_chunk_frames": 3, "initial_codec_chunk_frames": 1}
    manager = _manager(settings)
    builder, hook = _codec(native, RAW[0], settings)
    req = _request()
    assert _step(native, builder, manager, hook, req, _row(torch.arange(4), torch.tensor(True)), False) is None
    _step(native, builder, manager, hook, req, _row(torch.arange(4), UnexpectedRead()), True)


def test_rejected_first_row_does_not_cache_prefix(native):
    builder, _ = _codec(native, RAW[0], {})
    with pytest.raises(ValueError, match="width"):
        builder.build(_row(torch.arange(2)), _request(info=_voice()), True, 0)
    fresh = builder.build(_row(torch.arange(2)), _request(), True, 0)
    assert fresh["codes"]["audio"].tolist() == [0, 1]


@pytest.mark.parametrize("atomic", [False, True])
def test_failed_width_quarantines_only_request_and_clean_reuse(native, atomic):
    scope = uuid.uuid4().hex
    with ExitStack() as stack:
        tx, rx = (
            _plane(_configuration(RAW[0], stage, True, {}, scope=scope, atomic=atomic), stack) for stage in (0, 1)
        )
        for failed in (True, False):
            req = _request(info=_voice() if failed else None)
            tx.register_request(req)
            output = _output(5)
            output.inter_stage_outputs = output.pooler_output = [{"codes.audio": torch.arange(2)}]
            tx.reserve_output(output)
            tx.publish_output(output)
            tx.request_terminal({"r"})
            tx.drain_outputs()
            failures = tx.get_omni_connector_output().permanent_send_failures
            if failed:
                assert list(failures) == ["r"] and "width" in failures["r"][1]
                assert tx.coverage()["execution"]["outbound"]["sent"] == 0
                rx.register_receivers([OmniChunkRecvHandle("r", "s")])
            else:
                assert not failures
                _until(lambda: rx.coverage()["endpoint"]["received"] == 1)
                assert not rx.get_omni_connector_output().permanent_recv_failures
                assert rx.pop_local_stage_payload("r")["codes"]["audio"].tolist() == [0, 1]
        assert tx.coverage()["producer"]["request_errors"] == 1
        rx.abort_requests({"r"})


def test_bad_width_cannot_latch_first_audio_or_mutate_pending_rows(native):
    builder, _ = _codec(native, RAW[0], {"initial_codec_chunk_frames": 2, "codec_chunk_frames": 4})
    req = _request()
    assert builder.build(_row(torch.arange(4)), req, False, 0) is None
    with pytest.raises(ValueError, match="width"):
        builder.build(_row(torch.arange(2), True), req, False, 0)
    item = builder.build(_row(torch.arange(4) + 4), req, False, 0)
    assert item["codes"]["audio"].tolist() == [0, 4, 1, 5, 2, 6, 3, 7]
    assert "first_audio" not in item["meta"]
