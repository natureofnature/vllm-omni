# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU MRv2 runner outputs, real SHM claims and downstream model buffers."""

import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
import torch

from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires
from tests.worker import test_omni_ar_model_runner as ar
from tests.worker import test_rust_full as stages
from tests.worker.test_rust_qwen3_policy import EOS, PROMPT, _rows
from tests.worker.test_rust_qwen3_tts import _configuration
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav import _codec_ids_from_payload_or_input
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker.omni_ar_model_runner import _snapshot_backend, _uses_native_tx
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _payload(value):
    if isinstance(value, torch.Tensor):
        assert value.device.type == "cpu" and not value.requires_grad
        return [str(value.dtype), list(value.shape), value.tolist()]
    if isinstance(value, dict):
        return {str(k): _payload(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_payload(v) for v in value]
    return value


def _turn():
    for step, token in enumerate((12, 13, EOS)):
        length = len(PROMPT) if not step else 1
        hidden = _rows(length + (step == 0), step * 70)
        yield (
            token,
            length,
            {
                "hidden_states": {"layers": {0: hidden, 24: hidden + 1}},
                "embed": {"tts_bos": _rows(1, 101), "tts_pad": _rows(1, 102), "tts_eos": _rows(1, 103)},
            },
        )


def _codec(streaming, tts):
    for code in [4] if streaming else [4, 7]:
        yield code, 1, {"codes": {"audio": torch.arange(code, code + 16).reshape(1, 16)}}
    if tts and not streaming:
        # TTS crops codec rows against the sampled sequence excluding EOS.
        yield EOS, 1, {"codes": {"audio": torch.zeros(1, 16, dtype=torch.long)}}


def _produce(runner, steps, streaming):
    plane = runner._omni_data_plane
    native = _snapshot_backend(runner)
    tx_sender = _uses_native_tx(plane)
    assert tx_sender == (native is not None)
    computed = 0
    sources = []
    for token, length, mm in steps:
        sources.append(mm["hidden_states"]["layers"][0] if "hidden_states" in mm else mm["codes"]["audio"])
        rejected = int("hidden_states" in mm and not computed)
        scheduled = length + rejected
        batch = SimpleNamespace(
            query_start_loc_np=np.array([0, scheduled]),
            num_scheduled_tokens=np.array([scheduled]),
            num_reqs=1,
            num_tokens_after_padding=scheduled,
            num_computed_tokens_np=np.array([computed]),
        )
        sampler = ar.SamplerOutput(
            torch.tensor([[token]]), None, None, torch.ones(1, dtype=torch.long), torch.tensor([rejected])
        )
        future = ar._async_output(
            ["r"],
            sampler_output=sampler,
            num_sampled_tokens=sampler.num_sampled,
            num_rejected_tokens=sampler.num_rejected,
            input_batch=batch,
            multimodal_outputs=mm,
            async_chunk=streaming,
            native_snapshots=native,
            tx_sender=tx_sender,
        )
        out = future.model_runner_output
        runner._reserve_native_data_plane_outputs(out)
        with patch.object(future, "_route_transfer_rows", wraps=future._route_transfer_rows) as route:
            if tx_sender:
                route.side_effect = AssertionError("E called the Python row router")
            assert runner._materialize_native_output(future).get_output() is out
            assert route.call_count == int(not tx_sender)
        assert out.sampled_token_ids == [[token]]
        assert out.inter_stage_outputs is out.pooler_output is None
        if not streaming:
            assert out.full_payload_token_ranges == {"r": (computed, computed + length)}
        computed += length
    plane.request_terminal({"r"})
    plane.drain_outputs()
    assert not plane.get_omni_connector_output().permanent_send_failures
    for source in sources:
        source.fill_(-1)


def _install(runner, streaming, generation):
    plane = runner._omni_data_plane
    if not streaming:
        stages._until(lambda: plane.recv_full_payload_inputs(None) is not None)
    metadata = {}
    finished = set()
    ready = set()

    def signals():
        out = plane.get_omni_connector_output()
        assert not out.permanent_recv_failures
        metadata.update(out.request_metadata)
        finished.update(out.chunk_finished_req_ids)
        ready.update(out.chunk_ready_req_ids if streaming else out.stage_recv_req_ids)
        return "r" in (finished if streaming and not generation else ready)

    stages._until(signals)
    buffer = runner.model_state.intermediate_buffer
    native = getattr(plane, "backend", None) == "rust_full"
    with patch.object(buffer, "update", wraps=buffer.update) as update_row:
        if native:
            update_row.side_effect = AssertionError("E called the Python install path")
        runner._sync_native_data_plane_payloads(SimpleNamespace(num_scheduled_tokens={"r": 1}))
        assert update_row.call_count == int(not native)
    [row] = buffer.gather(SimpleNamespace(idx_mapping_np=np.array([1])))
    assert row and not buffer.buffers[0]
    update = asdict(metadata["r"]) if "r" in metadata else None
    if streaming and generation:
        plane.update_pending_generation_recv_hold(["r"], set())
        stages._until(lambda: signals() and "r" in finished)
    return row, update


def _open(config, stack, backend):
    if backend == "rust_full":
        return stages._plane(config, stack)
    plane = OmniRunnerDataPlane(config, config.model_config)
    stack.callback(plane.close)
    return plane


def _chain(stack, backend, atomic, streaming, tts):
    scope, wire = uuid4().hex, uuid4().hex
    guard = WorkerTripwires(strict=backend == "rust_full")
    stack.callback(guard.close)
    runners = []
    for stage in range(2 if tts else 3):
        cfg = (_configuration if tts else stages._config)(stage, scope, atomic=atomic, streaming=streaming)
        plane = _open(cfg, stack, backend)
        runner = stages._runner(plane)
        runner.model_config = cfg.model_config
        runner.model = SimpleNamespace(gpu_resident_buffer_keys=set())
        runner.req_states.req_id_to_index = {"r": 1}
        runner.model_state.intermediate_buffer = OmniIntermediateBuffer(2)
        runners.append(runner)
        if stage:
            plane.register_receivers([OmniChunkRecvHandle("r", wire)])

    records = []
    for i, runner in enumerate(runners[:-1]):
        req = stages._request()
        req.external_req_id = wire
        runner._omni_data_plane.register_request(req)
        generation = i == len(runners) - 2
        try:
            _produce(runner, _codec(streaming, tts) if generation else _turn(), streaming)
        finally:
            if runner._native_output_materializer is not None:
                runner._native_output_materializer.close()
        row, metadata = _install(runners[i + 1], streaming, generation)
        records.append((row, metadata))
    return records, runners, guard.snapshot()["counts"], wire, scope


def _check(records, wire, streaming, tts):
    if not tts:
        thinker, _ = records[0]
        embed = thinker["embed"]
        # The rejected draft row must not displace either following row.
        rows = torch.cat((embed["prefill"], embed["decode"])) if streaming else embed["prefill"]
        expected = torch.cat((_rows(len(PROMPT)), _rows(1, 70), _rows(1, 140)))
        if streaming:
            # The audio span of the fixed prompt reads the accept-hidden layer.
            expected[5:8] += 1
        torch.testing.assert_close(rows, expected, rtol=0, atol=0)
    audio, metadata = records[-1]
    codes = torch.as_tensor(audio["codes"]["audio"])
    frames = [4] if streaming else [4, 7]
    expected_codes = torch.stack([torch.arange(i, i + 16) for i in frames], dim=1)
    assert codes.shape == (16 * len(frames),)
    if tts:
        assert isinstance(audio["codes"]["audio"], torch.Tensor)
        code_ids = _codec_ids_from_payload_or_input(torch.full_like(codes, -1), audio)
    else:
        code_ids = torch.tensor(metadata["prompt_token_ids"])
    torch.testing.assert_close(code_ids.reshape(16, -1), expected_codes)
    torch.testing.assert_close(codes, code_ids)
    data = _payload(records)
    meta = data[-1][0]["meta"]
    if "request_id" in meta:
        assert meta["request_id"] == wire
        meta["request_id"] = "<stream>"
    return data


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Canonical SHA-256 of CPU Python receipts on ab67ca65, identical in both SHM modes.
# Includes metadata, dtypes, shapes and every row. Only the checked stream ID varies.
_GOLDEN = {
    "omni-full": "1b5918744e33fd2c7f7df967bea7499372601f4bd90ee989c9c62c1bd596ac3c",
    "omni-stream": "ca9a67fd031740b1c846c8ccf7fae3db80d3c70c9655f95a7879a257cd7bffc8",
    "tts-full": "c1fd413c87ddb1a5e3e910e8741166a03465cf62829a1c9b8e8c25e396227c3b",
    "tts-stream": "a52ffb05851be7a04ceb383411555622fc459451fa03dfde239be7bd8367f8a7",
}


@pytest.fixture(params=["python", "rust_full"])
def backend(request, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_CONNECTOR_BACKEND", request.param)
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    if request.param == "rust_full":
        native = pytest.importorskip("_omni_shm")
        assert native.TX_OUTPUT_API_VERSION == 1
    return request.param


def _check_closed(planes, backend, scope):
    for plane in planes:
        if backend == "rust_full":
            assert plane.stopped and not plane.pumps_alive()
        else:
            assert not plane._native_outputs_in_flight
            for name in ("_native_output_worker", "_recv_thread", "_save_thread"):
                thread = getattr(plane, name, None)
                assert thread is None or not thread.is_alive()
    digest = hashlib.sha256(scope.encode()).hexdigest()[:24]
    assert not list(Path("/dev/shm").glob(f"*omni_shm*_{os.getuid()}_{digest}*"))


def _native_edges(planes, expected):
    for i, messages in enumerate(expected):
        src = planes[i].coverage()["execution"]
        tx = src["outbound"]
        rx = planes[i + 1].coverage()["execution"]["inbound"]
        assert tx["source"] == rx["source"] == i
        assert tx["target"] == rx["target"] == i + 1
        assert tx["encoded"] == tx["submitted"] == tx["sent"] == rx["received"] == rx["decoded"] == messages
        assert tx["request_errors"] == tx["send_errors"] == rx["recv_errors"] == 0
        assert src["policy"]["emitted"] > 0
        assert src["policy"]["build_errors"] == src["policy"]["defer_errors"] == 0
        assert planes[i + 1]._endpoint.install_counts() == dict(batches=1, popped=1, installed=1, spans=0, errors=0)


@pytest.mark.parametrize("atomic", [False, True], ids=["locked", "atomic"])
@pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("tts", [False, True], ids=["omni", "tts"])
def test_materialized_shm_chain(backend, atomic, streaming, tts):
    if backend == "rust_full":
        import _omni_shm

        before = _omni_shm.tx_output_counts()
    with ExitStack() as stack:
        records, runners, trips, wire, scope = _chain(stack, backend, atomic, streaming, tts)
        planes = [r._omni_data_plane for r in runners]
        frozen = _check(records, wire, streaming, tts)
        suite = "-".join(("tts" if tts else "omni", "stream" if streaming else "full"))
        assert _digest(frozen) == _GOLDEN[suite]
        expected = ([] if tts else [3 if streaming else 1]) + [2 if streaming else 1]
        if backend == "rust_full":
            assert not any(trips.values())
            _native_edges(planes, expected)
            calls = (0 if tts else 3) + (1 if streaming else 3 if tts else 2)
            delta = {k: v - before[k] for k, v in _omni_shm.tx_output_counts().items()}
            assert delta == dict(calls=calls, rows=calls, ranges=0 if streaming else calls, masked=0, errors=0)
        else:
            assert all(trips.values()) and trips["python_publish"] == sum(expected)
            assert not any(getattr(plane, "_rust_connector", None) for plane in planes)
    _check_closed(planes, backend, scope)
    assert frozen == _check(records, wire, streaming, tts)


@pytest.mark.parametrize("atomic", [False, True], ids=["locked", "atomic"])
@pytest.mark.parametrize("streaming", [False, True], ids=["full", "stream"])
@pytest.mark.parametrize("order", [(1, 0, 2), (2, 0, 1)], ids=["talker_first", "talker_last"])
def test_abort_reserved_talker_with_pending_receive(backend, atomic, streaming, order):
    scope, wire = uuid4().hex, uuid4().hex
    with ExitStack() as stack:
        guard = WorkerTripwires(strict=backend == "rust_full")
        stack.callback(guard.close)
        owners = [stack.enter_context(ExitStack()) for _ in order]
        planes = [_open(stages._config(i, scope, atomic, streaming), owner, backend) for i, owner in enumerate(owners)]
        _, talker, decoder = planes
        talker.register_receivers([OmniChunkRecvHandle("pending", uuid4().hex)])
        req = stages._request()
        req.external_req_id = wire
        talker.register_request(req)
        out = stages._output(4)
        stages._runner(talker)._reserve_native_data_plane_outputs(out)
        talker.abort_requests({"r"})
        talker.publish_output(out)
        talker.drain_outputs()
        if backend == "rust_full":
            state = talker.coverage()
            assert state["producer"]["reserved"] == 0
            assert state["endpoint"]["sent"] == state["endpoint"]["submitted"] == 0
            assert not any(guard.snapshot()["counts"].values())
        else:
            # Python publishes one finish-only notification, never the canceled row.
            stages._until(lambda: not talker._pending_save_counts)
            marker, _ = decoder._omni_connector.get("1", "2", f"{wire}_1_0")
            assert marker.keys() == {"meta"} and marker["meta"].keys() == {"finished"}
            assert bool(marker["meta"]["finished"])
            assert guard.snapshot()["counts"]["python_publish"] == 1
        for i in order:
            owners[i].close()
    _check_closed(planes, backend, scope)
