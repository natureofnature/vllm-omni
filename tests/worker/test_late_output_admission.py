# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 output reservations outlive the model step, but never an admission."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from tests.worker import test_full_payload_receive as receipt
from tests.worker.test_connector_batch import _pair
from tests.worker.test_omni_ar_model_runner import _async_output, _FakeEvent
from tests.worker.test_rust_connector import _until
from tests.worker.test_rust_full import _runner
from tests.worker.test_rust_producer import _output, _request
from vllm_omni.core.sched.output import OmniChunkCommit, OmniChunkRecvHandle
from vllm_omni.worker import omni_generation_model_runner as generation

backend = receipt.backend
pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _admit(runner):
    stream = uuid4().hex
    runner._prepare_native_data_plane(SimpleNamespace(scheduled_new_reqs=[_request("i1", stream)]))
    return stream


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("pause", ["materializer", "dequeued"])
def test_runner_reuse_after_reservation(backend, atomic, pause, monkeypatch):
    """A finished model future only proves enqueue. A later abort may win before publication."""
    monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
    with _pair(atomic, streaming=False) as (tx, rx):
        runner = _runner(tx)
        runner.model_config = SimpleNamespace(async_chunk=False)
        assert runner._uses_native_output_materializer()
        arrived, resume = Event(), Event()

        def stop(output=None):
            arrived.set()
            assert resume.wait(5)
            return output

        if pause == "dequeued":
            complete = tx.complete_outputs

            def blocked(**kwargs):
                stop()
                return complete(**kwargs)

            monkeypatch.setattr(tx, "complete_outputs", blocked)

        def submit(offset, length, finalize=None):
            rows = torch.arange(offset, offset + length).reshape(-1, 1)
            out = _output([{"hidden": rows}], ids=["i1"], full_payload_token_ranges={"i1": (0, length)})
            future = _async_output(["i1"], model_runner_output=out, finalize_output=finalize)
            runner._reserve_native_data_plane_outputs(out)
            return runner._materialize_native_output(future)

        old = _admit(runner)
        try:
            pending = submit(0, 5, stop if pause == "materializer" else None)
            assert arrived.wait(5)
            if pause == "dequeued":
                pending.get_output()
            runner._prepare_native_data_plane(SimpleNamespace(finished_req_ids={"i1"}))
            runner.release_omni_shm_resources([old])
            new = _admit(runner)
            assert old != new
            current = submit(300, 9)
            resume.set()
            pending.get_output()
            current.get_output()
        finally:
            resume.set()
            if runner._native_output_materializer is not None:
                runner._native_output_materializer.close()
        tx.drain_outputs()
        runner._prepare_native_data_plane(SimpleNamespace(finished_req_ids={"i1"}, data_plane_terminal_req_ids={"i1"}))
        _until(lambda: not tx._pending_save_counts)
        receipt._register(rx, new)
        _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
        payload = rx.recv_full_payload_inputs(None)["i1"]
        assert payload["hidden"].flatten().tolist() == list(range(300, 309))


def _finish_successor(tx, admissions):
    assert tx._native_outputs_in_flight == {"i1": 1}
    assert tx._native_terminal_pending == {"i1"}
    assert tx._native_requests["i1"].output_token_ids == []
    tx.complete_outputs(
        req_ids=["i1"], inter_stage_outputs=[{"value": 9}], sampled_token_ids=[[9]], admissions=admissions
    )
    assert not tx._native_outputs_in_flight and not tx._native_terminal_pending
    assert "i1" not in tx._native_requests
    assert tx.request_terminal({"i1"}) == 0


def test_queued_rows_keep_sibling_positions_and_successor_hold(backend, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx):
        runner = _runner(tx)
        runner.model_config = SimpleNamespace(async_chunk=False)
        arrived, resume = Event(), Event()
        complete, build = tx.complete_outputs, tx._build_chunk_entries
        seen = []

        def block_prior(**kwargs):
            if kwargs["req_ids"] == ["prior"]:
                arrived.set()
                assert resume.wait(5)
            return complete(**kwargs)

        def track(**kwargs):
            if "sibling" in kwargs["req_ids"]:
                seen.append(kwargs)
            return build(**kwargs)

        monkeypatch.setattr(tx, "complete_outputs", block_prior)
        monkeypatch.setattr(tx, "_build_chunk_entries", track)
        tx.register_request(_request("prior", uuid4().hex))
        _admit(runner)
        tx.register_request(_request("sibling", uuid4().hex))
        stale_row = {"hidden": torch.tensor([[1]])}
        live_row = {"hidden": torch.tensor([[5], [6]])}
        output = _output(
            [stale_row, live_row],
            ids=["i1", "sibling"],
            tokens=[[12], [34]],
            full_payload_token_ranges={"i1": (0, 1), "sibling": (0, 2)},
            full_payload_prefix_cache_keys={"i1": frozenset({"bad"}), "sibling": frozenset({"hidden"})},
        )
        runner._reserve_native_data_plane_outputs(output)
        output._duplex_perf_chunks = {"i1": (9, 8), "sibling": (3, 4)}
        try:
            tx.enqueue_outputs(req_ids=["prior"], inter_stage_outputs=None, sampled_token_ids=None)
            assert arrived.wait(5)
            runner._finalize_native_data_plane_output(output)
            assert tx._native_output_queue.qsize() == 1
            assert output.pooler_output is None and output.inter_stage_outputs is None
            assert not hasattr(output, "_native_output_admissions")
            tx.abort_requests({"i1"})
            successor = _admit(runner)
            current = tx.reserve_outputs(["i1"])
            assert tx.request_terminal({"i1"}) == 0
        finally:
            resume.set()
        tx.drain_outputs()
        [batch] = seen
        assert batch["req_ids"] == ["sibling"]
        assert batch["sampled_token_ids"] == [[34]]
        assert batch["inter_stage_outputs"] == [live_row]
        assert batch["perf_chunks"] == {"sibling": (3, 4)}
        assert batch["full_payload_token_ranges"] == {"sibling": (0, 2)}
        assert batch["full_payload_prefix_cache_keys"] == {"sibling": frozenset({"hidden"})}
        assert tx._native_requests["sibling"].output_token_ids == [34]
        assert set(tx._pending_full_payload_send) == {"sibling"}
        _finish_successor(tx, current)
        _until(lambda: not tx._pending_save_counts)
        receipt._register(rx, successor)
        _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
        assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 9}}
        tx.abort_requests({"sibling", "prior"})


def test_abort_and_readmit_after_send_before_reservation_release(backend, monkeypatch):
    with _pair(True) as (tx, _):
        old, new = uuid4().hex, uuid4().hex
        tx.register_request(_request("i1", old))
        send = tx.send_chunks
        arrived, resume = Event(), Event()
        sent: list[tuple[str, bool, object]] = []

        def blocked(entries, **kwargs):
            result = send(entries, **kwargs)
            sent.extend((req.external_req_id, req.is_finished(), payload) for req, payload in entries)
            if not arrived.is_set():
                arrived.set()
                assert resume.wait(5)
            return result

        monkeypatch.setattr(tx, "send_chunks", blocked)
        try:
            tx.enqueue_outputs(
                req_ids=["i1"],
                inter_stage_outputs=[{"value": 3}],
                sampled_token_ids=[[3]],
                admissions=tx.reserve_outputs(["i1"]),
            )
            assert arrived.wait(5)
            # Let the scheduler keep the output lock through two updates.
            # Once send ordering is released it can abort, then readmit.
            with tx._native_output_lock:
                resume.set()
                tx.abort_requests({"i1"})
                tx.register_request(_request("i1", new))
                current = tx.reserve_outputs(["i1"])
                assert tx.request_terminal({"i1"}) == 0
        finally:
            resume.set()
        tx.drain_outputs()
        _finish_successor(tx, current)
        assert sent[0] == (old, False, {"value": 3})
        assert [item for item in sent if item[0] == new] == [(new, False, {"value": 9}), (new, True, None)]


@pytest.mark.parametrize("new_segment", [False, True])
def test_resumable_staging_rejects_old_admission_and_keeps_replay(backend, new_segment):
    with _pair(True) as (tx, _):
        tx._native_resumable = True
        runner = _runner(tx)
        old, new = uuid4().hex, uuid4().hex

        def register(stream, generation):
            tx.register_request(_request("i1", stream, resumable=True, segment_generation=generation))

        def reserve(value):
            out = _output([{"value": value}], ids=["i1"])
            runner._reserve_native_data_plane_outputs(out)
            out._duplex_perf_chunks = {"i1": (value, 4)}
            return out

        unbound = reserve(1)
        register(old, 0)
        stale = reserve(2)
        tx.abort_requests({"i1"})
        register(new, 0)
        live = reserve(3)
        register(new, int(new_segment))
        for out in (unbound, stale, live):
            tx.publish_output(out)
        tx.drain_outputs()
        assert list(tx._uncommitted_payloads["i1"]) == [{"value": 3}]
        assert list(tx._uncommitted_perf_chunks["i1"]) == [(3, 4)]
        assert tx._native_outputs_in_flight == {"i1": 1}
        tx.commit_resumable_outputs([OmniChunkCommit("i1", [], discard=True)])
        assert not tx._native_outputs_in_flight
        tx.abort_requests({"i1"})


def test_stale_resumable_tag_does_not_disable_sibling_deferral(backend, monkeypatch):
    with _pair(True) as (tx, _):
        tx._native_resumable = True
        runner = _runner(tx)
        tx.register_request(_request("i1", uuid4().hex, resumable=True))
        sibling = uuid4().hex
        tx.register_request(_request("sibling", sibling))
        out = _output([{"value": 1}, {"value": 2}], ids=["i1", "sibling"])
        runner._reserve_native_data_plane_outputs(out)
        out._duplex_perf_chunks = {"i1": (1, 4)}
        tx.abort_requests({"i1"})
        tx.register_request(_request("i1", uuid4().hex, resumable=True))
        deferred = []

        def defer(plane, stream, payload):
            deferred.append((stream, payload))
            return True

        monkeypatch.setattr(tx._custom_process_func, "_defer_frame", defer, raising=False)
        tx.publish_output(out)
        tx.drain_outputs()
        assert deferred == [(sibling, {"value": 2})]
        assert not tx._uncommitted_payloads["i1"]
        assert not tx._native_outputs_in_flight
        tx.abort_requests({"i1", "sibling"})


@pytest.mark.parametrize("reuse", ["drained", "prewarm", "adopt"])
def test_finished_resumable_retires_ahead_holds(backend, reuse, monkeypatch):
    """EOS can retire the admission before a later model step materializes."""
    with _pair(True) as (tx, _):
        tx._native_resumable = True
        runner = _runner(tx)
        old, new = uuid4().hex, uuid4().hex
        tx.register_request(_request("i1", old, resumable=True))

        def reserve(value):
            out = _output([{"value": value}], ids=["i1"])
            runner._reserve_native_data_plane_outputs(out)
            return out

        eos, ahead = reserve(1), reserve(2)
        assert tx._native_outputs_in_flight == {"i1": 2}
        tx.publish_output(eos)
        tx.commit_resumable_outputs([OmniChunkCommit("i1", [1], request_finished=True)])
        assert "i1" not in tx._native_requests
        arrived, resume = Event(), Event()
        complete = tx.complete_outputs

        def blocked(**kwargs):
            arrived.set()
            assert resume.wait(5)
            return complete(**kwargs)

        monkeypatch.setattr(tx, "complete_outputs", blocked)
        try:
            tx.publish_output(ahead)
            assert arrived.wait(5)
            if reuse == "drained":
                resume.set()
                tx.drain_outputs()
                assert not tx._native_outputs_in_flight
            tx.register_receivers([OmniChunkRecvHandle("i1", new)])
            if reuse == "adopt":
                tx.register_request(_request("i1", new, resumable=True))
                current = reserve(3)
            else:
                tx.request_terminal({"i1"})
                assert not tx._native_terminal_pending and not tx._native_requests
        finally:
            resume.set()
        tx.drain_outputs()
        if reuse == "adopt":
            assert not tx._uncommitted_payloads["i1"]
            assert tx._native_outputs_in_flight == {"i1": 1}
            tx.publish_output(current)
            assert list(tx._uncommitted_payloads["i1"]) == [{"value": 3}]
            tx.commit_resumable_outputs([OmniChunkCommit("i1", [3], request_finished=True)])
        assert not tx._native_outputs_in_flight and not tx._native_terminal_pending
        assert not tx._native_requests and not tx._chunk_receiver_handles


def test_nonreply_rank_accounts_synchronous_output_without_a_hold(backend, monkeypatch):
    with _pair(True) as (tx, _):
        monkeypatch.setattr(tx, "is_data_transfer_rank", lambda: False)
        tx.register_request(_request("i1", uuid4().hex))
        out = _output([{"value": 1}], ids=["i1"], tokens=[[7]])
        _runner(tx)._reserve_native_data_plane_outputs(out)
        assert not tx._native_outputs_in_flight
        tx.publish_output(out)
        tx.drain_outputs()
        assert tx._native_requests["i1"].output_token_ids == [7]
        tx.request_terminal({"i1"})
        assert not tx._native_outputs_in_flight and not tx._native_requests


@pytest.mark.parametrize("wrapper", ["ar", "generation"])
def test_deferred_finalize_preserves_original_admission(backend, wrapper, monkeypatch):
    """Both production wrappers are constructed before the output is tagged."""
    with _pair(True) as (tx, _):
        tx.register_request(_request("i1", uuid4().hex))
        runner = _runner(tx)
        out = _output([{"value": 1}], ids=["i1"])
        finalize = runner._finalize_native_data_plane_output
        if wrapper == "ar":
            monkeypatch.setattr(torch.accelerator, "set_stream", lambda _: None)
            deferred = _async_output(["i1"], model_runner_output=out, finalize_output=finalize)
        else:
            monkeypatch.setattr(torch.cuda, "Event", lambda **kw: _FakeEvent())
            monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
            monkeypatch.setattr(generation, "_async_copy_mm", lambda *args, **kwargs: {})
            deferred = generation.OmniGenerationAsyncOutput(
                model_runner_output=out,
                multimodal_outputs={},
                num_reqs=1,
                main_stream=object(),
                copy_stream=SimpleNamespace(wait_stream=lambda stream: None),
                finalize_output=finalize,
            )
        runner._reserve_native_data_plane_outputs(out)
        admission = tx._native_requests["i1"].admission
        tx.abort_requests({"i1"})
        tx.register_request(_request("i1", uuid4().hex))
        assert tx._native_requests["i1"].admission is not admission
        publish = tx.publish_output

        def checked(output):
            assert output._native_output_admissions["i1"] is admission
            publish(output)

        monkeypatch.setattr(tx, "publish_output", checked)
        assert deferred.get_output() is out
        tx.drain_outputs()
        assert not hasattr(out, "_native_output_admissions")
        assert not tx._native_requests["i1"].output_token_ids
        tx.abort_requests({"i1"})
