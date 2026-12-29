# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Rust adapter integration using mutually independent MRv2 planes."""

import time
from types import SimpleNamespace

import pytest

from tests.worker.test_connector_batch import _ENV, _pair, _request

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust")


def _handle(index):
    return SimpleNamespace(request_id=f"i{index}", external_req_id=f"e{index}", payload_sender_info=None)


def _until(check):
    end = time.monotonic() + 4.0
    while not check():
        if time.monotonic() >= end:
            raise AssertionError("Rust bridge failed to deliver event")
        time.sleep(0.002)


@pytest.mark.parametrize("atomic", [True, False])
def test_rust_streaming(atomic):
    with _pair(atomic) as (tx, rx):
        assert tx._save_thread is rx._save_thread is None
        assert tx._recv_thread is rx._recv_thread is None
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        for n in range(3):
            tx.enqueue_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": n}], sampled_token_ids=[[1]])
        tx.drain_outputs()
        _until(lambda: rx._rust_connector.received == 3)
        assert tx._rust_connector.sent == 3
        assert rx._get_req_chunk["i1"] == 3
        assert not tx._pending_save_counts and not tx._pending_save_reqs


@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("cleanup", [True, False])
def test_rust_full_payload(atomic, cleanup):
    with _pair(atomic, streaming=False) as (tx, rx):
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        tx.complete_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": 7}], sampled_token_ids=[[1]])
        if cleanup:
            tx._cleanup_finished_entries(["i1"])
        else:
            assert tx.request_terminal({"i1"}) == 1
        _until(lambda: rx._rust_connector.received == 1)
        assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 7}}
        assert tx._rust_connector.sent == 1
        assert not tx._pending_save_counts and not tx._pending_save_reqs and not tx._deferred_send_cleanup


@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("drain_first", [True, False])
def test_generation_eligibility(atomic, drain_first):
    with _pair(atomic) as (tx, rx):
        rx._model_mode = "generation"
        rx._supports_pending_generation = True
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        for n in range(2):
            tx.enqueue_outputs(
                req_ids=["i1"], inter_stage_outputs=[{"codes": {"audio": [n + 1]}}], sampled_token_ids=[[1]]
            )
        tx.drain_outputs()
        _until(lambda: rx._rust_connector.received == 1)
        if drain_first:
            assert rx.get_omni_connector_output().chunk_ready_req_ids == {"i1"}
        assert rx.pop_local_stage_payload("i1")["codes"]["audio"] == [1]
        rx.update_pending_generation_recv_hold(["i1"], {"i1"})
        assert not rx._rust_connector._credits
        rx.update_pending_generation_recv_hold(["i1"], set())
        if not drain_first:
            assert not rx._rust_connector._credits
            assert rx.get_omni_connector_output().chunk_ready_req_ids == {"i1"}
        _until(lambda: rx._rust_connector.received == 2)
        assert rx.pop_local_stage_payload("i1")["codes"]["audio"] == [2]


@pytest.mark.parametrize("atomic", [True, False])
def test_before_publication_abort(atomic):
    with _pair(atomic, streaming=False) as (tx, rx):
        tx.register_request(_request(1))
        tx.complete_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": 7}], sampled_token_ids=[[1]])
        assert tx.abort_requests({"i1"}) == 0
        assert tx._rust_connector.sent == 0
        assert not tx._pending_save_counts and not tx._pending_full_payload_send
        assert not tx._native_requests


@pytest.mark.parametrize("atomic", [True, False])
def test_final_chunk_saturation_without_another_step(atomic):
    with _pair(atomic) as (tx, rx):
        for i in range(4):
            tx.register_request(_request(i))
        tx.enqueue_outputs(
            req_ids=[f"i{i}" for i in range(4)],
            inter_stage_outputs=[{"value": i} for i in range(4)],
            sampled_token_ids=[[1]] * 4,
        )
        tx.drain_outputs()
        assert tx._rust_connector.sent == 4
        assert tx._rust_connector.stalls == 3
        assert tx.release_shm_resources([f"e{i}" for i in range(4)]) == 0
        tx._cleanup_finished_entries([f"i{i}" for i in range(4)])
        assert not tx._deferred_shm_releases
        assert tx.release_shm_resources([f"e{i}" for i in range(4)]) == 0


@pytest.mark.asyncio
async def test_verify_every_worker_before_admission():
    from unittest.mock import AsyncMock

    from vllm_omni.worker.rust_connector import verify_rust_stages

    model = SimpleNamespace(stage_connector_config={"extra": {"wakeup_scope": "s", "atomic_chunk_shm": True}})
    pools = [
        SimpleNamespace(
            live_replica_ids=lambda: [0],
            stage_type="llm",
            stage_vllm_config=SimpleNamespace(model_config=model),
            collective_rpc=AsyncMock(return_value=[[i, "rust", "s", True]]),
        )
        for i in range(3)
    ]
    await verify_rust_stages(pools)
    for result in (None, [None], [[2, "python", "s", True]], [[2, "rust", "other", True]], [[2, "rust", "s", False]]):
        pools[-1].collective_rpc.return_value = result
        with pytest.raises(RuntimeError):
            await verify_rust_stages(pools)


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("error", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_decode_races_registration(atomic, error, replace, monkeypatch):
    from threading import Event

    with _pair(atomic) as (tx, rx):
        wakes: list = []
        rx.set_omni_connector_output_sink(wakes.append)
        connector = rx._rust_connector
        decode = connector._serde.deserialize
        claimed, resume = Event(), Event()

        def blocked_decode(data):
            claimed.set()
            assert resume.wait(3)
            if error:
                raise ValueError("old decode failed")
            return decode(data)

        monkeypatch.setattr(connector._serde, "deserialize", blocked_decode)
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        tx.enqueue_outputs(req_ids=["i1"], inter_stage_outputs=[{"codes": {"audio": [1]}}], sampled_token_ids=[[1]])
        tx.drain_outputs()
        assert claimed.wait(3)
        old_op = connector._credits["i1"]
        try:
            replacement = _handle(1)
            if replace:
                replacement.external_req_id = "new"
            rx.register_receivers([replacement])
        finally:
            resume.set()
        _until(lambda: connector._credits.get("i1") != old_op)
        if replace:
            assert not wakes and "i1" not in rx._get_req_chunk
            assert "i1" not in rx._local_stage_payload_cache
            assert "i1" in connector._credits
        elif error:
            _until(lambda: bool(wakes))
            assert len(wakes) == 1 and "i1" in wakes[0].permanent_recv_failures
        else:
            _until(lambda: connector.received == 1)
            assert rx._get_req_chunk["i1"] == 1


@pytest.mark.parametrize("atomic", [False, True])
def test_receive_fence_and_timeout_wake_idle_scheduler(atomic, monkeypatch):
    with _pair(atomic, streaming=False) as (_, rx):
        wakes: list = []
        rx.set_omni_connector_output_sink(wakes.append)
        rx._rust_connector.cancel("e1")
        rx.register_receivers([_handle(1)])
        assert len(wakes) == 1 and "i1" in wakes[0].permanent_recv_failures
        monkeypatch.setattr(rx, "_input_wait_timeout_s", lambda: 0.05)
        rx.register_receivers([_handle(2)])
        _until(lambda: len(wakes) == 2)
        assert "i2" in wakes[1].permanent_recv_failures
        assert not rx._pending_load_reqs and not rx._rust_connector._credits


@pytest.mark.parametrize("atomic", [False, True])
def test_cancel_unaccepted_send_while_draining_capacity(atomic, monkeypatch):
    with _pair(atomic) as (tx, rx):
        connector = tx._rust_connector
        settle = connector._settle

        def cancel_second(op, ticket):
            connector.cancel("e2")
            settle(op, ticket)

        monkeypatch.setattr(connector, "_settle", cancel_second)
        for i in (1, 2):
            tx.register_request(_request(i))
        tx.enqueue_outputs(
            req_ids=["i1", "i2"], inter_stage_outputs=[{"value": 1}, {"value": 2}], sampled_token_ids=[[1]] * 2
        )
        tx.drain_outputs()
        assert connector.stalls == connector.sent == 1
        assert connector.release("e1") == 1
        assert connector.release("e2") == 0


def test_only_admission_wire_uuid_may_cross_stage_pool():
    import uuid

    from vllm_omni.engine.stage_pool import StagePool

    pool = SimpleNamespace(_worker_request_ids={})
    original = SimpleNamespace(request_id="logical", external_req_id="logical")
    for stream in (None, "logical"):
        with pytest.raises(ValueError, match="admission UUID"):
            StagePool._worker_request(pool, original, stream)
    admission = uuid.uuid4().hex
    first = StagePool._worker_request(pool, original, admission)
    assert first.request_id == original.request_id and first.external_req_id == admission
    assert StagePool._worker_request(pool, original, admission).external_req_id == admission
    assert StagePool._worker_request(pool, original, uuid.uuid4().hex).external_req_id != admission


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("expired", [False, True])
def test_failed_generation_fences_unaccepted_follower_after_ack(atomic, expired):
    from vllm_omni.worker.delivery import DeliverySkippedError

    with _pair(atomic) as (tx, _):
        connector = tx._rust_connector
        first = tx._create_send_completion(request_id="logical", put_key="request_0_0")
        second = tx._create_send_completion(request_id="logical", put_key="request_0_1")
        if expired:
            first.deadline = 0.0
        tasks = [
            {"request_id": "request", "completion": first, "data": {"value": 1}, "next_stage_id": 1 if expired else 7},
            {"request_id": "request", "completion": second, "data": {"value": 2}, "next_stage_id": 1},
        ]
        connector.deliver(tasks, 1)
        with pytest.raises(RuntimeError, match="expired" if expired else "attempts_exhausted"):
            first.wait()
        with pytest.raises(DeliverySkippedError):
            second.wait()
        assert connector.sent == 0 and connector._sequence == 1
        # A later cohort is fenced as well, even after capacity was released.
        third = tx._create_send_completion(request_id="logical", put_key="request_0_2")
        connector.deliver([{**tasks[-1], "completion": third}], 1)
        with pytest.raises(DeliverySkippedError):
            third.wait()
        assert connector._sequence == 1


class _AdmissionShim:
    def __init__(self, runtime, *, accepted):
        self.runtime = runtime
        self.accepted = accepted

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def try_send(self, *args):
        if self.accepted:
            assert self.runtime.try_send(*args) == "accepted"
        raise RuntimeError("interrupted admission")

    def lookup(self, op):
        if self.accepted:
            return self.runtime.lookup(op)
        raise RuntimeError("cannot resolve admission")


@pytest.mark.parametrize("atomic", [False, True])
def test_ambiguous_admission_awaited_once(atomic):
    with _pair(atomic) as (tx, rx):
        native = tx._rust_connector
        native._runtime = _AdmissionShim(native._runtime, accepted=True)
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        tx.enqueue_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": 1}], sampled_token_ids=[[1]])
        tx.drain_outputs()
        _until(lambda: rx._rust_connector.received == 1)
        assert native.sent == native._sequence == 1


@pytest.mark.parametrize("atomic", [False, True])
def test_admission_fault_wakes_pending_and_later_receive_once(atomic):
    import uuid

    from tests.worker.test_connector_batch import _model
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    plane = OmniRunnerDataPlane(SimpleNamespace(), _model(uuid.uuid4().hex, atomic, 1, True))
    wakes: list = []
    try:
        plane.set_omni_connector_output_sink(wakes.append)
        plane.register_receivers([_handle(1)])
        native = plane._rust_connector
        native._runtime = _AdmissionShim(native._runtime, accepted=False)
        ticket = plane._create_send_completion(request_id="i3", put_key="e3_1_0")
        task = {"request_id": "e3", "completion": ticket, "data": {"value": 1}, "next_stage_id": 2}
        with pytest.raises(RuntimeError, match="cannot resolve admission"):
            plane._deliver_direct([task])
        plane.register_receivers([_handle(2)])
        assert [list(w.permanent_recv_failures) for w in wakes] == [["i1"], ["i2"]]
        assert not plane._pending_load_reqs and not native._credits
    finally:
        with pytest.raises(RuntimeError, match="native output worker failed"):
            plane.close()


@pytest.mark.parametrize("atomic", [False, True])
def test_bad_segment_does_not_pause_receiver(atomic):
    with _pair(atomic) as (tx, rx):
        rx._model_mode = "gen"
        rx._native_resumable = True
        wakes: list = []
        rx.set_omni_connector_output_sink(wakes.append)
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        payload = {"codes": {"audio": [1]}, "meta": {"is_segment_finished": True, "next_stage_prompt_ids": ["bad"]}}
        tx.enqueue_outputs(req_ids=["i1"], inter_stage_outputs=[payload], sampled_token_ids=[[1]])
        tx.drain_outputs()
        _until(lambda: wakes)
        assert len(wakes) == 1 and "i1" in wakes[0].permanent_recv_failures
        assert not rx._paused_chunk_receivers and not rx._local_stage_payload_cache and not rx._get_req_chunk


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("arm", ["python", "python_batch", "rust_helper", "rust"])
def test_worker_reports_installed_transport(monkeypatch, arm, atomic):
    from vllm_omni.worker.mixins import OmniWorkerMixin

    monkeypatch.setenv(_ENV, arm)
    with _pair(atomic) as (tx, rx):
        # Changing the requested value after launch cannot change the report.
        monkeypatch.setenv(_ENV, "other")
        for stage, plane in enumerate((tx, rx)):
            worker = SimpleNamespace(model_runner=SimpleNamespace(_omni_data_plane=plane))
            expected = (stage, arm, plane._omni_connector.config["wakeup_scope"], atomic)
            assert OmniWorkerMixin.get_omni_connector_runtime(worker) == expected


@pytest.mark.parametrize("atomic", [True, False])
@pytest.mark.parametrize("decoding", [False, True], ids=["pending-credit", "claimed-before-abort"])
def test_abort_withdraws_receive_before_send_cleanup(atomic, decoding, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    cancelled, acknowledged = Event(), Event()
    claimed, resume = Event(), Event()

    class BarrierRuntime(_AdmissionShim):
        def cancel(self, *args):
            self.runtime.cancel(*args)
            cancelled.set()

        def ack(self, op):
            released = self.runtime.ack(op)
            if released:
                acknowledged.set()
            return released

    with _pair(atomic) as (tx, rx), ThreadPoolExecutor(max_workers=1) as pool:
        connector = rx._rust_connector
        connector._runtime = BarrierRuntime(connector._runtime, accepted=True)
        decode = connector._serde.deserialize

        def blocked_decode(data):
            claimed.set()
            assert resume.wait(5)
            return decode(data)

        monkeypatch.setattr(connector._serde, "deserialize", blocked_decode)
        wakes: list = []
        rx.set_omni_connector_output_sink(wakes.append)
        rx.register_request(_request(1))
        rx.register_receivers([_handle(1)])
        if decoding:
            tx.register_request(_request(1))
            tx.enqueue_outputs(req_ids=["i1"], inter_stage_outputs=[{"codes": {"audio": [1]}}], sampled_token_ids=[[1]])
            tx.drain_outputs()
            assert claimed.wait(3)

        with rx._native_send_lock:
            abort = pool.submit(rx.abort_requests, {"i1"})
            try:
                assert cancelled.wait(3)
                assert not abort.done()
            finally:
                resume.set()
            assert acknowledged.wait(3)
            # Re-parking the aborted handle cannot open another credit.
            rx.register_receivers([_handle(1)])
            assert not connector._credits and not connector._waiting
            assert not rx._pending_load_reqs and not rx._get_req_chunk
            assert not rx._local_stage_payload_cache and not wakes
            assert connector.received == 0
        assert abort.result(timeout=3) == 0
        assert not connector._receives and not rx._chunk_stream_completed
        assert not rx._native_requests and not wakes


@pytest.mark.parametrize("atomic", [True, False])
def test_paused_receiver_only_holds_its_own_wire_stream(atomic):
    with _pair(atomic) as (tx, rx):
        rx._native_resumable = True
        rx.register_receivers([_handle(1)])
        tx.register_request(_request(1))
        tx.enqueue_outputs(
            req_ids=["i1"],
            inter_stage_outputs=[{"ids": {"output": [1]}, "meta": {"is_segment_finished": True}}],
            sampled_token_ids=[[1]],
        )
        tx.drain_outputs()
        _until(lambda: "i1" in rx._paused_chunk_receivers)
        rx.register_receivers([_handle(1)])
        assert not rx._pending_load_reqs and not rx._rust_connector._credits
        assert "i1" in rx._paused_chunk_receivers
        assert rx._send_side_request_payload["e1"]["ids"]["output"] == [1]

        fresh = _handle(1)
        fresh.external_req_id = "e2"
        rx.register_receivers([fresh])
        assert "i1" not in rx._paused_chunk_receivers
        assert not rx._local_stage_payload_cache and "e1" not in rx._send_side_request_payload
        assert rx._pending_load_reqs["i1"] is fresh and "i1" in rx._rust_connector._credits
        tx.register_request(_request(2))
        tx.enqueue_outputs(req_ids=["i2"], inter_stage_outputs=[{"ids": {"output": [2]}}], sampled_token_ids=[[2]])
        tx.drain_outputs()
        _until(lambda: rx._rust_connector.received == 2)
        assert rx._get_req_chunk["i1"] == 1
        assert rx.pop_local_stage_payload("i1")["ids"]["output"] == [2]
