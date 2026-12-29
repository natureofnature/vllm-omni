# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real MRv2 output worker and both scoped SHM wire modes on CPU."""

import sys
import threading
import time
import uuid
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.worker.delivery import DeliveryState, DeliveryTicket
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_ENV = "VLLM_OMNI_CONNECTOR_BACKEND"


def _builder(transfer_manager, request, pooling_output, **kwargs):
    return pooling_output


def _model(scope, atomic, stage, streaming):
    return SimpleNamespace(
        stage_id=stage,
        model_stage="test",
        worker_type="ar",
        async_chunk=streaming,
        custom_process_next_stage_input_func=f"{__name__}._builder" if stage == 0 else None,
        stage_connector_config={
            "name": "SharedMemoryConnector",
            "extra": {
                "stage_id": stage,
                "role": "receiver" if stage else "sender",
                "wakeup_scope": scope,
                "atomic_chunk_shm": atomic,
                "delivery_timeout_s": 5.0,
            },
        },
    )


@contextmanager
def _pair(atomic, streaming=True):
    scope = uuid.uuid4().hex
    with (
        closing(OmniRunnerDataPlane(SimpleNamespace(), _model(scope, atomic, 1, streaming))) as consumer,
        closing(OmniRunnerDataPlane(SimpleNamespace(), _model(scope, atomic, 0, streaming))) as producer,
    ):
        yield producer, consumer


def _request(index):
    return SimpleNamespace(
        req_id=f"i{index}", external_req_id=f"e{index}", additional_information=None, prompt_token_ids=[1]
    )


@pytest.fixture(params=["python_batch", "rust_helper"])
def backend(request, monkeypatch):
    if request.param == "rust_helper":
        pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, request.param)
    return request.param


@pytest.mark.parametrize("atomic", [False, True])
def test_real_worker_one_wake_and_real_claim(backend, atomic, mocker):
    with _pair(atomic) as (sender, receiver):
        for plane in (sender, receiver):
            assert plane._recv_thread.is_alive() and plane._save_thread is None
            assert plane._connector_backend.name == backend
        wake = mocker.spy(sender._omni_connector, "_wake_receiver")
        helper = sender._connector_backend.helper
        if helper is not None:
            publish = mocker.spy(helper, "publish_batch")
            claim = mocker.spy(helper, "claim_batch")
        for i in range(3):
            sender.register_request(_request(i))
        sender.enqueue_outputs(
            req_ids=["i0", "i1", "i2"],
            inter_stage_outputs=[{"value": i} for i in range(3)],
            sampled_token_ids=[[1]] * 3,
        )
        sender.drain_outputs()
        wake.assert_called_once_with("1")
        assert not sender._pending_save_counts and not sender._pending_save_reqs
        for i in range(3):
            assert receiver._omni_connector.get("0", "1", f"e{i}_0_0")[0]["value"] == i
        if helper is not None:
            assert len(publish.call_args.args[0]) == 3
            assert publish.call_count == 1 and claim.call_count == 3


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("cleanup_flush", [False, True])
def test_full_payload_terminal_and_cleanup_flush(backend, atomic, cleanup_flush):
    with _pair(atomic, streaming=False) as (sender, receiver):
        request = _request(1)
        sender.register_request(request)
        sender.complete_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": 7}], sampled_token_ids=[[1]])
        assert "i1" in sender._pending_full_payload_send
        if cleanup_flush:
            sender._cleanup_finished_entries(["i1"])
        else:
            assert sender.request_terminal({"i1"}) == 1
        assert receiver._omni_connector.get("0", "1", "e1_0_0")[0]["value"] == 7
        assert receiver._omni_connector.get("0", "1", "e1_0_1") is None
        assert not sender._pending_save_counts and not sender._pending_full_payload_send


@pytest.mark.parametrize("atomic", [False, True])
def test_partial_failure_fences_sibling_but_wakes_success(backend, atomic, mocker):
    with _pair(atomic) as (sender, receiver):
        connector = sender._omni_connector
        assert connector.put("0", "1", "e1_0_0", "occupied")[0]
        wake = mocker.spy(connector, "_wake_receiver")
        sender._MAX_SEND_RETRIES = 1
        sent = sender._publish_chunk_cohort(
            [(_request(1), ({"n": 1}, {"n": 2})), (_request(2), {"n": 3})], wait_for_delivery=True
        )
        assert sent == 1
        wake.assert_called_once_with("1")
        assert not sender._delivery_manager.is_quarantined
        assert set(sender.get_omni_connector_output().permanent_send_failures) == {"i1"}
        assert not sender.get_omni_connector_output().permanent_send_failures
        assert not sender._pending_save_counts
        assert receiver._omni_connector.get("0", "1", "e1_0_0")[0] == "occupied"
        assert receiver._omni_connector.get("0", "1", "e1_0_1") is None
        assert receiver._omni_connector.get("0", "1", "e2_0_0")[0] == {"n": 3}


def test_nonblocking_caller_cannot_queue_without_a_save_thread(backend):
    with _pair(False) as (sender, _):
        with pytest.raises(ValueError, match="wait_for_delivery"):
            sender.send_chunks([(_request(1), {"n": 1})])
        assert not sender._put_req_chunk
        assert not sender._pending_save_counts


def test_default_python_keeps_both_threads(monkeypatch):
    monkeypatch.delenv(_ENV, raising=False)
    with _pair(False) as (sender, _):
        assert sender._recv_thread.is_alive() and sender._save_thread.is_alive()


def test_explicit_backend_selection_fails_closed(monkeypatch):
    config = _model("scope", False, 0, True)
    monkeypatch.setenv(_ENV, "bad")
    with pytest.raises(ValueError, match="Unknown"):
        OmniRunnerDataPlane(SimpleNamespace(), config)
    monkeypatch.setenv(_ENV, "python_batch")
    with pytest.raises(ValueError, match="TP=PP=1"):
        OmniRunnerDataPlane(SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2)), config)
    with pytest.raises(ValueError, match="wakeup_scope"):
        OmniRunnerDataPlane(SimpleNamespace(), _model("", False, 0, True))
    monkeypatch.setenv(_ENV, "rust_helper")
    monkeypatch.setitem(sys.modules, "_omni_shm", None)
    with pytest.raises(RuntimeError, match="_omni_shm"):
        OmniRunnerDataPlane(SimpleNamespace(), config)


def test_watchdog_quarantines_during_stuck_output_without_a_waiter(backend, monkeypatch):
    granted, release = threading.Event(), threading.Event()
    original = DeliveryTicket.mark_in_flight

    def block_after_grant(ticket):
        allowed = original(ticket)
        if allowed:
            granted.set()
            assert release.wait(timeout=5)
        return allowed

    monkeypatch.setattr(DeliveryTicket, "mark_in_flight", block_after_grant)
    with pytest.raises(RuntimeError, match="delivery timed out"), _pair(False) as (sender, _):
        manager = sender._delivery_manager
        manager.delivery_timeout_s = 0.2
        sender.register_request(_request(0))
        sender.enqueue_outputs(req_ids=["i0"], inter_stage_outputs=[{"n": 1}], sampled_token_ids=[[1]])
        try:
            assert granted.wait(timeout=3)
            # The worker is still in the send, and no model step is waiting.
            manager._watchdog.join(timeout=3)
            assert manager.is_quarantined and sender._native_output_error is not None
        finally:
            release.set()
    assert not manager._watchdog.is_alive()


def test_delayed_completion_callback_leaves_next_item_queued(backend, monkeypatch):
    committed, release = threading.Event(), threading.Event()
    original = DeliveryTicket.set_result
    observed = {}

    def hold_after_commit(ticket):
        result = original(ticket)
        if ticket.request_id == "i0":
            observed["first"] = ticket
            committed.set()
            assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(DeliveryTicket, "set_result", hold_after_commit)
    with _pair(True) as (sender, receiver):
        manager = sender._delivery_manager
        manager.delivery_timeout_s = 0.3
        for index in range(2):
            sender.register_request(_request(index))
        sender.enqueue_outputs(
            req_ids=["i0", "i1"], inter_stage_outputs=[{"n": 0}, {"n": 1}], sampled_token_ids=[[1], [1]]
        )
        try:
            assert committed.wait(timeout=3)
            with manager._lock:
                (queued,) = manager._tickets
            assert queued._event.wait(timeout=3)
            assert queued.state == DeliveryState.FAILED and queued.request_failure
            assert observed["first"].state == DeliveryState.DELIVERED
            assert not manager.is_quarantined
        finally:
            release.set()
        sender.drain_outputs()
        assert receiver._omni_connector.get("0", "1", "e0_0_0")[0] == {"n": 0}
        assert receiver._omni_connector.get("0", "1", "e1_0_0") is None
        assert set(sender.get_omni_connector_output().permanent_send_failures) == {"i1"}
        assert not sender._pending_save_counts


def test_retry_preserves_key_order_and_deadline(backend, monkeypatch, mocker):
    attempts = []
    original = DeliveryTicket.mark_in_flight

    def record(ticket):
        attempts.append((ticket.put_key, ticket.deadline))
        return original(ticket)

    monkeypatch.setattr(DeliveryTicket, "mark_in_flight", record)
    with _pair(True) as (sender, receiver):
        connector = sender._omni_connector
        wake = mocker.spy(connector, "_wake_receiver")
        helper = sender._connector_backend.helper
        if helper is None:
            publish = connector._put

            def miss(*args, **kwargs):
                monkeypatch.setattr(connector, "_put", publish)
                return False, 0, None

            monkeypatch.setattr(connector, "_put", miss)
        else:
            publish = helper.publish_batch

            def retry(items, callback, start):
                monkeypatch.setattr(helper, "publish_batch", publish)
                assert len(items) == 1 and start(0)
                callback(0, "retryable", None, "definitely unpublished")

            monkeypatch.setattr(helper, "publish_batch", retry)
        assert sender._publish_chunk_cohort([(_request(0), ({"n": 1}, {"n": 2}))], wait_for_delivery=True) == 2
        assert attempts[0] == attempts[1]
        assert [key for key, _ in attempts] == ["e0_0_0", "e0_0_0", "e0_0_1"]
        wake.assert_called_once_with("1")
        assert receiver._omni_connector.get("0", "1", "e0_0_0")[0] == {"n": 1}
        assert receiver._omni_connector.get("0", "1", "e0_0_1")[0] == {"n": 2}


@pytest.mark.parametrize("atomic", [False, True])
def test_corrupt_claim_is_terminal_and_handle_is_validated(backend, atomic):
    from pathlib import Path

    with _pair(atomic) as (sender, receiver):
        connector = receiver._omni_connector
        assert sender._publish_chunk_cohort([(_request(1), {"n": 1})], wait_for_delivery=True) == 1
        key = "e1_0_0"
        name = connector._shm_name(key)
        path = Path(connector.shm_directory, name)
        with pytest.raises(PermanentTransferError, match="handle"):
            connector.get("0", "1", key, {"shm": {"name": "../other"}})
        path.write_bytes(b"\xc1")
        with pytest.raises(PermanentTransferError, match="decode"):
            connector.get_with_deadline("0", "1", key, {"shm": {"name": name}}, deadline=time.monotonic() + 1)
        assert not path.exists()
        assert connector.get("0", "1", key) is None


def test_helper_splits_large_cohort_and_notifies_once(monkeypatch, mocker):
    helper = pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with _pair(False) as (sender, receiver):
        wake = mocker.spy(sender._omni_connector, "_wake_receiver")
        publish = mocker.spy(helper, "publish_batch")
        entries = [(_request(i), {"n": i}) for i in range(65)]
        assert sender._publish_chunk_cohort(entries, wait_for_delivery=True) == 65
        assert [len(call.args[0]) for call in publish.call_args_list] == [64, 1]
        wake.assert_called_once_with("1")
        for i in range(65):
            assert receiver._omni_connector.get("0", "1", f"e{i}_0_0")[0] == {"n": i}


def test_native_claim_exception_is_terminal_after_unlink(monkeypatch):
    helper = pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with _pair(True) as (sender, receiver):
        assert sender._publish_chunk_cohort([(_request(0), {"n": 1})], wait_for_delivery=True) == 1
        original = helper.claim_batch

        def fault(batch, callback):
            original(batch, callback)
            raise OSError("after unlink")

        with monkeypatch.context() as patch:
            patch.setattr(helper, "claim_batch", fault)
            with pytest.raises(PermanentTransferError, match="after unlink"):
                receiver._omni_connector.get("0", "1", "e0_0_0")
        assert receiver._omni_connector.get("0", "1", "e0_0_0") is None


def test_helper_exception_after_prefix_never_replays(monkeypatch, mocker):
    helper = pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with pytest.raises(RuntimeError, match="ambiguous helper result"), _pair(True) as (sender, receiver):
        wake = mocker.spy(sender._omni_connector, "_wake_receiver")
        original = helper.publish_batch

        def fault(batch, callback, start):
            original(batch[:1], callback, start)
            raise RuntimeError("ambiguous helper result")

        monkeypatch.setattr(helper, "publish_batch", fault)
        entries = [(_request(i), {"n": i}) for i in range(2)]
        with pytest.raises(RuntimeError, match="ambiguous helper result"):
            sender._publish_chunk_cohort(entries, wait_for_delivery=True)
        assert sender._delivery_manager.is_quarantined
        assert not sender._pending_save_counts
        wake.assert_called_once_with("1")
        assert receiver._omni_connector.get("0", "1", "e0_0_0")[0] == {"n": 0}
        assert receiver._omni_connector.get("0", "1", "e1_0_0") is None
        # close() reports the same quarantined stage on the normal worker path.
        sender._delivery_manager._watchdog.join(timeout=2)
        with pytest.raises(RuntimeError, match="ambiguous helper result"):
            sender._raise_output_error()


@pytest.mark.parametrize("streaming", [True, False])
def test_build_failure_releases_cleanup_holds_before_any_publication(backend, streaming, monkeypatch):
    with _pair(True, streaming=streaming) as (sender, receiver):
        create = sender._create_send_completion

        def build(*, request_id, put_key):
            if request_id == "i1":
                assert sender._pending_save_counts == {"e0": 1}
                sender.cleanup_finished_request("i0")
                assert sender._deferred_send_cleanup == {"e0"}
                raise ValueError("second builder failed")
            return create(request_id=request_id, put_key=put_key)

        monkeypatch.setattr(sender, "_create_send_completion", build)
        with pytest.raises(ValueError, match="second builder"):
            if streaming:
                sender._publish_chunk_cohort([(_request(i), {"n": i}) for i in range(2)], wait_for_delivery=True)
            else:
                sender.send_full_payload_outputs(None, {f"i{i}": ({"n": i}, _request(i)) for i in range(2)})
        assert not sender._delivery_manager._tickets
        assert not sender._pending_save_counts and not sender._deferred_send_cleanup
        assert "e0" not in sender._put_req_chunk
        assert receiver._omni_connector.get("0", "1", "e0_0_0") is None


def test_helper_lock_excludes_claim_until_released(monkeypatch):
    import fcntl

    pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with _pair(False) as (sender, receiver):
        assert sender._publish_chunk_cohort([(_request(0), {"n": 0})], wait_for_delivery=True) == 1
        conn = receiver._omni_connector
        key = "e0_0_0"
        with open(conn._lock_file(conn._shm_name(key)), "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert conn.get("0", "1", key) is None
        assert conn.get("0", "1", key)[0] == {"n": 0}


def test_helper_expiry_at_authorization_boundary(monkeypatch):
    from vllm_omni.worker.delivery import OmniDeliveryManager

    helper = pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with _pair(True) as (sender, receiver):
        backend = sender._connector_backend
        original = helper.publish_batch
        for before in (True, False):
            # Use an independent manager to force callback-first arbitration.
            manager = OmniDeliveryManager(delivery_timeout_s=5)
            ticket = manager.create_ticket(request_id="i0", put_key="e0_0_0")
            task = {"completion": ticket, "data": {"n": 0}, "next_stage_id": 1}

            def expire(batch, callback, start):
                assert batch[0][2] == ticket.deadline
                if not before:
                    assert start(0)
                ticket.deadline = time.monotonic() - 1
                if before:
                    assert not start(0)
                else:
                    # Rust checked the deadline after grant, just before link.
                    callback(0, "expired", None, None)

            with monkeypatch.context() as patch:
                patch.setattr(helper, "publish_batch", expire)
                backend.deliver([task], 3)
            assert ticket.request_failure is before
            assert manager.is_quarantined is not before
            assert ticket.state == DeliveryState.FAILED
            assert receiver._omni_connector.get("0", "1", "e0_0_0") is None
            manager.shutdown()
        assert helper.publish_batch is original


def test_helper_tracking_failure_cannot_replay_or_quarantine(monkeypatch):
    pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust_helper")
    with _pair(False) as (sender, receiver):

        def fail(*args, **kwargs):
            raise OSError("housekeeping")

        monkeypatch.setattr(sender._omni_connector, "_track_publication", fail)
        monkeypatch.setattr(sender._omni_connector, "reap_consumed", fail)
        assert sender._publish_chunk_cohort([(_request(0), {"n": 0})], wait_for_delivery=True) == 1
        assert not sender._delivery_manager.is_quarantined
        assert receiver._omni_connector.get("0", "1", "e0_0_0")[0] == {"n": 0}
        assert receiver._omni_connector.get("0", "1", "e0_0_0") is None


@pytest.mark.parametrize("arm", ["python", "python_batch", "rust_helper"])
@pytest.mark.parametrize("atomic", [False, True])
def test_commit_before_deadline_precedes_slow_tracking(arm, atomic, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    if arm == "rust_helper":
        pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, arm)
    start = time.monotonic()
    clock = SimpleNamespace(now=start)
    monkeypatch.setattr("vllm_omni.worker.delivery.time", SimpleNamespace(monotonic=lambda: clock.now))
    tracking, resume, cleaned = threading.Event(), threading.Event(), threading.Event()
    tickets = []
    with _pair(atomic) as (sender, receiver), ThreadPoolExecutor(max_workers=1) as pool:
        connector = sender._omni_connector
        manager = sender._delivery_manager
        mark, track, cleanup = DeliveryTicket.mark_in_flight, connector._track_publication, connector.cleanup_prefix

        def grant(ticket):
            if ticket.request_id == "i0":
                tickets.append(ticket)
                clock.now = start + 4.9
            return mark(ticket)

        def slow_tracking(key, name, inode):
            if key == "e0_0_0":
                clock.now = start + 5.1
                manager._timeout(tickets[0])
                tracking.set()
                assert resume.wait(timeout=5)
            track(key, name, inode)

        def release(prefix):
            removed = cleanup(prefix)
            if removed == 1:
                cleaned.set()
            return removed

        monkeypatch.setattr(DeliveryTicket, "mark_in_flight", grant)
        monkeypatch.setattr(connector, "_track_publication", slow_tracking)
        monkeypatch.setattr(connector, "cleanup_prefix", release)
        job = pool.submit(sender._publish_chunk_cohort, [(_request(0), {"n": 0})], wait_for_delivery=True)
        try:
            assert tracking.wait(timeout=3)
            assert tickets[0].state == DeliveryState.DELIVERED
            assert not manager.is_quarantined
            assert sender.release_shm_resources(["e0"]) == 0
            assert "e0" in sender._release_after_save
        finally:
            resume.set()
        assert job.result(timeout=3) == 1
        assert cleaned.wait(timeout=3)
        assert not sender._release_after_save
        assert receiver._omni_connector.get("0", "1", "e0_0_0") is None
        assert sender._publish_chunk_cohort([(_request(1), {"n": 1})], wait_for_delivery=True) == 1
        # The Python save thread may still own the POSIX lock at commit.
        deadline = time.monotonic() + 3
        while (result := receiver._omni_connector.get("0", "1", "e1_0_0")) is None:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert result[0] == {"n": 1}
