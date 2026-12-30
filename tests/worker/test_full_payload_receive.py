# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-payload receipt belongs to an admission, even after its scheduler signal drains."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from tests.worker.test_connector_batch import _ENV, _pair, _request
from tests.worker.test_rust_connector import _until
from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import _FullPayloadFrame
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=["python", "rust"])
def backend(request, monkeypatch):
    if request.param == "rust":
        pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, request.param)
    return request.param


def _publish(tx):
    tx.register_request(_request(1))
    tx.complete_outputs(req_ids=["i1"], inter_stage_outputs=[{"value": 7}], sampled_token_ids=[[1]])
    assert tx.request_terminal({"i1"}) == 1
    # The delivery decision precedes the Python writer's lock release.
    # Start counting gets only once the pre-published key is claimable.
    _until(lambda: not tx._pending_save_counts)


def _register(rx, stream="e1", inline=None):
    rx.register_receivers([OmniChunkRecvHandle("i1", stream, payload_sender_info=inline)])


def _assert_idle(rx):
    assert not rx._pending_load_reqs
    if native := getattr(rx, "_rust_connector", None):
        assert not native._credits and not native._waiting and not native._receives


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("before_broadcast", [False, True])
def test_one_full_receive_per_stream(backend, atomic, before_broadcast, monkeypatch):
    with _pair(atomic, streaming=False) as (tx, rx):
        _publish(tx)
        connector = rx._omni_connector
        # Record every issued get, including any spurious attempt at seq1.
        calls = []
        if backend == "rust":
            submit = connector._submit

            def tracked_submit(method, stream, key, *args):
                calls.append(key)
                return submit(method, stream, key, *args)

            monkeypatch.setattr(connector, "_submit", tracked_submit)
        else:
            get = connector.get

            def tracked_get(from_stage, to_stage, get_key, *args, **kwargs):
                calls.append(get_key)
                return get(from_stage, to_stage, get_key, *args, **kwargs)

            monkeypatch.setattr(connector, "get", tracked_get)
        _register(rx)
        _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
        if before_broadcast:
            _register(rx)
            _assert_idle(rx)
        assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 7}}
        assert rx.get_omni_connector_output().stage_recv_req_ids == {"i1"}
        assert rx.pop_local_stage_payload("i1") == {"value": 7}
        _register(rx)
        _assert_idle(rx)
        assert calls == ["e1_0_0"]
        assert rx._get_req_chunk["i1"] == 1
        assert rx.recv_full_payload_inputs(None) is None
        assert not rx.get_omni_connector_output().stage_recv_req_ids


@pytest.mark.parametrize("action", ["repark", "replace", "abort"])
@pytest.mark.parametrize("atomic", [False, True])
def test_full_receive_in_flight(backend, atomic, action, monkeypatch):
    with _pair(atomic, streaming=False) as (tx, rx):
        _publish(tx)
        claimed, resume, complete = Event(), Event(), Event()
        serde = rx._omni_connector._serde
        decode = serde.deserialize
        owner, method = (rx._rust_connector, "_receive") if backend == "rust" else (rx, "_poll_pending_requests_once")
        poll = getattr(owner, method)

        def delayed(data):
            claimed.set()
            assert resume.wait(4)
            return decode(data)

        def observe(*args, **kwargs):
            try:
                return poll(*args, **kwargs)
            finally:
                if claimed.is_set():
                    complete.set()

        monkeypatch.setattr(serde, "deserialize", delayed)
        monkeypatch.setattr(owner, method, observe)
        _register(rx)
        try:
            assert claimed.wait(4)
            if action == "abort":
                rx.abort_requests({"i1"})
            else:
                _register(rx, "new" if action == "replace" else "e1")
        finally:
            resume.set()
        assert complete.wait(4)
        if action == "repark":
            assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 7}}
            assert rx._get_req_chunk["i1"] == 1
            _register(rx)
            _assert_idle(rx)
        else:
            assert rx.recv_full_payload_inputs(None) is None
            assert not rx._get_req_chunk
            assert not rx.get_omni_connector_output().permanent_recv_failures
            if action == "replace":
                assert rx._full_payload_admissions["i1"].state == "waiting"
                assert rx._pending_load_reqs["i1"].external_req_id == "new"
            else:
                assert not rx._full_payload_admissions
                _assert_idle(rx)


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("cleanup", [False, True])
def test_reused_full_request_starts_at_zero(backend, atomic, cleanup):
    with _pair(atomic, streaming=False) as (tx, rx):
        _publish(tx)
        _register(rx)
        _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
        if cleanup:
            rx.cleanup_finished_request("i1")
        _register(rx, "e1" if cleanup else "new")
        assert rx._full_payload_admissions["i1"].state == "waiting"
        assert not rx._get_req_chunk
        assert not rx._local_stage_payload_cache
        assert "i1" in rx._pending_load_reqs
        assert rx.recv_full_payload_inputs(None) is None
        assert not rx.get_omni_connector_output().stage_recv_req_ids
        rx.abort_requests({"i1"})
        assert not rx._pending_load_reqs


@pytest.mark.parametrize("follower", [False, True])
def test_full_inline_replay_after_draining_readiness(backend, follower, monkeypatch):
    with _pair(True, streaming=False) as (_, rx):
        payload = {"value": 4}
        packets = iter([{"i1": _FullPayloadFrame("e1", payload)}, None])
        if follower:
            monkeypatch.setattr(rx, "is_data_transfer_rank", lambda: False)
            monkeypatch.setattr(rx, "_get_local_tp_group", lambda: SimpleNamespace(world_size=2))
            monkeypatch.setattr(rx, "_broadcast_tp_payload_packet", lambda _: next(packets))
        inline = OmniSerializer.serialize(payload)
        _register(rx, inline=inline)
        assert rx.recv_full_payload_inputs(None) == {"i1": payload}
        assert rx.get_omni_connector_output().stage_recv_req_ids == {"i1"}
        assert rx.pop_local_stage_payload("i1") == payload
        _register(rx, inline=inline)
        _register(rx)
        _assert_idle(rx)
        assert rx.recv_full_payload_inputs(None) is None
        assert rx.pop_local_stage_payload("i1") is None
        rx.abort_requests({"i1"})
        assert not rx._full_payload_admissions


@pytest.mark.parametrize("failure", ["decode", "snapshot"])
def test_unsuccessful_full_receive_has_no_receipt(backend, failure, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx):
        _publish(tx)

        def fail(_):
            raise ValueError("injected claim failure")

        if failure == "decode":
            monkeypatch.setattr(rx._omni_connector._serde, "deserialize", fail)
        else:
            monkeypatch.setattr(rx, "_snapshot_payload", fail)
        _register(rx)
        _until(lambda: "i1" in rx._permanent_recv_failure_map())
        assert rx._full_payload_admissions["i1"].state == "failed"
        assert not rx._get_req_chunk
        assert rx.recv_full_payload_inputs(None) is None
        _assert_idle(rx)


def test_registered_metadata_error_is_terminal(backend, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx):
        _publish(tx)
        _register(rx)
        _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)

        def fail(_):
            raise ValueError("invalid scheduling metadata")

        with monkeypatch.context() as patch:
            patch.setattr(rx, "_extract_scheduling_metadata_update", fail)
            assert rx.recv_full_payload_inputs(None) is None
        out = rx.get_omni_connector_output()
        assert not out.stage_recv_req_ids
        assert "invalid scheduling metadata" in out.permanent_recv_failures["i1"][1]
        _register(rx)
        _assert_idle(rx)
        assert rx.recv_full_payload_inputs(None) is None
        assert not rx.get_omni_connector_output().permanent_recv_failures
        assert rx.pop_local_stage_payload("i1") is None
        assert rx._get_req_chunk["i1"] == 1


@pytest.mark.parametrize("follower", [False, True])
@pytest.mark.parametrize("action", ["abort", "replace", "reuse"])
@pytest.mark.parametrize("invalid", [False, True])
def test_full_broadcast_commit_checks_live_admission(backend, follower, action, invalid, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx), ThreadPoolExecutor(1) as pool:
        stream = "e2" if action == "replace" else "e1"
        if follower:
            monkeypatch.setattr(rx, "is_data_transfer_rank", lambda: False)
            monkeypatch.setattr(rx, "_get_local_tp_group", lambda: SimpleNamespace(world_size=2))
            monkeypatch.setattr(
                rx, "_broadcast_tp_payload_packet", lambda _: {"i1": _FullPayloadFrame(stream, {"value": 8})}
            )
        else:
            _publish(tx)
        _register(rx)
        if not follower:
            _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
        entered, resume = Event(), Event()

        def metadata(payload):
            entered.set()
            assert resume.wait(4)
            if follower:
                error = (0, "old") if invalid else None
                return {"i1": _FullPayloadFrame("e1", {"value": 7}, failure=error)}
            if invalid:
                raise ValueError("old metadata error")

        with monkeypatch.context() as patch:
            method = "_broadcast_tp_payload_packet" if follower else "_extract_scheduling_metadata_update"
            patch.setattr(rx, method, metadata)
            posted = pool.submit(rx.recv_full_payload_inputs, None)
            try:
                assert entered.wait(4)
                if action != "replace":
                    rx.abort_requests({"i1"})
                if action != "abort":
                    _register(rx, stream, OmniSerializer.serialize({"value": 8}))
            finally:
                resume.set()
            assert posted.result(timeout=4) is None
        out = rx.get_omni_connector_output()
        assert not out.stage_recv_req_ids and not out.permanent_recv_failures
        if action == "abort":
            assert rx.pop_local_stage_payload("i1") is None
        else:
            assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 8}}
            assert rx.get_omni_connector_output().stage_recv_req_ids == {"i1"}
            assert rx.pop_local_stage_payload("i1") == {"value": 8}


@pytest.mark.parametrize("drain_failure", [False, True])
def test_claim_failure_is_terminal_for_its_stream_only(backend, drain_failure, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx):
        _publish(tx)

        def fail(_):
            raise ValueError("failed snapshot")

        with monkeypatch.context() as patch:
            patch.setattr(rx, "_snapshot_payload", fail)
            _register(rx)
            _until(lambda: "i1" in rx._permanent_recv_failure_map())
        if drain_failure:
            assert "i1" in rx.get_omni_connector_output().permanent_recv_failures
        _register(rx)
        _assert_idle(rx)
        _register(rx, "e2", OmniSerializer.serialize({"value": 8}))
        assert rx.recv_full_payload_inputs(None) == {"i1": {"value": 8}}
        out = rx.get_omni_connector_output()
        assert out.stage_recv_req_ids == {"i1"}
        assert not out.permanent_recv_failures


@pytest.mark.parametrize("reverse", [False, True])
def test_full_metadata_outcomes_are_per_admission(backend, reverse, monkeypatch):
    with _pair(True, streaming=False) as (_, rx):
        ids = ["good", "failed", "stale"]
        if reverse:
            ids.reverse()
        for name in ids:
            payload = OmniSerializer.serialize({"id": name})
            rx.register_receivers([OmniChunkRecvHandle(name, name, payload_sender_info=payload, client_index=5)])

        def metadata(payload):
            if payload["id"] == "failed":
                raise ValueError("bad input")
            if payload["id"] == "stale":
                rx.abort_requests({"stale"})
                replacement = OmniSerializer.serialize({"id": "new"})
                rx.register_receivers([OmniChunkRecvHandle("stale", "stale", payload_sender_info=replacement)])
                raise ValueError("obsolete input")

        with monkeypatch.context() as patch:
            patch.setattr(rx, "_extract_scheduling_metadata_update", metadata)
            assert rx.recv_full_payload_inputs(None) == {"good": {"id": "good"}}
        first = rx.get_omni_connector_output()
        assert first.stage_recv_req_ids == {"good"}
        assert first.permanent_recv_failures == {"failed": (5, "full input metadata: bad input")}
        assert rx.pop_local_stage_payload("failed") is None
        assert rx.recv_full_payload_inputs(None) == {"stale": {"id": "new"}}
        second = rx.get_omni_connector_output()
        assert second.stage_recv_req_ids == {"stale"} and not second.permanent_recv_failures
        _assert_idle(rx)


def test_terminal_then_cleanup_flushes_only_once(backend, monkeypatch):
    with _pair(True, streaming=False) as (tx, _):
        serde = tx._omni_connector._serde
        method = "serialize" if backend == "rust" else "serialize_into"
        serialize = getattr(serde, method)
        counts = []

        def observe(*args, **kwargs):
            counts.append(tx._put_req_chunk["e1"])
            return serialize(*args, **kwargs)

        monkeypatch.setattr(serde, method, observe)
        _publish(tx)
        tx._cleanup_finished_entries(["i1"])
        assert counts == [1]
        assert not tx._pending_full_payload_send and not tx._pending_save_counts


def _gloo_full_payload(rank, rendezvous):
    import os
    from datetime import timedelta

    import torch.distributed as dist

    os.environ[_ENV] = "python"
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=35))

    class Group:
        world_size = 2
        rank_in_group = rank
        replace = False

        def broadcast_object(self, packet, src):
            if packet and "sibling" in packet:
                # A valid first frame must remain uncommitted if a later
                # tag cannot be matched by the follower.
                packet = {"sibling": packet["sibling"], **packet}
            received = [packet]
            dist.broadcast_object_list(received, src=src)
            if self.replace:
                self.replace = False
                rx.abort_requests({"i1"})
                _register(rx, inline=OmniSerializer.serialize({"value": 8}))
            return received[0]

    group = Group()
    try:
        for mode in ("normal", "replace", "invalid", "mismatch", "missing", "direct"):
            with _pair(True, streaming=False) as (tx, rx), pytest.MonkeyPatch.context() as patch:
                patch.setattr(rx, "_get_local_tp_group", lambda: group)
                if rank == 0 and mode == "direct":
                    with rx._lock:
                        rx._stage_full_payload_locked("i1", {"value": 7})
                elif rank == 0:
                    _publish(tx)
                if mode != "direct" and not (rank and mode == "missing"):
                    _register(rx, "other" if rank and mode == "mismatch" else "e1")
                if mode in ("mismatch", "missing"):
                    data = OmniSerializer.serialize({"value": 9})
                    rx.register_receivers([OmniChunkRecvHandle("sibling", "s2", payload_sender_info=data)])
                if rank == 0:
                    _until(lambda: "i1" in rx._full_payload_pending_broadcast_req_ids)
                if mode == "invalid":

                    def invalid(_):
                        raise ValueError("invalid on leader")

                    if rank == 0:
                        patch.setattr(rx, "_extract_scheduling_metadata_update", invalid)
                    assert rx.recv_full_payload_inputs(None) is None
                    assert "i1" in rx.get_omni_connector_output().permanent_recv_failures
                    _register(rx)
                    assert rx._full_payload_admissions["i1"].state == "failed"
                elif rank and mode in ("mismatch", "missing"):
                    with pytest.raises(RuntimeError, match="stream differs|no captured admission"):
                        rx.recv_full_payload_inputs(None)
                    assert rx.pop_local_stage_payload("i1") is None
                    assert rx.pop_local_stage_payload("sibling") is None
                    assert not rx.get_omni_connector_output().stage_recv_req_ids
                    assert rx._full_payload_admissions["sibling"].state == "waiting"
                else:
                    if mode == "replace":
                        group.replace = True
                        assert rx.recv_full_payload_inputs(None) is None
                        assert not rx.get_omni_connector_output().stage_recv_req_ids
                    expected = {"value": 8 if mode == "replace" else 7}
                    packet = {"i1": expected}
                    if mode in ("mismatch", "missing"):
                        packet["sibling"] = {"value": 9}
                    assert rx.recv_full_payload_inputs(None) == packet
                    assert rx.get_omni_connector_output().stage_recv_req_ids == set(packet)
                    assert rx.pop_local_stage_payload("i1") == expected
                    if mode != "direct":
                        _register(rx)
                        assert rx._full_payload_admissions["i1"].state == "received"
                _assert_idle(rx)
                rx.abort_requests({"i1", "sibling"})
                assert not rx._full_payload_admissions
                dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_ranks_share_full_outcomes_and_reject_a_wrong_stream(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires CPU Gloo")
    mp.spawn(_gloo_full_payload, args=((tmp_path / "full").as_uri(),), nprocs=2)


def test_broken_inline_admission_cannot_claim_or_emit_twice(backend):
    with _pair(True, streaming=False) as (_, rx):
        _register(rx, inline=b"\xc1")
        _register(rx)
        assert rx.recv_full_payload_inputs(None) is None
        assert "i1" in rx.get_omni_connector_output().permanent_recv_failures
        _register(rx)
        assert not rx.get_omni_connector_output().permanent_recv_failures
        _assert_idle(rx)


def test_pending_decode_cannot_publish_to_the_same_reused_handle(backend, monkeypatch):
    with _pair(True, streaming=False) as (tx, rx):
        _publish(tx)
        claimed, resume, complete = Event(), Event(), Event()
        serde = rx._omni_connector._serde
        decode = serde.deserialize
        owner, name = (rx._rust_connector, "_receive") if backend == "rust" else (rx, "_poll_pending_requests_once")
        poll = getattr(owner, name)

        def pause(raw):
            claimed.set()
            assert resume.wait(4)
            return decode(raw)

        def observed(*args, **kwargs):
            try:
                return poll(*args, **kwargs)
            finally:
                if claimed.is_set():
                    complete.set()

        monkeypatch.setattr(serde, "deserialize", pause)
        monkeypatch.setattr(owner, name, observed)
        handle = OmniChunkRecvHandle("i1", "e1")
        rx.register_receivers([handle])
        try:
            assert claimed.wait(4)
            rx.abort_requests({"i1"})
            rx.register_receivers([handle])
        finally:
            resume.set()
        assert complete.wait(4)
        assert rx._full_payload_admissions["i1"].state == "waiting"
        assert rx._pending_load_reqs["i1"] is handle
        assert not rx._get_req_chunk
        assert rx.recv_full_payload_inputs(None) is None
        assert rx.get_local_stage_payload("i1") is None
        rx.abort_requests({"i1"})


def test_bare_full_follower_accepts_a_direct_payload(monkeypatch):
    monkeypatch.setenv(_ENV, "python")
    with _pair(True, streaming=False) as (_, rx):
        monkeypatch.setattr(rx, "is_data_transfer_rank", lambda: False)
        monkeypatch.setattr(rx, "_get_local_tp_group", lambda: SimpleNamespace(world_size=2))
        packet = {"i1": {"value": 7}}
        monkeypatch.setattr(rx, "_broadcast_tp_payload_packet", lambda _: packet)
        assert rx.recv_full_payload_inputs(None) == packet
        assert rx.get_omni_connector_output().stage_recv_req_ids == {"i1"}
        assert rx.pop_local_stage_payload("i1") == packet["i1"]


@pytest.mark.parametrize("cause", ["authorize", "quarantine"])
def test_native_failure_survives_signal_drain_and_reaches_followers(cause, monkeypatch):
    pytest.importorskip("_omni_shm")
    monkeypatch.setenv(_ENV, "rust")
    with _pair(True, streaming=False) as (_, rx):
        native = rx._rust_connector
        errors: list[BaseException] = []
        monkeypatch.setattr(rx, "_record_output_error", errors.append)
        if cause == "authorize":
            native.cancel("e1")
        _register(rx)
        if cause == "quarantine":
            assert native.quarantine(rx, RuntimeError("injected quarantine"))
            assert len(errors) == 1
        assert rx._full_payload_admissions["i1"].state == "failed"
        failure = rx.get_omni_connector_output().permanent_recv_failures["i1"]
        _register(rx)
        assert not rx._pending_load_reqs and not native._credits
        sent: list[dict[str, _FullPayloadFrame]] = []

        def broadcast(packet):
            sent.append(packet)
            return packet

        monkeypatch.setattr(rx, "_broadcast_tp_payload_packet", broadcast)
        assert rx.recv_full_payload_inputs(None) is None
        assert sent[0]["i1"].failure == failure
        assert not rx.get_omni_connector_output().permanent_recv_failures
        monkeypatch.setenv(_ENV, "python")
        with _pair(True, streaming=False) as (_, follower):
            monkeypatch.setattr(follower, "is_data_transfer_rank", lambda: False)
            monkeypatch.setattr(follower, "_get_local_tp_group", lambda: SimpleNamespace(world_size=2))
            monkeypatch.setattr(follower, "_broadcast_tp_payload_packet", lambda _: sent[0])
            _register(follower)
            assert follower.recv_full_payload_inputs(None) is None
            assert follower.get_omni_connector_output().permanent_recv_failures["i1"] == failure
            _register(follower)
            assert follower._full_payload_admissions["i1"].state == "failed"
            _assert_idle(follower)
