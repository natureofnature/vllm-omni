# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Receive-loop drain: do not rescan requests whose next chunk is absent."""

from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.engine.stage_engine_core_proc import _bind_native_data_plane_ready_sink
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_N_REQS = 32
_QUEUED = 8
_DEPTH = 4


class _Host(OmniConnectorModelRunnerMixin):
    pass


class _Connector:
    def __init__(self) -> None:
        self.gets = 0
        self._store: dict[str, Any] = {}
        self._generation = 0
        self._signaled = False
        self._wake = threading.Condition()
        self._store_lock = threading.Lock()

    def put(self, from_stage, to_stage, put_key, data):
        with self._store_lock:
            self._store[f"{from_stage}_{to_stage}_{put_key}"] = data
        with self._wake:
            self._signaled = True
            self._wake.notify_all()
        return True, 1, None

    def get(self, from_stage, to_stage, get_key, metadata=None):
        self.gets += 1
        # Stand in for the shared-memory open and msgpack walk on every poll.
        total = 0
        for i in range(800):
            total += i
        with self._store_lock:
            data = self._store.pop(f"{from_stage}_{to_stage}_{get_key}", None)
        del total
        if data is None:
            return None
        return data, 1

    def close(self) -> None:
        return None

    def get_wakeup_generation(self) -> int:
        return self._generation

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        with self._wake:
            if self._generation != generation:
                return True
            if not self._signaled:
                self._wake.wait(timeout=timeout)
            if self._generation != generation:
                return True
            if not self._signaled:
                return False
            self._signaled = False
            self._generation += 1
            return True


def _host(connector: _Connector, *, async_chunk: bool = True) -> _Host:
    host = _Host()
    host.init_omni_connectors(
        SimpleNamespace(
            stage_connector_config=None,
            async_chunk=async_chunk,
            worker_type="ar",
            custom_process_next_stage_input_func=None,
            scheduling_metadata_adapter=None,
            stage_id=1,
        )
    )
    host._omni_connector = connector
    for i in range(_N_REQS):
        request = SimpleNamespace(
            request_id=f"r{i}",
            external_req_id=f"r{i}",
            additional_information=None,
            prompt_token_ids=[],
            num_computed_tokens=0,
            payload_sender_info=None,
        )
        host.register_chunk_recv(request)
    return host


def _queue(connector: _Connector, req_idx: int, depth: int) -> None:
    for chunk_id in range(depth):
        connector.put("0", "1", f"r{req_idx}_0_{chunk_id}", {"embed": {"decode": [chunk_id]}})


def _rows(host: _Host) -> int:
    with host._lock:
        return sum(
            len(payload.get("embed", {}).get("decode", ())) for payload in host._local_stage_payload_cache.values()
        )


def _legacy_until_idle(host: _Host) -> None:
    pending = [f"r{i}" for i in range(_N_REQS)]
    while host._poll_pending_requests_once(pending):
        pass


def _drain_until_idle(host: _Host) -> None:
    active = [f"r{i}" for i in range(_N_REQS)]
    while active:
        active = host._poll_pending_requests_once(active)


def test_queued_chunks_are_drained_without_rescanning_misses():
    """Eight requests already hold four chunks each. The other 24 have none.

    The old loop scans all 32 requests once per queued chunk, then once more
    to discover that nothing is left. The drain rescans only the requests
    that just returned a chunk.
    """
    legacy_connector = _Connector()
    legacy = _host(legacy_connector)
    drain_connector = _Connector()
    drain = _host(drain_connector)
    for req_idx in range(_QUEUED):
        _queue(legacy_connector, req_idx, _DEPTH)
        _queue(drain_connector, req_idx, _DEPTH)

    _legacy_until_idle(legacy)
    _drain_until_idle(drain)

    expected = _QUEUED * _DEPTH
    assert _rows(legacy) == expected
    assert _rows(drain) == expected
    print(
        f"queued drain: gets {legacy_connector.gets} -> {drain_connector.gets} "
        f"({legacy_connector.gets / drain_connector.gets:.2f}x fewer)"
    )
    assert drain_connector.gets * 2 <= legacy_connector.gets


class _FailingConnector(_Connector):
    def get(self, from_stage, to_stage, get_key, metadata=None):
        if get_key == "r0_0_0":
            raise PermanentTransferError("bad payload")
        return super().get(from_stage, to_stage, get_key, metadata)


@pytest.mark.parametrize("failure", ["permanent", "timeout"])
@pytest.mark.parametrize("with_ready", [False, True])
def test_async_recv_failure_wakes_idle_scheduler_once(mocker, request, failure, with_ready):
    connector = _FailingConnector()
    host = _host(connector)
    request.addfinalizer(host.shutdown_omni_connectors)
    scheduler = OmniSchedulerMixin()
    scheduler._outputs_awaiting_stage_payload = {}
    scheduler._init_omni_connector_output_inbox()
    input_queue: queue.SimpleQueue[tuple[EngineCoreRequestType, None]] = queue.SimpleQueue()
    executor = mocker.Mock(spec=UniProcExecutor)
    parallel = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    executor.vllm_config = SimpleNamespace(parallel_config=parallel)
    executor.driver_worker = mocker.Mock()
    executor.driver_worker.worker.model_runner._omni_data_plane = host
    assert _bind_native_data_plane_ready_sink(executor, scheduler, input_queue)
    assert not scheduler.has_requests()

    host._pending_load_reqs["r0"].client_index = 7
    if failure == "timeout":
        # Async streams normally track their wait in the coordinator. Inject
        # an expired receive here to exercise the poller's failure handoff.
        mocker.patch.object(host, "_input_wait_timeout_s", return_value=1.0)
        host._recv_wait_since()["r0"] = time.monotonic() - 10
        reason = "timed out waiting for connector input"
    else:
        reason = "bad payload"

    if with_ready:
        _queue(connector, 1, 1)
    publish = mocker.spy(host, "publish_omni_connector_output_to_sink")
    active = host._poll_pending_requests_once(["r0", "r1"] if with_ready else ["r0"])
    assert active == (["r1"] if with_ready else [])
    assert "r0" not in host._pending_load_reqs
    assert scheduler.has_requests()
    publish.assert_called_once_with()
    assert input_queue.get_nowait() == (EngineCoreRequestType.WAKEUP, None)
    assert input_queue.empty()
    (output,) = scheduler._drain_omni_connector_outputs()
    assert output.chunk_ready_req_ids == ({"r1"} if with_ready else set())
    assert set(output.permanent_recv_failures) == {"r0"}
    client, message = output.permanent_recv_failures["r0"]
    assert client == 7 and reason in message
    assert not scheduler.has_requests()
    assert not host.get_omni_connector_output().permanent_recv_failures


def test_empty_and_missed_recv_do_not_publish(mocker, request):
    host = _host(_Connector())
    request.addfinalizer(host.shutdown_omni_connectors)
    publish = mocker.spy(host, "publish_omni_connector_output_to_sink")
    assert host._poll_pending_requests_once([]) == []
    assert host._poll_pending_requests_once(["r0"]) == []
    publish.assert_not_called()


def test_full_payload_recv_failure_stays_on_runner_path(mocker, request):
    host = _host(_FailingConnector(), async_chunk=False)
    request.addfinalizer(host.shutdown_omni_connectors)
    sink = mocker.Mock()
    host.set_omni_connector_output_sink(sink)
    assert host._poll_pending_requests_once(["r0"]) == []
    sink.assert_not_called()
    assert set(host.get_omni_connector_output().permanent_recv_failures) == {"r0"}


def _legacy_loop(host: _Host) -> None:
    while not host._stop_event.is_set():
        snapshot = getattr(host._omni_connector, "get_wakeup_generation", None)
        generation = snapshot() if callable(snapshot) else None
        with host._lock:
            pending_ids = list(host._pending_load_reqs.keys())
        if not pending_ids:
            host._work_available.wait(timeout=0.01)
            host._work_available.clear()
            continue
        if not host._poll_pending_requests_once(pending_ids) and not host._stop_event.is_set():
            host._wait_for_next_payload(generation)


_BURST_ROUNDS = 12
_BURST_TIMEOUT_S = 60.0


class _BurstConnector(_Connector):
    """Each round lands in one wakeup while the receive loop is parked.

    Poll counts then follow from the loop alone: how much a wakeup has
    queued, and how often the short poll timeout fires, would otherwise
    depend on thread timing and machine load.
    """

    def __init__(self, stop: threading.Event) -> None:
        super().__init__()
        self._stop = stop
        self.parked = False

    def put_round(self, items: dict[str, Any]) -> None:
        with self._store_lock:
            self._store.update(items)
        with self._wake:
            self.parked = False
            self._signaled = True
            self._wake.notify_all()

    def wait_until_parked(self, deadline: float) -> None:
        with self._wake:
            while not self.parked:
                assert time.perf_counter() < deadline, "receive loop never parked"
                self._wake.wait(timeout=0.01)

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        with self._wake:
            while self._generation == generation and not self._signaled and not self._stop.is_set():
                self.parked = True
                self._wake.notify_all()
                self._wake.wait(timeout=0.01)
            self.parked = False
            if self._generation != generation:
                return True
            if not self._signaled:
                return False
            self._signaled = False
            self._generation += 1
            return True


def _burst(loop) -> tuple[int, float, int]:
    """Deliver ``_BURST_ROUNDS`` rounds of one chunk per queued request."""
    stop = threading.Event()
    connector = _BurstConnector(stop)
    host = _host(connector)

    def produce() -> None:
        for round_idx in range(_BURST_ROUNDS):
            connector.wait_until_parked(deadline)
            if stop.is_set():
                return
            connector.put_round(
                {f"0_1_r{req_idx}_0_{round_idx}": {"embed": {"decode": [round_idx]}} for req_idx in range(_QUEUED)}
            )

    host._recv_thread = threading.Thread(target=loop, args=(host,), daemon=True)
    iters = 0
    start = time.perf_counter()
    deadline = start + _BURST_TIMEOUT_S
    producer = threading.Thread(target=produce, daemon=True)
    host._recv_thread.start()
    producer.start()
    expected = _BURST_ROUNDS * _QUEUED
    try:
        rows = 0
        while rows < expected:
            assert time.perf_counter() < deadline, f"only {rows}/{expected} chunks in {_BURST_TIMEOUT_S}s"
            for _ in range(1000):
                iters += 1
            rows = _rows(host)
        connector.wait_until_parked(deadline)
        gets = connector.gets
        return gets, iters / (time.perf_counter() - start), rows
    finally:
        stop.set()
        producer.join(timeout=1)
        host.shutdown_omni_connectors()


class _StreamingConnector(_Connector):
    """r0 always has its next chunk queued; ``late`` registers mid-stream."""

    def __init__(self, stream_len: int) -> None:
        super().__init__()
        self.host: _Host | None = None
        self.stream_len = stream_len
        self.r0_chunks = 0
        self.late_at: int | None = None
        self.done = threading.Event()

    def get(self, from_stage, to_stage, get_key, metadata=None):
        result = super().get(from_stage, to_stage, get_key, metadata)
        if result is None:
            return None
        if get_key.startswith("r0_0_"):
            self.r0_chunks += 1
            if self.r0_chunks == 2:
                assert self.host is not None
                self.host.register_chunk_recv(
                    SimpleNamespace(
                        request_id="late",
                        external_req_id="late",
                        additional_information=None,
                        prompt_token_ids=[],
                        num_computed_tokens=0,
                        payload_sender_info=None,
                    )
                )
                self.put("0", "1", "late_0_0", {"embed": {"decode": [0]}})
            if self.r0_chunks < self.stream_len:
                self.put("0", "1", f"r0_0_{self.r0_chunks}", {"embed": {"decode": [self.r0_chunks]}})
            else:
                self.done.set()
        elif get_key.startswith("late_0_"):
            self.late_at = self.r0_chunks
            self.done.set()
        return result


def test_request_registered_during_a_burst_is_polled_before_it_ends():
    stream_len = 200
    connector = _StreamingConnector(stream_len)
    host = _host(connector)
    connector.host = host
    connector.put("0", "1", "r0_0_0", {"embed": {"decode": [0]}})
    host._recv_thread = threading.Thread(target=_Host._recv_loop, args=(host,), daemon=True)
    host._recv_thread.start()
    try:
        assert connector.done.wait(timeout=10)
    finally:
        host.shutdown_omni_connectors()
    assert connector.late_at is not None
    assert connector.late_at < stream_len // 2


class _MissThenReadyConnector(_Connector):
    """r0 always has its next chunk queued; r1 misses once, then becomes ready."""

    def __init__(self, stream_len: int) -> None:
        super().__init__()
        self.stream_len = stream_len
        self.r0_chunks = 0
        self.r1_queued = False
        self.r1_at: int | None = None
        self.done = threading.Event()

    def get(self, from_stage, to_stage, get_key, metadata=None):
        result = super().get(from_stage, to_stage, get_key, metadata)
        if get_key.startswith("r1_0_"):
            if result is None and not self.r1_queued:
                self.r1_queued = True
                self.put("0", "1", "r1_0_0", {"embed": {"decode": [0]}})
            elif result is not None:
                self.r1_at = self.r0_chunks
                self.done.set()
        elif result is not None and get_key.startswith("r0_0_"):
            self.r0_chunks += 1
            if self.r0_chunks < self.stream_len:
                self.put("0", "1", f"r0_0_{self.r0_chunks}", {"embed": {"decode": [self.r0_chunks]}})
            else:
                self.done.set()
        return result


def test_registered_request_that_missed_is_polled_again_during_a_burst():
    stream_len = 200
    connector = _MissThenReadyConnector(stream_len)
    host = _host(connector)
    connector.put("0", "1", "r0_0_0", {"embed": {"decode": [0]}})
    host._recv_thread = threading.Thread(target=_Host._recv_loop, args=(host,), daemon=True)
    host._recv_thread.start()
    try:
        assert connector.done.wait(timeout=10)
    finally:
        host.shutdown_omni_connectors()
    assert connector.r1_queued
    assert connector.r1_at is not None
    assert connector.r1_at < stream_len // 2


def test_burst_receive_yields_the_model_thread():
    legacy_gets, legacy_rate, legacy_rows = _burst(_legacy_loop)
    drain_gets, drain_rate, drain_rows = _burst(_Host._recv_loop)
    print(
        f"burst: gets {legacy_gets} -> {drain_gets}, "
        f"model-thread iters/s {legacy_rate:.0f} -> {drain_rate:.0f}, "
        f"chunks {legacy_rows} -> {drain_rows}"
    )
    assert legacy_rows == drain_rows == _BURST_ROUNDS * _QUEUED
    # Each round: the legacy loop rescans all 32 requests to find nothing left
    # (32 + 32 gets); the drain rescans only the 8 that returned a chunk.
    # The iteration rate shows the model thread got more of the GIL, but it
    # moves with machine load.
    assert drain_gets < legacy_gets * 0.85
