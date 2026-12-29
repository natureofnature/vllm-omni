# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker adapter for the optional, single-owner native SHM runtime."""

from __future__ import annotations

import hashlib
import importlib
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.worker.delivery import DeliverySkippedError

logger = init_logger(__name__)
Op = tuple[int, int]


def _generation(stream: str) -> int:
    # The engine issues a fresh wire ID per admission. Reconstruct its tag
    # after producer completion without retaining a second table of retired IDs.
    # Rust compares the entire stream string as well as the numeric tag.
    return int.from_bytes(hashlib.blake2b(stream.encode(), digest_size=8).digest(), "little")


@dataclass
class NativeDelivery:
    """The output worker drains native decisions before returning a cohort."""

    request_id: str
    put_key: str
    deadline: float
    request_failure: bool = False
    error: Exception | None = None
    delivered: bool = False

    def fail_request(self, error: Exception) -> None:
        self.request_failure = True
        self.error = error

    def wait(self) -> None:
        if self.error is not None:
            raise self.error
        if not self.delivered:
            raise RuntimeError("Unsettled Rust delivery")


class RustConnector:
    name = "rust"
    python_receive = False
    python_deadlines = False

    def __init__(self, config: dict, max_active: int):
        self.config = config
        self._max_active = max_active
        self._admission = threading.Lock()
        self._sequence = 0
        self._serde = OmniSerde()
        self._credits: dict[str, Op] = {}
        self._waiting: set[str] = set()
        self._receives: dict[Op, tuple[str, tuple[Any, str], str]] = {}
        self._cancelled: set[str] = set()
        self._closed = False
        self._fault: BaseException | None = None
        self._bridge: threading.Thread | None = None
        self._runtime: Any = None
        self.sent = self.received = self.stalls = 0
        self.stall_seconds = 0.0

    def create_connector(self, model_config: Any, factory: Callable) -> RustConnector:
        # Preserve the factory's flat extra schema. Start only once the runner
        # has validated its timeouts, callbacks and scheduling metadata.
        self.stage_id = int(model_config.stage_id)
        return self

    def start(self, plane: Any) -> None:
        try:
            runtime = importlib.import_module("_omni_shm").Runtime
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("rust requires the _omni_shm runtime extension") from exc
        scope = str(self.config["wakeup_scope"])
        atomic = bool(self.config.get("atomic_chunk_shm"))
        slots = int(self.config.get("rust_send_slots", self._max_active))
        # Scheduler input registrations may precede assignment to a model
        # slot. Reserve additional credits for parked or retiring streams.
        credits = int(self.config.get("rust_recv_slots", max(1024, 2 * self._max_active)))
        if credits < self._max_active:
            raise ValueError("Rust receive slots must cover at least max_num_seqs")
        self._runtime = runtime(scope, self.stage_id, atomic, slots, credits)
        self._bridge = threading.Thread(
            target=self._events, args=(plane,), name=f"omni-rust-events-{self.stage_id}", daemon=True
        )
        self._bridge.start()
        logger.info("MRv2 SHM stage=%s backend=rust atomic=%s scope=%s", self.stage_id, atomic, scope)

    def report(self) -> tuple[int, str, str, bool]:
        native = self._runtime
        return native.stage, native.backend, native.scope, native.atomic

    def _submit(self, method: Callable, stream: str, *args: Any) -> tuple[str, Op]:
        # One contiguous operation sequence across directions. No capacity or
        # I/O waits under this lock. Receive callers also hold the runner lock,
        # so an immediate event cannot overtake recording its registration.
        with self._admission:
            if self._closed:
                raise RuntimeError("Rust SHM endpoint is closed")
            if self._fault is not None:
                raise RuntimeError("Rust SHM endpoint quarantined") from self._fault
            op = (_generation(stream), self._sequence + 1)
            if stream in self._cancelled:
                return "fenced", op
            try:
                status = method(op, stream, *args)
            except BaseException as admission_error:
                try:
                    status = self._runtime.lookup(op)
                except BaseException as lookup_error:
                    self._fault = lookup_error
                    raise
                if status != "active":
                    self._fault = admission_error
                    raise
                status = "accepted"
            if status == "accepted":
                self._sequence += 1
            elif status == "closed":
                self._fault = RuntimeError("Rust SHM admission stopped")
                raise self._fault
            return status, op

    def _settle(self, op: Op, ticket: NativeDelivery) -> None:
        status, withdrawn, detail = self._runtime.wait_send(op)
        # Rust fenced failed generations before publishing the terminal
        # result. Acknowledgement releases the slot, never that stream fence.
        if not self._runtime.ack(op):
            raise RuntimeError("Lost Rust delivery completion")
        if status == "quarantined":
            raise RuntimeError(f"Rust SHM quarantined: {detail}")
        if status == "cancelled" or withdrawn:
            ticket.error = DeliverySkippedError(ticket.put_key)
        elif status == "published":
            ticket.delivered = True
            self.sent += 1
            if self.sent == 1:
                logger.info("Rust SHM stage=%s published first key=%s", self.stage_id, ticket.put_key)
        else:
            ticket.fail_request(RuntimeError(f"Rust SHM {ticket.put_key}: {status} {detail or ''}"))

    def deliver(self, tasks: list[dict], max_retries: int) -> None:
        pending: deque[tuple[Op, NativeDelivery]] = deque()
        try:
            for task in tasks:
                ticket: NativeDelivery = task["completion"]
                stream = task["request_id"]
                try:
                    data = self._serde.serialize(task["data"])
                except Exception as exc:
                    self.cancel(stream)
                    ticket.fail_request(exc)
                    continue
                while True:
                    status, op = self._submit(
                        self._runtime.try_send,
                        stream,
                        int(task["next_stage_id"]),
                        ticket.put_key,
                        data,
                        ticket.deadline,
                        max_retries + 1,
                    )
                    if status == "accepted":
                        pending.append((op, ticket))
                        break
                    if status == "fenced":
                        ticket.error = DeliverySkippedError(ticket.put_key)
                        break
                    if status not in ("full", "busy"):
                        raise RuntimeError(f"Invalid Rust admission result: {status}")
                    self.stalls += 1
                    start = time.monotonic()
                    if pending:
                        self._settle(*pending.popleft())
                    elif not self._runtime.wait_send_space(ticket.deadline, stream, op[0], ticket.put_key):
                        if time.monotonic() >= ticket.deadline:
                            self.cancel(stream)
                            ticket.fail_request(TimeoutError(f"Rust admission expired for {ticket.put_key}"))
                        else:
                            ticket.error = DeliverySkippedError(ticket.put_key)
                    self.stall_seconds += time.monotonic() - start
                    if ticket.error is not None:
                        break
        finally:
            error = None
            while pending:
                try:
                    self._settle(*pending.popleft())
                except BaseException as exc:
                    error = error or exc
            if error is not None:
                raise error

    def quarantine(self, plane: Any, error: BaseException) -> bool:
        """Fence admissions and fail every live receive, even on an idle stage."""
        with self._admission:
            self._fault = error
        plane._record_output_error(error)
        failed = False
        with plane._lock:
            for req_id in tuple(plane._pending_load_reqs):
                self.withdraw_receive(req_id)
                failed |= plane._record_permanent_recv_failure(req_id, str(error), plane._recv_registration(req_id))
        return failed

    def authorize(self, plane: Any, req_id: str) -> bool:
        """With the runner lock held, return whether a failure needs a wakeup."""
        if req_id in self._credits or req_id not in plane._pending_load_reqs or self._closed:
            return False
        registration = plane._recv_registration(req_id)
        if self._fault is not None:
            return plane._record_permanent_recv_failure(req_id, str(self._fault), registration)
        if not plane._chunk_recv_eligible(req_id):
            return False
        request, stream = registration
        _, _, key, _ = plane._stage_payload_recv_spec(
            stream,
            str(self.stage_id - 1),
            str(self.stage_id),
            plane._get_req_chunk.get(req_id, 0),
            getattr(request, "payload_sender_info", None),
        )
        deadline = None if plane._async_chunk else plane._full_payload_recv_deadline(req_id)
        try:
            status, op = self._submit(self._runtime.authorize_recv, stream, key, None, deadline)
        except BaseException as error:
            return self.quarantine(plane, error)
        if status == "busy":
            # An acknowledgement for the previous credit wakes this exact key.
            self._waiting.add(req_id)
            return False
        self._waiting.discard(req_id)
        if status == "accepted":
            self._credits[req_id] = op
            self._receives[op] = (req_id, registration, key)
            return False
        if status == "full":
            raise RuntimeError("Rust receive credits exhausted; raise rust_recv_slots for all pending streams")
        return plane._record_permanent_recv_failure(req_id, f"Rust receive rejected: {status}", registration)

    def _receive(
        self, plane: Any, op: Op, stream: str, key: str, status: str, data: bytes | None, detail: str | None
    ) -> None:
        with plane._lock:
            req_id, registration, expected_key = self._receives.pop(op)
            if self._credits.get(req_id) != op:
                return
            if (stream, key) != (registration[1], expected_key):
                raise RuntimeError("Rust receive event does not match its authorized stream and key")
            if not plane._recv_current_locked(req_id, registration):
                return
        error = detail or status
        payload = None
        if status == "claimed" and data is not None:
            try:
                payload = self._serde.deserialize(data)
            except Exception as exc:
                error = f"decode after claim: {exc}"
        failed = False
        with plane._lock:
            # Both outcomes are generation checked again after unlocked decode.
            if self._credits.get(req_id) != op:
                return
            self._credits.pop(req_id)
            if self._closed or not plane._recv_current_locked(req_id, registration):
                return
            if self._fault is not None:
                failed = plane._record_permanent_recv_failure(req_id, str(self._fault), registration)
            elif status != "claimed" or payload is None:
                failed = plane._record_permanent_recv_failure(req_id, error, registration)
            else:
                try:
                    plane._consume_stage_payload(req_id, registration, key, payload, publish_ready=False)
                except Exception as exc:
                    failed = plane._record_permanent_recv_failure(req_id, f"apply after claim: {exc}", registration)
                else:
                    self.received += 1
                    if self.received == 1:
                        logger.info("Rust SHM stage=%s claimed first key=%s", self.stage_id, key)
        if plane._async_chunk or failed:
            plane.publish_omni_connector_output_to_sink()
        with plane._lock:
            failed = self.authorize(plane, req_id)
        if failed:
            plane.publish_omni_connector_output_to_sink()

    def _events(self, plane: Any) -> None:
        try:
            while events := self._runtime.wait_events():
                for op, stream, key, kind, status, data, detail in events:
                    if kind == "recv":
                        try:
                            self._receive(plane, op, stream, key, status, data, detail)
                        finally:
                            if not self._runtime.ack(op):
                                raise RuntimeError("Lost Rust receive completion")
                    elif status == "quarantined":
                        raise RuntimeError("Rust SHM runtime quarantined")
                    failed = False
                    with plane._lock:
                        for req_id in tuple(self._waiting):
                            failed |= self.authorize(plane, req_id)
                    if failed:
                        plane.publish_omni_connector_output_to_sink()
        except BaseException as exc:
            if self.quarantine(plane, exc):
                plane.publish_omni_connector_output_to_sink()
            logger.exception("Rust SHM event bridge failed")

    def cancel(self, stream: str) -> None:
        with self._admission:
            self._cancelled.add(stream)
            self._runtime.cancel(stream, _generation(stream))

    def withdraw_receive(self, req_id: str) -> None:
        """Under the runner lock, revoke eligibility but retain events for ack."""
        self._waiting.discard(req_id)
        self._credits.pop(req_id, None)

    def retire(self, req_id: str, stream: str) -> None:
        self.withdraw_receive(req_id)
        generation = _generation(stream)
        with self._admission:
            self._runtime.cancel(stream, generation)
            self._runtime.retire(stream, generation)
            self._cancelled.discard(stream)

    def release(self, stream: str) -> int:
        return self._runtime.cleanup(stream, _generation(stream))

    def close(self) -> None:
        if self._runtime is None:
            return
        self._closed = True
        deadline = time.monotonic() + 4.9
        status = self._runtime.close(4.9)
        if self._bridge and self._bridge.ident is not None:
            self._bridge.join(timeout=max(0, deadline - time.monotonic()))
        logger.info(
            "Rust SHM stage=%d sent=%d received=%d discarded=%d stalls=%d stall_s=%.6f shutdown=%s",
            self.stage_id,
            self.sent,
            self.received,
            self._runtime.discarded_claims,
            self.stalls,
            self.stall_seconds,
            status,
        )
        if status != "clean" or (self._bridge and self._bridge.is_alive()):
            raise RuntimeError("Rust SHM shutdown quarantined")


async def verify_rust_stages(pools: list[Any]) -> None:
    """Fail startup before the engine publishes its admission future."""
    if len(pools) < 2:
        raise ValueError("rust requires a multi-stage SHM pipeline")
    expected = None
    for stage_id, pool in enumerate(pools):
        replicas = list(pool.live_replica_ids())
        if len(replicas) != 1 or pool.stage_type == "diffusion":
            raise ValueError("rust requires one dedicated AR or generation worker per stage")
        reports = await pool.collective_rpc(replica_id=replicas[0], method="get_omni_connector_runtime", timeout=30.0)
        if not isinstance(reports, list) or len(reports) != 1 or not reports[0]:
            raise RuntimeError(f"Missing Rust SHM worker for stage {stage_id}")
        stage, backend, scope, atomic = reports[0]
        if stage_id != stage or backend != "rust" or not scope or not isinstance(atomic, bool):
            raise RuntimeError(f"Invalid SHM runtime report for stage {stage_id}: {reports}")
        if expected is None:
            expected = (scope, atomic)
        config = pool.stage_vllm_config.model_config.stage_connector_config
        extra = config["extra"] if isinstance(config, dict) else config.extra
        if (scope, atomic) != expected or expected != (str(extra["wakeup_scope"]), bool(extra.get("atomic_chunk_shm"))):
            raise RuntimeError(f"Rust SHM scope/mode mismatch on stage {stage_id}")
    logger.info("Confirmed %d Rust SHM stages (scope, atomic)=%s", len(pools), expected)
