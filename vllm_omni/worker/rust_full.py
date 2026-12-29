# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 boundary for the native Qwen3-Omni SHM data plane."""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from copy import copy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_mrv2_data_plane, uses_native_resumable_speech
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm_omni.worker.native_output_worker import NativeAsyncOutput, NativeOutputWorker

logger = init_logger(__name__)
_BACKEND = "rust_full"
_QWEN = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."
TOKEN_ONLY = _QWEN + "thinker2talker_token_only"
_STAGE_ROLES = (("thinker", "ar"), ("talker", "ar"), ("code2wav", "generation"))
_STARTUP_S = 5.0
_SHUTDOWN_S = 5.0


def enabled() -> bool:
    return os.environ.get("VLLM_OMNI_CONNECTOR_BACKEND") == _BACKEND


def _extension() -> Any:
    try:
        native = importlib.import_module("_omni_shm")
    except ImportError as error:
        raise RuntimeError("rust_full requires the _omni_shm extension") from error
    required = (
        "Endpoint",
        "Producer",
        "Qwen3Policy",
        "encode_payload",
        "decode_payload",
        "SnapshotPlan",
        "copy_prepacked_output",
        "qwen3_frame_finalizer",
        "partition_output",
        "copy_output_tree",
        "merge_output_trees",
        "client_output",
    )
    missing = [name for name in required if not callable(getattr(native, name, None))]
    if missing or getattr(native, "SNAPSHOT_API_VERSION", None) != 1:
        raise RuntimeError(f"Incompatible rust_full extension (snapshot ABI 1 required, missing={missing})")
    return native


def _digest(native: Any) -> str:
    digest = hashlib.sha256()
    with Path(native.__file__).open("rb") as extension:
        for block in iter(lambda: extension.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _connector_extra(config: Any, stage: int) -> dict[str, Any]:
    spec = config.stage_connector_config
    if isinstance(spec, dict):
        name, extra, ranks = spec.get("name"), spec.get("extra"), spec.get("rank_mapping")
    else:
        name, extra, ranks = (
            getattr(spec, "name", None),
            getattr(spec, "extra", None),
            getattr(spec, "rank_mapping", None),
        )
    if name != "SharedMemoryConnector" or not isinstance(extra, dict) or not extra.get("wakeup_scope"):
        raise ValueError("rust_full requires an explicit SharedMemoryConnector with wakeup_scope")
    if ranks and any(int(ranks.get(attr, 1)) != 1 for attr in ("from_tp", "to_tp")):
        raise ValueError("rust_full requires TP=1 on both sides of each edge")
    if extra.get("implementation", "rust") != "rust":
        raise ValueError("rust_full requires native SHM on every edge")
    if int(extra.get("stage_id", stage)) != stage:
        raise ValueError("rust_full connector stage_id does not match the worker")
    role = extra.get("role")
    if role is not None and role != ("receiver" if stage else "sender"):
        raise ValueError(f"Invalid rust_full role {role!r} for stage {stage}")
    return extra


def _validate(vllm_config: Any, model: Any) -> tuple[int, str, dict[str, Any]]:
    parallel = vllm_config.parallel_config
    if sys.platform != "linux" or any(
        getattr(parallel, attr, 1) != 1 for attr in ("tensor_parallel_size", "pipeline_parallel_size")
    ):
        raise ValueError("rust_full requires Linux and TP=PP=1")
    if not uses_native_mrv2_data_plane(model) or getattr(model, "session_mode", "turn") != "turn":
        raise ValueError("rust_full requires the turn-mode native MRv2 data plane")
    if not model.async_chunk and getattr(model, "scheduling_metadata_adapter", None) is not None:
        raise ValueError("rust_full supports only the default scheduling metadata adapter")
    stage, mode = int(model.stage_id), model.worker_type
    if stage not in range(3) or _STAGE_ROLES[stage] != (model.model_stage, mode):
        raise ValueError("rust_full requires Qwen3-Omni Thinker, Talker and Code2Wav in that order")
    return stage, mode, _connector_extra(model, stage)


def token_only(
    source_outputs: list[Any], prompt: Any = None, requires_multimodal_data: bool = False, streaming_context: Any = None
) -> list[Any]:
    """Allocate full-mode Talker placeholders. The native policy owns offsets."""
    streaming = bool(getattr(streaming_context, "enabled", False))
    states = streaming_context.bridge_states if streaming else {}
    policy = states.get(TOKEN_ONLY)
    if policy is None:
        policy = _extension().Qwen3Policy("thinker2talker_token_only", None, {})
        states[TOKEN_ONLY] = policy
    return policy.token_only(
        source_outputs, prompt, streaming, getattr(streaming_context, "new_prompt_len_snapshot", None)
    )


def _has_signals(output: OmniConnectorOutput) -> bool:
    return bool(
        output.chunk_ready_req_ids
        or output.chunk_finished_req_ids
        or output.request_metadata
        or output.stage_recv_req_ids
        or output.stage_payloads
        or output.permanent_send_failures
        or output.permanent_recv_failures
    )


@dataclass(frozen=True)
class _Cohort:
    """One materializer submission retains exactly one native reservation."""

    plane: RustFullDataPlane
    token: int

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        if self.plane._stopping:
            raise RuntimeError("rust_full stopped before output materialization completed")
        self.plane._producer.publish_output(output, self.token)

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        return self.plane.get_omni_connector_output()

    def fail(self, reason: str) -> None:
        self.plane._producer.fail(self.token, reason)

    def completed(self, future: Future) -> None:
        if future.cancelled():
            self.fail("native output materialization cancelled")
        elif (error := future.exception()) is not None:
            self.fail(f"native output materialization failed: {error}")

    def submit(self, worker: NativeOutputWorker, output: Any) -> NativeAsyncOutput:
        pending = worker.submit(output, self)
        future = pending._future
        assert future is not None  # Only get_output() can release it, after submit returns.
        future.add_done_callback(self.completed)
        return pending


class RustFullDataPlane:
    """Scheduler and torch handoffs for one bidirectional native endpoint."""

    backend = _BACKEND

    def __init__(self, vllm_config: Any, model_config: Any):
        stage, mode, extra = _validate(vllm_config, model_config)
        native = _extension()
        self._digest = _digest(native)
        self._snapshot_abi = native.SNAPSHOT_API_VERSION
        self._streaming = bool(model_config.async_chunk)
        self._processor = getattr(model_config, "custom_process_next_stage_input_func", None)
        self._can_send = self._processor is not None
        self._sink: Callable[[OmniConnectorOutput], None] | None = None
        self._drain_lock = threading.RLock()
        self._closed = False
        self._stopping = False
        self._threads: list[threading.Thread] = []
        self._materializer_join: threading.Thread | None = None
        self._materializer_error: BaseException | None = None
        self._probe: Any = None
        self._startup: tuple | None = (stage, mode, extra, vllm_config, model_config, native)

    @property
    def awaiting_start(self) -> bool:
        return self._startup is not None

    @staticmethod
    def check_warmup_ids(req_ids: Iterable[str]) -> None:
        # The extensible KV sizing pass uses a separate ID prefix in vLLM.
        if any(not is_warmup_request(req_id) and not req_id.startswith("_context_warmup_") for req_id in req_ids):
            raise RuntimeError("rust_full cannot admit requests before scheduler binding")

    def check_warmup_step(self, schedule: Any) -> None:
        """Only vLLM's synthetic kernel schedules can run before sink binding."""
        if any(
            getattr(schedule, field, None)
            for field in (
                "pending_input_registrations",
                "pending_request_prewarms",
                "chunk_commits",
                "resume_chunk_receivers",
                "data_plane_terminal_req_ids",
                "discarded_req_ids",
            )
        ):
            raise RuntimeError("rust_full cannot accept connector work before scheduler binding")
        self.check_warmup_ids(request.req_id for request in schedule.scheduled_new_reqs)
        self.check_warmup_ids(getattr(getattr(schedule, "scheduled_cached_reqs", None), "req_ids", ()))
        self.check_warmup_ids(schedule.num_scheduled_tokens)
        self.check_warmup_ids(schedule.finished_req_ids)

    def start(self) -> None:
        """Acquire native resources only once model and KV initialization succeeded."""
        from vllm_omni.core.sched.omni_scheduler_mixin import DEFAULT_INPUT_WAIT_TIMEOUT_S

        if self._stopping or self._closed:
            raise RuntimeError("rust_full is stopping")
        if self._startup is None:
            return
        stage, mode, extra, vllm_config, model_config, native = self._startup
        self._startup = None
        try:
            if os.environ.get("VLLM_OMNI_CONNECTOR_TRIPWIRES") == "1":
                from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires

                self._probe = WorkerTripwires(strict=True)
            self._endpoint = native.Endpoint(
                stage,
                mode,
                self._streaming,
                extra,
                vllm_config.scheduler_config.max_num_seqs,
                resumable=uses_native_resumable_speech(model_config),
                pending_generation=bool(getattr(model_config, "supports_pending_generation", False)),
                input_wait_timeout_s=DEFAULT_INPUT_WAIT_TIMEOUT_S,
            )
            self._producer = native.Producer(self._endpoint, vllm_config, model_config, extra, self._processor)
            for name, target in (("recv", self._endpoint.run), ("send", self._producer.run)):
                thread = threading.Thread(
                    target=self._pump, args=(target,), name=f"omni-rust-full-{name}-{stage}", daemon=False
                )
                thread.start()
                self._threads.append(thread)
            # Thread.start() can return before Rust has taken the policy.
            # Wait for its running latch before the first verification RPC.
            deadline = time.monotonic() + _STARTUP_S
            while not self._producer.stats()["running"]:
                self.report()
                if time.monotonic() >= deadline:
                    raise TimeoutError("rust_full producer did not start before the deadline")
                time.sleep(0.001)
        except BaseException:
            self._stop()
            raise
        logger.info("MRv2 rust_full started stage=%s extension=%s", stage, self._digest)

    def _pump(self, target: Callable[[], None]) -> None:
        try:
            target()
        except BaseException as error:
            self._endpoint.quarantine(str(error))
            logger.exception("Native rust_full pump failed")

    def report(self) -> tuple[int, str, str, bool]:
        if self._stopping or len(self._threads) != 2 or not all(t.is_alive() for t in self._threads):
            raise RuntimeError("rust_full requires both native pumps")
        self._producer.check()
        return self._endpoint.report()

    def coverage(self) -> dict[str, Any]:
        runtime = self.report()
        producer = self._producer.stats()
        endpoint = self._endpoint.counters()
        outstanding = {
            **{
                key: producer[key]
                for key in ("active", "queued", "reserved", "processing", "pending_commits", "withheld_full_payloads")
            },
            "streams": endpoint["active"],
            "retiring": endpoint["retiring"],
            "deferred_releases": endpoint["deferred_releases"],
        }
        return {
            "runtime": runtime,
            "owners": _owners(runtime[0]),
            "extension_sha256": self._digest,
            "snapshot_abi": self._snapshot_abi,
            "async_chunk": self._streaming,
            "processor": self._processor,
            "sink_bound": self._sink is not None,
            "producer": producer,
            "endpoint": endpoint,
            "outstanding": outstanding,
            "quiescent": not any(outstanding.values()),
            "tripwires": self._probe.snapshot() if self._probe is not None else {"enabled": False, "counts": {}},
        }

    def set_omni_connector_output_sink(self, sink: Callable[[OmniConnectorOutput], None] | None) -> None:
        if sink is not None:
            self.start()
        elif self._startup is not None:
            return
        self._sink = sink
        self._endpoint.set_sink(self._publish_ready if sink is not None else None)

    def _publish_ready(self) -> None:
        sink = self._sink
        if sink is not None:
            signals = self.get_omni_connector_output()
            if _has_signals(signals):
                sink(signals)

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        with self._drain_lock:
            ready, finished, metadata, received, failures = self._endpoint.drain()
            return OmniConnectorOutput(
                chunk_ready_req_ids=ready,
                chunk_finished_req_ids=finished,
                request_metadata=metadata,
                stage_recv_req_ids=received,
                permanent_recv_failures=failures,
                permanent_send_failures=self._producer.drain_failures(),
                stage_payloads=self._producer.drain_stage_payloads(),
            )

    def attach_omni_connector_output(self, output: Any) -> Any:
        signals = self.get_omni_connector_output()
        if not _has_signals(signals):
            return output
        if output is None:
            output = EMPTY_MODEL_RUNNER_OUTPUT
        if isinstance(output, OmniModelRunnerOutput):
            return replace(output, omni_connector_output=signals)
        if isinstance(output, ModelRunnerOutput):
            values = {field.name: getattr(output, field.name) for field in fields(ModelRunnerOutput)}
            return OmniModelRunnerOutput(**values, omni_connector_output=signals)
        output = copy(output)
        output.omni_connector_output = signals
        return output

    def register_request(self, request: Any) -> None:
        if self.awaiting_start:
            raise RuntimeError("rust_full cannot register requests before scheduler binding")
        self._producer.register_request(request)

    def register_receivers(self, handles: list[Any]) -> None:
        if self.awaiting_start:
            raise RuntimeError("rust_full cannot register receivers before scheduler binding")
        for handle in handles:
            req = handle.request_id
            stream = handle.external_req_id if handle.external_req_id is not None else req
            data = getattr(handle, "payload_sender_info", None)
            self._endpoint.register(
                req, stream, int(getattr(handle, "client_index", 0) or 0), data if isinstance(data, bytes) else None
            )

    def resume_chunk_receivers(self, req_ids: Iterable[str]) -> None:
        for req in req_ids:
            self._endpoint.resume(req)

    def recv_full_payload_inputs(self, scheduler_output: Any) -> dict[str, Any] | None:
        return self._endpoint.full_inputs()

    def pop_local_stage_payload(self, req_id: str) -> Any:
        return self._endpoint.pop(req_id)

    def update_pending_generation_recv_hold(self, req_ids: Iterable[str], pending_req_ids: set[str]) -> None:
        if self.awaiting_start:
            self.check_warmup_ids(req_ids)
            self.check_warmup_ids(pending_req_ids)
            return
        for req in req_ids:
            self._endpoint.hold(req, req in pending_req_ids)

    def reserve_output(self, output: Any) -> None:
        if hasattr(output, "_rust_full_reservation"):
            raise RuntimeError("Model output already owns a rust_full reservation")
        token = self._producer.reserve_outputs(output.req_ids)
        try:
            output._rust_full_reservation = token
        except BaseException as error:
            self._producer.fail(token, str(error))
            raise

    def cohort(self, output: Any) -> _Cohort:
        token = output._rust_full_reservation
        del output._rust_full_reservation
        return _Cohort(self, token)

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        self.cohort(output).publish_output(output)

    def commit_resumable_outputs(self, commits: list[Any]) -> None:
        self._producer.commit_resumable_outputs(commits)

    def reset_request_checkpoint(self, req_id: str, target_tokens: int) -> None:
        if self.awaiting_start:
            self.check_warmup_ids([req_id])
            return
        self._producer.reset_request_checkpoint(req_id, target_tokens)

    def request_terminal(self, req_ids: set[str]) -> int:
        return self._producer.request_terminal(req_ids)

    def abort_requests(self, req_ids: set[str]) -> None:
        self._producer.abort_requests(req_ids)

    def release_shm_resources(self, request_ids: list[str]) -> int:
        reclaimed = 0
        first_error = None
        for stream in request_ids:
            try:
                reclaimed += self._endpoint.release(stream)
            except OSError as error:
                first_error = first_error or error
        if first_error is not None:
            raise first_error
        return reclaimed

    def drain_outputs(self) -> None:
        self._producer.drain_outputs()

    @property
    def stopped(self) -> bool:
        return self._closed and self._materializer_join is None

    def pumps_alive(self) -> bool:
        return any(thread.is_alive() for thread in self._threads)

    def _join_materializer(self, worker: NativeOutputWorker) -> None:
        try:
            worker.close()
        except BaseException as error:
            self._materializer_error = error

    def close_materializer(self, worker: NativeOutputWorker) -> None:
        """Retain a bounded wait on the executor's otherwise unbounded shutdown."""
        if self._materializer_join is None:
            waiter = threading.Thread(
                target=self._join_materializer,
                args=(worker,),
                name="omni-rust-full-materializer-join",
                daemon=True,
            )
            waiter.start()
            self._materializer_join = waiter
        self._materializer_join.join(_SHUTDOWN_S)
        if self._materializer_join.is_alive():
            # The pending host copy owns its model buffers. Fence publication
            # without waiting for its unfilled reservation a second time.
            self._stop()
            raise TimeoutError("rust_full materializer did not stop before the deadline")
        if self._materializer_error is not None:
            error, self._materializer_error = self._materializer_error, None
            try:
                self._stop()
            finally:
                self._materializer_join = None
            raise error
        self._materializer_join = None
        self._close_probe_if_idle()

    def _close_probe_if_idle(self) -> None:
        if self._stopping and self._materializer_join is None and not self.pumps_alive() and self._probe is not None:
            self._probe.close()
            self._probe = None

    def _stop(self) -> None:
        # A stalled publication may consume the full drain budget. The endpoint
        # and pump joins share a separate stop budget.
        self._stopping = True
        self._startup = None
        self._sink = None
        deadline = time.monotonic() + _SHUTDOWN_S
        status = "clean"
        was_quarantined = False
        try:
            if endpoint := getattr(self, "_endpoint", None):
                was_quarantined = bool(endpoint.counters()["quarantined"])
                status = endpoint.close(_SHUTDOWN_S)
        finally:
            try:
                if producer := getattr(self, "_producer", None):
                    producer.close()
            finally:
                for thread in self._threads:
                    if thread is not threading.current_thread():
                        thread.join(max(0.0, deadline - time.monotonic()))
                self._close_probe_if_idle()
        if self.pumps_alive():
            raise RuntimeError("rust_full shutdown left a running pump")
        # Endpoint reports an earlier quarantine even after a successful
        # teardown. Surface that fault once, then permit idempotent close.
        # A new stop failure or a live pump above must remain retryable.
        self._closed = status == "clean" or was_quarantined
        if status != "clean":
            raise RuntimeError("rust_full shutdown did not complete cleanly")

    def close(self) -> None:
        if self._closed:
            return
        if self._stopping or self._startup is not None:
            self._stop()
            return
        try:
            self._producer.drain_outputs(timeout=_SHUTDOWN_S)
        except BaseException:
            try:
                self._stop()
            except Exception:
                logger.exception("Failed to stop rust_full after output drain error")
            raise
        self._stop()


def _owners(stage: int) -> dict[str, str]:
    sender = "rust" if stage < 2 else "none"
    receiver = "rust" if stage > 0 else "none"
    return {
        # Code2Wav materializes final audio and never stages AR snapshots.
        "snapshot": sender,
        "build": sender,
        "encode": sender,
        "publish": sender,
        "receive": receiver,
        "decode": receiver,
        "aggregate": receiver,
        "output": "rust",
    }


async def verify_rust_full_stages(pools: list[Any]) -> None:
    """Verify the installed workers and compiled ABI before first admission."""
    if len(pools) != len(_STAGE_ROLES):
        raise ValueError("rust_full requires three Qwen3-Omni stages")
    digest = _digest(_extension())
    expected = None
    for stage, pool in enumerate(pools):
        replicas = list(pool.live_replica_ids())
        if len(replicas) != 1 or pool.stage_type == "diffusion":
            raise ValueError("rust_full requires a dedicated local worker per stage")
        model = pool.stage_vllm_config.model_config
        extra = _connector_extra(model, stage)
        signature = (extra["wakeup_scope"], bool(extra.get("atomic_chunk_shm")), bool(model.async_chunk))
        if expected is None:
            expected = signature
        if signature != expected:
            raise RuntimeError(f"rust_full scope, mode or streaming mismatch at stage {stage}")
        reports = await pool.collective_rpc(replica_id=replicas[0], method="get_omni_connector_coverage", timeout=30.0)
        if not isinstance(reports, list) or len(reports) != 1 or not isinstance(reports[0], dict):
            raise RuntimeError(f"Missing rust_full coverage for stage {stage}")
        report = reports[0]
        runtime = report.get("runtime")
        producer, endpoint = report.get("producer"), report.get("endpoint")
        probe = report.get("tripwires")
        if (
            not isinstance(runtime, (tuple, list))
            or tuple(runtime) != (stage, _BACKEND, *signature[:2])
            or report.get("extension_sha256") != digest
            or report.get("snapshot_abi") != 1
            or report.get("async_chunk") is not signature[2]
            or report.get("processor") != getattr(model, "custom_process_next_stage_input_func", None)
            or report.get("sink_bound") is not True
            or report.get("owners") != _owners(stage)
            or not isinstance(producer, dict)
            or producer.get("running") != 1
            or not {"built", "encoded"}.issubset(producer)
            or not isinstance(endpoint, dict)
            or endpoint.get("quarantined") != 0
            or not {"submitted", "sent", "authorized", "decoded", "received"}.issubset(endpoint)
            or not isinstance(probe, dict)
            or probe.get("enabled") is not (os.environ.get("VLLM_OMNI_CONNECTOR_TRIPWIRES") == "1")
            or not isinstance(probe.get("counts"), dict)
            or any(probe["counts"].values())
        ):
            raise RuntimeError(f"Invalid rust_full runtime, ABI or owner report at stage {stage}")
    logger.info("Verified three rust_full stages extension=%s", digest)
