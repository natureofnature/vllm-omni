# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 boundary for the native connector and stage-policy data plane."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future
from copy import copy
from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_mrv2_data_plane, uses_native_resumable_speech
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.distributed.omni_connectors.utils.ordered import (
    SDK_PROVIDERS,
    SHM,
    authorize_ordered_peers,
    check_peer_links,
    check_provider_report,
    describe_links,
)
from vllm_omni.distributed.omni_connectors.utils.topology import same_topology, verified_nodes, worker_graph
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_omni.worker.rust_sender import OutputRole, sender_rank, source_width, verify_sender_reports
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm_omni.worker.native_output_worker import NativeAsyncOutput, NativeOutputWorker

logger = init_logger(__name__)
_BACKEND = "rust_full"
_QWEN = "vllm_omni.model_executor.stage_input_processors.qwen3_omni."
TOKEN_ONLY = _QWEN + "thinker2talker_token_only"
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
        "StageRoute",
        "ReplicaOwner",
        "StagePolicy",
        "InputPolicy",
        "PrewarmPolicy",
        "PromptPlanner",
        "prewarm_prompt_length",
        "prewarm_counts",
        "prewarm_prompt_counts",
        "worker_input_counts",
        "pack_minicpm_handoff",
        "unpack_minicpm_handoff",
        "check_topology",
        "describe_runtime_links",
        "policy_hooks",
        "input_policy_counts",
        "engine_edge_counts",
        "default_engine_inputs",
        "default_input_counts",
        "encode_payload",
        "decode_payload",
        "SnapshotPlan",
        "rewrite_mooncake_captures",
        "copy_prepacked_output",
        "row_snapshot_partitioned",
        "copy_row_snapshot",
        "qwen3_frame_finalizer",
        "partition_output",
        "overlay_cached_rows",
        "prefix_overlay_counts",
        "copy_output_tree",
        "merge_output_trees",
        "client_output",
    )
    missing = [name for name in required if not callable(getattr(native, name, None))]
    if missing or getattr(native, "SNAPSHOT_API_VERSION", None) != 1:
        raise RuntimeError(f"Incompatible rust_full extension (snapshot ABI 1 required, missing={missing})")
    if not all(callable(getattr(native.Endpoint, name, None)) for name in ("install_payloads", "install_counts")):
        raise RuntimeError("Incompatible rust_full extension (native model buffer installation required)")
    prefix_api = getattr(native, "PREFIX_OVERLAY_API_VERSION", None)
    if type(prefix_api) is not int or prefix_api != 1:
        raise RuntimeError("Incompatible rust_full extension (prefix overlay ABI 1 required)")
    if getattr(native, "POLICY_API_VERSION", None) != 1:
        raise RuntimeError("Incompatible rust_full extension (policy ABI 1 required)")
    if getattr(native, "CONTROLLER_COUNTER_ABI", None) != 2:
        raise RuntimeError("Incompatible rust_full extension (controller ABI 2 required)")
    capture_api = getattr(native, "MOONCAKE_CAPTURE_API_VERSION", None)
    if type(capture_api) is not int or capture_api != 1:
        raise RuntimeError("Incompatible rust_full extension (Mooncake capture ABI 1 required)")
    if not hasattr(native.StageRoute, "duplex_language"):
        raise RuntimeError("Incompatible rust_full extension (duplex language admission required)")
    if not hasattr(native.StageRoute, "source_tp"):
        raise RuntimeError("Incompatible rust_full extension (TP source routes required)")
    if getattr(native, "RUNTIME_PROVIDER_API_VERSION", None) != 1:
        raise RuntimeError("Incompatible rust_full extension (ordered provider ABI 1 required)")
    return native


def _digest(native: Any) -> str:
    digest = hashlib.sha256()
    with Path(native.__file__).open("rb") as extension:
        for block in iter(lambda: extension.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _connector_extra(config: Any, stage: int, route: Any, sender_tp: int = 1) -> dict[str, Any]:
    spec = config.stage_connector_config
    if isinstance(spec, dict):
        name, extra, ranks = spec.get("name"), spec.get("extra"), spec.get("rank_mapping")
    else:
        name, extra, ranks = (
            getattr(spec, "name", None),
            getattr(spec, "extra", None),
            getattr(spec, "rank_mapping", None),
        )
    if not isinstance(extra, dict) or not extra.get("wakeup_scope"):
        raise ValueError("rust_full requires an explicit provider with wakeup_scope")
    if "runtime_links" in extra:
        links = extra["runtime_links"]
        if not isinstance(links, dict):
            raise ValueError("Invalid rust_full runtime_links")
        primary = links.get("inbound", links.get("outbound"))
        if not isinstance(primary, dict) or primary.get("name") != name or (name not in SDK_PROVIDERS and name != SHM):
            raise ValueError("rust_full primary provider does not match its worker edge")
        if name != SHM and extra.get("atomic_chunk_shm"):
            raise ValueError("atomic_chunk_shm applies only to SHM links")
    elif name != SHM:
        raise ValueError("rust_full store providers require explicit runtime_links")
    allowed_width = sender_tp if route.worker_to_diffusion or sender_tp == route.source_tp else 1
    if ranks and (int(ranks.get("from_tp", allowed_width)) != allowed_width or int(ranks.get("to_tp", 1)) != 1):
        raise ValueError("rust_full connector rank mapping disagrees with the stage")
    if extra.get("implementation", "rust") != "rust":
        raise ValueError("rust_full requires native SHM or native store providers")
    if int(extra.get("stage_id", stage)) != stage:
        raise ValueError("rust_full connector stage_id does not match the worker")
    role = extra.get("role")
    if role is not None and role != ("receiver" if route.inbound is not None else "sender"):
        raise ValueError(f"Invalid rust_full role {role!r} for stage {stage}")
    return extra


def _validate(vllm_config: Any, model: Any) -> tuple[int, str]:
    parallel = vllm_config.parallel_config
    if sys.platform != "linux" or getattr(parallel, "pipeline_parallel_size", 1) != 1:
        raise ValueError("rust_full requires Linux and PP=1")
    if not uses_native_mrv2_data_plane(model):
        raise ValueError("rust_full requires the native MRv2 data plane")
    if not model.async_chunk and getattr(model, "scheduling_metadata_adapter", None) is not None:
        raise ValueError("rust_full supports only the default scheduling metadata adapter")
    stage, mode = int(model.stage_id), model.worker_type
    return stage, mode


def _stage_route(native: Any, model: Any, graph: list[dict[str, Any]] | None = None) -> Any:
    return native.StageRoute(
        int(model.stage_id),
        model.model_stage,
        model.worker_type,
        bool(model.async_chunk),
        getattr(model, "custom_process_next_stage_input_func", None),
        requires_full_payload_input=getattr(model, "requires_full_payload_input", None),
        has_downstream_stages=getattr(model, "has_downstream_stages", None),
        graph=worker_graph(model) if graph is None else graph,
        session=getattr(model, "session_mode", "turn"),
    )


@dataclass(frozen=True)
class NativeInputProcessor:
    """Persist stream-local native state in the orchestrator's existing context."""

    path: str
    engine_only: bool = False

    @cached_property
    def _engine_policy(self) -> Any:
        # Only model tools are shared. Rust constructs a fresh invocation
        # for each call and holds no mutable Python borrow across callbacks.
        return _extension().InputPolicy(self.path)

    @cached_property
    def __signature__(self) -> inspect.Signature:
        """Expose optional inputs only on edges that explicitly consume them."""
        signature = inspect.signature(self.__call__)
        optional = {
            "target_model_config": self.engine_only and self._engine_policy.wants_target_model_config,
            "next_stage_hf_config": self.engine_only and self._engine_policy.wants_next_stage_hf_config,
            "sampling_params": self.engine_only and self._engine_policy.wants_sampling_params,
        }
        return signature.replace(parameters=[p for p in signature.parameters.values() if optional.get(p.name, True)])

    def __reduce__(self):
        # Do not serialize process-local tokenizer objects into stage metadata.
        return type(self), (self.path, self.engine_only)

    @property
    def __name__(self) -> str:
        """Preserve the processor identity used by orchestrator routing."""
        return self.path.rsplit(".", 1)[-1]

    def __call__(
        self,
        source_outputs: list[Any],
        prompt: Any = None,
        requires_multimodal_data: bool = False,
        streaming_context: Any = None,
        *,
        target_model_config: Any = None,
        next_stage_hf_config: Any = None,
        sampling_params: Any = None,
    ) -> list[Any] | dict[str, Any] | None:
        streaming = bool(getattr(streaming_context, "enabled", False))
        if self.engine_only:
            return self._engine_policy.transform(
                source_outputs,
                prompt,
                streaming,
                getattr(streaming_context, "new_prompt_len_snapshot", None),
                requires_multimodal_data=requires_multimodal_data,
                streaming_context=streaming_context,
                target_model_config=target_model_config,
                next_stage_hf_config=next_stage_hf_config,
                sampling_params=sampling_params,
            )
        states = streaming_context.bridge_states if streaming else {}
        policy = states.get(self.path)
        staged = policy is None
        if staged:
            policy = _extension().InputPolicy(self.path)
        result = policy.transform(
            source_outputs,
            prompt,
            streaming,
            getattr(streaming_context, "new_prompt_len_snapshot", None),
            requires_multimodal_data=requires_multimodal_data,
        )
        if staged and streaming:
            states[self.path] = policy
        return result


token_only = NativeInputProcessor(TOKEN_ONLY)


def resolve_input_processor(path: str) -> NativeInputProcessor:
    if _extension().policy_hooks().get(path) != "input":
        raise ValueError(f"Unsupported rust_full stage input processor {path!r}")
    return (
        token_only
        if path == TOKEN_ONLY
        else NativeInputProcessor(path, engine_only=path in _extension().engine_edge_counts())
    )


def _execution(route: Any, producer: dict[str, int] | None, endpoint: dict[str, int] | None) -> dict[str, Any]:
    """Label actual policy calls and native operations by directed worker edge."""
    if not route.needs_transport:
        return {"processor": None, "policy": None, "inbound": None, "outbound": None}
    if producer is None or endpoint is None:
        raise RuntimeError("Missing rust_full worker transport execution data")
    inbound = outbound = None
    if route.inbound is not None:
        source, target = route.inbound
        inbound = {
            "source": source,
            "target": target,
            **{key: endpoint[key] for key in ("authorized", "received", "decoded", "recv_errors")},
        }
    if route.outbound is not None:
        source, target = route.outbound
        outbound = {
            "source": source,
            "target": target,
            "encoded": producer["encoded"],
            "request_errors": producer["request_errors"],
            **{key: endpoint[key] for key in ("submitted", "sent", "send_errors")},
        }
    return {
        "processor": route.processor,
        "policy": {
            key: producer[key]
            for key in (
                "built",
                "emitted",
                "buffered",
                "build_errors",
                "defer_errors",
                "request_errors",
                "deferred_frames",
                "placeholder_frames",
                "skipped_references",
                "rejected_audio",
            )
        },
        "inbound": inbound,
        "outbound": outbound,
    }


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
        if self.plane._transport:
            self.plane._producer.publish_output(output, self.token)
        else:
            # Keep pooler_output and multimodal_outputs for the engine.
            output.inter_stage_outputs = None

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        return self.plane.get_omni_connector_output()

    def fail(self, reason: str) -> None:
        if self.plane._transport:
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
        stage, mode = _validate(vllm_config, model_config)
        native = _extension()
        self._digest = _digest(native)
        self._snapshot_abi = native.SNAPSHOT_API_VERSION
        self._policy_abi = native.POLICY_API_VERSION
        self._provider_abi = native.RUNTIME_PROVIDER_API_VERSION
        from vllm_omni.worker.rust_replicas import worker_owner

        self._route = _stage_route(native, model_config)
        self._duplex_language = self._route.duplex_language
        self._rank, self._width = sender_rank(vllm_config, self._route)
        self._output_role: OutputRole | None = None
        self.tp_sender = self._width > 1
        self.tp_follower = self._rank != 0
        self._replica_owner = worker_owner(native, vllm_config, model_config, follower=self.tp_follower)
        self._mixed_binding: tuple[int, int, str, str] | None = None
        self._transport = self._route.needs_transport and not self.tp_follower
        extra = _connector_extra(model_config, stage, self._route, self._width) if self._route.needs_transport else None
        self._ordered = extra is not None and "runtime_links" in extra
        if extra is not None:
            self._route.validate_options(model_config, extra)
        self._provider_links = (
            describe_links(native, self._route, stage, extra) if self._transport and extra is not None else {}
        )
        self._can_send = self._route.outbound is not None and not self.tp_follower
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

    @classmethod
    def check_warmup_step(cls, schedule: Any) -> None:
        """Only vLLM's synthetic kernel schedules can run before sink binding."""
        if any(
            getattr(schedule, field, None)
            for field in (
                "finished_requests_needing_kv_transfer",
                "pending_input_registrations",
                "pending_request_prewarms",
                "chunk_commits",
                "resume_chunk_receivers",
                "data_plane_terminal_req_ids",
                "discarded_req_ids",
            )
        ):
            raise RuntimeError("rust_full cannot accept connector work before scheduler binding")
        cls.check_warmup_ids(request.req_id for request in schedule.scheduled_new_reqs)
        cls.check_warmup_ids(getattr(getattr(schedule, "scheduled_cached_reqs", None), "req_ids", ()))
        cls.check_warmup_ids(schedule.num_scheduled_tokens)
        cls.check_warmup_ids(schedule.finished_req_ids)

    def start(self, *, output_role: OutputRole | None = None) -> None:
        """Acquire native resources only once model and KV initialization succeeded."""
        from vllm_omni.core.sched.omni_scheduler_mixin import DEFAULT_INPUT_WAIT_TIMEOUT_S

        if self._stopping or self._closed:
            raise RuntimeError("rust_full is stopping")
        if self._startup is None:
            return
        if self.tp_sender and not self._route.worker_to_diffusion:
            if output_role != OutputRole(self._rank, self._width, 0):
                raise RuntimeError("TP source must bind the executor output rank before startup")
            self._output_role = output_role
        stage, mode, extra, vllm_config, model_config, native = self._startup
        self._startup = None
        try:
            if os.environ.get("VLLM_OMNI_CONNECTOR_TRIPWIRES") == "1":
                from benchmarks.distributed.omni_connectors.worker_tripwires import WorkerTripwires

                self._probe = WorkerTripwires(strict=True, processor=self._route.processor)
            if not self._transport:
                logger.info(
                    "MRv2 %s stage=%s rank=%s extension=%s",
                    "TP follower" if self.tp_follower else "engine input only",
                    stage,
                    self._rank,
                    self._digest,
                )
                return
            self._endpoint = native.Endpoint(
                stage,
                mode,
                self._route.async_chunk,
                extra,
                vllm_config.scheduler_config.max_num_seqs,
                resumable=uses_native_resumable_speech(model_config),
                pending_generation=bool(getattr(model_config, "supports_pending_generation", False)),
                input_wait_timeout_s=DEFAULT_INPUT_WAIT_TIMEOUT_S,
                route=self._route,
            )
            check_provider_report(
                self._provider_links,
                {"providers": self._endpoint.providers(), "provider_abi": self._provider_abi},
                stage,
            )
            self._producer = native.Producer(
                self._endpoint,
                vllm_config,
                model_config,
                extra,
                self._route.processor,
                sender=(self._route, self._rank) if self.tp_sender else None,
            )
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
        finally:
            # The producer can be parked without work when an SDK host
            # exits. Its idempotent close wakes reservations without joining.
            if self._ordered:
                self._producer.close()

    def report(self) -> tuple[int, str, str | None, bool | None]:
        if not self._transport:
            if self._stopping or self.awaiting_start:
                raise RuntimeError("rust_full engine stage is not running")
            return self._route.stage, _BACKEND, None, None
        if self._stopping or len(self._threads) != 2 or not all(t.is_alive() for t in self._threads):
            raise RuntimeError("rust_full requires both native pumps")
        self._producer.check()
        return self._endpoint.report()

    def coverage(self) -> dict[str, Any]:
        runtime = self.report()
        producer = self._producer.stats() if self._transport else None
        endpoint = self._endpoint.counters() if self._transport else None
        providers = self._endpoint.providers() if self._transport else {}
        owners = self._route.owners()
        if self.tp_follower:
            owners = {name: "none" for name in owners}
        outstanding = (
            {}
            if producer is None or endpoint is None
            else {
                **{key: producer[key] for key in ("active", "queued", "reserved", "processing", "pending_commits")},
                "streams": endpoint["active"],
                "provider_calls": sum(p.get("in_flight", 0) + p.get("queued", 0) for p in providers.values()),
                "retiring": endpoint["retiring"],
                "deferred_releases": endpoint["deferred_releases"],
            }
        )
        return {
            "runtime": runtime,
            "owners": owners,
            "rank": self._rank,
            "replica": self._replica_owner.report() if self._replica_owner is not None else None,
            **({"mixed": self._mixed_binding} if self._mixed_binding is not None else {}),
            "tp_size": self._width,
            "output_rank": self._output_role.output_rank if self._output_role is not None else None,
            "pumps": sum(thread.is_alive() for thread in self._threads),
            "worker_source": self._endpoint.worker_source()
            if self._route.worker_to_diffusion and self._transport
            else None,
            "topology": self._route.topology(),
            "policy_abi": self._policy_abi,
            "provider_abi": self._provider_abi,
            "providers": providers,
            "execution": None if self.tp_follower else _execution(self._route, producer, endpoint),
            "extension_sha256": self._digest,
            "snapshot_abi": self._snapshot_abi,
            "async_chunk": self._route.async_chunk,
            "processor": self._producer.processor if self._transport else None,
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
        if self._transport:
            self._endpoint.set_sink(self._publish_ready if sink is not None else None)

    def _publish_ready(self) -> None:
        sink = self._sink
        if sink is not None:
            signals = self.get_omni_connector_output()
            if _has_signals(signals):
                sink(signals)

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        if not self._transport:
            return OmniConnectorOutput()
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
        if self._transport:
            self._producer.register_request(request)
        elif self._stopping:
            raise RuntimeError("rust_full engine stage is stopping")
        elif self._duplex_language:
            # Duplex appends carry model input, never a worker transfer.
            # Recheck the final (non-resumable) update as well.
            if type(request) is not OmniNewRequestData or type(request.resumable) is not bool:
                raise RuntimeError("invalid resumable language request")

            from vllm_omni.worker.rust_replicas import LanguagePayloadError, validate_language_request

            owner = self._replica_owner
            try:
                validate_language_request(
                    owner if getattr(owner, "resource_ids", False) else None, request, worker_id=request.req_id
                )
            except LanguagePayloadError as exc:
                raise RuntimeError(str(exc)) from exc
        elif getattr(request, "resumable", False):
            raise RuntimeError("rust_full engine stage cannot register a resumable request")

    def register_receivers(self, handles: list[Any]) -> None:
        if self.awaiting_start:
            raise RuntimeError("rust_full cannot register receivers before scheduler binding")
        if handles and self._route.inbound is None:
            raise ValueError("rust_full stage has no incoming worker edge")
        for handle in handles:
            req = handle.request_id
            stream = handle.external_req_id if handle.external_req_id is not None else req
            data = getattr(handle, "payload_sender_info", None)
            self._endpoint.register(
                req, stream, int(getattr(handle, "client_index", 0) or 0), data if isinstance(data, bytes) else None
            )

    def resume_chunk_receivers(self, req_ids: Iterable[str]) -> None:
        for req in req_ids:
            if self._route.inbound is None:
                raise ValueError("rust_full stage has no incoming worker edge")
            self._endpoint.resume(req)

    def recv_full_payload_inputs(self, scheduler_output: Any) -> dict[str, Any] | None:
        return self._endpoint.full_inputs() if self._route.inbound is not None else None

    def pop_local_stage_payload(self, req_id: str) -> Any:
        return self._endpoint.pop(req_id) if self._route.inbound is not None else None

    def install_payloads(
        self,
        scheduled: Iterable[str],
        indices: dict[str, int],
        buffers: list[dict[str, Any]],
        gpu_keys: set[Any],
    ) -> None:
        """Resolve scheduler slots only. The endpoint owns the entire connector handoff."""
        if self._route.inbound is not None:
            rows = [(req, idx) for req in scheduled if (idx := indices.get(req)) is not None]
            self._endpoint.install_payloads(rows, indices, buffers, gpu_keys)

    def update_pending_generation_recv_hold(self, req_ids: Iterable[str], pending_req_ids: set[str]) -> None:
        if self.awaiting_start:
            self.check_warmup_ids(req_ids)
            self.check_warmup_ids(pending_req_ids)
            return
        if self._route.inbound is not None:
            for req in req_ids:
                self._endpoint.hold(req, req in pending_req_ids)

    def reserve_output(self, output: Any) -> None:
        if hasattr(output, "_rust_full_reservation"):
            raise RuntimeError("Model output already owns a rust_full reservation")
        if self._stopping or self.awaiting_start:
            raise RuntimeError("rust_full stage cannot reserve output before startup or during shutdown")
        token = self._producer.reserve_outputs(output.req_ids) if self._transport else 0
        try:
            if self.tp_sender and self._transport:
                # Bind terminal decisions to this schedule before MP hands
                # the output to its independent materialization thread.
                output.omni_connector_output = self.get_omni_connector_output()
            output._rust_full_reservation = token
        except BaseException as error:
            if self._transport:
                self._producer.fail(token, str(error))
            raise

    def cohort(self, output: Any) -> _Cohort:
        token = output._rust_full_reservation
        del output._rust_full_reservation
        return _Cohort(self, token)

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        self.cohort(output).publish_output(output)

    def commit_resumable_outputs(self, commits: list[Any]) -> None:
        if self._transport:
            self._producer.commit_resumable_outputs(commits)
        elif commits:
            raise ValueError("no engine-only resumable commits")

    def reset_request_checkpoint(self, req_id: str, target_tokens: int) -> None:
        if self.awaiting_start:
            self.check_warmup_ids([req_id])
            return
        if self._transport:
            self._producer.reset_request_checkpoint(req_id, target_tokens)

    def request_terminal(self, req_ids: set[str]) -> int:
        if not self._transport:
            return 0
        try:
            return self._producer.request_terminal(req_ids)
        except TimeoutError as error:
            if self.tp_sender:
                self._endpoint.quarantine(str(error))
                self._producer.close()
            raise

    def abort_requests(self, req_ids: set[str]) -> None:
        if self._transport:
            self._producer.abort_requests(req_ids)

    def release_shm_resources(self, request_ids: list[str]) -> int:
        if not self._transport:
            return 0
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
        if self._transport:
            self._producer.drain_outputs()

    @property
    def stopped(self) -> bool:
        return self._closed and self._materializer_join is None

    def pumps_alive(self) -> bool:
        if any(thread.is_alive() for thread in self._threads):
            return True
        endpoint = getattr(self, "_endpoint", None)
        return bool(
            self._ordered
            and endpoint is not None
            and any(p.get("joined") != 1 for p in endpoint.providers().values() if p["name"] in SDK_PROVIDERS)
        )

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
            raise RuntimeError("rust_full shutdown left a running pump or unjoined SDK host")
        # Endpoint reports an earlier quarantine even after a successful
        # teardown. Surface that fault once, then permit idempotent close.
        # A new stop failure or a live pump above must remain retryable.
        # A supervised XGMI exporter joins its threads here. Its HIP arena
        # remains registered until the guard proves importer process exit.
        joined = status in ("clean", "retained_until_exit")
        self._closed = joined or was_quarantined
        if not joined:
            raise RuntimeError("rust_full shutdown did not complete cleanly")

    def close(self) -> None:
        if self._closed:
            return
        if (
            self._stopping
            or self._startup is not None
            or not self._transport
            or ((self._ordered or self.tp_sender) and self._endpoint.counters()["quarantined"])
        ):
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


def _valid_probe(probe: Any) -> bool:
    enabled = os.environ.get("VLLM_OMNI_CONNECTOR_TRIPWIRES") == "1"
    if not isinstance(probe, dict) or probe.get("enabled") is not enabled:
        return False
    counts = probe.get("counts")
    if not isinstance(counts, dict):
        return False
    if not enabled:
        return not counts
    return counts.keys() == {
        "python_builder",
        "python_codec",
        "python_publish",
        "python_receive",
        "python_accumulate",
        "python_snapshot",
        "python_io_loop",
    } and all(type(value) is int and value == 0 for value in counts.values())


def _valid_transport(report: dict[str, Any], required: bool) -> bool:
    if not required:
        return (
            "producer" in report
            and report["producer"] is None
            and "endpoint" in report
            and report["endpoint"] is None
            and report.get("outstanding") == {}
            and report.get("quiescent") is True
        )
    producer, endpoint = report.get("producer"), report.get("endpoint")
    return not (
        not isinstance(producer, dict)
        or producer.get("running") != 1
        or not {
            "built",
            "encoded",
            "emitted",
            "buffered",
            "build_errors",
            "defer_errors",
            "request_errors",
            "deferred_frames",
            "placeholder_frames",
            "skipped_references",
            "rejected_audio",
        }.issubset(producer)
        or not isinstance(endpoint, dict)
        or endpoint.get("quarantined") != 0
        or not {"submitted", "sent", "authorized", "decoded", "received", "send_errors", "recv_errors"}.issubset(
            endpoint
        )
    )


def _verify_prewarm(native: Any, expected: str | None, prewarm: Any) -> None:
    # The declared binding must exist even in full mode. Whether a given
    # streaming placeholder includes a voice remains request-dependent.
    if prewarm is None:
        if expected is not None:
            raise ValueError("Missing declared rust_full prewarm payload processor")
    elif type(prewarm) is not native.PrewarmPolicy or prewarm.processor != expected:
        raise ValueError("Unsupported rust_full prewarm payload processor")


async def verify_rust_full_stages(pools: list[Any], *, local_stages: Sequence[Any] = ()) -> None:
    """Validate the resolved model graph and installed workers before admission."""
    if any(pool.stage_type == "diffusion" for pool in pools):
        from vllm_omni.worker.rust_diffusion import verify_diffusion_stages

        await verify_diffusion_stages(pools, local_stages)
        return
    native = _extension()
    digest = _digest(native)
    routes = []
    sources = []
    inputs = []
    requires_multimodal_data = []
    engine_hooks = native.engine_edge_counts()
    from vllm_omni.worker.rust_replicas import expected_replicas

    graph = verified_nodes(pools, local_stages=local_stages)
    groups = expected_replicas(native, pools, local_stages)
    identities: set[str] = set()
    for pool in pools:
        client = pool.stage_client
        processor = client.custom_process_input_func
        if processor is not None and type(processor) is not NativeInputProcessor:
            raise ValueError("rust_full requires a native stage input processor")
        if processor is not None and processor.engine_only is not (processor.path in engine_hooks):
            raise ValueError("rust_full input carrier does not match its declared transform")
        inputs.append(processor.path if processor is not None else None)
        requires_multimodal_data.append(bool(getattr(client, "requires_multimodal_data", False)))
        sources.append(list(client.engine_input_source or ()))
        route = _stage_route(native, pool.stage_vllm_config.model_config, graph)
        prewarm = getattr(client, "async_chunk_prewarm_payload_func", None)
        _verify_prewarm(native, route.prewarm, prewarm)
        routes.append(route)
    native.check_topology(routes, sources, inputs, requires_multimodal_data=requires_multimodal_data)
    if any(route.prompt_handoff is not None for route in routes):
        from vllm_omni.worker.rust_prompt import PromptStage
        from vllm_omni.worker.rust_request import check_request_ranks, request_edge

        for index, pool in enumerate(pools):
            config = pool.stage_vllm_config
            edge = request_edge(config)
            if (
                not isinstance(edge, PromptStage)
                or edge.route.stage != index
                or list(pool.live_replica_ids()) != [0]
                or (local_stages and local_stages[index].parallel_config.tensor_parallel_size != edge.width)
            ):
                raise RuntimeError("inconsistent engine-only text deployment")
            reports = await pool.collective_rpc(replica_id=0, method="get_omni_connector_coverage", timeout=30.0)
            check_request_ranks(edge, config, reports)
        return
    descriptions = []
    live_providers = []
    options: dict[int, dict[str, Any]] = {}
    edges: dict[tuple[int, int], tuple[str, bool | None, bool]] = {}
    for stage, pool in enumerate(pools):
        replicas = list(pool.live_replica_ids())
        route = routes[stage]
        model = pool.stage_vllm_config.model_config
        width = source_width(pool.stage_vllm_config, route)
        if local_stages and local_stages[stage].parallel_config.tensor_parallel_size != width:
            raise ValueError(f"rust_full TP width disagrees with the local stage {stage}")
        runtime_expected: tuple[int, str, str | None, bool | None] = (stage, _BACKEND, None, None)
        providers = {}
        if route.needs_transport:
            extra = _connector_extra(model, stage, route, width)
            options[stage] = extra
            route.validate_options(model, extra, options[route.inbound[0]] if route.inbound is not None else None)
            providers = describe_links(native, route, stage, extra)
            signature = (extra["wakeup_scope"], bool(extra.get("atomic_chunk_shm")), bool(model.async_chunk))
            # An atomic SHM link can be adjacent to a store link. Compare
            # each provider below without imposing a global SHM mode.
            deployment = (signature[0], None if "runtime_links" in extra else signature[1], signature[2])
            # Worker links agree at their two physical endpoints. Engine
            # bridges may change modes without sharing a transport.
            for edge in (route.inbound, route.outbound):
                if edge is not None and edges.setdefault(edge, deployment) != deployment:
                    raise RuntimeError(f"rust_full scope, mode or streaming mismatch at stage {stage}")
            runtime_expected = (stage, _BACKEND, *signature[:2])
        descriptions.append(providers)
        for replica in replicas:
            reports = await pool.collective_rpc(replica_id=replica, method="get_omni_connector_coverage", timeout=30.0)
            report = verify_sender_reports(reports, width, route, digest, runtime_expected, providers)
            check_provider_report(providers, report, stage)
            if groups is not None:
                groups[stage].add(native, replica, report, identities, tuple(len(group.clients) for group in groups))
                if width > 1:
                    from vllm_omni.worker.rust_mixed import check_bindings

                    check_bindings(reports, report["replica"])
            elif report.get("replica") is not None:
                raise RuntimeError(f"Unexpected replica coverage at stage {stage}")
            if replica == replicas[0]:
                live_providers.append(report["providers"])
            runtime = report.get("runtime")
            producer, endpoint = report.get("producer"), report.get("endpoint")
            probe = report.get("tripwires")
            if (
                not isinstance(runtime, (tuple, list))
                or tuple(runtime) != runtime_expected
                or report.get("extension_sha256") != digest
                or report.get("snapshot_abi") != 1
                or report.get("async_chunk") is not bool(model.async_chunk)
                or report.get("processor") != getattr(model, "custom_process_next_stage_input_func", None)
                or report.get("sink_bound") is not (width == 1)
                or report.get("owners") != route.owners()
                or not same_topology(report.get("topology"), route.topology())
                or report.get("policy_abi") != 1
                or not _valid_transport(report, route.needs_transport)
                or report.get("execution") != _execution(route, producer, endpoint)
                or not _valid_probe(probe)
            ):
                raise RuntimeError(f"Invalid rust_full runtime, ABI or owner report at stage {stage}")
    check_peer_links(descriptions)
    await authorize_ordered_peers(pools, live_providers)
    if groups is not None:
        for pool, group in zip(pools, groups, strict=True):
            group.check_membership(pool)
        for pool, group in zip(pools, groups, strict=True):
            pool._replica_group = group
    logger.info("Verified %d rust_full stages extension=%s", len(pools), digest)
