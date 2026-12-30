# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind a local SHM stream to one verified EngineCore incarnation per stage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.utils.ordered import SHM
from vllm_omni.distributed.omni_connectors.utils.topology import REPLICAS, worker_graph

logger = init_logger(__name__)


def _projection(model: Any) -> Any:
    spec = getattr(model, "stage_connector_config", None)
    return spec.get(REPLICAS) if isinstance(spec, dict) else None


def _tp_width(stage: int, widths: tuple[int, ...], duplex: bool) -> int:
    return 4 if duplex and stage == 0 and widths == (1, 4, 1) else 1


def _validate(native: Any, config: Any, stage: int, widths: tuple[int, ...]) -> bool:
    from vllm_omni.engine.stage_init_utils import _stage_declares_cfg_pairs

    model = config.model_config
    if _stage_declares_cfg_pairs(model):
        raise ValueError(f"rust_full replica stage {stage} does not support CFG")
    spec = getattr(model, "stage_connector_config", None)
    if (
        not isinstance(spec, dict)
        or model.stage_id != stage
        or spec.get("name", SHM) != SHM
        or "runtime_links" in spec.get("extra", {})
        or REPLICAS in spec.get("extra", {})
        or any(type(n) is not int or n < 1 for n in widths)
        or any(
            getattr(config.parallel_config, axis, 1) != 1
            for axis in (
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
                "nnodes_within_dp",
            )
        )
    ):
        raise ValueError(f"rust_full replica stage {stage} requires local TP=PP=DP=1 workers with SHM")
    graph = worker_graph(model)
    if not isinstance(graph, list):
        raise ValueError("missing rust_full replica topology")
    duplex = native.ReplicaOwner.check_layout(graph, widths)
    width = config.parallel_config.tensor_parallel_size
    if type(width) is not int or width != _tp_width(stage, widths, duplex):
        raise ValueError(f"rust_full replica stage {stage} requires local TP=PP=DP=1 outside mixed MiniCPM")
    if width > 1:
        from vllm_omni.worker.rust_full import _stage_route
        from vllm_omni.worker.rust_sender import source_width

        if getattr(config.scheduler_config, "async_scheduling", None) is not False:
            raise ValueError("mixed source requires synchronous output and TP=PP=DP=1 on other workers")
        route = _stage_route(native, model, graph)
        if not route.duplex_language or route.needs_transport or source_width(config, route) != 4:
            raise ValueError("rust_full mixed stage 0 requires the engine-only duplex source")
    return duplex


def _project(config: Any, **fields: Any) -> Any:
    # Replica configurations normally share the logical stage configuration.
    # Never mutate the shared model, provider options or siblings in place.
    result = copy(config)
    model = result.model_config = copy(config.model_config)
    spec = model.stage_connector_config
    if REPLICAS in spec:
        raise ValueError("rust_full replica metadata is reserved for local stage plans")
    model.stage_connector_config = {**spec, REPLICAS: fields}
    return result


def preflight_duplex(config: Any, plugin: Any, widths: Sequence[int], client: Mapping[str, Any]) -> tuple[int, ...]:
    """Check explicit sticky placement against the resolved launch before workers start."""
    from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
    from vllm_omni.model_executor.models.realtime_venus.duplex import RealtimeVenusDuplexPlugin
    from vllm_omni.model_executor.models.sage_interaction.duplex.plugin import SageInteractionDuplexPlugin

    if type(plugin) not in (MiniCPMO45DuplexPlugin, RealtimeVenusDuplexPlugin, SageInteractionDuplexPlugin):
        raise ValueError("unsupported rust_full duplex replica plugin")
    if (
        plugin.supports_auxiliary_requests
        or not plugin.deployment_capabilities(max_sessions=config.max_sessions).supports_core_resumable_request
    ):
        raise ValueError("rust_full duplex replicas require a single resumable resource without auxiliary requests")
    if config.replica_policy != "least_sessions":
        raise ValueError(
            "rust_full duplex replicas require explicit replica_policy=least_sessions and max_sessions_per_replica"
        )
    DuplexReplicaPlacement(
        stage_replica_counts=widths,
        max_sessions_per_replica=config.max_sessions_per_replica,
        replica_groups=config.replica_groups,
        frontend_count=int(client.get("client_count", 1)),
        frontend_index=int(client.get("client_index", 0)),
    )
    return tuple(widths)


def prepare_replicas(
    plans: Sequence[Any],
    widths: tuple[int, ...],
    *,
    distributed: bool = False,
    duplex_layout: tuple[int, ...] | None = None,
) -> None:
    """Project launch-only identities before starting any local engines."""
    if all(n == 1 for n in widths):
        return
    if distributed or len(plans) != len(widths) or any(p.metadata.stage_type != "llm" for p in plans):
        raise ValueError("rust_full replicas require a complete local LLM graph")
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    from vllm_omni.worker.rust_full import _extension

    native = _extension()
    for stage, plan in enumerate(plans):
        if plan.stage_id != stage or len(plan.replicas) != widths[stage]:
            raise ValueError("incomplete rust_full replica stage")
        if getattr(plan.metadata, "prompt_expand_func", None) is not None:
            raise ValueError(f"rust_full replica stage {stage} cannot expand CFG requests")
        duplex = _validate(native, plan.stage_vllm_config, stage, widths)
        if (widths if duplex else None) != duplex_layout:
            raise ValueError("missing or mismatched rust_full duplex replica placement")
        for slot, replica in enumerate(plan.replicas):
            if replica.replica_id != slot or replica.num_replicas != widths[stage] or replica.launch_mode != "local":
                raise ValueError("invalid rust_full replica launch identity")
            executor = getattr(replica, "executor_class", None)
            expected_executor = (
                MultiprocExecutor
                if plan.stage_vllm_config.parallel_config.tensor_parallel_size > 1
                else UniProcExecutor
            )
            if not isinstance(executor, type) or not issubclass(executor, expected_executor):
                raise ValueError(f"rust_full replica stage {stage} requires {expected_executor.__name__}")
            if _validate(native, replica.stage_vllm_config, stage, widths) != duplex:
                raise ValueError("inconsistent rust_full replica session mode")
    for stage, plan in enumerate(plans):
        expected = tuple(uuid4().hex for _ in range(widths[stage]))
        plan.stage_vllm_config = _project(plan.stage_vllm_config, widths=widths, expected=expected)
        for i, replica in enumerate(plan.replicas):
            replica.stage_vllm_config = _project(
                replica.stage_vllm_config, widths=widths, replica=i, enrollment=expected[i]
            )


class LanguagePayloadError(ValueError):
    """A connector payload was supplied to an engine-only language stage."""


def _section(key: Any) -> str | None:
    # Serialized and flat payloads are unflattened at the first dot. A
    # cached update can also use a (section, qualifier) pair directly.
    if isinstance(key, tuple) and len(key) == 2:
        key = key[0]
    return key.partition(".")[0] if isinstance(key, str) else None


def validate_language_metadata(info: Any, *, reserved: bool = True) -> None:
    """Check the same additional information on ingress, registration and cached updates."""
    if info is None:
        return
    from vllm_omni.data_entry_keys import ASYNC_CHUNK_PREWARM_NS, RETURN_STAGE_PAYLOAD_KEY
    from vllm_omni.engine import AdditionalInformationPayload

    serialized = isinstance(info, AdditionalInformationPayload)
    tags = info.entries if serialized else info
    if not isinstance(tags, dict):
        raise LanguagePayloadError("invalid duplex language additional information")
    for key, entry in tags.items():
        section = _section(key)
        if reserved and section == "duplex":
            raise ValueError("additional information cannot supply reserved duplex state")
        if section == RETURN_STAGE_PAYLOAD_KEY:
            # The frontend writes False even for requests without a worker
            # transfer. Do not coerce media tensors to a scalar here.
            flag = getattr(entry, "scalar_data", None) if serialized else entry
            if key == RETURN_STAGE_PAYLOAD_KEY and type(flag) in (bool, int) and not flag:
                continue
        elif section not in (ASYNC_CHUNK_PREWARM_NS, "_stage_payload_transfer"):
            continue
        raise LanguagePayloadError("duplex language input cannot own worker payloads")


def validate_language_request(owner: Any, request: Any, *, worker_id: str | None = None) -> None:
    """Validate the complete append envelope before scheduling and again on the runner."""
    validate_language_metadata(getattr(request, "additional_information", None), reserved=owner is not None)
    buffer = getattr(request, "model_intermediate_buffer", None)
    if isinstance(buffer, dict) and any(_section(k) == "duplex" for k in buffer if k != "duplex"):
        raise ValueError("model input cannot shadow reserved duplex state")
    if getattr(request, "payload_sender_info", None) is not None or (
        buffer is not None
        and (not isinstance(buffer, dict) or buffer.keys() - {"request_id", "global_request_id", "duplex"})
    ):
        raise LanguagePayloadError("duplex language input cannot own worker payloads")
    if owner is None:
        return
    key = worker_id if worker_id is not None else request.request_id
    fields = owner.resource(key)
    duplex = buffer.get("duplex") if isinstance(buffer, dict) else None
    if fields is None:
        if isinstance(buffer, dict) and "duplex" in buffer:
            raise ValueError("ordinary turn cannot carry a duplex append")
    elif (
        not isinstance(buffer, dict)
        or not isinstance(duplex, dict)
        or buffer.get("request_id", key.partition(".")[2]) != key.partition(".")[2]
        or duplex.get("session_id") != fields.session_id
        or type(duplex.get("epoch")) is not int
        or duplex["epoch"] != fields.epoch
    ):
        raise ValueError("native duplex append does not match its admitted resource")


def check_launch(model: Any, stage: int | None, replica: int) -> None:
    """Match the launcher's actual process slot before allocating model resources."""
    slot = _projection(model)
    if slot is not None and (
        not isinstance(slot, dict)
        or model.stage_id != stage
        or type(replica) is not int
        or slot.get("replica") != replica
    ):
        raise ValueError("rust_full replica assignment disagrees with the process slot")


def worker_owner(native: Any, config: Any, model: Any, *, follower: bool = False) -> Any:
    slot = _projection(model)
    if slot is None:
        return None
    if not isinstance(slot, dict) or set(slot) != {"widths", "replica", "enrollment"}:
        raise ValueError("invalid rust_full replica projection")
    widths = tuple(slot["widths"])
    stage, index = model.stage_id, slot["replica"]
    duplex = _validate(native, config, stage, widths)
    if (
        type(index) is not int
        or not 0 <= stage < len(widths)
        or not 0 <= index < widths[stage]
        or slot != _projection(config.model_config)
    ):
        raise ValueError("invalid rust_full replica slot")
    if follower:
        if config.parallel_config.tensor_parallel_size != 4:
            raise ValueError("invalid rust_full replica follower")
        return None
    return native.ReplicaOwner(stage, index, slot["enrollment"], uuid4().hex, widths, duplex=duplex)


def expected_replicas(native: Any, pools: Sequence[Any], local_stages: Sequence[Any]) -> list[ReplicaGroup] | None:
    """Verify independently resolved widths, complete local membership and projected slots."""
    slots = [_projection(pool.stage_vllm_config.model_config) for pool in pools]
    live = [tuple(pool.live_replica_ids()) for pool in pools]
    widths = tuple(getattr(getattr(stage, "runtime_config", None), "num_replicas", 1) for stage in local_stages)
    if not any(s is not None for s in slots) and all(n == 1 for n in widths):
        if any(len(ids) != 1 or getattr(pool, "num_replicas", 1) != 1 for pool, ids in zip(pools, live, strict=True)):
            raise ValueError("rust_full requires a dedicated local worker per stage or a verified replica layout")
        return None
    if len(widths) != len(pools) or all(n == 1 for n in widths):
        raise ValueError("missing independently resolved rust_full replica widths")
    groups = []
    for stage, pool in enumerate(pools):
        width, slot = widths[stage], slots[stage]
        duplex = _validate(native, pool.stage_vllm_config, stage, widths)
        if (
            not isinstance(slot, dict)
            or set(slot) != {"widths", "expected"}
            or tuple(slot["widths"]) != widths
            or len(slot["expected"]) != width
            or live[stage] != tuple(range(width))
            or getattr(pool, "num_replicas", None) != width
            or len(pool.clients) != width
            or any(client is None for client in pool.clients)
            or getattr(pool, "is_distributed", False)
        ):
            raise ValueError(f"incomplete or invalid rust_full replica table at stage {stage}")
        groups.append(ReplicaGroup(stage, tuple(slot["expected"]), tuple(pool.clients), duplex))
    return groups


@dataclass(eq=False, slots=True)
class Admission:
    request: str
    owner: Any
    streams: tuple[Any, ...]
    processors: dict[str, str]
    closing: bool = False
    # Retain partial OP results until the controller settles every peer.
    abort_outputs: tuple[Any, ...] | None = None

    @property
    def aborted(self) -> bool:
        return self.abort_outputs is not None


class ReplicaGroup:
    """Verified peer incarnations and the WorkerStream objects admitted to each."""

    def __init__(self, stage: int, expected: tuple[str, ...], clients: tuple[Any, ...], duplex: bool):
        self.stage = stage
        self.duplex = duplex
        self.expected = expected
        self.clients = clients
        self.owners: list[Any] = []
        self.active: dict[str, Admission] = {}
        self.by_wire: dict[str, Admission] = {}
        self.dropped_outputs = 0
        self.misrouted_outputs = 0

    def add(self, native: Any, index: int, report: dict[str, Any], seen: set[str], widths: tuple[int, ...]) -> None:
        evidence = report.get("replica")
        if (
            not isinstance(evidence, (list, tuple))
            or len(evidence) != 5
            or type(evidence[0]) is not int
            or type(evidence[1]) is not int
            or tuple(evidence[:3]) != (self.stage, index, self.expected[index])
            or not isinstance(evidence[3], str)
            or not isinstance(evidence[4], (list, tuple))
            or tuple(evidence[4]) != widths
            or any(type(n) is not int for n in evidence[4])
            or index != len(self.owners)
            or evidence[2] in seen
            or evidence[3] in seen
            or type(report.get("rank")) is not int
            or report["rank"] != 0
            or type(report.get("tp_size")) is not int
            or report["tp_size"] != _tp_width(self.stage, widths, self.duplex)
        ):
            raise RuntimeError(f"invalid rust_full replica report at stage {self.stage} slot {index}")
        self.owners.append(native.ReplicaOwner(*evidence, duplex=self.duplex))
        seen.update(evidence[2:4])

    def check_membership(self, pool: Any) -> None:
        incumbent = getattr(pool, "_replica_group", None)
        if (
            (incumbent is not None and incumbent.active)
            or len(self.owners) != len(self.clients)
            or tuple(pool.live_replica_ids()) != tuple(range(len(self.clients)))
            or len(pool.clients) != len(self.clients)
            or any(actual is not original for actual, original in zip(pool.clients, self.clients, strict=True))
        ):
            raise RuntimeError(f"rust_full stage {self.stage} membership changed during verification")

    def check_client(self, pool: Any, replica: int) -> None:
        if (
            type(replica) is not int
            or not 0 <= replica < len(self.clients)
            or replica >= len(pool.clients)
            or pool.clients[replica] is not self.clients[replica]
            or not pool.is_replica_available(replica)
        ):
            from vllm_omni.engine.stage_pool import StageUnavailableError

            raise StageUnavailableError(f"rust_full stage {self.stage} replica {replica} lost its verified worker")

    def preflight(self, request: str, streams: tuple[Any, ...]) -> None:
        wires = {s.wire for s in streams}
        if (
            request in self.active
            or not streams
            or len(wires) != len(streams)
            or any(s.suffix for s in streams)
            or (
                any(s.admission.session is not None for s in streams)
                and (not self.duplex or len(streams) != 1 or streams[0].sample != 0 or streams[0].owner != request)
            )
            or not self.by_wire.keys().isdisjoint(wires)
            or any(s.admission.closed or self.stage in s.admission.bound for s in streams)
        ):
            raise ValueError(f"rust_full stage {self.stage} cannot reassign an admitted or retired stream")

    def bind(self, pool: Any, request: str, streams: tuple[Any, ...], replica: int, requests: Sequence[Any]) -> None:
        self.preflight(request, streams)
        self.check_client(pool, replica)
        if (session := streams[0].admission.session) is not None and not session.owns(self.stage, replica):
            raise ValueError("missing or stale rust_full session reservation")
        processors = {
            s.worker_id(self.stage, duplex=self.duplex): r.request_id for s, r in zip(streams, requests, strict=True)
        }
        if len(set(processors.values())) != len(streams):
            raise ValueError("duplicate replica processor ID")
        entry = Admission(request, self.owners[replica], streams, processors)
        for stream in streams:
            stream.admission.bound.add(self.stage)
            self.by_wire[stream.wire] = entry
        self.active[request] = entry

    def retire(self, request: str) -> None:
        entry = self.active.pop(request, None)
        if entry is not None:
            for stream in entry.streams:
                del self.by_wire[stream.wire]

    def matches(self, request: str, streams: tuple[Any, ...]) -> bool:
        current = self.active.get(request)
        return (
            current is not None
            and len(streams) == len(current.streams)
            and all(s is expected for s, expected in zip(streams, current.streams, strict=True))
        )

    def owner(self, pool: Any, request: str, streams: tuple[Any, ...] | None = None) -> Any:
        if request not in self.active or (streams is not None and not self.matches(request, streams)):
            raise ValueError("missing or stale rust_full replica admission")
        entry = self.active[request]
        self.check_client(pool, entry.owner.replica)
        if (
            entry.closing
            or any(s.admission.closed for s in entry.streams)
            or (
                (session := entry.streams[0].admission.session) is not None
                and not session.owns(self.stage, entry.owner.replica)
            )
            or pool.get_bound_replica_id(request) != entry.owner.replica
        ):
            raise ValueError("retired or misrouted rust_full replica admission")
        return entry.owner

    def live(self, pool: Any, entry: Admission) -> bool:
        replica = entry.owner.replica
        return (
            self.active.get(entry.request) is entry
            and not entry.closing
            and not any(s.admission.closed for s in entry.streams)
            and ((session := entry.streams[0].admission.session) is None or session.owns(self.stage, replica))
            and replica < len(pool.clients)
            and pool.clients[replica] is self.clients[replica]
            and pool.get_bound_replica_id(entry.request) == replica
            and pool.is_replica_available(replica)
        )

    def lookup(self, worker_id: str) -> Admission | None:
        wire = worker_id.partition(".")[0] if self.duplex and self.stage == 0 else worker_id
        entry = self.by_wire.get(wire)
        return entry if entry is not None and worker_id in entry.processors else None

    def root(self, pool: Any, wire: str) -> str | None:
        entry = self.lookup(wire)
        return entry.request if entry is not None and self.live(pool, entry) else None

    def accept(self, pool: Any, replica: int, raw: Any) -> ReplicaPoll:
        return ReplicaPoll(self, pool, replica, raw)

    async def submit(self, pool: Any, request: str, wire: Any) -> None:
        entry = self.active[request]
        client = self.clients[entry.owner.replica]
        worker_id = wire.request_id
        try:
            await client.add_request_async(wire)
            self.owner(pool, request, entry.streams)
        except BaseException:
            # Abort may have overtaken a suspended ADD, or the client may
            # have accepted it before reporting a failure. Only the captured
            # client and worker ID can belong to this operation.
            if not self.live(pool, entry):
                try:
                    await client.abort_requests_async([worker_id])
                except Exception:
                    logger.warning(
                        "Failed to withdraw a stale ADD on stage %s replica %s",
                        self.stage,
                        entry.owner.replica,
                        exc_info=True,
                    )
            raise

    def abort(self, request: str) -> int | None:
        current = self.active.get(request)
        if current is None or current.aborted:
            return None
        current.closing = True
        return current.owner.replica


class ReplicaPoll:
    """Per-poll owner snapshot, retained across engine and watermark awaits."""

    def __init__(self, group: ReplicaGroup, pool: Any, replica: int, raw: Any) -> None:
        self.group = group
        self.replica = replica
        self.pool = pool
        self.admissions: dict[str, Admission] = {}
        self.worker_ids: dict[str, str] = {}
        self.processor_ids: dict[str, str] = {}
        outputs = []
        finished = getattr(raw, "finished_requests", None)
        observed = set()
        for item in raw.outputs:
            if finished:
                observed.add(item.request_id)
            wire = item.request_id
            processor = self._resolve(wire)
            if processor is None:
                continue
            # A model's global KV transfer identity is independent of its
            # local worker ID. Rewrite only echoes of the exact current ID.
            params = getattr(item, "kv_transfer_params", None)
            if isinstance(params, dict):
                for key in ("request_id", "req_id", "remote_request_id"):
                    if isinstance(params.get(key), str) and params[key] == wire:
                        params[key] = processor
            item.request_id = processor
            outputs.append(item)
        raw.outputs = outputs
        if finished:
            for wire in finished - observed:
                self._resolve(wire)
            raw.finished_requests = {self.processor_ids[wire] for wire in finished if wire in self.processor_ids}

    def _resolve(self, wire: str) -> str | None:
        entry = self.group.lookup(wire)
        if entry is None or not self.group.live(self.pool, entry):
            self.group.dropped_outputs += 1
            return None
        if entry.owner.replica != self.replica:
            self.group.misrouted_outputs += 1
            logger.error("Ignoring a misrouted rust_full output on stage %s replica %s", self.group.stage, self.replica)
            return None
        processor = entry.processors[wire]
        self.admissions[entry.request] = self.admissions[processor] = entry
        self.worker_ids[processor] = wire
        self.processor_ids[wire] = processor
        return processor

    def live(self, key: str) -> bool:
        entry = self.admissions.get(key)
        return entry is not None and self.group.live(self.pool, entry)

    def retain(self, raw: Any) -> None:
        surviving = [eco for eco in raw.outputs if self.live(eco.request_id)]
        self.group.dropped_outputs += len(raw.outputs) - len(surviving)
        raw.outputs = surviving
        if getattr(raw, "finished_requests", None):
            raw.finished_requests = {k for k in raw.finished_requests if self.live(k)}

    def hold(self, output: Any) -> Any:
        # First-frame accumulation can resume on another poll or stage.
        # Its next resolver must see a wire UUID, never a reusable OP ID.
        saved = copy(output)
        saved.request_id = self.worker_ids[output.request_id]
        return saved

    def results(self, outputs: list[Any]) -> ProcessedOutputs:
        return ProcessedOutputs(outputs, self)

    def terminal(self, request: str) -> str:
        return next(iter(self.admissions[request].processors))

    def abort_ids(self, processor_ids: list[str]) -> list[str]:
        result = set()
        for key in processor_ids:
            if self.live(key):
                if key in self.worker_ids:
                    result.add(self.worker_ids[key])
                else:
                    result.update(self.admissions[key].processors)
        return list(result)


class ProcessedOutputs(list[Any]):
    """The engine can await while routing a sibling from this same poll."""

    def __init__(self, outputs: list[Any], poll: ReplicaPoll):
        super().__init__(out for out in outputs if poll.live(out.request_id))
        self.replica_poll = poll
