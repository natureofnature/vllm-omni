# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pass only resolved local model and hook identities into the Rust route checker."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from .config import ConnectorSpec, OmniTransferConfig
from .ordered import STORES

TOPOLOGY = "_rust_full_topology"
REPLICAS = "_rust_full_replicas"


def _get(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _untrusted(spec: Any) -> None:
    if isinstance(spec, Mapping) and (TOPOLOGY in spec or REPLICAS in spec):
        raise ValueError("rust_full topology is reserved for the resolved stage graph")
    extra = _get(spec, "extra")
    if isinstance(extra, Mapping) and (TOPOLOGY in extra or REPLICAS in extra):
        raise ValueError("rust_full topology cannot come from connector options")


def validate_declarations(named: Mapping[str, Any], stages: Sequence[Any]) -> None:
    """Check both ends before any connector constructor can collapse them."""
    for value in named.values():
        _untrusted(value)
    for stage in stages:
        _untrusted(stage)
        for group in (stage, _get(stage, "engine_args"), _get(stage, "connector_config")):
            for name in ("stage_connector_spec", "stage_connector_config", "stage_connector"):
                _untrusted(_get(group, name))
            for direction in ("input_connectors", "output_connectors"):
                edges = _get(group, direction)
                if isinstance(edges, Mapping):
                    for declaration in edges.values():
                        _untrusted(declaration)


def _local_node(stage: Any) -> dict[str, Any]:
    # Read the per-stage mode after applying the actual deploy overlay.
    # Neither provider details nor arbitrary model settings belong here.
    return {
        "stage": stage.stage_id,
        "model_stage": stage.model_stage,
        "worker_type": stage.worker_type,
        "async_chunk": bool(stage.connector_config.async_chunk),
        "session": stage.model_config.session_mode,
        "sources": list(stage.input_sources),
        "input": stage.custom_process_input_func,
        "processor": stage.custom_process_next_stage_input_func,
        "multimodal": bool(stage.requires_multimodal_data),
        "full": bool(stage.model_config.requires_full_payload_input),
        "downstream": bool(stage.model_config.has_downstream_stages),
    }


def attach_worker_graph(spec: dict[str, Any], config: dict[str, Any]) -> None:
    """Preserve validated identity through OmniEngineArgs without provider leakage."""
    if TOPOLOGY in spec:
        config[TOPOLOGY] = spec[TOPOLOGY]
        if config["extra"].get("role") == "none":
            config.pop("name", None)


def worker_graph(model: Any) -> list[dict[str, Any]] | None:
    spec = getattr(model, "stage_connector_config", None)
    return _get(spec, TOPOLOGY)


def _local_llm_graph(stages: Sequence[Any]) -> bool:
    if not stages or any(_get(node, "stage_type") == "diffusion" for node in stages):
        return False
    if any(_get(node, "stage_pipeline_config") is None for node in stages):
        raise ValueError("rust_full requires a resolved pipeline for every local LLM stage")
    return True


def verified_nodes(pools: Sequence[Any], *, local_stages: Sequence[Any] = ()) -> list[dict[str, Any]] | None:
    """Read engine-side input bindings independently of the worker projection."""
    models = [p.stage_vllm_config.model_config for p in pools]
    projections = [worker_graph(model) is not None for model in models]
    # Check the independently resolved local graph even when every model
    # config has lost its projection. A distributed launch has no such graph.
    local = _local_llm_graph(local_stages)
    if not local and not any(projections):
        return None
    if not all(projections):
        raise ValueError("rust_full requires a complete projection for every local stage")
    result = []
    for pool, model in zip(pools, models, strict=True):
        client = pool.stage_client
        result.append(
            {
                "stage": model.stage_id,
                "model_stage": model.model_stage,
                "worker_type": model.worker_type,
                "async_chunk": bool(model.async_chunk),
                "session": model.session_mode,
                "sources": list(client.engine_input_source or ()),
                "input": getattr(client.custom_process_input_func, "path", None),
                "processor": getattr(model, "custom_process_next_stage_input_func", None),
                "multimodal": bool(getattr(client, "requires_multimodal_data", False)),
                "full": bool(model.requires_full_payload_input),
                "downstream": bool(model.has_downstream_stages),
            }
        )
    if local and not same_topology([_local_node(stage) for stage in local_stages], result):
        raise ValueError("rust_full stage bindings do not match the resolved local graph")
    if any(not same_topology(worker_graph(model), result) for model in models):
        raise ValueError("rust_full engine metadata disagrees with the worker projection")
    return result


def same_topology(actual: Any, expected: Any) -> bool:
    # Equality on nested dictionaries otherwise equates False and stage ID 0.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


@dataclass(frozen=True)
class ResolvedEdges:
    """The native matcher classifies links before connector options are applied."""

    workers: tuple[tuple[int, int, bool], ...]
    logical: frozenset[tuple[str, str]]
    cache_only: bool = False
    hunyuan_tp2: bool = False
    store_cache: bool = False

    def checked_workers(
        self, connectors: Mapping[tuple[str, str], ConnectorSpec], *, complete: bool
    ) -> dict[tuple[str, str], ConnectorSpec]:
        workers = {(str(source), str(target)) for source, target, _ in self.workers}
        for edge, spec in connectors.items():
            _untrusted(spec)
            if "runtime_links" in spec.extra:
                raise ValueError("runtime_links is reserved for stage-local projection")
            store = spec.name in STORES
            experimental = "experimental_store_cache" in spec.extra
            if experimental and not (self.store_cache and store):
                raise ValueError("Experimental Store cache requires a TP1 Alpamayo2 or Bagel request edge")
            if edge not in self.logical:
                raise ValueError(f"Unexpected rust_full connector edge {edge}")
            if self.cache_only:
                from .ordered import SHM

                if spec.name == "MooncakeTransferEngineConnector" and self.hunyuan_tp2:
                    if spec.extra.get("protocol") != "tcp" or not spec.extra.get("paired_kv_layout"):
                        raise ValueError(
                            "Hunyuan KV provider requires the paired TCP profile. RDMA is unqualified in Rust"
                        )
                elif store and self.store_cache:
                    if not experimental:
                        raise ValueError("Store request edges require explicit experimental_store_cache limits")
                elif spec.name not in {SHM, "NixlConnector"}:
                    raise ValueError(f"Unsupported rust_full KV provider {spec.name!r} on a request route")
            if edge not in workers and spec.name != "SharedMemoryConnector":
                raise ValueError(f"rust_full transport-free edge {edge} cannot use an explicit store or device")
        missing = workers.difference(connectors)
        if (complete or self.cache_only) and missing:
            raise ValueError(f"Missing rust_full physical connectors for {sorted(missing)}")
        # An explicit SHM declaration can belong to a transport-free full
        # mode. It must not supply options or a role to a worker edge.
        return {edge: spec for edge, spec in connectors.items() if edge in workers}


def _request_node(stage: Any) -> dict[str, Any]:
    pipeline = stage.stage_pipeline_config
    kv = stage.connector_config.omni_kv_config or {}
    role = "diffusion" if stage.stage_type == "diffusion" else stage.worker_type
    return {
        **_local_node(stage),
        "worker_type": role,
        "width": stage.parallel_config.world_size,
        "tp": stage.parallel_config.tensor_parallel_size,
        "collector": stage.cfg_kv_collect_func,
        "send": kv.get("need_send_cache", False),
        "receive": kv.get("need_recv_cache", False),
        "per_sample": kv.get("per_sample_kv", False),
        "payload": bool(
            pipeline.stage_input_payload_keys
            or pipeline.stage_input_optional_payload_keys
            or pipeline.stage_output_payload_keys
        ),
    }


def request_graph(stages: Sequence[Any]) -> tuple[Any, list[dict[str, Any]]] | None:
    """Keep engine prompts and optional KV transfers independent of ordered worker links."""
    if len(stages) != 2 or _get(stages[0], "stage_type") != "llm" or _get(stages[1], "stage_type") != "diffusion":
        return None
    if not all(_get(s, "stage_pipeline_config") is not None for s in stages):
        return None
    nodes = [_request_node(stage) for stage in stages]
    edge = import_module("_omni_shm").RequestEdge.resolve(nodes)
    return (edge, nodes) if edge is not None else None


def diffusion_routes(stages: Sequence[Any]) -> list[Any]:
    """Resolve full worker and engine edges from the declared local model graph."""
    if len(stages) < 2 or any(_get(stage, "stage_pipeline_config") is None for stage in stages):
        raise ValueError("rust_full requires verified diffusion stage bindings before admission")
    native = import_module("_omni_shm")
    hooks = native.engine_edge_counts()
    routes = []
    for stage in stages:
        full = bool(stage.model_config.requires_full_payload_input)
        worker = stage.worker_type
        if stage.stage_type == "diffusion":
            worker = "diffusion"
            hook = stage.custom_process_input_func
            full = hook is not None and hook not in hooks
        routes.append(
            native.StageRoute(
                stage.stage_id,
                stage.model_stage,
                worker,
                bool(stage.connector_config.async_chunk),
                stage.custom_process_next_stage_input_func,
                requires_full_payload_input=full,
                has_downstream_stages=bool(stage.model_config.has_downstream_stages),
                session=stage.model_config.session_mode,
            )
        )
    native.check_topology(
        routes,
        [list(s.input_sources) for s in stages],
        [s.custom_process_input_func for s in stages],
        requires_multimodal_data=[bool(s.requires_multimodal_data) for s in stages],
    )
    return routes


def physical_edges(local_stages: Sequence[Any]) -> ResolvedEdges | None:
    """Resolve worker edges only when all local stage descriptions are available."""
    if len(local_stages) > 1 and any(_get(s, "stage_type") == "diffusion" for s in local_stages):
        # A mixed deployment may omit the default SHM provider on an
        # explicitly declared worker edge. A decoder-only prompt travels
        # via the engine and must not add a second worker connection.
        if not all(_get(stage, "stage_pipeline_config") is not None for stage in local_stages):
            return None
        if all(s.stage_type == "diffusion" for s in local_stages):
            return None
        validate_declarations({}, local_stages)
        if request := request_graph(local_stages):
            edge, _ = request
            return ResolvedEdges(
                ((0, 1, False),) if edge.cache else (),
                frozenset({("0", "1")}),
                cache_only=edge.cache,
                hunyuan_tp2=bool(getattr(edge, "hunyuan_tp2", False)),
                store_cache=bool(getattr(edge, "store_cache", False)),
            )
        routes = diffusion_routes(local_stages)
        workers = tuple(
            (source, target, False)
            for route in routes
            if route.worker_to_diffusion
            for source, target in [route.outbound]
        )
        logical = frozenset((str(src), str(s.stage_id)) for s in local_stages for src in s.input_sources)
        return ResolvedEdges(workers, logical)
    if not _local_llm_graph(local_stages) or len(local_stages) < 2:
        return None
    validate_declarations({}, local_stages)
    graph = [_local_node(node) for node in local_stages]
    workers = import_module("_omni_shm").StageRoute.physical_edges(graph)
    logical = frozenset((str(src), str(node["stage"])) for node in graph for src in node["sources"])
    return ResolvedEdges(tuple(workers), logical)


def worker_transfer(transfer: OmniTransferConfig | None, local_stages: Sequence[Any]) -> OmniTransferConfig | None:
    """Recheck caller-built or mutated transfers before any hook can select a peer."""
    edges = physical_edges(local_stages)
    if transfer is not None and os.environ.get("VLLM_OMNI_CONNECTOR_BACKEND") == "rust_full":
        from .ordered import PAIRED, READ

        # The callback and READ protocols require an ordered worker
        # handshake. A diffusion handle cannot confer these rights.
        diffusion = {str(_get(stage, "stage_id")) for stage in local_stages if _get(stage, "stage_type") == "diffusion"}
        for (source, target), spec in transfer.connectors.items():
            if edges is not None and edges.hunyuan_tp2 and spec.name in PAIRED:
                continue
            if spec.name in PAIRED | READ and (str(source) in diffusion or str(target) in diffusion):
                raise ValueError(f"Unsupported rust_full provider {spec.name!r} on a diffusion route")
    if edges is None:
        return None
    connectors = edges.checked_workers(transfer.connectors if transfer is not None else {}, complete=True)
    # KV configuration is resolved separately from the original transfer.
    # Never turn its provider into a second ordered endpoint.
    return OmniTransferConfig(connectors={} if edges.cache_only else connectors)


def verify_stage_hook(
    before: tuple[OmniTransferConfig, dict[str, Any]],
    selected: dict[str, Any],
    transfer: OmniTransferConfig | None,
    stages: Sequence[Any],
    hook_name: str | None,
) -> None:
    """The first-frame hook may change model flags, never provider selection."""
    _untrusted(selected)
    expected, initial = before
    if expected != worker_transfer(transfer, stages):
        raise ValueError("rust_full connector bindings changed during stage projection")

    def settings(spec: dict[str, Any]) -> dict[str, Any]:
        options = dict(spec.get("extra") or {})
        if hook_name == "vllm_omni.model_executor.models.qwen3_omni.codec_config.resolve_first_frame_connector_spec":
            options.pop("_first_frame_decoder_verified", None)
            options.pop("talker_first_audio", None)
        return {"name": spec.get("name"), "extra": options, "rank_mapping": spec.get("rank_mapping")}

    if not same_topology(settings(initial), settings(selected)):
        raise ValueError("rust_full connector settings changed during stage projection")


def _middle_send_options(transfer: OmniTransferConfig | None, stage: int, options: dict[str, Any]) -> None:
    """A middle worker has one set of model options, matching Python.

    Its incoming edge takes precedence for model settings such as
    codec_chunk_frames. Outbound settings govern its publication budget.
    Receive slots stay local to the inbound side. The direct SHM backend
    shares one scope and one publication mode across both directions.
    """
    if transfer is None or "runtime_links" in options:
        return
    incoming = transfer.connectors.get((str(stage - 1), str(stage)))
    outgoing = transfer.connectors.get((str(stage), str(stage + 1)))
    if incoming is None or outgoing is None:
        return
    if incoming.name != "SharedMemoryConnector" or outgoing.name != "SharedMemoryConnector":
        return
    if incoming.extra.get("wakeup_scope") != outgoing.extra.get("wakeup_scope") or bool(
        incoming.extra.get("atomic_chunk_shm")
    ) != bool(outgoing.extra.get("atomic_chunk_shm")):
        raise ValueError(f"rust_full cannot mix SHM scope or publication mode at stage {stage}")
    for key in ("rust_send_slots", "delivery_timeout_s", "max_send_retries"):
        if key in outgoing.extra:
            options[key] = outgoing.extra[key]
        else:
            options.pop(key, None)


def project_stage_topology(
    transfer: Any, spec: dict[str, Any], stage_id: int, stage: Any, local_stages: Sequence[Any]
) -> dict[str, Any]:
    """Attach the graph after provider selection and model spec hooks."""
    _untrusted(spec)
    for edge in (getattr(transfer, "connectors", None) or {}).values():
        _untrusted(edge)
    validate_declarations({}, (*local_stages, stage))
    if request := request_graph(local_stages):
        _, nodes = request
        if stage_id not in (0, 1) or stage is None or not same_topology(_request_node(stage), nodes[stage_id]):
            raise ValueError("rust_full request stage differs from its declared local edge")
        return {"extra": {"role": "none"}, TOPOLOGY: nodes}
    if _get(stage, "stage_type") == "diffusion" or any(
        _get(node, "stage_type") == "diffusion" for node in local_stages
    ):
        return spec

    if not local_stages:
        # Distributed heads do not have the remote peer's resolved mode.
        # Never infer non-adjacent edges or a session bridge from its index.
        sources = _get(stage, "input_sources")
        if (sources is not None and list(sources) != ([stage_id - 1] if stage_id else [])) or _get(
            _get(stage, "model_config"), "session_mode", "turn"
        ) != "turn":
            raise ValueError("rust_full requires resolved local peers for this topology")
        if spec.get("extra") is not None:
            _middle_send_options(transfer, stage_id, spec["extra"])
        return spec

    if not _local_llm_graph(local_stages) or len(local_stages) < 2 or stage is None:
        return spec

    nodes = [_local_node(node) for node in local_stages]
    if stage_id < 0 or stage_id >= len(nodes) or not same_topology(_local_node(stage), nodes[stage_id]):
        raise ValueError("rust_full stage does not match its local graph")
    role = import_module("_omni_shm").StageRoute.projected_role(nodes, stage_id)
    if role == "none":
        # An explicit SHM declaration may still exist when this mode uses
        # the orchestrator (for example full Higgs). There is no endpoint.
        if spec.get("name", "SharedMemoryConnector") != "SharedMemoryConnector":
            raise ValueError(f"rust_full transport-free stage {stage_id} cannot use an explicit store or device")
        return {"extra": {"role": "none"}, TOPOLOGY: nodes}
    extra = dict(spec.get("extra") or {})
    _middle_send_options(transfer, stage_id, extra)
    if extra.setdefault("role", role) != role:
        raise ValueError(f"rust_full connector direction disagrees with the topology at stage {stage_id}")
    return {**spec, "extra": extra, TOPOLOGY: nodes}
