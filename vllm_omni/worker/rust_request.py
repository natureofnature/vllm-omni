# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Admission and ownership checks for engine-only AR prompt edges."""

from __future__ import annotations

import sys
from typing import Any

from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id
from vllm_omni.distributed.omni_connectors.utils.topology import same_topology, worker_graph
from vllm_omni.worker.rust_full import _digest, _extension, enabled
from vllm_omni.worker.rust_sender import local_tp_rank


def request_edge(config: Any) -> Any:
    """Match the resolved graph and the local model independently of the controller."""
    model = getattr(config, "model_config", None)
    if model is None:
        return None
    graph = worker_graph(model)
    if not graph or "collector" not in graph[-1]:
        return None
    edge = _extension().RequestEdge.resolve(graph)
    if edge is None:
        raise ValueError("Missing registered native request edge")
    spec = model.stage_connector_config
    kv = getattr(model, "omni_kv_config", None) or {}
    if (
        sys.platform != "linux"
        or model.stage_id != 0
        or model.worker_type != "ar"
        or model.model_stage != edge.source
        or model.async_chunk
        or not model.has_downstream_stages
        or model.requires_full_payload_input
        or getattr(model, "custom_process_next_stage_input_func", None) is not None
        or getattr(model, "session_mode", "turn") != "turn"
        or config.parallel_config.tensor_parallel_size != edge.source_tp
        or (
            edge.image_priors
            and (config.scheduler_config.max_num_seqs != 1 or config.cache_config.enable_prefix_caching)
        )
        or getattr(config, "kv_transfer_config", None) is not None
        or spec.get("name") is not None
        or not same_topology(spec.get("extra"), {"role": "none", "stage_id": 0})
        or kv.get("need_send_cache", False) is not False
        or kv.get("need_recv_cache", False) is not False
        or kv.get("per_sample_kv", False) is not False
        or kv.get("connector_config") is not None
    ):
        raise ValueError("AR worker does not match its native request edge")
    return edge


def _header(edge: Any, rank: int, native: Any) -> dict[str, Any]:
    return {
        "runtime": (0, "rust_full", None, None),
        "stage": 0,
        "model_stage": edge.source,
        "rank": rank,
        "size": edge.source_tp,
        "replica_id": 0,
        "processor": edge.processor,
        "edge": edge.signature,
        "extension_sha256": _digest(native),
        "policy_abi": native.POLICY_API_VERSION,
        "snapshot_abi": native.SNAPSHOT_API_VERSION,
        "pumps": 0,
        "endpoint": None,
        "snapshot": "rust",
        "image_priors": edge.image_priors,
    }


def request_coverage(runner: Any) -> dict[str, Any]:
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _snapshot_backend

    native = _extension()
    edge = runner._native_request_edge
    config = runner.vllm_config
    rank, width = local_tp_rank(config.parallel_config)
    if (
        not enabled()
        or not isinstance(runner, OmniARModelRunner)
        or type(edge) is not native.RequestEdge
        or runner._omni_data_plane is not None
        or _snapshot_backend(runner) is not native
        or width != edge.source_tp
        or get_omni_replica_id() != 0
        or getattr(runner, "kv_transfer_manager", None) is not None
    ):
        raise RuntimeError("Invalid native AR request ownership")
    if edge.image_priors:
        images = getattr(runner, "_native_glm_images", None)
        if type(images) is not native.GlmImagePriors or runner.get_model()._native_glm_images is not images:
            raise RuntimeError("Missing native image prior owner")
    return _header(edge, rank, native)


def _request_report(worker: Any) -> dict[str, Any]:
    runner = getattr(worker, "worker", worker).model_runner
    edge = runner._native_request_edge
    if edge.image_priors and getattr(runner, "_native_glm_images", None) is None:
        model = runner.get_model()
        images = edge.new_image_priors()
        model.bind_glm_image_priors(images)
        runner._native_glm_images = images
    return request_coverage(runner)


def check_request_ranks(edge: Any, config: Any, reports: Any) -> None:
    native = _extension()
    resolved = request_edge(config)
    if resolved is None or edge.signature != resolved.signature:
        raise RuntimeError("Mismatched AR request edge")
    if not isinstance(reports, list) or len(reports) != edge.source_tp:
        raise RuntimeError("Incomplete AR request rank reports")
    pending = set(range(edge.source_tp))
    for row in reports:
        rank = row.get("rank") if isinstance(row, dict) else None
        if type(rank) is not int or rank not in pending:
            raise RuntimeError("Invalid or duplicate AR request rank")
        pending.remove(rank)
        if not same_topology(_header(edge, rank, native), row):
            raise RuntimeError(f"AR request owner disagrees with stage 0 rank {rank}")


def bind_request_ranks(executor: Any, edge: Any) -> None:
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    if isinstance(executor, MultiprocExecutor):
        if (
            executor.world_size != edge.source_tp
            or executor.local_world_size != edge.source_tp
            or executor.output_rank != 0
        ):
            raise RuntimeError("Native request edges require local TP with output rank zero")
    elif not isinstance(executor, UniProcExecutor) or edge.source_tp != 1:
        raise RuntimeError("Native request edges require a local executor")
    reports = executor.collective_rpc(_request_report, timeout=45)
    check_request_ranks(edge, executor.vllm_config, reports)
