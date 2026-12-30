# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Admission and ownership checks for AR prompts and optional KV prefixes."""

from __future__ import annotations

import sys
from functools import partial
from typing import Any

from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id
from vllm_omni.distributed.omni_connectors.utils.ordered import STORES
from vllm_omni.distributed.omni_connectors.utils.topology import same_topology, worker_graph
from vllm_omni.worker.rust_full import _digest, _extension, enabled
from vllm_omni.worker.rust_prompt import PromptStage, check_prompt_ranks, prompt_coverage, prompt_stage
from vllm_omni.worker.rust_sender import bind_output_role, local_tp_rank

logger = init_logger(__name__)


def request_edge(config: Any) -> Any:
    """Match the resolved graph and the local model independently of the controller."""
    model = getattr(config, "model_config", None)
    if model is None:
        return None
    graph = worker_graph(model)
    if not graph:
        return None
    if "collector" not in graph[-1]:
        return prompt_stage(config, graph)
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
        or kv.get("need_send_cache", False) is not edge.cache
        or kv.get("need_recv_cache", False) is not False
        or kv.get("per_sample_kv", False) is not edge.per_sample
        or (kv.get("connector_config") is not None) != edge.cache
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
        "provider_abi": native.RUNTIME_PROVIDER_API_VERSION,
        "cache_abi": native.KV_TRANSFER_API_VERSION,
    }


def request_coverage(runner: Any) -> dict[str, Any]:
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _snapshot_backend

    native = _extension()
    edge = runner._native_request_edge
    if isinstance(edge, PromptStage):
        return prompt_coverage(runner, edge, native)
    config = runner.vllm_config
    rank, width = local_tp_rank(config.parallel_config)
    manager = getattr(runner, "kv_transfer_manager", None)
    if (
        not enabled()
        or not isinstance(runner, OmniARModelRunner)
        or type(edge) is not native.RequestEdge
        or (edge.cache and type(manager) is not native.KVTransfer)
        or (not edge.cache and manager is not None)
        or runner._omni_data_plane is not None
        or _snapshot_backend(runner) is not native
        or width != edge.source_tp
        or get_omni_replica_id() != 0
    ):
        raise RuntimeError("Invalid native AR request ownership")
    if edge.image_priors:
        images = getattr(runner, "_native_glm_images", None)
        if type(images) is not native.GlmImagePriors or runner.get_model()._native_glm_images is not images:
            raise RuntimeError("Missing native image prior owner")
    cache = manager.request_report() if manager is not None else None
    return dict(_header(edge, rank, native), cache=cache)


def _request_report(worker: Any, *, output_rank: int | None = None) -> dict[str, Any]:
    runner = getattr(worker, "worker", worker).model_runner
    edge = runner._native_request_edge
    if isinstance(edge, PromptStage) and output_rank is not None:
        bind_output_role(runner, output_rank)
    if edge.cache:
        runner._ensure_kv_transfer_manager()
    if edge.image_priors and getattr(runner, "_native_glm_images", None) is None:
        model = runner.get_model()
        images = edge.new_image_priors()
        model.bind_glm_image_priors(images)
        runner._native_glm_images = images
    return request_coverage(runner)


def _retire(worker: Any) -> None:
    runner = getattr(worker, "worker", worker).model_runner
    manager = getattr(runner, "kv_transfer_manager", None)
    if type(manager) is _extension().KVTransfer:
        manager.close()


def _cache_report(edge: Any, config: dict[str, Any], report: Any, stage: int, rank: int) -> str | None:
    spec = config.get("connector_config") or {}
    if not edge.cache:
        if report is not None or spec:
            raise RuntimeError("Unexpected cache endpoint on a prompt-only edge")
        return None
    if not isinstance(report, dict):
        raise RuntimeError("Missing native request KV rank")
    identity = report.get("identity")
    expected = {
        "source": 0,
        "target": 1,
        "edge": edge.signature,
        "stage": stage,
        "rank": rank,
        "source_tp": edge.source_tp,
        "target_tp": edge.target_tp,
        "role": "receiver" if stage else "sender",
        "send": stage == 0,
        "receive": stage == 1,
        "collector": stage == 1 and edge.collector is not None,
        "scope": spec.get("wakeup_scope"),
        "provider": spec.get("type"),
        "identity": identity,
    }
    if stage == 0 and expected["provider"] == "NixlConnector":
        contact = report.get("contact")
        if not isinstance(contact, dict) or set(contact) != {"host", "zmq_port"}:
            raise RuntimeError("Missing bound NIXL KV sender")
        expected["contact"] = contact
    if expected["provider"] in STORES:
        info = report.get("store")
        projected, profile, ttl = _extension().KVTransfer._store_cache_declaration(config, stage)
        nonce = info.get("incarnation") if isinstance(info, dict) else None
        if (
            not edge.store_cache
            or identity != projected
            or not isinstance(nonce, str)
            or len(nonce) != 32
            or any(c not in "0123456789abcdef" for c in nonce)
        ):
            raise RuntimeError("Store cache rank disagrees with its declared profile")
        expected["store"] = {"profile": profile, "incarnation": nonce, "ttl_ms": ttl}
    if expected["provider"] == "MooncakeTransferEngineConnector":
        contact = report.get("contact")
        projected, host, port = _extension().KVTransfer._cache_pair_declaration(config, stage, rank)
        if (
            not edge.hunyuan_tp2
            or identity != projected
            or not isinstance(contact, dict)
            or set(contact) != {"host", "zmq_port", "incarnation"}
            or contact["host"] != host
            or type(contact["zmq_port"]) is not int
            or contact["zmq_port"] != port
            or not isinstance(contact["incarnation"], str)
            or len(contact["incarnation"]) != 32
        ):
            raise RuntimeError("Paired cache owner disagrees with its declared profile")
        expected["contact"] = contact
    if (
        not expected["scope"]
        or not isinstance(identity, str)
        or len(identity) != 64
        or any(c not in "0123456789abcdef" for c in identity)
        or not same_topology(expected, report)
    ):
        raise RuntimeError("Conflicting native request KV report")
    return identity


def check_request_ranks(edge: Any, config: Any, reports: Any) -> list[dict[str, Any]]:
    native = _extension()
    resolved = request_edge(config)
    if isinstance(edge, PromptStage):
        if not isinstance(resolved, PromptStage):
            raise RuntimeError("Mismatched text prompt binding")
        return check_prompt_ranks(resolved, reports, native)
    if resolved is None or edge.signature != resolved.signature:
        raise RuntimeError("Mismatched AR request edge")
    if not isinstance(reports, list) or len(reports) != edge.source_tp:
        raise RuntimeError("Incomplete AR request rank reports")
    kv = getattr(config.model_config, "omni_kv_config", None) or {}
    pending = set(range(edge.source_tp))
    for row in reports:
        rank = row.get("rank") if isinstance(row, dict) else None
        if type(rank) is not int or rank not in pending:
            raise RuntimeError("Invalid or duplicate AR request rank")
        pending.remove(rank)
        if not same_topology(dict(_header(edge, rank, native), cache=row.get("cache")), row):
            raise RuntimeError(f"AR request owner disagrees with stage 0 rank {rank}")
        _cache_report(edge, kv, row["cache"], 0, rank)
    return sorted(reports, key=lambda row: row["rank"])


def bind_request_ranks(executor: Any, edge: Any) -> None:
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    width = edge.width if isinstance(edge, PromptStage) else edge.source_tp
    output_rank = 0
    if isinstance(executor, MultiprocExecutor):
        output_rank = executor.output_rank
        if (
            executor.world_size != width
            or executor.local_world_size != width
            or type(output_rank) is not int
            or output_rank != 0
        ):
            raise RuntimeError("Native request edges require local TP with output rank zero")
    elif not isinstance(executor, UniProcExecutor) or width != 1:
        raise RuntimeError("Native request edges require a local executor")
    try:
        report = partial(_request_report, output_rank=output_rank) if isinstance(edge, PromptStage) else _request_report
        reports = executor.collective_rpc(report, timeout=45)
        check_request_ranks(edge, executor.vllm_config, reports)
    except BaseException:
        if edge.cache:
            try:
                executor.collective_rpc(_retire, timeout=15)
            except Exception:
                logger.warning("Unable to retire native KV after request binding failed", exc_info=True)
        raise


def authorize_rank(runner: Any, peers: list[dict[str, Any]]) -> int:
    """Keep the startup challenge inside the verified native session."""
    manager = getattr(runner, "kv_transfer_manager", None)
    if type(manager) is not _extension().KVTransfer:
        raise RuntimeError("Missing paired KV rank")
    return manager.authorize_cache_pair(peers)


async def authorize_cache_pairs(
    source: Any, target: Any, senders: list[dict[str, Any]], receivers: list[dict[str, Any]]
) -> tuple[str, str, str, int] | None:
    """Pin all live ranks before publishing the request binding."""
    rows = [row["cache"] for row in senders + receivers]
    store = None
    if rows and rows[0]["provider"] in STORES:
        if len(senders) != 1 or len(receivers) != 1:
            raise RuntimeError("Store cache requires two local owners")
        left, right = (row["store"] for row in rows)
        if left["profile"] != right["profile"] or left["incarnation"] == right["incarnation"]:
            raise RuntimeError("Store cache owners disagree or share an incarnation")
        store = (left["profile"], left["incarnation"], right["incarnation"], left["ttl_ms"])
    elif (
        len(rows) != 4
        or len({row["contact"]["zmq_port"] for row in rows}) != 4
        or len({row["contact"]["incarnation"] for row in rows}) != 4
    ):
        raise RuntimeError("Expected four distinct cache owners")
    for pool, peers in ((source, receivers), (target, senders)):
        reply = await pool.collective_rpc(
            replica_id=0, method="authorize_native_cache_pair", args=([r["cache"] for r in peers],), timeout=30.0
        )
        ranks = [0] if store else [0, 1]
        expected: list[Any]
        if pool is source:
            expected = list(ranks)
        else:
            expected = [{"cache_ranks": ranks}]
        if not same_topology(reply, expected):
            raise RuntimeError("Incomplete paired cache activation")
    return store


def verify_request(
    edge: Any,
    source: Any,
    source_stage: Any,
    target: Any,
    senders: list[dict[str, Any]],
    receivers: list[dict[str, Any]],
) -> tuple[str, tuple[str, int] | None]:
    """Reconcile the controller's transform and device scope with every live owner."""
    from vllm_omni.distributed.omni_connectors.utils.initialization import KV_RANK_PORT_STRIDE

    config = target.connector_config.omni_kv_config or {}
    spec = config.get("connector_config") or {}
    identity = senders[0]["cache"]["identity"]
    for rank, row in enumerate(receivers):
        if _cache_report(edge, config, row.get("cache"), 1, rank) != identity:
            raise RuntimeError("Request KV provider identities disagree")
    for rank, row in enumerate(senders):
        if spec.get("type") == "MooncakeTransferEngineConnector" or spec.get("type") in STORES:
            # Recheck the controller's source declaration independently of the
            # AR worker model config, before granting either direction.
            _cache_report(edge, source_stage.connector_config.omni_kv_config or {}, row["cache"], 0, rank)
        if row["cache"]["identity"] != identity:
            raise RuntimeError("Request KV sender identities disagree")
    if spec.get("type") != "NixlConnector":
        return identity, None
    info = source.stage_client.get_kv_sender_info()
    if not isinstance(info, dict) or not isinstance(info.get("host"), str) or type(info.get("zmq_port")) is not int:
        raise RuntimeError("Missing native KV sender address")
    host, port = info["host"], info["zmq_port"]
    if not host or host in {"0.0.0.0", "*", "::", "auto"} or not 0 < port < 65536:
        raise RuntimeError("Invalid native KV sender address")
    for rank, row in enumerate(senders):
        expected = {"host": host, "zmq_port": port + rank * KV_RANK_PORT_STRIDE}
        if not same_topology(row["cache"]["contact"], expected):
            raise RuntimeError("NIXL KV sender does not match the live listener")
    return identity, (host, port)


def cache_handoff(
    binding: Any, source: Any, request: str, state: Any, output: Any, prompt: Any, companions: dict[str, str]
) -> Any:
    """Issue generation-specific authority only to this verified local diffusion replica."""
    from vllm_omni.engine.worker_stream import WorkerStream, check_sample_owners

    if (
        state.request_id != request
        or state.yield_stage_id is not None
        or state.native_kv_transfer_id is not None
        or getattr(output, "stage_payload_receipt", None) is not None
        or not isinstance(prompt, (dict, str))
        or isinstance(prompt, dict)
        and ("_stage_payload_transfer" in prompt or "_stage_receipt_transfer" in prompt)
    ):
        raise ValueError("unexpected native cache handoff")
    streams = source._admission_streams(request, state)
    n = getattr(state.sampling_params_list[source.stage_id], "n", 1) or 1
    check_sample_owners(streams, request, n)
    samples = [(s.owner, s.wire) for s in streams]
    if set(companions.values()) != set(state.admitted_cfg_branches):
        raise ValueError("incomplete native cache companions")
    branches = {}
    for role, branch in companions.items():
        stream = state.admitted_cfg_branches[branch]
        if not isinstance(stream, WorkerStream) or stream.owner != branch:
            raise ValueError("mismatched native cache companion")
        branches[role] = (stream.owner, stream.wire)
    sender = None
    if binding.cache_contact is not None:
        live = source.get_bound_client(request)
        info = live.get_kv_sender_info() if live is not None else None
        host, port = binding.cache_contact
        if not isinstance(info, dict) or info.get("host") != host or info.get("zmq_port") != port:
            raise ValueError("changed native cache sender")
        sender = {0: {"host": host, "zmq_port": port}}
    receipt = _extension().KVTransfer._issue_cache(
        binding.request_edge,
        binding.cache_identity,
        request,
        samples,
        branches,
        binding.cache_contact,
        binding.cache_store,
    )
    return {"stage_payload_receipt": receipt, "kv_sender_info": sender}
