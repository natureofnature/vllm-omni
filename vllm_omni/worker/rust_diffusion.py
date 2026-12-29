# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Startup reports and physical bindings for native diffusion edges."""

from __future__ import annotations

from typing import Any

from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id


def rank_coverage(worker: Any) -> dict[str, Any]:
    """Inspect the installed session, including ranks without an I/O endpoint."""
    from vllm_omni.worker.rust_full import _digest, _extension, enabled

    native = _extension()
    model = worker.model_runner
    cfg = worker.od_config
    transfer = getattr(model, "_native_stage_transfer", None)
    if (
        not enabled()
        or type(transfer) is not native.StageTransfer
        or type(getattr(model, "kv_transfer_manager", None)) is not native.KVTransfer
    ):
        raise RuntimeError("missing native diffusion stage transfer")
    deployment = transfer.deployment()
    connector = (cfg.omni_kv_config or {}).get("connector_config") or {}
    rank, size = int(worker.rank), int(cfg.num_gpus)
    if size > 1:
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        group = get_world_group()
        if int(group.rank) != rank or list(group.ranks) != list(range(size)):
            raise RuntimeError("unexpected diffusion world membership")
    if deployment["active"] and (deployment["world_size"] != size or deployment["rank"] != rank):
        raise RuntimeError("native diffusion rank disagrees with the worker world")
    return {
        "rank": rank,
        "size": size,
        "stage": int(cfg.stage_id),
        "model_stage": cfg.model_stage,
        "replica_id": get_omni_replica_id(),
        "extension_sha256": _digest(native),
        "transfer_abi": native.STAGE_TRANSFER_API_VERSION,
        "policy_abi": native.POLICY_API_VERSION,
        "provider_abi": native.RUNTIME_PROVIDER_API_VERSION,
        "atomic": bool(connector.get("atomic_chunk_shm")),
        "deployment": deployment,
        "stats": transfer.stats(),
    }
