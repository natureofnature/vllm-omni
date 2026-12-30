# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rank verification for engine text prompts on stages with no worker connector."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id
from vllm_omni.distributed.omni_connectors.utils.topology import same_topology
from vllm_omni.worker.rust_full import _digest, _extension, _stage_route, _valid_probe, enabled
from vllm_omni.worker.rust_sender import OutputRole, local_tp_rank, local_width, validate_output_options


@dataclass(frozen=True)
class PromptStage:
    """One side of a registered text handoff with no worker transport."""

    route: Any
    width: int
    cache = False
    image_priors = False

    def report(self, rank: int, native: Any, digest: str, output_rank: int = 0) -> dict[str, Any]:
        stage = self.route.stage
        return {
            "runtime": (stage, "rust_full", None, None),
            "stage": stage,
            "rank": rank,
            "size": self.width,
            "replica_id": 0,
            "output_rank": output_rank,
            "model_stage": self.route.model_stage,
            "processor": self.route.prompt_handoff,
            "topology": self.route.topology(),
            "carrier": "engine",
            "snapshot": "rust" if not stage and rank == output_rank else "none",
            "extension_sha256": digest,
            "policy_abi": native.POLICY_API_VERSION,
            "snapshot_abi": native.SNAPSHOT_API_VERSION,
            "pumps": 0,
            "endpoint": None,
        }


def prompt_stage(config: Any, graph: list[dict[str, Any]]) -> PromptStage | None:
    model = config.model_config
    if len(graph) != 2 or getattr(model, "async_chunk", False):
        return None
    route = _stage_route(_extension(), model, graph)
    if route.prompt_handoff is None:
        return None
    spec = model.stage_connector_config
    width = local_width(config.parallel_config)
    validate_output_options(config, width)
    if (
        sys.platform != "linux"
        or bool(getattr(model, "supports_native_mrv2_data_plane", False))
        or getattr(config, "kv_transfer_config", None) is not None
        or any(
            (getattr(model, "omni_kv_config", None) or {}).get(k)
            for k in ("connector_config", "need_send_cache", "need_recv_cache")
        )
        or not graph[0]["multimodal"]
        or spec.get("name") is not None
        or not same_topology(spec.get("extra"), {"role": "none", "stage_id": route.stage})
        or (route.stage == 1 and width != 1)
    ):
        raise ValueError("invalid engine-only text stage")
    return PromptStage(route, width)


def prompt_coverage(runner: Any, edge: PromptStage, native: Any) -> dict[str, Any]:
    from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, _snapshot_backend
    from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner
    from vllm_omni.worker.rust_request import request_edge

    stage = edge.route.stage
    rank, width = local_tp_rank(runner.vllm_config.parallel_config)
    bound = getattr(runner, "_native_output_role", None)
    live = request_edge(runner.vllm_config)
    if (
        not enabled()
        or not isinstance(live, PromptStage)
        or not same_topology(live.route.topology(), edge.route.topology())
        or bound != OutputRole(rank, width, 0)
        or width != edge.width
        or get_omni_replica_id() != 0
        or not isinstance(runner, OmniGenerationModelRunner if stage else OmniARModelRunner)
        or (stage == 0 and _snapshot_backend(runner) is not native)
        or runner._omni_data_plane is not None
        or getattr(runner, "kv_transfer_manager", None) is not None
    ):
        raise RuntimeError("invalid engine-only worker ownership")
    probe = getattr(runner, "_omni_connector_probe", None)
    return dict(
        edge.report(rank, native, _digest(native), bound.output_rank),
        tripwires=probe.snapshot() if probe is not None else {"enabled": False, "counts": {}},
    )


def check_prompt_ranks(expected: PromptStage, reports: Any, native: Any) -> list[dict[str, Any]]:
    if not isinstance(reports, list) or len(reports) != expected.width:
        raise RuntimeError("incomplete text prompt rank reports")
    digest = _digest(native)
    remaining = set(range(expected.width))
    for row in reports:
        rank = row.get("rank") if isinstance(row, dict) else None
        if type(rank) is not int or rank not in remaining:
            raise RuntimeError("invalid or duplicate text prompt rank")
        remaining.remove(rank)
        probe = row.get("tripwires")
        if not _valid_probe(probe) or not same_topology(
            dict(expected.report(rank, native, digest), tripwires=probe), row
        ):
            raise RuntimeError("conflicting text prompt rank report")
    return sorted(reports, key=lambda row: row["rank"])
