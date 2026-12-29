# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inventory native stage hooks by registered profile, direction and mode.

Run `python -m benchmarks.distributed.omni_connectors.policy_manifest --output hooks.json`.
A compiled topology still requires worker, deployment and hardware validation.
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import PipelineConfig, _select_processor_funcs

# These launcher/model hooks stay outside the connector. Prewarm and
# metadata adapters affect connector payloads and require explicit ports.
_BOUNDARIES = (
    "prompt_transform_func",
    "prompt_expand_func",
    "first_frame_connector_spec_func",
    "first_frame_finalize_func",
)
_ADAPTERS = ("async_chunk_prewarm_payload_func", "scheduling_metadata_adapter", "cfg_kv_collect_func")


def _profiles() -> Iterator[tuple[str, PipelineConfig]]:
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

    for key in sorted(OMNI_PIPELINES):
        # The Qwen resolver requires checkpoint config. Its caption-only
        # alternative is a separate registered, single-stage profile.
        pipeline = (
            QWEN3_OMNI_PIPELINE if key in {"qwen3_omni_moe", "qwen3_omni_moe_thinker"} else resolve_pipeline_config(key)
        )
        if pipeline is None:
            raise ValueError(f"Missing offline topology for {key}")
        yield key, pipeline


def _stages(profile: PipelineConfig, streaming: bool) -> list[dict[str, Any]]:
    result = []
    for stage in profile.stages:
        input_hook, builder = _select_processor_funcs(stage, streaming)
        hooks = {field: getattr(stage, field) for field in (*_BOUNDARIES, *_ADAPTERS)}
        if not streaming:
            hooks.pop("async_chunk_prewarm_payload_func")
        hooks.update(input=input_hook, builder=builder)
        result.append(
            {
                "stage": stage.stage_id,
                "model_stage": stage.model_stage,
                "worker_type": stage.execution_type.value.removeprefix("llm_"),
                "mrv2": stage.supports_native_mrv2_data_plane,
                "requires_full_payload_input": stage.requires_full_payload_input,
                "requires_multimodal_data": stage.requires_multimodal_data,
                "sources": list(stage.input_sources),
                "targets": [s.stage_id for s in profile.stages if stage.stage_id in s.input_sources],
                "hooks": {kind: name for kind, name in hooks.items() if name},
            }
        )
    return result


def _topology(stages: list[dict[str, Any]], streaming: bool, native: Any) -> str:
    if len(stages) < 2:
        return "single_stage"
    if any(not stage["mrv2"] or set(stage["hooks"]).intersection(_ADAPTERS) for stage in stages):
        return "unsupported"
    try:
        routes = [
            native.StageRoute(
                stage["stage"],
                stage["model_stage"],
                stage["worker_type"],
                streaming,
                stage["hooks"].get("builder"),
                requires_full_payload_input=stage["requires_full_payload_input"],
                has_downstream_stages=bool(stage["targets"]),
            )
            for stage in stages
        ]
        native.check_topology(
            routes,
            [s["sources"] for s in stages],
            [s["hooks"].get("input") for s in stages],
            requires_multimodal_data=[s["requires_multimodal_data"] for s in stages],
        )
    except ValueError:
        return "unsupported"
    return "compiled"


def hook_inventory() -> dict[str, str]:
    """List every hook even in Python-only CI without a compiled extension."""
    return {
        path: "boundary" if kind in _BOUNDARIES else "connector"
        for _, profile in _profiles()
        for streaming in (False, True)
        for stage in _stages(profile, streaming)
        for kind, path in stage["hooks"].items()
    }


def manifest(native: Any) -> Iterator[dict[str, Any]]:
    hooks = native.policy_hooks()
    for key, profile in _profiles():
        for streaming in (False, True):
            mode = "stream" if streaming else "full"
            stages = _stages(profile, streaming)
            topology = _topology(stages, streaming, native)
            for stage in stages:
                for kind, path in stage["hooks"].items():
                    expected = mode if kind == "builder" else kind
                    status = "boundary" if kind in _BOUNDARIES else "unsupported"
                    if hooks.get(path) == expected:
                        status = "native"
                    stage["hooks"][kind] = {"path": path, "status": status}
            yield {"key": key, "profile": profile.model_type, "mode": mode, "topology": topology, "stages": stages}


def main() -> None:
    import _omni_shm as native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = {"policy_abi": native.POLICY_API_VERSION, "profiles": list(manifest(native))}
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
