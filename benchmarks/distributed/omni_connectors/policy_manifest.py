# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inventory native stage hooks by registered profile, direction and mode.

Run `python -m benchmarks.distributed.omni_connectors.policy_manifest --output hooks.json`.
A compiled topology still requires worker, deployment and hardware validation.
"""

import argparse
import json
import subprocess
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


def _select(stages: list[Any], streaming: bool, native: Any) -> dict[str, Any]:
    """Check the requested model graph, without creating endpoints or worker processes."""
    from vllm_omni.distributed.omni_connectors.utils import topology
    from vllm_omni.worker.rust_full import _verify_prewarm

    if not stages or any(s is None or s.stage_pipeline_config is None for s in stages):
        return {"selection": "not_checked", "reason": "missing typed stage"}
    modes = [s.connector_config.async_chunk for s in stages]
    if any(mode is not streaming for mode in modes):
        return {"selection": "coerced", "reason": "mode changed by configuration", "effective_streaming": modes}
    if not streaming and any(s.stage_pipeline_config.scheduling_metadata_adapter is not None for s in stages):
        return {"selection": "unsupported", "reason": "metadata adapter in full mode"}

    # Use the loader's resolved flags, including cache direction, per-sample
    # ownership and parallel layout. The path of a collector alone proves none of these.
    diffusion = any(s.stage_type == "diffusion" for s in stages)
    if any(s.cfg_kv_collect_func for s in stages) and any(not s.connector_config.omni_kv_config for s in stages):
        return {"selection": "not_checked", "reason": "missing KV options"}
    if diffusion and any(s.async_chunk_prewarm_payload_func for s in stages):
        return {"selection": "unsupported", "reason": "prewarm on diffusion graph"}

    try:
        edges = topology.physical_edges(stages)
        if edges is None:
            # Diffusion-only edges are checked against live rank reports, not by StageRoute.
            return {"selection": "not_checked", "reason": "requires live diffusion rank reports"}
        if not diffusion and not streaming:
            workers = {i for a, b, _ in edges.workers for i in (a, b)}
            if any(
                s.stage_id in workers and not s.stage_pipeline_config.supports_native_mrv2_data_plane for s in stages
            ):
                return {"selection": "unsupported", "reason": "full worker requires MRv2"}
        if not diffusion:
            graph = [topology._local_node(s) for s in stages]
            routes = []
            for stage, node in zip(stages, graph, strict=True):
                route = native.StageRoute(
                    node["stage"],
                    node["model_stage"],
                    node["worker_type"],
                    streaming,
                    node["processor"],
                    requires_full_payload_input=node["full"],
                    has_downstream_stages=node["downstream"],
                    graph=graph,
                    session=node["session"],
                )
                routes.append(route)
                name = stage.async_chunk_prewarm_payload_func
                _verify_prewarm(native, route.prewarm, native.PrewarmPolicy(name) if name else None)
            native.check_topology(
                routes,
                [node["sources"] for node in graph],
                [node["input"] for node in graph],
                requires_multimodal_data=[node["multimodal"] for node in graph],
            )
    except ValueError as exc:
        return {"selection": "unsupported", "reason": str(exc)}

    physical = {(a, b) for a, b, _ in edges.workers}
    links = []
    for first, second in sorted(edges.logical):
        source, target = int(first), int(second)
        kind = "engine"
        if (source, target) in physical:
            kind = "kv" if edges.cache_only else "worker"
        link = {"source": source, "target": target, "kind": kind}
        if kind == "kv":
            link["prompt_hook"] = stages[target].custom_process_input_func
        links.append(link)
    return {"selection": "physical" if physical else "engine_only", "edges": links}


def _topology(profile: PipelineConfig, streaming: bool, native: Any) -> dict[str, Any]:
    from vllm_omni.config.omni_config import VllmOmniConfig

    if len(profile.stages) < 2:
        return {"selection": "single_stage"}
    try:
        config = VllmOmniConfig.from_pipeline_config(profile, cli_overrides={"async_chunk": streaming})
    except ValueError as exc:
        if "non-streaming worker connector transport requires" not in str(exc):
            raise
        return {"selection": "unsupported", "reason": str(exc)}
    return _select([config.stage_by_id(s.stage_id) for s in profile.stages], streaming, native)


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
    hooks = native.connector_hook_inventory()
    for key, profile in _profiles():
        for streaming in (False, True):
            mode = "stream" if streaming else "full"
            stages = _stages(profile, streaming)
            decision = _topology(profile, streaming, native)
            selected = decision["selection"] in {"physical", "engine_only"}
            for stage in stages:
                for kind, path in stage["hooks"].items():
                    expected = mode if kind == "builder" else kind
                    registered = hooks.get(path)
                    boundary = kind in _BOUNDARIES
                    if selected and not boundary and registered != expected and kind != "scheduling_metadata_adapter":
                        raise RuntimeError(f"Native registry mismatch for {key}/{mode}/{expected}: {path}")
                    stage["hooks"][kind] = {
                        "path": path,
                        "status": "boundary" if boundary else ("native" if registered else "unsupported"),
                        "registered_as": registered,
                        "selected": selected and registered == expected,
                    }
            yield {
                "key": key,
                "profile": profile.model_type,
                "mode": mode,
                "topology": "compiled" if selected else decision["selection"],
                **decision,
                "stages": stages,
            }


def _source(native: Any, *, require_build: bool) -> dict[str, Any]:
    """Cross-check the artifact recorded by the release build, when present."""
    from .qwen3_campaign import MANIFEST, digest, rust_digest, sha, valid_build

    root = Path(__file__).resolve().parents[3]
    revision = tree = None
    if (root / ".git").exists():
        git = ["git", "-C", str(root)]
        revision, tree = subprocess.check_output([*git, "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
        if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"]):
            tree = None
    elif (root / "REV").is_file() and (root / "TREE").is_file():
        revision, tree = ((root / name).read_text().strip() for name in ("REV", "TREE"))
    extension = Path(native.__file__).resolve()
    info = {
        "revision": revision,
        "tree": tree,
        "extension": extension.name,
        "extension_sha256": sha(extension),
        "rust_sha256": rust_digest(root),
        "lock_sha256": sha(root / "rust/Cargo.lock"),
    }
    artifact = root / MANIFEST
    if artifact.is_file():
        info.update(build=json.loads(artifact.read_text(encoding="utf-8")), build_sha256=sha(artifact))
    matched = bool(digest(revision, 40) and digest(tree, 40) and valid_build({"args": info, **info}))
    if (require_build or artifact.is_file()) and not matched:
        raise ValueError("Missing or mismatched native release build")
    return {**info, "build_verified": matched}


def main() -> None:
    import _omni_shm as native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-build", action="store_true", help="Require the release build manifest")
    args = parser.parse_args()
    data = {
        "policy_abi": native.POLICY_API_VERSION,
        "source": _source(native, require_build=args.require_build),
        "scope": (
            "Hook status describes registration. Selection checks the requested typed model graph, "
            "not a deployment override, provider, running worker, model output or hardware. "
            "build_verified compares revision and tree IDs, Rust sources and extension to the release record. "
            "Archive revision markers do not verify the Python sources."
        ),
        "profiles": list(manifest(native)),
    }
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
