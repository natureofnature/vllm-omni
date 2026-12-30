# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Utilities for OmniConnector configuration and validation."""

import json
import os
import uuid
import warnings
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..factory import OmniConnectorFactory, native_connector_module
from .config import TRANSFER_ENGINE_CONNECTOR_NAMES, ConnectorSpec, OmniTransferConfig, native_connector_requested
from .env import expand_env_int
from .local_rank import get_connector_local_rank
from .logging import get_connector_logger
from .topology import ResolvedEdges

if TYPE_CHECKING:
    from ..connectors.base import OmniConnectorBase
else:
    OmniConnectorBase = Any

logger = get_connector_logger(__name__)

# Reserve a separate port range for KV-transfer sockets so they do not
# collide with request-forwarding endpoints that share the same base port.
KV_TRANSFER_PORT_OFFSET = 100

# Port stride between TP ranks so each worker binds a unique ZMQ port
# when TP > 1.  Must be larger than the maximum number of pipeline stages.
# Formula:
#   zmq_port = base + KV_TRANSFER_PORT_OFFSET
#            + replica * KV_REPLICA_PORT_STRIDE
#            + rank * KV_RANK_PORT_STRIDE
#            + stage
KV_RANK_PORT_STRIDE = 16

# Port stride between Omni replicas of the same stage.  This reserves a
# comfortably sized block per replica for TP-rank and stage offsets.
KV_REPLICA_PORT_STRIDE = 1024

REQUEST_FORWARDING_PORT_OFFSET = 0
ORCHESTRATOR_PORT_OFFSET = 200

ConnectorPurpose = Literal["request_forwarding", "kv_transfer", "orchestrator"]


def compute_connector_zmq_port(
    base_port: int,
    *,
    purpose: ConnectorPurpose,
    from_stage: int,
    local_rank: int = 0,
    replica_id: int = 0,
) -> int:
    """Return a collision-free connector endpoint for an edge and worker."""
    purpose_offsets = {
        "request_forwarding": REQUEST_FORWARDING_PORT_OFFSET,
        "kv_transfer": KV_TRANSFER_PORT_OFFSET,
        "orchestrator": ORCHESTRATOR_PORT_OFFSET,
    }
    if purpose not in purpose_offsets:
        raise ValueError(f"Unsupported connector purpose: {purpose}")
    if not 0 <= from_stage < KV_RANK_PORT_STRIDE:
        raise ValueError(f"from_stage must be in [0, {KV_RANK_PORT_STRIDE}), got {from_stage}")
    if local_rank < 0:
        raise ValueError(f"local_rank must be non-negative, got {local_rank}")
    if replica_id < 0:
        raise ValueError(f"replica_id must be non-negative, got {replica_id}")

    port = (
        base_port
        + purpose_offsets[purpose]
        + replica_id * KV_REPLICA_PORT_STRIDE
        + local_rank * KV_RANK_PORT_STRIDE
        + from_stage
    )
    if not 1 <= port <= 65535:
        raise ValueError(f"Resolved connector port must be in [1, 65535], got {port}")
    return port


def resolve_connector_spec(
    spec: ConnectorSpec,
    *,
    stage_id: int,
    role: str | None,
    purpose: ConnectorPurpose = "request_forwarding",
    local_rank: int = 0,
    replica_id: int = 0,
) -> ConnectorSpec:
    """Copy and resolve a connector spec for one stage worker."""
    if native_connector_requested(spec.extra):
        native = native_connector_module(spec.name)
        resolved = native.resolve_native_spec(
            spec.name,
            spec.extra,
            stage_id=stage_id,
            role=role,
            purpose=purpose,
            local_rank=local_rank,
            replica_id=replica_id,
        )
        return ConnectorSpec(name=spec.name, extra=resolved)

    extra = dict(spec.extra or {})
    extra["stage_id"] = stage_id
    if role is not None:
        extra["role"] = role
    if spec.name not in TRANSFER_ENGINE_CONNECTOR_NAMES:
        return ConnectorSpec(name=spec.name, extra=extra)

    resolved_port = None
    if role != "receiver" or "sender_zmq_port" not in extra:
        resolved_port = compute_connector_zmq_port(
            expand_env_int(extra.get("zmq_port", 50051), "zmq_port"),
            purpose=purpose,
            from_stage=int(extra.get("from_stage", stage_id)),
            local_rank=local_rank,
            replica_id=replica_id,
        )
    if role == "receiver":
        extra.setdefault("sender_host", extra.get("host", "127.0.0.1"))
        extra.setdefault("sender_zmq_port", resolved_port)
        extra.pop("zmq_port", None)
        outgoing = extra.get("outgoing")
        if spec.name == "NixlConnector" and isinstance(outgoing, dict):
            extra["zmq_port"] = compute_connector_zmq_port(
                expand_env_int(outgoing.get("zmq_port", 50051), "zmq_port"),
                purpose=purpose,
                from_stage=int(outgoing.get("from_stage", stage_id)),
                local_rank=local_rank,
                replica_id=replica_id,
            )
            extra["host"] = outgoing.get("host", "auto")
    else:
        extra["zmq_port"] = resolved_port
    return ConnectorSpec(name=spec.name, extra=extra)


def initialize_connectors_from_config(
    config_path: str | Path | None = None,
    purpose: str = "request_forwarding",
    caller_stage_id: int | str | None = None,
    is_sender: bool | None = None,
) -> tuple[OmniTransferConfig | None, dict[tuple[str, str], OmniConnectorBase]]:
    """
    Initialize connectors from configuration file.

    Returns:
        tuple: (OmniTransferConfig, dict of {(from, to): connector_instance})
    """
    transfer_config = load_omni_transfer_config(config_path)

    if not transfer_config:
        logger.info("No OmniTransferConfig provided")
        return None, {}

    # create connectors from config
    connectors = create_connectors_from_config(
        transfer_config.connectors,
        purpose=purpose,
        caller_stage_id=caller_stage_id,
        is_sender=is_sender,
    )
    return transfer_config, connectors


def create_connectors_from_config(
    connectors_config: dict[tuple[str, str], ConnectorSpec],
    purpose: str = "request_forwarding",
    caller_stage_id: int | str | None = None,
    is_sender: bool | None = None,
) -> dict[tuple[str, str], OmniConnectorBase]:
    """
    Create connectors from config.

    Args:
        connectors_config: A dictionary of connector configurations.

    Returns:
        A dictionary of connectors.
    """
    connectors = {}
    for edge_key, connector_spec in connectors_config.items():
        from_stage, to_stage = edge_key
        try:
            if native_connector_requested(connector_spec.extra):
                native = native_connector_module(connector_spec.name)
                stage = None if caller_stage_id is None or caller_stage_id == "orchestrator" else int(caller_stage_id)
                role = None if is_sender is None else ("sender" if is_sender else "receiver")
                transfer = connector_spec.name in TRANSFER_ENGINE_CONNECTOR_NAMES
                orchestrator = caller_stage_id == "orchestrator"
                extra = native.resolve_native_spec(
                    connector_spec.name,
                    connector_spec.extra,
                    from_stage=int(from_stage),
                    to_stage=int(to_stage),
                    stage_id=stage,
                    role=role,
                    purpose="orchestrator" if orchestrator else purpose,
                    local_rank=get_connector_local_rank() if transfer and not orchestrator else 0,
                    replica_id=max(int(os.environ.get("VLLM_OMNI_REPLICA_ID", "0")), 0) if transfer else 0,
                )
                connector = OmniConnectorFactory.create_connector(ConnectorSpec(name=connector_spec.name, extra=extra))
            elif connector_spec.name in TRANSFER_ENGINE_CONNECTOR_NAMES:
                extra = dict(connector_spec.extra) if connector_spec.extra else {}
                try:
                    from_stage_id = int(from_stage)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Transfer-engine stage id must be an integer, got {from_stage!r}") from exc

                is_orchestrator = str(caller_stage_id) == "orchestrator"
                local_rank = 0 if is_orchestrator else get_connector_local_rank()
                resolved_purpose: ConnectorPurpose = "orchestrator" if is_orchestrator else purpose  # type: ignore[assignment]
                if is_sender is not None:
                    role = "sender" if is_sender else "receiver"
                elif caller_stage_id is not None and str(caller_stage_id) == to_stage:
                    role = "receiver"
                elif caller_stage_id is not None and str(caller_stage_id) == from_stage:
                    role = "sender"
                else:
                    role = str(extra.get("role", "auto"))
                extra["from_stage"] = from_stage_id
                extra["to_stage"] = int(to_stage)
                replica_id = max(int(os.environ.get("VLLM_OMNI_REPLICA_ID", "0")), 0)
                resolved_spec = resolve_connector_spec(
                    ConnectorSpec(name=connector_spec.name, extra=extra),
                    stage_id=int(caller_stage_id)
                    if caller_stage_id is not None and str(caller_stage_id).isdigit()
                    else from_stage_id,
                    role=role,
                    purpose=resolved_purpose,
                    local_rank=local_rank,
                    replica_id=replica_id,
                )
                connector = OmniConnectorFactory.create_connector(resolved_spec)
            else:
                connector = OmniConnectorFactory.create_connector(connector_spec)
            connectors[edge_key] = connector
            logger.info(
                "Created connector for %s -> %s: %s",
                from_stage,
                to_stage,
                type(connector).__name__,
            )
        except Exception as e:
            # A partially built endpoint set is never published to the caller.
            for opened in connectors.values():
                if getattr(opened, "backend", None) == "rust":
                    opened.close()
            raise RuntimeError(f"Failed to initialize connector for edge {edge_key}: {e}") from e

    return connectors


def get_connectors_config_for_stage(transfer_config: OmniTransferConfig | None, stage_id: str | int) -> dict[str, Any]:
    """
    Extract connector configurations relevant for a specific stage worker.

    Returns a dict compatible with worker initialization:
    {
        "from_stage_X": {
            "spec": {
                "name": "ConnectorName",
                "extra": {...}
            }
        },
        ...
    }
    """
    if not transfer_config:
        return {}

    stage_connectors_config = {}
    target_stage = str(stage_id)

    # Iterate through all configured edges and inject direction-specific role.
    # The shared edge-level ConnectorSpec is role-neutral; each stage gets
    # the correct role ("sender" or "receiver") based on its position in
    # the edge so that MooncakeTransferEngineConnector (and any future
    # role-aware connector) initializes correctly.
    for (from_stage, to_stage), spec in transfer_config.connectors.items():
        if to_stage == target_stage:
            # Incoming edge → this stage is the receiver
            extra = dict(spec.extra) if spec.extra else {}
            extra.setdefault("role", "receiver")
            extra["from_stage"] = int(from_stage)
            extra["to_stage"] = int(to_stage)
            stage_connectors_config[f"from_stage_{from_stage}"] = {"spec": {"name": spec.name, "extra": extra}}
        elif from_stage == target_stage and target_stage == "0":
            # Outgoing edge for stage 0 — included for async_chunk spec
            # extraction (omni_stage.py), NOT for connector instantiation.
            extra = dict(spec.extra) if spec.extra else {}
            extra.setdefault("role", "sender")
            extra["from_stage"] = int(from_stage)
            extra["to_stage"] = int(to_stage)
            stage_connectors_config[f"to_stage_{to_stage}"] = {"spec": {"name": spec.name, "extra": extra}}

    return stage_connectors_config


def _check_edge_implementation(edge: tuple[str, str], existing: ConnectorSpec, incoming: ConnectorSpec) -> None:
    native = native_connector_requested(existing.extra)
    if native != native_connector_requested(incoming.extra):
        raise ValueError(f"Conflicting connector implementations for edge {edge}")
    if (
        native
        and existing.name == incoming.name
        and (existing.name == "SharedMemoryConnector" or native_connector_requested(None))
    ):
        if existing.name == "SharedMemoryConnector" and existing.extra.get(
            "atomic_chunk_shm", False
        ) != incoming.extra.get("atomic_chunk_shm", False):
            raise ValueError(f"Conflicting atomic_chunk_shm formats for edge {edge}")
        scope = incoming.extra.get("wakeup_scope")
        if scope is not None:
            if existing.extra.get("wakeup_scope") is None:
                existing.extra["wakeup_scope"] = scope
            elif existing.extra["wakeup_scope"] != scope:
                raise ValueError(f"Conflicting wakeup_scope values for edge {edge}")


def load_omni_transfer_config(
    config_path: str | Path | None = None,
    config_dict: dict[str, Any] | None = None,
    deployment_scope: str | None = None,
    *,
    native_edges: ResolvedEdges | None = None,
) -> OmniTransferConfig | None:
    """Load OmniTransferConfig from file or dict."""
    if config_path is None and config_dict is None:
        # Even if no config provided, we might want to return a default config with SHM connectors
        # But without stage info we can't do much.
        return None

    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, encoding="utf-8") as f:
            if config_path.suffix.lower() == ".json":
                config_dict = json.load(f)
            elif config_path.suffix.lower() in [".yaml", ".yml"]:
                try:
                    import yaml

                    config_dict = yaml.safe_load(f)
                except ImportError:
                    raise ImportError("PyYAML required for YAML config files")
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")

    if config_dict is None:
        return None

    return _build_transfer_config(*_transfer_declarations(config_dict), deployment_scope, native_edges)


def _transfer_declarations(
    config_dict: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    # Normalize new-schema (top-level ``connectors`` + ``stages``) into the
    # legacy ``runtime.connectors`` + ``stage_args`` shape the parser reads.
    if "stages" in config_dict and "stage_args" not in config_dict:
        normalized: dict[str, Any] = dict(config_dict)
        runtime = dict(normalized.get("runtime") or {})
        if "connectors" in normalized and "connectors" not in runtime:
            runtime["connectors"] = normalized["connectors"]
        if "edges" in normalized and "edges" not in runtime:
            runtime["edges"] = normalized["edges"]
        normalized["runtime"] = runtime
        normalized["stage_args"] = normalized["stages"]
        config_dict = normalized

    runtime_config = config_dict.get("runtime", {})

    # Parse global connectors (from runtime.connectors)
    global_connectors = runtime_config.get("connectors", {})
    # Transfer config is also loaded directly from the resolved YAML, without
    # DeployConfig. Apply the same named-connector overlay on this path.
    from vllm_omni.config.stage_config import _merge_connectors, _merge_stage_lists
    from vllm_omni.platforms import current_omni_platform

    platform = (current_omni_platform.device_name or "").lower()
    platform_section = (config_dict.get("platforms") or {}).get(platform) or {}
    platform_connectors = platform_section.get("connectors")
    if platform_connectors:
        global_connectors = _merge_connectors(global_connectors, platform_connectors) or {}

    # Parse stage-level connectors
    stage_args = config_dict.get("stage_args", [])
    platform_stages = platform_section.get("stages")
    if platform_stages:
        stage_args = _merge_stage_lists(stage_args, platform_stages)
    return runtime_config, global_connectors, stage_args


def _non_python_declaration(spec: Any) -> bool:
    if isinstance(spec, str):
        return "${" in spec
    extra = spec.get("extra") if isinstance(spec, Mapping) else None
    if isinstance(extra, str):
        return "${" in extra
    return isinstance(extra, Mapping) and extra.get("implementation", "python") != "python"


def _declaration_values(items: Any) -> Iterable[Any]:
    if isinstance(items, Mapping):
        return items.values()
    if isinstance(items, str):
        return (items,)
    return items if isinstance(items, Sequence) else ()


def _uses_non_python_declaration(named: Any, stages: Any) -> bool:
    if not isinstance(named, Mapping) and any(_non_python_declaration(s) for s in _declaration_values(named)):
        return True
    if isinstance(stages, Mapping) and ("input_connectors" in stages or "output_connectors" in stages):
        stages = [stages]
    for stage in _declaration_values(stages):
        if not isinstance(stage, Mapping):
            if _non_python_declaration(stage):
                return True
            continue
        for field in ("input_connectors", "output_connectors"):
            declarations = stage.get(field)
            if _non_python_declaration(declarations):
                return True
            for ref in _declaration_values(declarations):
                if _non_python_declaration(ref):
                    return True
                if isinstance(ref, str) and isinstance(named, Mapping) and _non_python_declaration(named.get(ref)):
                    return True
    return False


def _visible_non_python_declaration(config_dict: Mapping[str, Any]) -> bool:
    from vllm_omni.platforms import current_omni_platform

    platforms = config_dict.get("platforms")
    if isinstance(platforms, str) and _non_python_declaration(platforms):
        return True
    device = (current_omni_platform.device_name or "").lower()
    selected = platforms.get(device) if isinstance(platforms, Mapping) else None
    for section in (config_dict, config_dict.get("runtime"), selected):
        if not isinstance(section, Mapping):
            if _non_python_declaration(section):
                return True
            continue
        visible = section.get("connectors")
        if any(_non_python_declaration(spec) for spec in _declaration_values(visible)):
            return True
        if any(_uses_non_python_declaration(visible, section.get(key)) for key in ("stages", "stage_args")):
            return True
    return False


def _unresolved_non_python_declaration(config_path: str) -> bool:
    """Inspect readable overlays only after the normal YAML resolver failed."""
    import regex as re
    import yaml

    from vllm_omni.config.yaml_util import create_config, load_yaml_config

    class DeclarationLoader(yaml.SafeLoader):
        # SafeLoader expands YAML merge keys before constructing mapping
        # entries. Preserve that behavior while skipping scalar converters.
        def construct_object(self, node, deep=False):
            if isinstance(node, yaml.ScalarNode):
                return node.value
            return super().construct_object(node, deep=deep)

    path = Path(config_path)
    seen: set[Path] = set()
    while True:
        try:
            source = path.resolve()
            if source in seen or not source.is_file():
                return False
            seen.add(source)
        except (OSError, RuntimeError, ValueError):
            return False
        try:
            # Keep each node attached to its original parent. Reading only
            # the connector fields resolves their interpolations without
            # forcing unrelated options to resolve successfully.
            raw = load_yaml_config(source)
        except Exception:
            # Scalar constructors or interpolation can fail independently
            # of the connector section. Keep the original error intact.
            try:
                text = source.read_text(encoding="utf-8-sig")
            except (OSError, ValueError):
                return False
            try:
                raw = yaml.load(text, Loader=DeclarationLoader)
            except (yaml.YAMLError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
                # Broken syntax may still contain an explicit choice.
                choices = re.findall(
                    r"""(?:^[ \t-]*|[,{][ \t]*)["']?implementation["']?[ \t]*:([^,}\]#\n]*)""", text, re.M
                )
                return any(choice.strip().strip("\"'") != "python" for choice in choices)
            try:
                raw = create_config(raw)
            except Exception:
                # Broken interpolations can also prevent construction.
                # Keep inspecting the unconverted declarations in that case.
                pass
        if not isinstance(raw, Mapping):
            return False
        try:
            if _visible_non_python_declaration(raw):
                return True
        except Exception:
            # Resolution of a connector-bearing path itself failed. Never
            # classify an unknown connector choice as a Python default.
            return True
        try:
            base = raw.get("base_config")
        except Exception:
            return False
        if not isinstance(base, str) or not base:
            return False
        path = path.parent / base


def requires_native_transfer_config(config_dict: dict[str, Any] | None, config_path: str | None = None) -> bool:
    """Classify a failed load without replacing its exception or hiding native edges."""
    if native_connector_requested(None):
        return True
    if not isinstance(config_dict, dict):
        return config_path is not None and _unresolved_non_python_declaration(config_path)
    try:
        _, named, stages = _transfer_declarations(config_dict)
    except (AttributeError, KeyError, TypeError, ValueError):
        # Invalid section shapes can prevent platform merging.
        return _visible_non_python_declaration(config_dict)
    return _uses_non_python_declaration(named, stages)


def _validate_ordered_claim(
    edge: tuple[str, str],
    sender: bool,
    incoming: ConnectorSpec,
    existing: ConnectorSpec | None,
    claims: set[tuple[tuple[str, str], bool]],
) -> None:
    # Both endpoints share one ConnectorSpec. Never silently drop the
    # opposite declaration's SDK settings, local options or credentials.
    if (edge, sender) in claims:
        raise ValueError(f"Duplicate rust_full connector declaration on the same side of edge {edge}")
    claims.add((edge, sender))
    if existing is not None and existing.name != incoming.name:
        raise ValueError(f"Conflicting rust_full connector types for edge {edge}")
    if "runtime_links" in incoming.extra:
        raise ValueError("runtime_links is reserved for stage-local projection")
    if incoming.name == "MooncakeTransferEngineConnector" and incoming.extra.get("protocol") == "rdma":
        raise ValueError(
            "Mooncake RDMA provider is not qualified in Rust. For a separate local Hunyuan TP2 CPU TCP experiment, "
            "select rust/examples/hunyuan_image_3_moe_mooncake_tp2.yaml explicitly. This profile excludes TP4 and RDMA."
        )
    if (
        incoming.name == "MoriTransferEngineConnector"
        and incoming.extra.get("backend_type") == "xgmi"
        and incoming.extra.get("host") == "auto"
    ):
        raise ValueError(
            "Rust MoRI XGMI rejects host=auto. The supervised three-stage experiment requires explicit loopback "
            "contacts, distinct per-edge credentials and pinned libraries. See "
            "rust/examples/qwen3_omni_moe_mori_xgmi.yaml. ROCm hardware remains unverified."
        )
    native_connector_requested(incoming.extra)
    native = native_connector_module(incoming.name)
    opposite = existing.extra if existing is not None else None
    merged = native.validate_runtime_edge(
        int(edge[0]),
        int(edge[1]),
        incoming.name,
        incoming.extra if sender else opposite,
        opposite if sender else incoming.extra,
    )
    # The typed parser checked the declaring role. The shared spec must
    # remain neutral so a single claim also works on the opposite side.
    for key in ("stage_id", "role", "from_stage", "to_stage"):
        merged.pop(key, None)
    incoming.extra = merged
    if existing is not None:
        existing.extra = merged


def _build_transfer_config(
    runtime_config: dict[str, Any],
    global_connectors: dict[str, Any],
    stage_args: list[dict[str, Any]],
    deployment_scope: str | None,
    native_edges: ResolvedEdges | None = None,
) -> OmniTransferConfig:
    connectors: dict[tuple[str, str], ConnectorSpec] = {}
    expected_edges: set[tuple[str, str]] = set()
    ordered = native_connector_requested(None)
    if ordered:
        from .topology import validate_declarations

        validate_declarations(global_connectors, stage_args)
    claims: set[tuple[tuple[str, str], bool]] = set()
    for stage_config in stage_args:
        stage_id = str(stage_config["stage_id"])

        # Input connectors (this stage is the receiver)
        # NOTE: role is NOT injected here — the shared edge-level ConnectorSpec
        # must remain role-neutral.  Role is injected per-stage in
        # get_connectors_config_for_stage() / resolve_omni_kv_config_for_stage().
        for input_key, conn_ref in stage_config.get("input_connectors", {}).items():
            if isinstance(conn_ref, str):
                # Reference to global connector
                if conn_ref in global_connectors:
                    conn_config = global_connectors[conn_ref]
                    extra = dict(conn_config.get("extra", {}))
                else:
                    raise ValueError(f"Undefined connector reference: {conn_ref}")
                connector = ConnectorSpec(name=conn_config["name"], extra=extra)
            else:
                # Inline connector definition
                extra = dict(conn_ref.get("extra", {}))
                connector = ConnectorSpec(name=conn_ref["name"], extra=extra)

            # Parse from_stage from key (e.g., "from_stage_0" -> "0")
            from_stage = str(input_key).removeprefix("from_stage_") if ordered else input_key.replace("from_stage_", "")
            edge_key = (from_stage, stage_id)
            if ordered:
                edge_key = (str(int(from_stage)), str(int(stage_id)))
                _validate_ordered_claim(edge_key, False, connector, connectors.get(edge_key), claims)
            # Both sides of an edge may define the same connector reference;
            # verify consistency if already registered.
            if edge_key in connectors:
                existing = connectors[edge_key]
                _check_edge_implementation(edge_key, existing, connector)
                if existing.name != connector.name:
                    raise ValueError(
                        f"Connector type mismatch for edge {edge_key[0]}->{edge_key[1]}: "
                        f"previously registered as '{existing.name}', "
                        f"but input_connectors of stage {stage_id} specifies '{connector.name}'"
                    )
            else:
                connectors[edge_key] = connector
            expected_edges.add(edge_key)

        # Output connectors (this stage is the sender)
        for output_key, conn_ref in stage_config.get("output_connectors", {}).items():
            if isinstance(conn_ref, str):
                # Reference to global connector
                if conn_ref in global_connectors:
                    conn_config = global_connectors[conn_ref]
                    extra = dict(conn_config.get("extra", {}))
                else:
                    raise ValueError(f"Undefined connector reference: {conn_ref}")
                connector = ConnectorSpec(name=conn_config["name"], extra=extra)
            else:
                # Inline connector definition
                extra = dict(conn_ref.get("extra", {}))
                connector = ConnectorSpec(name=conn_ref["name"], extra=extra)

            # Parse to_stage from key (e.g., "to_stage_1" -> "1")
            to_stage = str(output_key).removeprefix("to_stage_") if ordered else output_key.replace("to_stage_", "")
            edge_key = (stage_id, to_stage)
            if ordered:
                edge_key = (str(int(stage_id)), str(int(to_stage)))
                _validate_ordered_claim(edge_key, True, connector, connectors.get(edge_key), claims)
            if edge_key in connectors:
                existing = connectors[edge_key]
                _check_edge_implementation(edge_key, existing, connector)
                if existing.name != connector.name:
                    raise ValueError(
                        f"Connector type mismatch for edge {edge_key[0]}->{edge_key[1]}: "
                        f"previously registered as '{existing.name}', "
                        f"but output_connectors of stage {stage_id} specifies '{connector.name}'"
                    )
            else:
                connectors[edge_key] = connector
            expected_edges.add(edge_key)

    if ordered and native_edges is not None:
        # Resolve omissions only after checking the explicit declarations.
        # Logical input_sources may also denote transport-free engine bridges.
        connectors = native_edges.checked_workers(connectors, complete=False)
        declared = {(str(edge.get("from")), str(edge.get("to"))) for edge in runtime_config.get("edges") or ()}
        declared.update(
            (str(source), str(stage["stage_id"]))
            for stage in stage_args
            for source in stage.get("engine_input_source") or ()
        )
        unexpected = declared.difference(native_edges.logical)
        if unexpected:
            raise ValueError(f"Unexpected rust_full deployment edges {sorted(unexpected)}")
        expected_edges.clear()
        for source, target, streaming in native_edges.workers:
            edge_key = str(source), str(target)
            expected_edges.add(edge_key)
            if edge_key not in connectors:
                logger.info(
                    "rust_full inferred SharedMemoryConnector for physical edge %s->%s (streaming=%s)",
                    source,
                    target,
                    streaming,
                )
                connectors[edge_key] = ConnectorSpec(name="SharedMemoryConnector")
    # Auto-configure SharedMemoryConnector for missing edges based on runtime edges / engine_input_source
    elif stage_args:
        try:
            # Prefer explicit runtime edges if provided
            runtime_edges = runtime_config.get("edges", [])
            if isinstance(runtime_edges, list) and runtime_edges:
                for edge in runtime_edges:
                    from_stage = edge.get("from")
                    to_stage = edge.get("to")
                    if from_stage is None or to_stage is None:
                        continue
                    edge_key = (str(from_stage), str(to_stage))
                    expected_edges.add(edge_key)
                    if edge_key not in connectors:
                        logger.info(f"Auto-configuring SharedMemoryConnector for edge {edge_key}")
                        connectors[edge_key] = ConnectorSpec(name="SharedMemoryConnector")

            # Fallback: infer edges from engine_input_source for each stage
            for stage_config in stage_args:
                to_stage = str(stage_config["stage_id"])
                # Check explicit input sources
                sources = stage_config.get("engine_input_source", [])

                for from_stage in sources:
                    from_stage_str = str(from_stage)
                    edge_key = (from_stage_str, to_stage)
                    expected_edges.add(edge_key)

                    if edge_key not in connectors:
                        logger.info(f"Auto-configuring SharedMemoryConnector for edge {edge_key}")
                        connectors[edge_key] = ConnectorSpec(name="SharedMemoryConnector")

        except Exception as e:
            if native_connector_requested(None) or any(
                native_connector_requested(c.extra) for c in connectors.values()
            ):
                raise
            logger.warning(f"Failed to auto-configure SHM connectors: {e}")

    if ordered and native_edges is None:
        # No local resolver can vouch for a skip, fan-out or remote peer.
        # Accept only the adjacent-stage keys used by the distributed ABI.
        for src, dst in connectors:
            if not (src.isdecimal() and str(int(src)) == src and str(int(src) + 1) == dst):
                raise ValueError(f"Unresolved non-adjacent rust_full edge {src}->{dst}")

    # Fail fast if any expected edge is still missing a connector
    missing_edges = [edge for edge in expected_edges if edge not in connectors]
    if missing_edges:
        missing_str = ", ".join([f"{f}->{t}" for f, t in missing_edges])
        raise ValueError(
            "Connector configuration missing for edges: "
            f"{missing_str}. Define connectors or allow auto SHM creation for these edges."
        )

    # One scope per deployment. Head generates it and registration hands the
    # same value to --headless; hashing each side's master address would
    # split 127.0.0.1 from a hostname for the same endpoint. An explicit
    # extra still wins. A caller with no scope keeps one UUID for this load.
    wakeup_scope = deployment_scope or uuid.uuid4().hex
    for spec in connectors.values():
        native = native_connector_requested(spec.extra)
        if native:
            spec.extra["implementation"] = "rust"
        if spec.name == "SharedMemoryConnector" or ordered:
            # An explicit null must not silently select legacy names on
            # a deployed native edge. Direct legacy construction remains
            # available, as does the original Python-only config behavior.
            if "wakeup_scope" not in spec.extra or (native and spec.extra["wakeup_scope"] is None):
                spec.extra["wakeup_scope"] = wakeup_scope
    config = OmniTransferConfig(connectors=connectors)

    logger.info(f"Loaded OmniTransferConfig with {len(connectors)} connector configurations")
    return config


# High-level management functions


def initialize_orchestrator_connectors(
    config_path: str | None,
) -> tuple[OmniTransferConfig | None, dict[tuple[str, str], OmniConnectorBase]]:
    """Initialize connectors shared at orchestrator level.
    Args:
        config_path: The path to the configuration file.
    Returns:
        A tuple containing the OmniTransferConfig and a dictionary of connectors.
    """
    transfer_config, connectors = initialize_connectors_from_config(
        config_path,
        purpose="request_forwarding",
        caller_stage_id="orchestrator",
        is_sender=True,
    )
    return transfer_config, connectors


def get_stage_connector_config(
    transfer_config: OmniTransferConfig | None,
    stage_id: int,
) -> dict[str, Any]:
    """Return the serialized connector config payload for a specific stage."""
    if transfer_config is None:
        return {}

    try:
        return get_connectors_config_for_stage(transfer_config, stage_id)
    except Exception as exc:  # pragma: no cover - defensive logging
        if native_connector_requested(None) or any(
            native_connector_requested(c.extra) for c in transfer_config.connectors.values()
        ):
            raise
        logger.warning(
            "Failed to build connector config for stage %s: %s. Using IPC fallback.",
            stage_id,
            exc,
        )
        return {}


def build_stage_connectors(
    stage_id: int,
    connectors_config: dict[str, Any],
    purpose: str = "request_forwarding",
) -> dict[tuple[str, str], Any] | None:
    """Instantiate OmniConnectors for a stage based on config.

    Deprecated: prefer ``get_stage_connector_config`` plus the unified
    connector factory. Kept as a thin shim so legacy callers keep working.
    """
    warnings.warn(
        "build_stage_connectors is deprecated; use get_stage_connector_config and OmniConnectorFactory instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not connectors_config:
        return {}

    logger.info(
        "[Stage-%s] Initializing OmniConnectors with config keys: %s",
        stage_id,
        list(connectors_config.keys()),
    )

    from .config import ConnectorSpec

    connectors: dict[tuple[str, str], Any] = {}
    # Convert dictionary-formatted config to ConnectorSpec objects.
    # Only instantiate INPUT connectors ("from_stage_X") — the stage worker
    # only receives via connectors.  Output connectors are handled at the
    # orchestrator level.
    stage_connector_specs = {}
    for key, config in connectors_config.items():
        if not key.startswith("from_stage_"):
            continue

        from_stage = key.replace("from_stage_", "")
        spec_dict = config.get("spec", {})
        if not spec_dict:
            continue

        connector_spec = ConnectorSpec(
            name=spec_dict.get("name", "SharedMemoryConnector"),
            extra=spec_dict.get("extra", {}),
        )
        stage_connector_specs[(str(from_stage), str(stage_id))] = connector_spec

    try:
        # Use unified connector creation logic
        connectors = create_connectors_from_config(
            stage_connector_specs,
            purpose=purpose,
            caller_stage_id=stage_id,
            is_sender=False,
        )
    except Exception as exc:  # pragma: no cover - defensive logging
        # Fail fast so the stage does not start with missing connectors.
        logger.exception("[Stage-%s] Failed to initialize connectors: %s", stage_id, exc)
        raise

    return connectors


def resolve_omni_kv_config_for_stage(
    transfer_cfg: OmniTransferConfig | None, stage_id: int | str
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Resolve connector configuration for a specific stage (Sender/Receiver).

    This determines the primary connector configuration to be injected into the
    engine arguments, prioritizing outgoing edges (Sender role).
    """
    if not transfer_cfg or not getattr(transfer_cfg, "connectors", None):
        return None, None, None

    stage_id_str = str(stage_id)

    # Find outgoing edges (Sender logic)
    outgoing = [
        (to_stage, spec)
        for (from_stage, to_stage), spec in transfer_cfg.connectors.items()
        if from_stage == stage_id_str
    ]

    # Find incoming edges (Receiver logic)
    incoming = [
        (from_stage, spec)
        for (from_stage, to_stage), spec in transfer_cfg.connectors.items()
        if to_stage == stage_id_str
    ]

    omni_conn_cfg = None
    omni_from = None
    omni_to = None

    # Prioritize outgoing (Sender) if exists, else check incoming (Receiver).
    # Inject direction-specific role so the connector initializes correctly.
    if outgoing:
        if len(outgoing) > 1:
            logger.debug(
                "Stage-%s has %d outgoing edges; using the smallest to_stage",
                stage_id,
                len(outgoing),
            )
        outgoing.sort(key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0]))
        to_s, spec = outgoing[0]
        omni_conn_cfg = {"type": spec.name, **(spec.extra or {})}
        omni_conn_cfg.setdefault("role", "sender")
        omni_from = stage_id_str
        omni_to = str(to_s)
    elif incoming:
        # For receiver, pick one incoming edge to configure the connector
        incoming.sort(key=lambda x: int(x[0]) if str(x[0]).isdigit() else str(x[0]))
        from_s, spec = incoming[0]
        omni_conn_cfg = {"type": spec.name, **(spec.extra or {})}
        omni_conn_cfg.setdefault("role", "receiver")
        omni_from = str(from_s)
        omni_to = stage_id_str

    if (
        omni_conn_cfg is not None
        and omni_conn_cfg["type"] in TRANSFER_ENGINE_CONNECTOR_NAMES
        and omni_conn_cfg.get("role") == "auto"
        and native_connector_requested(omni_conn_cfg)
    ):
        # Project neutral declarations before clients advertise the sender.
        omni_conn_cfg["role"] = "sender" if outgoing else "receiver"

    return omni_conn_cfg, omni_from, omni_to
