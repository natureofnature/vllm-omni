# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-local configuration and startup verification for ordered Rust links."""

from __future__ import annotations

from typing import Any

from .config import OmniTransferConfig

SHM = "SharedMemoryConnector"
STORES = frozenset({"MooncakeStoreConnector", "YuanrongConnector"})
PAIRED = frozenset({"MooncakeTransferEngineConnector"})
READ = frozenset({"MoriTransferEngineConnector", "YuanrongTransferEngineConnector"})
SDK_PROVIDERS = STORES | PAIRED | READ | {"NixlConnector"}


def project_stage_links(transfer: OmniTransferConfig | None, stage: int) -> dict[str, Any] | None:
    """Preserve the primary model options and carry both physical edges to one worker."""
    edges = getattr(transfer, "connectors", None)
    if not edges or all(spec.name == SHM for spec in edges.values()):
        return None
    links: dict[str, dict[str, Any]] = {}
    scope = None
    for (src, dst), spec in edges.items():
        source, target = int(src), int(dst)
        if stage not in (source, target):
            continue
        side = "outbound" if source == stage else "inbound"
        if side in links or target != source + 1:
            raise ValueError(f"Ambiguous or non-adjacent rust_full {side} edge at stage {stage}")
        if spec.name != SHM and spec.name not in SDK_PROVIDERS:
            raise ValueError(f"Unsupported rust_full provider {spec.name!r}")
        options = dict(spec.extra)
        if "runtime_links" in options:
            raise ValueError("runtime_links is reserved for stage-local projection")
        declared = options.pop("wakeup_scope", None)
        if not isinstance(declared, str) or not declared.strip():
            raise ValueError("Every ordered edge requires a deployment wakeup_scope")
        if scope is not None and scope != declared:
            raise ValueError(f"Ordered provider scope mismatch at stage {stage}")
        scope = declared
        links[side] = {"source": source, "target": target, "name": spec.name, "extra": options}
    if not links:
        return None

    # Existing stage policies read their primary (usually inbound) model
    # options here. Bound outbound transport work by its own edge settings.
    primary = links.get("inbound") or links["outbound"]
    extra = dict(primary["extra"])
    extra.pop("from_stage", None)
    extra.pop("to_stage", None)
    if "outbound" in links and "inbound" in links:
        outgoing = links["outbound"]["extra"]
        for key in ("rust_send_slots", "delivery_timeout_s", "max_send_retries"):
            if key in outgoing:
                extra[key] = outgoing[key]
            else:
                extra.pop(key, None)
    extra["role"] = "receiver" if "inbound" in links else "sender"
    extra["wakeup_scope"] = scope
    extra["runtime_links"] = links
    return {"name": primary["name"], "extra": extra}


def describe_links(native: Any, route: Any, stage: int, extra: dict[str, Any]) -> dict[str, Any]:
    """Use model policy for direction and the native parser for effective provider identity."""
    if "runtime_links" not in extra:
        return route.direct_shm_links(extra["wakeup_scope"], bool(extra.get("atomic_chunk_shm")))
    expected = {"inbound": route.inbound, "outbound": route.outbound}
    links = extra["runtime_links"]
    if not isinstance(links, dict) or set(links) != {side for side, edge in expected.items() if edge is not None}:
        raise ValueError(f"rust_full provider directions do not match stage {stage}")
    if any(isinstance(link, dict) and link.get("name") == "NixlConnector" for link in links.values()):
        if getattr(native, "NATIVE_NIXL_ORDERED_API_VERSION", None) != 1:
            raise ValueError("ordered NIXL requires control-zmq and native ordered API version 1")
    if any(isinstance(link, dict) and link.get("name") in PAIRED for link in links.values()):
        if getattr(native, "NATIVE_MOONCAKE_ORDERED_API_VERSION", None) != 1:
            raise ValueError("paired transfer requires control-zmq and native ordered API version 1")
    if any(isinstance(link, dict) and link.get("name") in READ for link in links.values()):
        if getattr(native, "NATIVE_DEVICE_READ_ORDERED_API_VERSION", None) != 1:
            raise ValueError("device READ requires control-zmq and native ordered API version 1")
    resolved = native.describe_runtime_links(stage, extra["wakeup_scope"], links)
    for side, binding in resolved.items():
        if (binding["source"], binding["target"]) != expected[side]:
            raise ValueError(f"rust_full provider edge does not match {side} at stage {stage}")
    return resolved


def check_peer_links(expected: list[dict[str, Any]]) -> None:
    for stage, bindings in enumerate(expected):
        for side, binding in bindings.items():
            partner = binding["target" if side == "outbound" else "source"]
            peer = (
                expected[partner].get("inbound" if side == "outbound" else "outbound")
                if partner < len(expected)
                else None
            )
            if peer is None or peer["shared_sha256"] != binding["shared_sha256"]:
                raise RuntimeError(f"rust_full {side} provider mismatch between stages {stage} and {partner}")


def check_provider_report(expected: dict[str, Any], report: dict[str, Any], stage: int) -> None:
    observed = report.get("providers")
    if report.get("provider_abi") != 1 or not isinstance(observed, dict) or set(observed) != set(expected):
        raise RuntimeError(f"Invalid rust_full provider report at stage {stage}")
    for side, identity in expected.items():
        live = observed[side]
        if not isinstance(live, dict) or any(
            type(live.get(k)) is not type(v) or live[k] != v for k, v in identity.items()
        ):
            raise RuntimeError(f"Unexpected rust_full {side} provider at stage {stage}")
        if identity["name"] in SDK_PROVIDERS and (
            live.get("failed") != 0
            or live.get("stopped") != 0
            or live.get("joined") != 0
            or live.get("failure") is not None
            or not {"in_flight", "queued", "sdk_calls", "successes", "misses"}.issubset(live)
        ):
            raise RuntimeError(f"Unavailable rust_full {side} SDK host at stage {stage}")


async def authorize_ordered_peers(pools: list[Any], providers: list[dict[str, Any]]) -> None:
    """Pin the producer and, for a remote write, the callback endpoint."""
    grants = []
    for source, links in enumerate(providers):
        sender = links.get("outbound")
        if not sender or sender["name"] not in PAIRED | READ | {"NixlConnector"}:
            continue
        bound = sender.get("bound")
        target = sender["target"]
        if (
            not isinstance(bound, dict)
            or list(pools[source].live_replica_ids()) != [0]
            or list(pools[target].live_replica_ids()) != [0]
        ):
            raise RuntimeError(f"Ordered device edge {source}->{target} requires a bound replica zero")
        grants.append((source, target, bound))
        if sender["name"] in PAIRED:
            callback = providers[target].get("inbound", {}).get("bound")
            if not isinstance(callback, dict):
                raise RuntimeError(f"Missing paired callback at stage {target}")
            grants.append((target, source, callback))
    # Require a complete contact set before installing the first right.
    for source, target, bound in grants:
        confirmed = await pools[target].collective_rpc(
            replica_id=0, method="authorize_omni_connector_peer", args=(bound,), timeout=15.0
        )
        if not isinstance(confirmed, list) or len(confirmed) != 1 or confirmed[0] is not True:
            raise RuntimeError(f"Ordered device peer handshake failed for {source}->{target}")
