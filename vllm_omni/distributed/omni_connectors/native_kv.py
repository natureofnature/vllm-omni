# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Construct the KV owner once, after the stage's process groups exist."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any, Protocol, TypeGuard, cast

from .factory import OmniConnectorFactory, native_connector_module
from .utils.config import TRANSFER_ENGINE_CONNECTOR_NAMES, ConnectorSpec
from .utils.ordered import STORES


class KVTransfer(Protocol):
    """Runner ABI shared by the Python manager and the frozen Rust session."""

    @property
    def config(self) -> Any: ...

    @property
    def connector(self) -> Any: ...

    @property
    def tp_topology(self) -> Any: ...

    @property
    def send_stages(self) -> tuple[str | None, str | None]: ...

    @property
    def recv_stages(self) -> tuple[str | None, str | None]: ...

    def close(self) -> None: ...

    def update_sender_info(self, sender_info: dict[str, Any], sender_stage_id: str | int | None = None) -> None: ...

    def handle_finished_requests_kv_transfer(
        self,
        finished_reqs: dict[str, dict[str, Any]],
        kv_caches: list[Any],
        block_size: int,
        cache_dtype: str,
        request_id_resolver: Callable[[str], str] | None = None,
    ) -> list[str]: ...

    def receive_kv_cache_for_request(
        self,
        request_id: str,
        target_device: Any | None = None,
        *,
        sender_info: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any] | None, int]: ...

    def apply_kv_cache_to_request(self, req: Any, data: dict[str, Any]) -> None: ...

    def receive_kv_cache(self, req: Any, target_device: Any | None = None) -> bool: ...

    def receive_multi_kv_cache(
        self, req: Any, cfg_kv_collect_func: Callable | None = None, target_device: Any | None = None
    ) -> bool: ...

    def receive_multi_kv_cache_distributed(
        self, req: Any, cfg_kv_collect_func: Callable | None = None, target_device: Any | None = None
    ) -> bool: ...

    def consume_and_distribute_kv_cache(self, req: Any, target_device: Any | None = None) -> bool: ...

    def start_prefetch(self, kv_prefetch_job: Any, target_device: Any | None = None) -> None: ...

    def consume_prefetched_kv(self, req: Any) -> tuple[dict[str, Any] | None, int]: ...

    def wait_prefetch(self, timeout: float | None = None) -> bool: ...

    def shutdown_prefetch(self) -> None: ...


def native_kv_requested() -> bool:
    """Transport-only implementation=rust still uses the Python manager."""
    return os.environ.get("VLLM_OMNI_CONNECTOR_BACKEND") == "rust_full"


class NativeStageTransfer(Protocol):
    def deployment(self) -> dict[str, Any]: ...

    def authorize_worker(
        self, edge: tuple[int, int, int], provider: tuple[str, str], report: dict[str, Any]
    ) -> bytes: ...

    @property
    def leader(self) -> bool: ...

    def receive(self, request: Any, device: Any = None, *, retry_seconds: float = 2.0) -> None: ...

    def send(self, requests: list[Any], outputs: list[Any]) -> None: ...

    def stats(self) -> dict[str, Any]: ...


class NativeKVTransfer(KVTransfer, Protocol):
    def stage_transfer(self, config: Any, groups: dict[str, Any]) -> NativeStageTransfer: ...

    def request_report(self) -> dict[str, Any] | None: ...

    def register_cache_stream(self, request: str, stream: str) -> None: ...

    def release_cache_streams(self, streams: list[str]) -> int: ...

    def send_outcomes(
        self,
        finished_reqs: dict[str, dict[str, Any]],
        kv_caches: list[Any],
        block_size: int,
        cache_dtype: str,
        *,
        request_id_sources: tuple[Any, Any] | None = None,
    ) -> tuple[list[str], dict[str, str]]: ...

    def abort_requests(self, ids: list[str]) -> None: ...


def owns_native_kv(manager: object) -> TypeGuard[NativeKVTransfer]:
    """Use the selected session's ABI until teardown, including during shutdown."""
    return type(manager) is getattr(sys.modules.get("_omni_shm"), "KVTransfer", None)


def open_native_stage(manager: NativeKVTransfer, config: Any) -> NativeStageTransfer:
    """Supply coordinator handles to the existing KV owner once at startup."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_dp_group,
        get_fs_group,
        get_hsdp_replicate_group,
        get_pp_group,
    )

    if getattr(sys.modules.get("_omni_shm"), "STAGE_TRANSFER_API_VERSION", None) != 1:
        raise RuntimeError("rust_full requires native stage transfer API version 1")
    groups = {}
    for name, lookup in (
        ("dp", get_dp_group),
        ("pp", get_pp_group),
        ("fs", get_fs_group),
        ("replicate", get_hsdp_replicate_group),
    ):
        try:
            groups[name] = lookup()
        except AssertionError:
            # Rust validates the configured dimensions against the complete
            # world. Uninitialized optional size-one groups need no handles.
            pass
    return manager.stage_transfer(config, groups)


def _groups() -> dict[str, Any]:
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group

    from vllm_omni.diffusion.distributed.parallel_state import get_cfg_group, get_sp_group, get_world_group

    result = {}
    for name, lookup in (
        ("tp", get_tp_group),
        ("pp", get_pp_group),
        ("world", get_world_group),
        ("cfg", get_cfg_group),
        ("sp", get_sp_group),
    ):
        try:
            result[name] = lookup()
        except AssertionError:
            # An uninitialized, optional group has no peers. Rust checks
            # configured rank mappings against the real local group size.
            pass
    return result


def open_native_kv(cfg: dict[str, Any] | None, collector: Any, *, stage_config: Any = None) -> KVTransfer:
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError("native KV configuration must be a mapping")
    connector = cfg.get("connector_config")
    name = ""
    fixed = False
    if connector is not None:
        if not isinstance(connector, dict) or not isinstance(connector.get("type"), str) or not connector["type"]:
            raise ValueError("native KV connector_config requires a type")
        name = connector["type"]
        fixed = name in (
            "MooncakeTransferEngineConnector",
            "MoriTransferEngineConnector",
            "YuanrongTransferEngineConnector",
        )
        if fixed and cfg.get("stage_id") is None:
            # Inherit the model's stage without mutating the shared edge.
            # Rust checks the stage and both transfer directions.
            cfg = {**cfg, "stage_id": getattr(stage_config, "stage_id", None)}
    module = native_connector_module(name)
    if getattr(module, "KV_TRANSFER_API_VERSION", None) != 1:
        raise RuntimeError("rust_full requires native KV transfer API version 1")
    from .utils.topology import worker_graph

    graph = getattr(stage_config, "_native_request_graph", None)
    if graph is None:
        graph = worker_graph(stage_config)
    binding = {}
    if isinstance(graph, list) and graph and "collector" in graph[-1]:
        edge = module.RequestEdge.resolve(graph)
        if edge is None or edge.cache != bool(connector):
            raise ValueError("Missing or unexpected native request KV endpoint")
        if edge.cache:
            binding["request_edge"] = edge
    if (
        connector is not None
        and "paired_kv_layout" in connector
        and not getattr(binding.get("request_edge"), "hunyuan_tp2", False)
    ):
        raise ValueError("Paired TP2 cache requires the verified Hunyuan request graph")
    if connector is not None and ("experimental_store_cache" in connector or (binding and name in STORES)):
        if not getattr(binding.get("request_edge"), "store_cache", False):
            raise ValueError("Store cache requires a verified TP1 Alpamayo2 or Bagel edge")
        module.KVTransfer._store_cache_declaration(cfg, cfg.get("stage_id"))
    groups = _groups() if connector is not None else {}
    if connector and "paired_kv_layout" in connector and cfg.get("need_send_cache") and "world" not in groups:
        # AR ranks are initialized by vLLM. A diffusion world group is
        # usually absent here and cannot establish the sender's width.
        from vllm.distributed.parallel_state import get_world_group

        groups["world"] = get_world_group()
    endpoint = None
    if connector is not None and module.KVTransfer.needs_endpoint(cfg, groups):
        extra = {k: v for k, v in connector.items() if k != "type"}
        if cfg.get("stage_id") is not None and extra.get("stage_id") is None:
            extra["stage_id"] = cfg["stage_id"]
        if name in TRANSFER_ENGINE_CONNECTOR_NAMES:
            from .utils.kv_utils import get_omni_replica_id

            options = {"stage_config": stage_config} if fixed else {}
            extra = module.KVTransfer.endpoint_config(cfg, groups, extra, get_omni_replica_id(), **options)
        endpoint = OmniConnectorFactory.create_connector(ConnectorSpec(name=name, extra=extra))
    try:
        return cast(KVTransfer, module.KVTransfer(cfg, endpoint, groups, collector, **binding))
    except BaseException:
        if endpoint is not None:
            endpoint.close()
        raise
