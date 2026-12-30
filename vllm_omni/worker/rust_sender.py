# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process and output ownership for a sender-only tensor-parallel stage."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

from vllm.logger import init_logger
from vllm.v1.outputs import AsyncModelRunnerOutput

logger = init_logger(__name__)


class SenderOutput(AsyncModelRunnerOutput):
    """Keep the reservation live until the MP copy thread has finished."""

    def __init__(self, output: AsyncModelRunnerOutput, cohort: Any) -> None:
        self._output = output
        self._cohort = cohort

    def get_output(self) -> Any:
        try:
            result = self._output.get_output()
            if not getattr(result, "sampled_token_ids_materialized", False):
                raise RuntimeError("MP sender received non-materialized sampled token IDs")
            self._cohort.publish_output(result)
            return result
        except BaseException as error:
            self._cohort.fail(str(error))
            raise

    def get_kv_connector_output(self) -> Any:
        return self._output.get_kv_connector_output()


def sender_output(plane: Any, model_output: Any, finalize: Callable[[], Any]) -> SenderOutput:
    cohort = plane.cohort(model_output)
    try:
        result = finalize()
        if not isinstance(result, AsyncModelRunnerOutput):
            raise RuntimeError("Expected a deferred MP sender result")
        return SenderOutput(result, cohort)
    except BaseException as error:
        cohort.fail(str(error))
        raise


def local_width(parallel: Any) -> int:
    """Validate local placement before consulting a worker's process group."""
    width = getattr(parallel, "tensor_parallel_size", 1)
    if (
        type(width) is not int
        or width < 1
        or any(
            type(value := getattr(parallel, attr, 1)) is not int or value != 1
            for attr in (
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
                "nnodes_within_dp",
            )
        )
    ):
        raise ValueError("rust_full TP sources require a single local group with PP=DP=1")
    return width


def local_tp_rank(parallel: Any) -> tuple[int, int]:
    """Read a complete local tensor-parallel group from the actual worker."""
    width = local_width(parallel)
    if width == 1:
        return 0, 1
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    rank = group.rank_in_group
    if (
        type(rank) is not int
        or type(group.rank) is not int
        or group.world_size != width
        or group.rank != rank
        or any(type(index) is not int for index in group.ranks)
        or list(group.ranks) != list(range(width))
        or not 0 <= rank < width
    ):
        raise ValueError("rust_full sender requires an exact local TP rank set")
    return rank, width


def validate_output_options(config: Any, width: int) -> None:
    """Validate rank-local sampling before a source can open its endpoint."""
    if width > 1 and (
        getattr(config, "kv_transfer_config", None) is not None
        or getattr(config, "ec_transfer_config", None) is not None
        or getattr(config, "speculative_config", None) is not None
        or getattr(getattr(config, "aux_output_config", None), "enabled", False)
        or getattr(getattr(config, "cache_config", None), "enable_prefix_caching", False)
    ):
        raise ValueError("invalid TP source output configuration")


def source_width(config: Any, route: Any) -> int:
    """Only registered token/latent sources may use this MP executor path."""
    from vllm_omni.distributed.omni_connectors.utils.topology import same_topology

    width = local_width(config.parallel_config)
    if width == 1 or route.worker_to_diffusion:
        return width
    validate_output_options(config, width)
    if route.source_tp != width:
        raise ValueError("rust_full requires TP=PP=1 outside a verified TP source")
    spec = config.model_config.stage_connector_config
    if not isinstance(spec, dict) or not isinstance(spec.get("extra"), dict):
        raise ValueError("missing TP source connector settings")
    if route.needs_transport:
        if spec.get("name") != "SharedMemoryConnector" or "runtime_links" in spec["extra"]:
            raise ValueError("rust_full TP tokens require direct shared memory")
    elif (
        spec.get("name") is not None
        or spec.get("rank_mapping")
        or not same_topology(spec["extra"], {"role": "none", "stage_id": route.stage})
    ):
        raise ValueError("engine-only TP source cannot own a worker connector")
    return width


def sender_rank(config: Any, route: Any) -> tuple[int, int]:
    """Validate the source on followers too, before opening the leader endpoint."""
    parallel = config.parallel_config
    if local_width(parallel) == 1 and not route.worker_to_diffusion:
        return 0, 1
    source_width(config, route)
    return local_tp_rank(parallel)


class OutputRole(NamedTuple):
    rank: int
    width: int
    output_rank: int

    @property
    def follower(self) -> bool:
        return self.rank != self.output_rank


def bind_output_role(runner: Any, output_rank: int) -> OutputRole:
    """Retain the rank chosen by the executor, independently checked in each process."""
    from vllm_omni.distributed.omni_connectors.utils.kv_utils import get_omni_replica_id

    cfg = runner.vllm_config
    rank, width = local_tp_rank(cfg.parallel_config)
    validate_output_options(cfg, width)
    if type(output_rank) is not int or output_rank != 0 or get_omni_replica_id() != 0:
        raise ValueError("invalid TP source output configuration")
    role = OutputRole(rank, width, output_rank)
    runner._native_output_role = role
    return role


def _plane(worker: Any) -> Any:
    runner = getattr(worker, "worker", worker).model_runner
    plane = getattr(runner, "_omni_data_plane", None)
    if getattr(plane, "backend", None) != "rust_full":
        raise RuntimeError("Missing native worker data plane")
    return plane


def _start_sender(worker: Any, *, output_rank: int | None = None) -> dict[str, Any]:
    plane = _plane(worker)
    runner = getattr(worker, "worker", worker).model_runner
    if output_rank is None:
        leader = not plane.tp_follower
        if not plane.tp_sender or getattr(runner.get_model(), "_component_leader", None) is not leader:
            raise RuntimeError("Native sender rank disagrees with the loaded model")
        plane.start()
    else:
        plane.start(output_role=bind_output_role(runner, output_rank))
    return plane.coverage()


def _close_sender(worker: Any) -> None:
    _plane(worker).close()


def check_sender_ranks(
    reports: Any,
    width: int,
    route: Any,
    digest: str,
    runtime: tuple[int, str, str | None, bool | None],
    providers: dict[str, Any],
) -> dict[str, Any]:
    from vllm_omni.distributed.omni_connectors.utils.ordered import check_provider_report
    from vllm_omni.distributed.omni_connectors.utils.topology import same_topology
    from vllm_omni.worker.rust_full import _execution, _valid_probe, _valid_transport

    if (
        (not route.worker_to_diffusion and route.source_tp != width)
        or not isinstance(reports, list)
        or len(reports) != width
    ):
        raise RuntimeError("Missing native sender rank reports")
    pending = set(range(width))
    leader = None
    for report in reports:
        rank = report.get("rank") if isinstance(report, dict) else None
        if type(rank) is not int or rank not in pending:
            raise RuntimeError("Duplicate or unexpected sender rank")
        pending.remove(rank)
        active = rank == 0
        transport = active and route.needs_transport
        owners = route.owners()
        if not active:
            owners = {name: "none" for name in owners}
        expected = runtime if active else (route.stage, "rust_full", None, None)
        if (
            type(report.get("tp_size")) is not int
            or report.get("tp_size") != width
            or (
                not route.worker_to_diffusion
                and (type(report.get("output_rank")) is not int or report["output_rank"] != 0)
            )
            or report.get("pumps") != (2 if transport else 0)
            or report.get("extension_sha256") != digest
            or report.get("snapshot_abi") != 1
            or report.get("policy_abi") != 1
            or report.get("async_chunk") is not route.async_chunk
            or not same_topology(report.get("topology"), route.topology())
            or report.get("owners") != owners
            or report.get("processor") != (route.processor if active else None)
            or not isinstance(report.get("runtime"), (tuple, list))
            or not same_topology(list(report["runtime"]), list(expected))
            or report.get("sink_bound") is not (width == 1)
            or not _valid_transport(report, transport)
            or not _valid_probe(report.get("tripwires"))
        ):
            raise RuntimeError(f"Invalid native sender configuration on rank {rank}")
        check_provider_report(providers if transport else {}, report, route.stage)
        expected_source = (
            dict(report["providers"]["outbound"], scope=runtime[2], async_chunk=False)
            if active and route.worker_to_diffusion
            else None
        )
        if report.get("worker_source") != expected_source:
            raise RuntimeError("Sender source report does not match its active provider")
        if active:
            leader = report
            if report.get("execution") != _execution(route, report["producer"], report["endpoint"]):
                raise RuntimeError("Missing sender execution evidence")
        elif report.get("execution") is not None or report.get("replica") is not None:
            raise RuntimeError(f"Invalid native sender configuration on follower rank {rank}")
    if leader is None:
        raise RuntimeError("Missing sender rank zero")
    return leader


def verify_sender_reports(
    reports: Any,
    width: int,
    route: Any,
    digest: str,
    runtime: tuple[int, str, str | None, bool | None],
    providers: dict[str, Any],
) -> dict[str, Any]:
    """Return only the leader to the per-edge verifier after checking all ranks."""
    if width > 1:
        return check_sender_ranks(reports, width, route, digest, runtime, providers)
    if (
        not isinstance(reports, list)
        or len(reports) != 1
        or not isinstance(reports[0], dict)
        or type(reports[0].get("rank")) is not int
        or reports[0]["rank"] != 0
        or type(reports[0].get("tp_size")) is not int
        or reports[0]["tp_size"] != 1
    ):
        raise RuntimeError(f"Missing rust_full coverage for stage {route.stage}")
    return reports[0]


def sender_settings(
    native: Any, config: Any
) -> tuple[Any, int, tuple[int, str, str | None, bool | None], dict[str, Any]]:
    from vllm_omni.distributed.omni_connectors.utils.ordered import describe_links
    from vllm_omni.worker.rust_full import _connector_extra, _stage_route

    model = config.model_config
    route = _stage_route(native, model)
    width = source_width(config, route)
    if not route.worker_to_diffusion and width == 1:
        raise ValueError("rust_full requires a verified full-payload worker sender")
    if not route.needs_transport:
        return route, width, (int(route.stage), "rust_full", None, None), {}
    extra = _connector_extra(model, route.stage, route, width)
    runtime = (int(route.stage), "rust_full", str(extra["wakeup_scope"]), bool(extra.get("atomic_chunk_shm")))
    return route, width, runtime, describe_links(native, route, route.stage, extra)


def bind_sender_ranks(executor: Any) -> Any:
    """Only MP output rank zero carries terminal signals back to the scheduler."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    from vllm_omni.worker.rust_full import _digest, _extension

    if not isinstance(executor, MultiprocExecutor):
        raise RuntimeError("rust_full requires a local native MRv2 runner and scheduler sink")
    native = _extension()
    route, width, runtime, providers = sender_settings(native, executor.vllm_config)
    if (
        width <= 1
        or executor.world_size != width
        or executor.local_world_size != width
        or type(executor.output_rank) is not int
        or executor.output_rank != 0
    ):
        raise RuntimeError("rust_full sender requires one local TP group with output rank zero")
    try:
        start = _start_sender if route.worker_to_diffusion else partial(_start_sender, output_rank=executor.output_rank)
        reports = executor.collective_rpc(start, timeout=45)
        check = partial(
            check_sender_ranks, width=width, route=route, digest=_digest(native), runtime=runtime, providers=providers
        )
        leader = check(reports)
        from vllm_omni.worker.rust_replicas import _projection

        slot = _projection(executor.vllm_config.model_config)
        if slot is not None:
            from vllm_omni.worker.rust_mixed import bind_mixed

            if width != 4 or not route.duplex_language or route.needs_transport:
                raise RuntimeError("invalid mixed language sender")
            return bind_mixed(native, executor, slot, reports, leader, check)
        if leader.get("replica") is not None:
            raise RuntimeError("unconfigured TP worker replica")
        return None
    except BaseException:
        try:
            executor.collective_rpc(_close_sender, timeout=15)
        except Exception:
            logger.exception("Failed to close TP sender ranks after startup failure")
        raise
