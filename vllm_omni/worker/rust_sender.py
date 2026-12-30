# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process and output ownership for a full-payload, sender-only TP stage."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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


def sender_rank(parallel: Any, route: Any) -> tuple[int, int]:
    """Select only a validated model leader in a single local TP group."""
    width = getattr(parallel, "tensor_parallel_size", 1)
    if width == 1 and not route.worker_to_diffusion:
        return 0, 1
    if not route.worker_to_diffusion:
        raise ValueError("rust_full requires TP=PP=1 outside a verified full-payload sender")
    return local_tp_rank(parallel)


def local_tp_rank(parallel: Any) -> tuple[int, int]:
    """Read a complete local tensor-parallel group from the actual worker."""
    width = getattr(parallel, "tensor_parallel_size", 1)
    if (
        type(width) is not int
        or width < 1
        or any(
            getattr(parallel, attr, 1) != 1
            for attr in (
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
                "nnodes_within_dp",
            )
        )
    ):
        raise ValueError("rust_full requires TP=PP=1 outside a verified full-payload sender")
    if width == 1:
        return 0, 1
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    rank = group.rank_in_group
    if (
        group.world_size != width
        or group.rank != rank
        or list(group.ranks) != list(range(width))
        or not 0 <= rank < width
    ):
        raise ValueError("rust_full sender requires an exact local TP rank set")
    return rank, width


def _plane(worker: Any) -> Any:
    runner = getattr(worker, "worker", worker).model_runner
    plane = getattr(runner, "_omni_data_plane", None)
    if getattr(plane, "backend", None) != "rust_full":
        raise RuntimeError("Missing native worker data plane")
    return plane


def _start_sender(worker: Any) -> dict[str, Any]:
    plane = _plane(worker)
    runner = getattr(worker, "worker", worker).model_runner
    model = runner.get_model()
    leader = not plane.tp_follower
    if not plane.tp_sender or getattr(model, "_component_leader", None) is not leader:
        raise RuntimeError("Native sender rank disagrees with the loaded model")
    plane.start()
    return plane.coverage()


def _close_sender(worker: Any) -> None:
    _plane(worker).close()


def check_sender_ranks(
    reports: Any,
    width: int,
    route: Any,
    digest: str,
    runtime: tuple[int, str, str, bool],
    providers: dict[str, Any],
) -> dict[str, Any]:
    from vllm_omni.distributed.omni_connectors.utils.ordered import check_provider_report
    from vllm_omni.worker.rust_full import _execution, _valid_probe, _valid_transport

    if not route.worker_to_diffusion or not isinstance(reports, list) or len(reports) != width:
        raise RuntimeError("Missing native sender rank reports")
    pending = set(range(width))
    leader = None
    for report in reports:
        rank = report.get("rank") if isinstance(report, dict) else None
        if type(rank) is not int or rank not in pending:
            raise RuntimeError("Duplicate or unexpected sender rank")
        pending.remove(rank)
        active = rank == 0
        owners = route.owners()
        if not active:
            owners = {name: "none" for name in owners}
        expected = runtime if active else (route.stage, "rust_full", None, None)
        if (
            report.get("tp_size") != width
            or report.get("pumps") != (2 if active else 0)
            or report.get("extension_sha256") != digest
            or report.get("snapshot_abi") != 1
            or report.get("policy_abi") != 1
            or report.get("async_chunk") is not False
            or report.get("owners") != owners
            or report.get("processor") != (route.processor if active else None)
            or not isinstance(report.get("runtime"), (tuple, list))
            or tuple(report["runtime"]) != expected
            or report.get("sink_bound") is not (width == 1)
            or not _valid_transport(report, active)
            or not _valid_probe(report.get("tripwires"))
        ):
            raise RuntimeError(f"Invalid native sender configuration on rank {rank}")
        check_provider_report(providers if active else {}, report, route.stage)
        if active:
            leader = report
            if report.get("execution") != _execution(route, report["producer"], report["endpoint"]):
                raise RuntimeError("Missing sender execution evidence")
            if report.get("worker_source") != dict(
                report["providers"]["outbound"], scope=runtime[2], async_chunk=False
            ):
                raise RuntimeError("Sender source report does not match its active provider")
        elif report.get("execution") is not None or report.get("worker_source") is not None:
            raise RuntimeError("Unexpected follower transport")
    if leader is None:
        raise RuntimeError("Missing sender rank zero")
    return leader


def sender_settings(native: Any, config: Any) -> tuple[Any, int, tuple[int, str, str, bool], dict[str, Any]]:
    from vllm_omni.distributed.omni_connectors.utils.ordered import describe_links
    from vllm_omni.worker.rust_full import _connector_extra, _stage_route

    model = config.model_config
    route = _stage_route(native, model)
    width = config.parallel_config.tensor_parallel_size
    if not route.worker_to_diffusion:
        raise ValueError("rust_full requires a verified full-payload worker sender")
    extra = _connector_extra(model, route.stage, route, width)
    runtime = (int(route.stage), "rust_full", str(extra["wakeup_scope"]), bool(extra.get("atomic_chunk_shm")))
    return route, width, runtime, describe_links(native, route, route.stage, extra)


def bind_sender_ranks(executor: Any) -> None:
    """Only MP output rank zero carries terminal signals back to the scheduler."""
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    from vllm_omni.worker.rust_full import _digest, _extension

    if not isinstance(executor, MultiprocExecutor):
        raise RuntimeError("rust_full requires a local native MRv2 runner and scheduler sink")
    native = _extension()
    route, width, runtime, providers = sender_settings(native, executor.vllm_config)
    if width <= 1 or executor.world_size != width or executor.local_world_size != width or executor.output_rank != 0:
        raise RuntimeError("rust_full sender requires one local TP group with output rank zero")
    try:
        reports = executor.collective_rpc(_start_sender, timeout=45)
        check_sender_ranks(reports, width, route, _digest(native), runtime, providers)
    except BaseException:
        try:
            executor.collective_rpc(_close_sender, timeout=15)
        except Exception:
            logger.exception("Failed to close TP sender ranks after startup failure")
        raise
