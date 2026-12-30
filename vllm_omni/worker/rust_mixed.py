# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Mixed MiniCPM deployment. One TP4 language executor, four TP1 Talkers.

The language source opens no connector SHM or device transport. The MP
executor's own broadcast and reply queues belong to its process family.
After a hard worker failure the remaining resource tracker can retain reply
rings until the parent exits. Never reuse the failed executor or its owner.
"""

from __future__ import annotations

import os
from array import array
from contextlib import suppress
from copy import copy, deepcopy
from datetime import timedelta
from functools import partial
from typing import Any

from vllm.v1.token_buffer import TokenBuffer

from vllm_omni.engine import AdditionalInformationPayload
from vllm_omni.worker.rust_replicas import REPLICAS


def _containers(value: Any) -> Any:
    # Preserve tensor and multimedia objects by identity. The only mutable
    # placement/window inputs on this route are plain containers.
    if isinstance(value, AdditionalInformationPayload):
        return AdditionalInformationPayload(entries=value.entries.copy())
    if isinstance(value, TokenBuffer):
        return TokenBuffer(value)
    if isinstance(value, array):
        return array(value.typecode, value)
    if isinstance(value, dict):
        return {k: _containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_containers(v) for v in value]
    if type(value) is tuple:
        return tuple(_containers(v) for v in value)
    return value


def _snapshot(frame: Any) -> Any:
    """Validate the same private command that WorkerWrapperBase will execute.

    Copy positional data, identity and control containers. Media tensors
    and model embeddings remain owned by the regular worker input path.
    """
    private = copy(frame)
    private.scheduled_new_reqs = []
    for original in frame.scheduled_new_reqs:
        row = copy(original)
        for name in (
            "model_intermediate_buffer",
            "additional_information",
            "block_ids",
            "prompt_token_ids",
            "prefill_token_ids",
            "prompt_is_token_ids",
        ):
            setattr(row, name, _containers(getattr(row, name)))
        private.scheduled_new_reqs.append(row)
    cached = private.scheduled_cached_reqs = copy(frame.scheduled_cached_reqs)
    for name in (
        "req_ids",
        "new_token_ids",
        "new_block_ids",
        "num_computed_tokens",
        "num_output_tokens",
        "additional_information",
    ):
        if hasattr(cached, name):
            setattr(cached, name, _containers(getattr(cached, name)))
    private.num_scheduled_tokens = frame.num_scheduled_tokens.copy()
    for name in (
        "scheduled_spec_decode_tokens",
        "scheduled_encoder_inputs",
        "new_block_ids_to_zero",
        "kv_cache_block_copies",
        "free_encoder_mm_hashes",
        "finished_req_ids",
        "preempted_req_ids",
        "discarded_req_ids",
        "data_plane_terminal_req_ids",
        "input_terminal_req_ids",
        "input_segment_finished_req_ids",
        "resume_chunk_receivers",
        "duplex_carry_ops",
        "chunk_commits",
        "pending_input_registrations",
        "pending_request_prewarms",
        "omni_checkpoint_ops",
        "finished_requests_needing_kv_transfer",
    ):
        setattr(private, name, deepcopy(getattr(frame, name)))
    return private


class _Commands:
    """Installed only on the bound MP instance, before its first scheduled step."""

    def __init__(self, reader: Any, timer: Any, group: Any, rank: int, execute: Any, sample: Any):
        self.reader = reader
        self.timer = timer
        self.group = group
        self.rank = rank
        self._execute = execute
        self._sample = sample

    def _agree(self, frame: Any) -> Any:
        import torch

        try:
            private = _snapshot(frame)
            ticket = private._mixed_ticket
            digest = self.reader.read(private, ticket)
            failure = 0
        except SystemExit:
            raise
        except BaseException:
            # All four ranks enter even for a malformed, absent or empty
            # command. A missing peer times out in the dedicated Gloo group.
            digest = bytes(32)
            failure = 1

        vote = torch.tensor([failure, *digest, *(255 - b for b in digest)], dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MAX, group=self.group)
        result = vote.tolist()
        if failure or result[0] or any(a + b != 255 for a, b in zip(result[1:33], result[33:], strict=True)):
            raise RuntimeError("mixed TP ranks rejected a language command")
        self.reader.commit(ticket[0])
        return private

    def _invoke(self, method: Any, arg: Any, *, validate: bool) -> Any:
        # WorkerProc only sends a response from rank zero and otherwise
        # swallows Exceptions. A divergent rank must fail the whole executor.
        serial = None
        try:
            serial = self.timer.arm()
            from vllm.v1.outputs import AsyncModelRunnerOutput

            result = method(self._agree(arg) if validate else arg)
            if self.rank == 0 and isinstance(result, AsyncModelRunnerOutput):
                # With synchronous scheduling this would normally happen in
                # WorkerProc.enqueue_output immediately after this call.
                result = result.get_output()
            self.timer.success(serial)
            return result
        except BaseException as exc:
            if isinstance(exc, SystemExit) and exc.code is None:  # vLLM normal SIGTERM/SIGINT
                if serial is not None:
                    # SIGTERM can land between a successful disarm and return.
                    with suppress(BaseException):
                        self.timer.success(serial)
                raise
            try:
                self.timer.fail()
            except BaseException as latch_error:
                raise SystemExit(70) from latch_error
            raise SystemExit(70) from exc

    def execute_model(self, scheduler_output: Any) -> Any:
        return self._invoke(self._execute, scheduler_output, validate=True)

    def sample_tokens(self, grammar_output: Any) -> Any:
        return self._invoke(self._sample, grammar_output, validate=False)


def _install_worker(
    worker: Any, *, leader: tuple[Any, ...], parent: int, children: tuple[int, ...], timeout: int
) -> dict[str, Any]:
    import torch.distributed as dist

    from vllm_omni.worker.rust_full import _extension
    from vllm_omni.worker.rust_sender import local_tp_rank

    runner = worker.worker.model_runner
    plane = runner._omni_data_plane
    config = runner.vllm_config
    rank, width = local_tp_rank(config.parallel_config)
    _, _, enrollment, incarnation, _ = leader
    if (
        width != 4
        or rank != plane._rank
        or children[rank] != os.getpid()
        or not plane._duplex_language
        or plane._transport
        or plane.awaiting_start
        or plane._mixed_binding is not None
        or (rank == 0 and plane._replica_owner.report() != leader)
        or (rank != 0 and plane._replica_owner is not None)
        or config.model_config.stage_connector_config[REPLICAS]["enrollment"] != enrollment
        or dist.get_world_size() != width
        or dist.get_rank() != rank
    ):
        raise RuntimeError("invalid mixed worker enrollment")
    reader = _extension().ReplicaOwner.frame_reader(enrollment, incarnation)
    watch = reader.watch(worker, rank, parent, children[rank], timeout)
    group = dist.new_group(ranks=list(range(width)), backend="gloo", timeout=timedelta(seconds=min(20, timeout // 2)))
    # WorkerProc dispatches these methods on its WorkerWrapperBase instance.
    # The same executor thread votes before MM cache, model or runner mutation.
    guard = _Commands(reader, watch, group, rank, worker.execute_model, worker.sample_tokens)
    runner.model._omni_replica_owner = reader
    worker.execute_model = guard.execute_model
    worker.sample_tokens = guard.sample_tokens
    plane._mixed_binding = (rank, children[rank], enrollment, incarnation)
    return plane.coverage()


def check_bindings(reports: list[dict[str, Any]], identity: Any, *, children: tuple[int, ...] | None = None) -> None:
    """Validate all four witnesses, independently of the leader-only owner."""
    pids = set()
    if len(reports) != 4:
        raise RuntimeError("missing mixed rank evidence")
    for report in reports:
        rank = report["rank"]
        binding = report.get("mixed")
        if (
            "replica" not in report
            or report["replica"] != (identity if rank == 0 else None)
            or not isinstance(binding, (tuple, list))
            or len(binding) != 4
            or type(binding[0]) is not int
            or binding[0] != rank
            or type(binding[1]) is not int
            or binding[1] <= 0
            or binding[1] in pids
            or (children is not None and binding[1] != children[rank])
            or tuple(binding[2:]) != tuple(identity[2:4])
        ):
            raise RuntimeError("missing or inconsistent mixed rank witness")
        pids.add(binding[1])


def bind_mixed(
    native: Any, executor: Any, slot: dict[str, Any], reports: list[dict[str, Any]], leader: dict[str, Any], check: Any
) -> Any:
    from vllm import envs

    identity = leader["replica"]
    if (
        not isinstance(identity, (tuple, list))
        or len(identity) != 5
        or type(identity[0]) is not int
        or type(identity[1]) is not int
        or tuple(identity[:3]) != (0, 0, slot["enrollment"])
        or tuple(identity[4]) != (1, 4, 1)
        or any(type(n) is not int for n in identity[4])
        or any("replica" not in report or report.get("mixed") is not None for report in reports)
        or executor.monitor_workers is not True
        or [worker.rank for worker in executor.workers] != [0, 1, 2, 3]
    ):
        raise RuntimeError("invalid mixed language leader or local worker set")
    owner = native.ReplicaOwner(*identity, duplex=True)
    children = tuple(worker.proc.pid for worker in executor.workers)
    timeout = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
    if (
        timeout < 8
        or len(set(children)) != 4
        or any(type(pid) is not int or pid <= 0 or pid == os.getpid() for pid in children)
    ):
        raise RuntimeError("invalid mixed executor timeout or child process")
    install = partial(_install_worker, leader=owner.report(), parent=os.getpid(), children=children, timeout=timeout)
    bound = executor.collective_rpc(install, timeout=45)
    if check(bound)["replica"] != identity:
        raise RuntimeError("mixed owner changed during startup")
    check_bindings(bound, identity, children=children)
    return owner
