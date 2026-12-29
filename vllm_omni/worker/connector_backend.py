# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in MRv2 SHM delivery on the ordered output worker."""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.worker.delivery import DeliveryState, DeliveryTicket
from vllm_omni.worker.rust_connector import RustConnector

logger = init_logger(__name__)
_BACKEND_ENV = "VLLM_OMNI_CONNECTOR_BACKEND"
_MAX_NATIVE_BATCH = 64


def select_connector_backend(vllm_config: Any, model_config: Any) -> BatchBackend | RustConnector | None:
    """Select the MRv2 transport before constructing any connector or thread."""
    name = os.environ.get(_BACKEND_ENV, "python")
    if name == "python":
        return None
    if name not in ("python_batch", "rust_helper", "rust"):
        raise ValueError(f"Unknown {_BACKEND_ENV}={name!r}")
    parallel = getattr(vllm_config, "parallel_config", None)
    if sys.platform != "linux" or any(
        getattr(parallel, attr, 1) != 1 for attr in ("tensor_parallel_size", "pipeline_parallel_size")
    ):
        raise ValueError(f"{name} requires Linux and TP=PP=1")
    config = getattr(model_config, "stage_connector_config", None)
    if isinstance(config, dict):
        kind, extra = config.get("name"), config.get("extra")
    else:
        kind, extra = getattr(config, "name", None), getattr(config, "extra", None)
    ranks = config.get("rank_mapping") if isinstance(config, dict) else getattr(config, "rank_mapping", None)
    if ranks and any(int(ranks.get(attr, 1)) != 1 for attr in ("from_tp", "to_tp")):
        raise ValueError(f"{name} requires both sides of the edge to use TP=1")
    if kind != "SharedMemoryConnector" or not isinstance(extra, dict) or not extra.get("wakeup_scope"):
        raise ValueError(f"{name} requires an explicit SharedMemoryConnector with wakeup_scope")
    if name == "rust":
        if getattr(model_config, "session_mode", "turn") == "duplex":
            raise ValueError("rust does not support duplex sessions")
        capacity = int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 1) or 1)
        return RustConnector(extra, capacity)
    helper = None
    if name == "rust_helper":
        try:
            helper = importlib.import_module("_omni_shm")
        except ImportError as exc:
            raise RuntimeError("rust_helper requires the _omni_shm extension") from exc
        if not all(callable(getattr(helper, method, None)) for method in ("publish_batch", "claim_batch")):
            raise RuntimeError("Incompatible _omni_shm extension")
        if "start" not in inspect.signature(helper.publish_batch).parameters:
            raise RuntimeError("_omni_shm must support per-item authorization")
    return BatchBackend(name, helper)


class BatchBackend:
    """One Python receiver and one synchronous sender per ordered cohort."""

    python_receive = True
    python_deadlines = True

    def __init__(self, name: str, helper: Any) -> None:
        self.name = name
        self.helper = helper

    def create_connector(self, model_config: Any, factory: Callable) -> SharedMemoryConnector:
        connector = factory(model_config)
        if type(connector) is not SharedMemoryConnector:
            if connector is not None:
                connector.close()
            raise ValueError(f"{self.name} requires the Linux SharedMemoryConnector")
        if self.helper is not None:
            # The helper parses the exact scoped name. Locked names select
            # the POSIX key lock and atomic names include a private directory.
            if connector.shm_directory != "/dev/shm" or connector._wire_mode not in (b"atomic-v1", b"locked-v2"):
                connector.close()
                raise ValueError("rust_helper requires scoped atomic or locked SHM in /dev/shm")
            connector._batch_claim = self._claim
        self.connector = connector
        logger.info(
            "MRv2 SHM stage=%s backend=%s mode=%s scope=%s",
            connector.stage_id,
            self.name,
            connector._wire_mode.decode(),
            connector.config["wakeup_scope"],
        )
        return connector

    def _claim(self, name: str, deadline: float | None) -> bytes | None:
        """The Python poller authorizes exactly one eligible key at a time."""
        result = None

        def complete(index, status, data, detail):
            nonlocal result
            if status == "claimed":
                result = data
            elif status not in ("miss", "retryable", "expired"):
                raise PermanentTransferError(f"SHM claim {name}: {status}: {detail}")

        try:
            self.helper.claim_batch([(name, None, deadline)], complete)
        except PermanentTransferError:
            raise
        except Exception as error:
            # Only an explicit pre-claim status authorizes another attempt.
            raise PermanentTransferError(f"Uncertain native claim {name}: {error}") from error
        return result

    def deliver(self, tasks: list[dict], max_retries: int) -> None:
        """Run one head per request so an unpublished retry cannot be overtaken."""
        with self.connector.publication_lease():
            self._deliver_ordered(tasks, max_retries)

    def _deliver_ordered(self, tasks: list[dict], max_retries: int) -> None:
        pending: dict[str, deque[dict]] = defaultdict(deque)
        for task in tasks:
            pending[task["completion"].request_id].append(task)
        wake: set[str] = set()
        try:
            while pending:
                heads = [queue[0] for queue in pending.values()]
                try:
                    self.connector.reap_consumed(max_keys=4 * len(heads))
                except OSError as error:
                    logger.warning("SHM reaping failed: %s", error)
                visible = set()
                for stage in {str(task["next_stage_id"]) for task in heads}:
                    try:
                        if self.connector._peer_visible(stage):
                            visible.add(stage)
                    except OSError as error:
                        logger.warning("SHM discovery failed for stage %s: %s", stage, error)
                eligible = [task for task in heads if str(task["next_stage_id"]) in visible]
                if self.helper is None:
                    for task in eligible:
                        self._python_send(task, wake)
                else:
                    for offset in range(0, len(eligible), _MAX_NATIVE_BATCH):
                        self._native_send(eligible[offset : offset + _MAX_NATIVE_BATCH], wake)
                for task in heads:
                    ticket = task["completion"]
                    if ticket.state == DeliveryState.QUEUED:
                        retries = task.get("_retry_count", 0)
                        if retries < max_retries:
                            task["_retry_count"] = retries + 1
                            continue
                        ticket.fail_request(
                            RuntimeError(f"SHM send failed for {ticket.put_key!r} after {max_retries + 1} attempts")
                        )
                    queue = pending[ticket.request_id]
                    queue.popleft()
                    if not queue:
                        del pending[ticket.request_id]
        finally:
            for stage in wake:
                self.connector._notify_committed(stage)

    def _python_send(self, task: dict, wake: set[str]) -> None:
        ticket: DeliveryTicket = task["completion"]
        if not ticket.mark_in_flight():
            return
        stage = str(task["next_stage_id"])

        def committed() -> None:
            ticket.set_result()
            wake.add(stage)

        try:
            ok, _, _ = self.connector._put(
                stage, ticket.put_key, task["data"], None, in_batch=True, record_delivery=committed
            )
        except Exception as error:
            ticket.set_failed(error)
        else:
            if not ok:
                ticket.mark_unpublished()

    def _native_send(self, tasks: list[dict], wake: set[str]) -> None:
        connector = self.connector
        batch = []
        entries = []
        for task in tasks:
            ticket: DeliveryTicket = task["completion"]
            if ticket.state != DeliveryState.QUEUED:
                continue
            stage = str(task["next_stage_id"])
            try:
                name = connector._shm_name(ticket.put_key)
                data = connector._serde.serialize(task["data"])
            except Exception as error:
                ticket.fail_request(error)
                continue
            batch.append((name, data, ticket.deadline))
            entries.append((ticket, stage))
        if not batch:
            return

        def start(index: int) -> bool:
            return entries[index][0].mark_in_flight()

        def complete(index, status, data, detail):
            ticket, stage = entries[index]
            if status == "published":
                ticket.set_result()
                wake.add(stage)
                name, payload, _ = batch[index]
                try:
                    connector._track_publication(ticket.put_key, name, int(detail))
                except Exception as error:
                    logger.warning("Cannot track committed SHM key %s: %s", ticket.put_key, error)
                connector._metrics["puts"] += 1
                connector._metrics["bytes_transferred"] += len(payload)
            elif status == "retryable":
                ticket.mark_unpublished()
            elif status == "expired":
                # start() already transferred authority to the in-flight
                # ticket. An unresolved deadline quarantines in either order.
                # Never downgrade it to a local error on a late response.
                ticket.set_failed(TimeoutError(f"SHM delivery timed out for {ticket.put_key}"))
            elif status == "permanent":
                if ticket.mark_unpublished():
                    ticket.fail_request(PermanentTransferError(f"SHM {status} for {ticket.put_key}: {detail}"))
            else:
                with connector._pending_keys_lock:
                    connector._uncertain_keys.add(ticket.put_key)
                ticket.set_failed(RuntimeError(f"Unknown publication for {ticket.put_key}: {detail}"))

        self.helper.publish_batch(batch, complete, start)
