# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Join cleanup of a worker admission across the request and output loops."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


# A worker callback can synchronously report an evicted replica. Its nested
# cleanup must not wait for an ancestor which is itself awaiting that callback.
@dataclass(slots=True)
class _Scope:
    parent: _Scope | None
    active: bool = True


_retiring: ContextVar[_Scope | None] = ContextVar("_retiring", default=None)


def _active_ancestor() -> _Scope | None:
    # A nested callback may already have returned while its caller is
    # still waiting for a task it spawned. Never join that active caller.
    scope = _retiring.get()
    while scope is not None and not scope.active:
        scope = scope.parent
    return scope


@dataclass(slots=True)
class _Closing:
    owner: Any
    task: asyncio.Task[list[Any]] | None = None


class Retirements:
    """One in-flight abort per owner. Failed aborts remain closed to reuse."""

    def __init__(self) -> None:
        self.closing: dict[str, _Closing] = {}

    async def settle(
        self,
        owners: dict[str, Any],
        cleanup: Callable[[list[str]], Awaitable[list[Any]]],
        *,
        abort: bool,
        notify_parent: bool,
    ) -> list[Any]:
        earlier = set()
        fresh = []
        for name, owner in owners.items():
            current = self.closing.get(name)
            if current is not None:
                if current.owner is not owner:
                    continue
                if current.task is not None:
                    earlier.add(current.task)
                    continue
                if not abort:
                    # A failed abort is retryable only as an abort.
                    continue
            fresh.append(name)

        async def work() -> list[Any]:
            scope = _Scope(_active_ancestor())
            token = _retiring.set(scope)
            # Also register before any user code in an eager task factory.
            for name in fresh:
                self.closing[name].task = asyncio.current_task()
            try:
                outputs = await cleanup(fresh)
            except BaseException:
                for name in fresh:
                    self.closing[name].task = None
                raise
            else:
                for name in fresh:
                    del self.closing[name]
                return outputs
            finally:
                # A child task may outlive the callback that spawned it. Its
                # inherited context must then join later retirements normally.
                scope.active = False
                _retiring.reset(token)

        result = []
        if fresh and (abort or notify_parent):
            for name in fresh:
                self.closing[name] = _Closing(owners[name])
            task = asyncio.create_task(work(), name="retire-worker-admissions")
            if not task.done():
                for name in fresh:
                    self.closing[name].task = task
            # Cancellation of a waiter must not cancel the worker RPCs.
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            result = await asyncio.shield(task)
        elif fresh:
            result = await cleanup(fresh)
        if _active_ancestor() is None:
            for previous in earlier:
                await asyncio.shield(previous)
        return result
