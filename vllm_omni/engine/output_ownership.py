# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Keep a polled worker batch bound to its original orchestrator requests."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


class OutputOwners:
    """Local workers may echo reusable IDs. Bind them before the first await.

    Replica groups carry admission-specific wire IDs and use ReplicaPoll.
    This snapshot only covers local output *after* the worker read. It
    cannot distinguish reuse that already happened before the read.
    """

    def __init__(self, states: Mapping[str, Any], pool: Any, rows: Iterable[Any], cfg: Any = None):
        self._states = states
        self._parent = getattr(pool, "parallel_sample_parent_id", None)
        self._bindings = getattr(pool, "_worker_request_ids", {})
        self._owners: dict[str, tuple[str, Any, str | None]] = {}
        self.capture(rows, cfg)

    def capture(self, rows: Iterable[Any], cfg: Any = None) -> None:
        for row in rows:
            key = row.request_id
            # A late KV failure may be delivered under a companion ID
            # even after the companion's own state was retired.
            params = getattr(row, "kv_transfer_params", None)
            if cfg is not None and isinstance(params, dict) and params.get("kv_error"):
                parent = cfg.get_parent_id(key)
                if parent is not None:
                    self._owners.setdefault(parent, (parent, self._states.get(parent), self._bindings.get(parent)))
            if key in self._owners:
                continue
            # A child can finish in the processor before the aggregate
            # reaches the controller. Retain both its ID and its parent.
            parent = self._parent(key) if key not in self._states and self._parent else None
            root = parent or key
            owner = (root, self._states.get(root), self._bindings.get(root))
            self._owners[key] = owner
            if parent is not None:
                self._owners.setdefault(parent, owner)

    def live(self, key: str, *, require_owner: bool = False) -> bool:
        if key not in self._owners:
            return False
        root, owner, worker = self._owners[key]
        if key != root and key in self._states:
            return False
        current = self._states.get(root)
        if current is not None:
            return current is owner and self._bindings.get(root) == worker
        # Preserve normal cancellation and unknown-ID handling, including
        # late cache feedback. An apparently unowned ID can also be a
        # child of a newly admitted n > 1 request.
        return not require_owner and (self._parent is None or self._parent(key) in (None, root))

    def retain(self, raw: Any) -> None:
        raw.outputs = [row for row in raw.outputs if self.live(row.request_id)]

    @staticmethod
    def hold(output: Any) -> Any:
        return output


class RawTerminals(set[str]):
    """The same poll can finish requests with or without a processor output."""

    def __init__(self, states: Mapping[str, Any], pool: Any, raw: Any, cfg: Any = None):
        super().__init__()
        self.owners = (
            None if getattr(pool, "_replica_group", None) is not None else OutputOwners(states, pool, raw.outputs, cfg)
        )
