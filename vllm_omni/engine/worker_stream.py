# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Engine-owned transport identities for rust_full worker admissions."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.contracts import DuplexStageRequestContext
    from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement, ReplicaReservation

# The scheduler strips these exact tails to pair external IDs. No arbitrary
# suffix or client-supplied external ID may become a storage key.
_CFG_SUFFIXES = {"uncond": "__cfg_uncond", "cfg_img": "__cfg_img", "cfg_text": "__cfg_text"}


def native_streams_enabled() -> bool:
    return os.environ.get("VLLM_OMNI_CONNECTOR_BACKEND") == "rust_full"


@dataclass(frozen=True, slots=True)
class _Session:
    id: str
    placement: DuplexReplicaPlacement
    reservation: ReplicaReservation

    def owns(self, stage: int, replica: int) -> bool:
        return self.reservation.replicas[stage] == replica and self.placement.owns(self.id, self.reservation)


@dataclass(slots=True)
class _Admissions:
    # Retained for exactly this UUID's lifetime. Releasing a stage route
    # never grants the same stream a second admission at that stage.
    closed: bool = False
    bound: set[int] = field(default_factory=set)
    session: _Session | None = None


@dataclass(frozen=True, slots=True)
class WorkerStream:
    """One worker admission, retained across updates and shared along its edges."""

    owner: str
    nonce: UUID = field(default_factory=uuid4)
    sample: int = 0
    suffix: str = ""
    admission: _Admissions = field(default_factory=_Admissions, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.owner or not isinstance(self.nonce, UUID) or self.nonce.version != 4 or self.sample < 0:
            raise ValueError("invalid worker admission UUID or sample")
        if self.suffix and (self.suffix not in _CFG_SUFFIXES.values() or not self.owner.endswith(self.suffix)):
            raise ValueError("invalid CFG stream suffix")

    @property
    def wire(self) -> str:
        return self.nonce.hex + self.suffix

    @classmethod
    def for_session(cls, context: DuplexStageRequestContext, placement: DuplexReplicaPlacement) -> WorkerStream:
        """Called only by the duplex actor for a new, pinned resident resource."""
        pin = placement.reservation(context.session_id)
        if pin is not context.reservation:
            raise ValueError("stale rust_full session reservation")
        stream = cls(context.request_id)
        stream.admission.session = _Session(context.session_id, placement, pin)
        return stream

    def worker_id(self, stage: int, *, duplex: bool) -> str:
        # Only the resident language scheduler carries KV across epochs.
        # Public turn IDs never select the session branch, even when callers
        # choose names that look like a session resource.
        if duplex and stage == 0:
            resource = self.owner if self.admission.session is not None else "turn"
            return f"{self.wire}.{resource}"
        return self.wire

    def companion(self, role: str, companion_id: str) -> WorkerStream:
        suffix = _CFG_SUFFIXES.get(role)
        if self.sample or self.suffix or suffix is None or companion_id != self.owner + suffix:
            raise ValueError("invalid CFG companion identity")
        return WorkerStream(companion_id, self.nonce, suffix=suffix)


def admit_samples(
    request_id: str,
    n: int = 1,
    companions: dict[str, str] | None = None,
    cfg_admission: str | None = None,
) -> tuple[WorkerStream, ...]:
    if companions:
        if n != 1 or not cfg_admission:
            raise ValueError("native CFG requires one sample with a paired admission UUID")
        # Queue correlation is independent of the storage identity. A
        # caller never gets to select the worker's transport nonce.
        if UUID(hex=cfg_admission).version != 4:
            raise ValueError("invalid CFG admission UUID")
        stream = WorkerStream(request_id)
        for role, companion in companions.items():
            stream.companion(role, companion)
        return (stream,)
    if n < 1 or cfg_admission is not None:
        raise ValueError("invalid native sample or CFG admission")
    return tuple(WorkerStream(request_id if n == 1 else f"{sample}_{request_id}", sample=sample) for sample in range(n))


def check_sample_owners(streams: tuple[str | WorkerStream, ...], request_id: str, n: int) -> None:
    """Check the whole stage batch before submitting any child or opening a route."""
    if n < 1 or len(streams) != n:
        raise ValueError("native worker sample count does not match its admission")
    for index, stream in enumerate(streams):
        owner = request_id if n == 1 else f"{index}_{request_id}"
        if not isinstance(stream, WorkerStream) or stream.owner != owner or stream.sample != index:
            raise ValueError("native worker sample owner does not match its admission")
