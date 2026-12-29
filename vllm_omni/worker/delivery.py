# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from enum import Enum, auto


class DeliveryState(Enum):
    QUEUED = auto()
    IN_FLIGHT = auto()
    DELIVERED = auto()
    FAILED = auto()
    CANCELLED = auto()


class DeliveryTimeoutError(TimeoutError):
    pass


class DeliveryCancelledError(RuntimeError):
    pass


class DeliverySkippedError(DeliveryCancelledError):
    """A preceding ticket has already failed this request."""


_TERMINAL_STATES = {
    DeliveryState.DELIVERED,
    DeliveryState.FAILED,
    DeliveryState.CANCELLED,
}


class DeliveryTicket:
    """Exactly-once completion for one MRv2 connector delivery."""

    def __init__(
        self,
        manager: OmniDeliveryManager,
        *,
        request_id: str,
        put_key: str,
        deadline: float,
    ) -> None:
        self._manager = manager
        self.request_id = request_id
        self.put_key = put_key
        self.deadline = deadline
        self._state = DeliveryState.QUEUED
        self._error: BaseException | None = None
        self._event = threading.Event()
        self.request_failure = False

    @property
    def state(self) -> DeliveryState:
        with self._manager._lock:
            return self._state

    def mark_in_flight(self) -> bool:
        return self._manager._mark_in_flight(self)

    def mark_unpublished(self) -> bool:
        """Return to the queue only after a definitely unpublished attempt."""
        return self._manager._mark_unpublished(self)

    def fail_request(self, error: BaseException) -> bool:
        """Reject a definitively unsent request without quarantining the stage."""
        with self._manager._lock:
            if self._state is not DeliveryState.QUEUED:
                return False
            return self._manager._fail_request_locked(self, error)

    def set_delivered(self) -> bool:
        return self._manager._set_delivered(self)

    def set_failed(self, error: BaseException) -> bool:
        return self._manager._set_failed(self, error)

    # Compatibility with the connector mixin's completion interface.
    def set_result(self) -> bool:
        return self.set_delivered()

    def set_error(self, error: BaseException) -> bool:
        return self.set_failed(error)

    def wait(self) -> None:
        while True:
            with self._manager._lock:
                state = self._state
                error = self._error
                remaining = self.deadline - time.monotonic()
            if state is DeliveryState.DELIVERED:
                return
            if state in (DeliveryState.FAILED, DeliveryState.CANCELLED):
                assert error is not None
                raise error
            if remaining <= 0:
                self._manager._timeout(self)
                continue
            self._event.wait(timeout=remaining)


class OmniDeliveryManager:
    """MRv2-only connector delivery state machine.

    Deadline and publication decisions share one lock. Only an unresolved
    attempt can quarantine the stage on expiry. Queued expiry and exhausted
    retries fence just the affected request until its lifecycle ends.
    """

    def __init__(
        self,
        *,
        delivery_timeout_s: float,
        shutdown_timeout_s: float = 5.0,
    ) -> None:
        if delivery_timeout_s <= 0:
            raise ValueError("delivery_timeout_s must be positive")
        if shutdown_timeout_s <= 0:
            raise ValueError("shutdown_timeout_s must be positive")
        self.delivery_timeout_s = float(delivery_timeout_s)
        self.shutdown_timeout_s = float(shutdown_timeout_s)
        self._lock = threading.Lock()
        self._tickets: set[DeliveryTicket] = set()
        self._failed_requests: set[str] = set()
        self._quarantine_error: BaseException | None = None
        self._closed = False
        self._deadline_changed = threading.Condition(self._lock)
        self._watchdog: threading.Thread | None = None

    def start_watchdog(self, report: Callable[[BaseException], None]) -> None:
        """Arbitrate deadlines when the output worker itself can block in I/O."""

        def monitor() -> None:
            with self._deadline_changed:
                while not self._closed and self._quarantine_error is None:
                    if not self._tickets:
                        self._deadline_changed.wait()
                        continue
                    ticket = min(self._tickets, key=lambda item: item.deadline)
                    remaining = ticket.deadline - time.monotonic()
                    if remaining > 0:
                        self._deadline_changed.wait(timeout=remaining)
                    else:
                        self._expire_locked(ticket)
                error = None if self._closed else self._quarantine_error
            if error is not None:
                report(error)

        self._watchdog = threading.Thread(target=monitor, name="omni-shm-deadlines", daemon=True)
        self._watchdog.start()

    @property
    def is_quarantined(self) -> bool:
        with self._lock:
            return self._quarantine_error is not None

    def create_ticket(self, *, request_id: str, put_key: str) -> DeliveryTicket:
        with self._lock:
            if self._closed:
                raise RuntimeError("MRv2 delivery manager is closed")
            if self._quarantine_error is not None:
                raise RuntimeError("MRv2 delivery manager is quarantined") from self._quarantine_error
            ticket = DeliveryTicket(
                self,
                request_id=request_id,
                put_key=put_key,
                deadline=time.monotonic() + self.delivery_timeout_s,
            )
            if request_id in self._failed_requests:
                self._cancel_locked(ticket)
            else:
                self._tickets.add(ticket)
                # A fixed timeout and monotonic creation order mean a later
                # admission cannot move an existing earliest deadline forward.
                if self._watchdog is not None and len(self._tickets) == 1:
                    self._deadline_changed.notify()
            return ticket

    def release_request(self, request_id: str) -> None:
        with self._lock:
            self._failed_requests.discard(request_id)

    def _cancel_locked(self, ticket: DeliveryTicket) -> None:
        error = DeliverySkippedError(f"previous send failed for request {ticket.request_id!r}")
        self._finish_locked(ticket, DeliveryState.CANCELLED, error)

    def _fail_request_locked(self, ticket: DeliveryTicket, error: BaseException) -> bool:
        self._failed_requests.add(ticket.request_id)
        ticket.request_failure = True
        for other in tuple(self._tickets):
            if other is not ticket and other.request_id == ticket.request_id and other._state is DeliveryState.QUEUED:
                self._cancel_locked(other)
        return self._finish_locked(ticket, DeliveryState.FAILED, error)

    def quarantine(self, error: BaseException) -> None:
        with self._lock:
            self._quarantine_locked(error, primary_ticket=None)

    def shutdown(self, cause: BaseException | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._quarantine_error is None:
                self._quarantine_error = cause or RuntimeError("MRv2 stage shutdown")
            for ticket in tuple(self._tickets):
                if ticket._state in _TERMINAL_STATES:
                    continue
                message = f"connector delivery cancelled for request {ticket.request_id!r}, key {ticket.put_key!r}"
                if cause is not None:
                    message += f": {cause}"
                self._finish_locked(
                    ticket,
                    DeliveryState.CANCELLED,
                    DeliveryCancelledError(message),
                )

            self._deadline_changed.notify_all()
        if self._watchdog is not None and self._watchdog.ident is not None:
            self._watchdog.join(timeout=self.shutdown_timeout_s)

    def _mark_in_flight(self, ticket: DeliveryTicket) -> bool:
        with self._lock:
            if ticket._state is not DeliveryState.QUEUED:
                return False
            if self._expire_locked(ticket):
                return False
            ticket._state = DeliveryState.IN_FLIGHT
            return True

    def _mark_unpublished(self, ticket: DeliveryTicket) -> bool:
        with self._lock:
            if ticket._state is not DeliveryState.IN_FLIGHT or self._expire_locked(ticket):
                return False
            if ticket.request_id in self._failed_requests:
                self._cancel_locked(ticket)
                return False
            ticket._state = DeliveryState.QUEUED
            return True

    def _set_delivered(self, ticket: DeliveryTicket) -> bool:
        with self._lock:
            if ticket._state in _TERMINAL_STATES or self._expire_locked(ticket):
                return False
            return self._finish_locked(ticket, DeliveryState.DELIVERED, None)

    def _set_failed(self, ticket: DeliveryTicket, error: BaseException) -> bool:
        with self._lock:
            if ticket._state in _TERMINAL_STATES or self._expire_locked(ticket):
                return False
            self._quarantine_locked(error, primary_ticket=ticket)
            return True

    def _timeout(self, ticket: DeliveryTicket) -> bool:
        with self._lock:
            return ticket._state not in _TERMINAL_STATES and self._expire_locked(ticket)

    def _expire_locked(self, ticket: DeliveryTicket) -> bool:
        if time.monotonic() < ticket.deadline:
            return False
        error = DeliveryTimeoutError(
            "connector delivery timed out after "
            f"{self.delivery_timeout_s:.3f}s for request "
            f"{ticket.request_id!r}, key {ticket.put_key!r}"
        )
        if ticket._state is DeliveryState.QUEUED:
            return self._fail_request_locked(ticket, error)
        self._quarantine_locked(error, primary_ticket=ticket)
        return True

    def _quarantine_locked(
        self,
        error: BaseException,
        *,
        primary_ticket: DeliveryTicket | None,
    ) -> None:
        if self._quarantine_error is None:
            self._quarantine_error = error
            self._deadline_changed.notify_all()
        stage_error = self._quarantine_error
        for ticket in tuple(self._tickets):
            if ticket._state in _TERMINAL_STATES:
                continue
            ticket_error = error if ticket is primary_ticket else stage_error
            self._finish_locked(ticket, DeliveryState.FAILED, ticket_error)

    def _finish_locked(
        self,
        ticket: DeliveryTicket,
        state: DeliveryState,
        error: BaseException | None,
    ) -> bool:
        if ticket._state in _TERMINAL_STATES:
            return False
        ticket._state = state
        ticket._error = error
        self._tickets.discard(ticket)
        ticket._event.set()
        return True
