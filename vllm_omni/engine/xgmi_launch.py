# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Private launch group for the three local MoRI XGMI stages.

The parent owns and reaps real multiprocessing children. A second, independent
guard in each child retains authenticated kernel handles to every importer.
That guard can enforce the same exit order even if the parent dies.
"""

from __future__ import annotations

import contextlib
import logging
import os
import select
import signal
import socket
import threading
import time
from multiprocessing.process import BaseProcess
from multiprocessing.util import Finalize
from typing import Any

logger = logging.getLogger(__name__)
_ORDER = (2, 1, 0)
_KILL_AFTER = 8.0


def _ready(fds: list[int], timeout: int | None = None) -> set[int]:
    poller = select.poll()
    for fd in fds:
        poller.register(fd, select.POLLIN)
    return {fd for fd, _ in poller.poll(timeout)}


def _pid(fd: int) -> int:
    if os.readlink(f"/proc/self/fd/{fd}") != "anon_inode:[pidfd]":
        raise RuntimeError("expected an XGMI pidfd")
    with open(f"/proc/self/fdinfo/{fd}") as info:
        for line in info:
            if line.startswith("Pid:"):
                pid = int(line.split()[1])
                if pid > 1:
                    return pid
    raise RuntimeError("dead or unidentifiable XGMI peer")


def _take(sock: socket.socket, tag: bytes, count: int) -> list[int]:
    data, fds, flags, _ = socket.recv_fds(sock, 2, count, socket.MSG_CMSG_CLOEXEC)
    if data != tag or len(fds) != count or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        for fd in fds:
            os.close(fd)
        raise RuntimeError("incomplete XGMI supervision handshake")
    return fds


def _run_rank(sock: socket.socket, parent: int, stage: int, scope: str, target: Any, kwargs: dict[str, Any]) -> None:
    os.setsid()
    guard = None
    failed = True
    try:
        with sock, contextlib.ExitStack() as stack:
            owner = os.pidfd_open(parent)
            stack.callback(os.close, owner)
            if parent != os.getppid():
                raise RuntimeError("orphaned XGMI rank")
            me = os.pidfd_open(os.getpid())
            stack.callback(os.close, me)
            socket.send_fds(sock, [b"H"], [me])
            # No registration before the group has every worker's pidfd.
            # The owner fd also detects parent death if a fork held the socket.
            if owner in _ready([owner, sock.fileno()]):
                raise RuntimeError("XGMI supervisor exited before attestation")
            handles = _take(sock, b"P", 3 - stage)
            for fd in handles:
                stack.callback(os.close, fd)
            import _omni_shm as native

            peers = [(_pid(fd), fd) for fd in handles[1:]]
            guard = native._attest_xgmi(stage, scope, sock.fileno(), handles[0], peers)
            sock.sendall(b"A")
            guard.wait_for_grant()
        target(**kwargs, _xgmi_guard=guard)
        failed = False
    except SystemExit as exit_request:
        # EngineCore.run_busy_loop ends a normal drain with SystemExit.
        if guard is None:
            raise
        failed = exit_request.code not in (0, None)
    except BaseException:
        if guard is not None:
            guard.request_drain()
        logger.exception("XGMI stage %d failed", stage)
        raise
    finally:
        if guard is not None:
            # Never run interpreter finalizers on an exposed rank. Native
            # supervision exits the process after every importer has died.
            guard.park(failed)


class XgmiLaunchGroup:
    """One supervisor, three child processes, no per-rank replacement."""

    def __init__(self, scope: str, timeout: float) -> None:
        import _omni_shm as native

        if not (
            scope
            and timeout > 0
            and callable(getattr(native, "_attest_xgmi", None))
            and getattr(native, "NATIVE_XGMI_ORDERED_API_VERSION", None) == 1
        ):
            raise RuntimeError("a Linux XGMI supervision build and a fresh deployment scope are required")
        self.scope = scope
        self.owner = os.getpid()
        self._self_fd = os.pidfd_open(self.owner)
        self._end = time.monotonic() + timeout
        self._children: dict[int, BaseProcess] = {}
        self._sockets: dict[int, socket.socket] = {}
        self._handles: dict[int, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.terminated = threading.Event()
        self.exits: dict[int, int | None] = {}
        self.failure: str | None = None
        # Run before multiprocessing's implicit non-daemon child joins.
        self._finalizer = Finalize(None, self.shutdown, exitpriority=100)
        try:
            self._thread = threading.Thread(target=self._supervise, daemon=True, name="xgmi-supervisor")
            self._thread.start()
        except BaseException:
            # No workers can be attached before construction returns.
            self._finalizer.cancel()
            self._stop.set()
            if getattr(getattr(self, "_thread", None), "ident", None) is None:
                os.close(self._self_fd)
                self.terminated.set()
            raise

    def spawn(self, context: Any, stage: int, target: Any, kwargs: dict[str, Any]) -> BaseProcess:
        with self._lock:
            if (
                os.getpid() != self.owner
                or context.get_start_method() != "spawn"
                or self._stop.is_set()
                or stage not in _ORDER
                or stage in self._children
            ):
                raise RuntimeError("XGMI requires a fresh, local, three-stage spawn group")
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            try:
                proc: BaseProcess = context.Process(
                    target=_run_rank,
                    name=f"StageEngineCoreProc_stage{stage}_replica0",
                    args=(child, self.owner, stage, self.scope, target, kwargs),
                    daemon=False,
                )
                proc.start()
                self._children[stage] = proc
                # Keep an identity even if bootstrap fails before the worker
                # can send H. Never escalate using a recyclable numeric PID.
                assert proc.pid is not None
                fd = os.pidfd_open(proc.pid)
                try:
                    os.waitid(os.P_PIDFD, fd, os.WEXITED | os.WNOWAIT | os.WNOHANG)
                    self._handles[stage] = fd
                except BaseException:
                    os.close(fd)
                    raise
                self._sockets[stage] = parent
                return proc
            except BaseException:
                parent.close()
                self._stop.set()
                raise
            finally:
                child.close()

    def _wait(self, sock: socket.socket | None = None) -> None:
        while not self._stop.is_set():
            if time.monotonic() >= self._end:
                raise TimeoutError("incomplete XGMI launch group")
            with self._lock:
                if _ready(list(self._handles.values()), 0):
                    raise RuntimeError("XGMI worker exited during startup")
                if sock is None and len(self._children) == 3:
                    return
            if sock is None:
                self._stop.wait(0.02)
            elif _ready([sock.fileno()], 50):
                return
        raise RuntimeError("XGMI launch stopped before grant")

    def _attest(self) -> None:
        self._wait()
        for stage in _ORDER:
            sock = self._sockets[stage]
            self._wait(sock)
            (fd,) = _take(sock, b"H", 1)
            try:
                proc = self._children[stage]
                pid = _pid(fd)
                if proc.pid != pid or _pid(self._handles[stage]) != pid or os.getsid(pid) != pid or proc.daemon:
                    raise RuntimeError("XGMI worker identity or session mismatch")
            finally:
                os.close(fd)
        for stage in _ORDER:
            fds = [self._self_fd, *(self._handles[i] for i in _ORDER if i > stage)]
            socket.send_fds(self._sockets[stage], [b"P"], fds)
        for sock in self._sockets.values():
            self._wait(sock)
            if sock.recv(2) != b"A":
                raise RuntimeError("XGMI worker refused supervision")
        self._grant()

    def _grant(self) -> None:
        with self._lock:
            if not self._stop.is_set():
                grant = b"G" + b"".join(_pid(self._handles[i]).to_bytes(4, "little") for i in range(3))
                for sock in self._sockets.values():
                    sock.sendall(grant)

    def _supervise(self) -> None:
        try:
            self._attest()
            watchers = [*self._handles.values(), *(s.fileno() for s in self._sockets.values())]
            while not self._stop.is_set():
                ready = _ready(watchers, 50)
                if ready and not self._stop.is_set():
                    # A fatal signal can close the socket before its
                    # pidfd becomes readable. Classify it conservatively,
                    # but still wait for real termination in _reap.
                    lost = {i for i, sock in self._sockets.items() if sock.fileno() in ready and sock.recv(2) != b"S"}
                    exited = _ready(list(self._handles.values()), 0)
                    for stage in reversed(_ORDER):
                        if stage in lost or self._handles[stage] in exited:
                            if any(self._handles[i] not in exited for i in _ORDER if i > stage):
                                raise RuntimeError(f"XGMI exporter {stage} exited before its importer")
                            raise RuntimeError(f"XGMI worker {stage} exited unexpectedly")
                    raise RuntimeError("XGMI worker requested group shutdown")
        except BaseException as error:
            if not self._stop.is_set():
                self.failure = str(error)
                logger.error("XGMI launch failed: %s", self.failure)
        finally:
            with self._lock:
                self._stop.set()
            for sock in self._sockets.values():
                with contextlib.suppress(OSError):
                    sock.sendall(b"S")
            for stage in _ORDER:
                if stage in self._children:
                    self._reap(stage)
            for sock in self._sockets.values():
                sock.close()
            for fd in (self._self_fd, *self._handles.values()):
                os.close(fd)
            self.terminated.set()

    def _reap(self, stage: int) -> None:
        proc = self._children[stage]
        assert proc.pid is not None
        fd = self._handles.get(stage)
        end = time.monotonic() + _KILL_AFTER
        while proc.exitcode is None:
            # A process sentinel may be held by a descendant or closed early.
            # Missing fd means spawn failed before any possible grant.
            if fd is None:
                time.sleep(0.05)
            if (fd is None or _ready([fd], 100)) and proc.exitcode is None:
                try:
                    kind, ref = (os.P_PID, proc.pid) if fd is None else (os.P_PIDFD, fd)
                    os.waitid(kind, ref, os.WEXITED | os.WNOWAIT | os.WNOHANG)
                except ChildProcessError:
                    # A concurrent Popen.poll may still be storing the status.
                    for _ in range(10):
                        time.sleep(0.01)
                        if proc.exitcode is not None:
                            break
                    else:
                        self.exits[stage] = None
                        self.failure = f"XGMI worker {stage} already reaped by another waiter"
                        logger.error("%s", self.failure)
                        return
                    break
            if proc.exitcode is None and time.monotonic() >= end:
                self.failure = f"XGMI worker {stage} has not terminated"
                logger.error("%s. Keeping upstream exporters alive.", self.failure)
                with contextlib.suppress(OSError):
                    if fd is not None:
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                end = time.monotonic() + 1
        proc.join()
        self.exits[stage] = proc.exitcode
        if proc.exitcode and not self.failure:
            self.failure = f"XGMI worker {stage} exit code {proc.exitcode}"
            logger.error("%s", self.failure)

    def request_stop(self) -> None:
        with self._lock:
            self._stop.set()

    def shutdown(self) -> None:
        if os.getpid() != self.owner:
            return
        self.request_stop()
        self.terminated.wait()


def prepare_xgmi_group(plans: Any, groups: dict, resolve: Any, timeout: float) -> XgmiLaunchGroup | None:
    """Refuse unsupported placement before any guard can grant registration."""

    def edges(replica: Any) -> dict:
        spec = getattr(replica, "stage_connector_spec", None)
        extra = spec.get("extra") if isinstance(spec, dict) else None
        links = extra.get("runtime_links") if isinstance(extra, dict) else None
        return links if isinstance(links, dict) else {}

    def selected(link: dict) -> bool:
        return (
            isinstance(link, dict)
            and link.get("name") == "MoriTransferEngineConnector"
            and link.get("extra", {}).get("backend_type") == "xgmi"
        )

    if not any(selected(link) for plan in plans for r in plan.replicas for link in edges(r).values()):
        return None

    from vllm.v1.executor import UniProcExecutor

    if [p.stage_id for p in plans] != [0, 1, 2] or len(groups) != 3 or any(len(g) != 1 for g in groups.values()):
        raise ValueError("XGMI requires three independently spawned local stages")
    devices = set()
    scopes = set()
    for stage, plan in enumerate(plans):
        if len(plan.replicas) != 1:
            raise ValueError("XGMI does not support replicas")
        replica = plan.replicas[0]
        expected = ({"outbound"}, {"inbound", "outbound"}, {"inbound"})[stage]
        links = edges(replica)
        if links.keys() != expected or not all(selected(link) for link in links.values()):
            raise ValueError("XGMI requires exactly two supervised worker edges")
        for side, link in links.items():
            options = link["extra"]
            source = stage if side == "outbound" else stage - 1
            if (
                options.get("experimental_read") is not True
                or options.get("implementation", "rust") != "rust"
                or (link.get("source"), link.get("target")) != (source, source + 1)
            ):
                raise ValueError("XGMI requires two explicitly enabled adjacent native links")
        scopes.add(replica.stage_connector_spec["extra"]["wakeup_scope"])
        physical = resolve(replica)
        model = replica.stage_vllm_config.model_config
        pc = replica.stage_vllm_config.parallel_config
        if (
            replica.launch_mode != "local"
            or replica.replica_id != 0
            or replica.num_replicas != 1
            or replica.metadata.stage_type == "diffusion"
            or replica.metadata.stage_id != stage
            or not physical
            or len(physical) != 1
            or replica.executor_class is not UniProcExecutor
            or (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.data_parallel_size) != (1, 1, 1)
            or getattr(pc, "enable_fault_tolerance", False)
            or model.model_stage != ("thinker", "talker", "code2wav")[stage]
            or model.worker_type != ("ar" if stage < 2 else "generation")
            or not model.async_chunk
        ):
            raise ValueError("XGMI requires one local UniProcExecutor per streaming Omni stage")
        devices.update(physical)
    if len(devices) != 3 or len(scopes) != 1:
        raise ValueError("XGMI requires three distinct devices and one deployment scope")
    return XgmiLaunchGroup(scopes.pop(), timeout)
