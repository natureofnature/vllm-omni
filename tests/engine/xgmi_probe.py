# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Isolated Linux child-process checks for the actual XGMI launcher."""

from __future__ import annotations

import contextlib
import ctypes
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch


def _launcher():
    # Load the dependency-free launch module directly in the inner processes.
    # The separate process-manager test exercises its engine-package import.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_omni" / "engine"))
    import xgmi_launch

    return xgmi_launch


def _wait(check, timeout=20):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "supervision did not converge"
        time.sleep(0.01)


def _stage(path, stage, scenario, _xgmi_guard):
    assert _xgmi_guard.active(stage, "deployment")
    assert not _xgmi_guard.active(stage, "other")
    assert os.getpid() == os.getsid(0)
    if scenario == "broken_control":
        reader, writer = os.pipe()
        os.close(reader)
        os.dup2(writer, 2)
        os.close(writer)
    if scenario == "guard_stall" and stage == 1:
        (path / str(stage)).touch()
        ctypes.PyDLL(None).sleep(30)
        raise AssertionError("independent guard did not exit")
    (path / str(stage)).touch()
    _xgmi_guard.wait_for_drain()
    assert not _xgmi_guard.active(stage, "deployment")
    if scenario == "clean_exit":
        raise SystemExit(None if stage == 0 else 0)


def _pre_hello(launch, ctx, scenario):
    """Exit before H, then consume the child's wait status outside the supervisor."""
    unpause = threading.Event()
    with patch.object(launch.XgmiLaunchGroup, "_attest", lambda self: unpause.wait(5)):
        group = launch.XgmiLaunchGroup("deployment", 15)
        with patch.object(launch, "_run_rank", _early_exit):
            if scenario == "pre_h_no_fd":
                with patch.object(os, "pidfd_open", side_effect=PermissionError):
                    try:
                        group.spawn(ctx, 0, _stage, {})
                    except PermissionError:
                        pass
                    else:
                        raise AssertionError("parent pidfd failure did not abort spawn")
                assert not group._handles
            else:
                group.spawn(ctx, 0, _stage, {})
                assert 0 in group._handles
        proc = group._children[0]
        assert os.waitpid(proc.pid, 0) == (proc.pid, 0)
        group.request_stop()
        with (
            patch.object(proc, "kill", side_effect=AssertionError("raw escalation")),
            patch.object(launch, "_KILL_AFTER", 0),
        ):
            if scenario == "pre_h_poll":
                # Recreate the gap between Popen.poll's waitpid and returncode store.
                def lost_status(*args):
                    threading.Timer(0.025, setattr, args=(proc._popen, "returncode", 0)).start()
                    raise ChildProcessError

                with patch.object(os, "waitid", side_effect=lost_status):
                    unpause.set()
                    assert group.terminated.wait(2)
                assert group.exits == {0: 0} and not group.failure
            else:
                unpause.set()
                assert group.terminated.wait(2)
                assert group.exits == {0: None} and "already reaped" in group.failure
            group.shutdown()


def _early_exit(*args):
    pass


def _group(scenario, path, report):
    os.setsid()
    launch = _launcher()
    ctx = mp.get_context("spawn")
    if scenario == "exposed":
        from tests.distributed.omni_connectors.test_xgmi_device import _exposed_owner

        _exposed_owner(path, report)
        return
    if scenario.startswith("pre_h_"):
        _pre_hello(launch, ctx, scenario)
        report.send(("ok", scenario))
        return

    def pause(_self):
        (path / "pause").touch()
        time.sleep(30)

    if scenario == "before_handshake":
        launch.XgmiLaunchGroup._attest = pause
    if scenario == "before_grant":
        launch.XgmiLaunchGroup._grant = pause
    group = launch.XgmiLaunchGroup("deployment", 15)
    for stage in range(3):
        kwargs = dict(path=path, stage=stage, scenario=scenario)
        if scenario == f"spawn_{stage}":
            with patch.object(ctx, "Process", side_effect=RuntimeError("spawn failed")):
                try:
                    group.spawn(ctx, stage, _stage, kwargs)
                except RuntimeError as error:
                    assert "spawn failed" in str(error)
                else:
                    raise AssertionError("unexpected launch")
            group.shutdown()
            assert list(group.exits) == list(reversed(range(stage)))
            assert not any((path / str(i)).exists() for i in range(3))
            report.send(("ok", scenario))
            return
        group.spawn(ctx, stage, _stage, kwargs)
    if scenario.startswith("before_"):
        _wait(lambda: (path / "pause").exists())
    else:
        _wait(lambda: all((path / str(i)).exists() for i in range(3)))
    if scenario in ("before_grant", "before_handshake", "owner_kill", "inherited_socket", "broken_control"):
        holder = None
        if scenario == "broken_control":
            # Force native escalation after losing the control socket
            # and the reader of stderr. The guard must never panic.
            signal.pidfd_send_signal(group._handles[2], signal.SIGSTOP)
            proc = group._children[2]
            assert os.waitpid(proc.pid, os.WUNTRACED)[0] == proc.pid
        if scenario == "inherited_socket":
            # A fork+exec inherits the supervisor's socket ends, suppressing EOF.
            fds = tuple(s.fileno() for s in group._sockets.values())
            holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], pass_fds=fds)
        report.send(("kill", [p.pid for p in group._children.values()], holder.pid if holder else None))
        time.sleep(30)
        raise AssertionError("supervisor should have died")
    if scenario == "finalizer":
        report.send(("ok", scenario))
        return
    if scenario == "external_wait":
        done = threading.Event()
        reap = group._reap

        def concurrent(stage):
            assert done.wait(5)
            reap(stage)

        with patch.object(group, "_reap", side_effect=concurrent):
            group.request_stop()
            proc = group._children[2]
            assert os.waitpid(proc.pid, 0)[0] == proc.pid
            done.set()
            group.shutdown()
        assert group.exits == {2: None, 1: 0, 0: 0}
        assert "already reaped" in group.failure
        report.send(("ok", scenario))
        return
    if scenario == "stuck":
        # Simulate an unkillable importer with all three guards suspended.
        # Inject the failed signal only in this parent process.
        for fd in group._handles.values():
            signal.pidfd_send_signal(fd, signal.SIGSTOP)
        for p in group._children.values():
            assert os.waitpid(p.pid, os.WUNTRACED)[0] == p.pid
        with (
            patch.object(signal, "pidfd_send_signal", side_effect=PermissionError),
            patch.object(launch, "_KILL_AFTER", 0.1),
        ):
            group._stop.set()
            _wait(lambda: group.failure is not None)
            assert not group.terminated.is_set() and not group.exits
            assert not launch._ready(list(group._handles.values()), 0)
        for fd in group._handles.values():
            signal.pidfd_send_signal(fd, signal.SIGCONT)
    elif scenario == "guard_stall":
        signal.pidfd_send_signal(group._handles[2], signal.SIGSTOP)
    elif scenario == "sigint":
        try:
            os.killpg(os.getpgrp(), signal.SIGINT)
        except KeyboardInterrupt:
            pass
    elif scenario in ("term", "crash_0", "crash_1"):
        rank = 1 if scenario == "crash_1" else 0
        sig = signal.SIGTERM if scenario == "term" else signal.SIGKILL
        signal.pidfd_send_signal(group._handles[rank], sig)
        assert group.terminated.wait(20)
        assert group.failure
        if sig == signal.SIGKILL:
            assert group.exits[rank] == -signal.SIGKILL
            assert "before its importer" in group.failure
    group.shutdown()
    assert list(group.exits) == [2, 1, 0]
    assert all(p.exitcode is not None for p in group._children.values())
    if scenario == "guard_stall":
        assert group.exits[2] == -signal.SIGKILL and group.exits[1] == 124
    elif not scenario.startswith("crash_"):
        assert not any(group.exits.values()), group.exits
    report.send(("ok", scenario))


def _exercise(path, scenario):
    ctx = mp.get_context("spawn")
    read, write = ctx.Pipe(False)
    owner = ctx.Process(target=_group, args=(scenario, path, write))
    owner.start()
    write.close()
    try:
        assert read.poll(120 if scenario == "exposed" else 45)
        result = read.recv()
        if result[0] == "kill":
            _, children, holder = result
            with contextlib.ExitStack() as stack:
                handles = [os.pidfd_open(pid) for pid in children]
                for fd in handles:
                    stack.callback(os.close, fd)
                owner.kill()
                owner.join(5)
                assert owner.exitcode == -signal.SIGKILL
                while handles:
                    ready = _launcher()._ready(handles, 12_000)
                    assert ready
                    if scenario != "before_handshake":
                        assert handles[-1] in ready, "exporter exited before importer"
                    for fd in ready:
                        handles.remove(fd)
                for pid in children:
                    assert os.waitpid(pid, 0)[0] == pid
                if holder:
                    # EOF is still suppressed at this point.
                    assert os.waitpid(holder, os.WNOHANG)[0] == 0
                    os.kill(holder, signal.SIGKILL)
                    os.waitpid(holder, 0)
        else:
            assert result == ("ok", scenario)
            owner.join(15)
            assert owner.exitcode == 0
        print("ok", scenario, flush=True)
    finally:
        read.close()
        if owner.is_alive():
            owner.kill()
            owner.join(10)


if __name__ == "__main__":
    # Isolate intentional supervisor loss. This test process reaps the
    # orphaned stage processes instead of depending on container PID 1.
    assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    for mode in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as directory:
            _exercise(Path(directory), mode)
