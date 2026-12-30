# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real process and control lifetimes with deterministic CPU SDK doubles."""

import multiprocessing
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from tests.distributed.omni_connectors import _read_double as hw
from vllm_omni.distributed.omni_connectors.connectors.base import PermanentTransferError

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
devices = hw.devices
_SAMPLE = b"test vector"


def _wait(predicate):
    deadline = time.monotonic() + 4
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.004)


def _check_gil_stall(env):
    # A foreign call can block every Python thread past the deadline.
    # The owner must still respect the deadline when control returns.
    tx = env.open(True)
    rx = env.open(False)
    assert tx.put(0, 1, "stall", _SAMPLE)[0]
    env.fault = "hold_gil"
    with pytest.raises(PermanentTransferError):
        rx.get_with_deadline(0, 1, "stall", deadline=time.monotonic() + 0.25)
    _wait(lambda: tx.health()["released"] == 1)
    assert env.reads == 1
    for owner in (rx, tx):
        owner.close()
        assert owner.drain(timeout=2)


def _producer(pipe, name, port, directory):
    with pytest.MonkeyPatch.context() as patch, contextmanager(hw._device)(name, patch, directory) as env:
        _check_gil_stall(env)
        env.port = port
        sender = env.open(True, max_pending_transfers=3, memory_pool_size=32768)
        for key in ("a", "b", "c"):
            assert sender.put(0, 1, key, _SAMPLE)[0]
        engine = env.engines[-1]
        pipe.send((engine.key, engine.port))
        while pipe.recv():
            health = sender.health()
            pipe.send((health["grants"], health["released"]))


def test_release_recovery_and_producer_death(devices, tmp_path):
    # Control traffic uses the real authenticated endpoint. The SDK double
    # writes a known local vector and never follows a foreign address.
    context = multiprocessing.get_context("spawn")
    control, child = context.Pipe()
    producer = context.Process(target=_producer, args=(child, devices.name, devices.port, tmp_path / "other"))
    producer.start()
    child.close()
    try:
        pid = producer.pid
        assert pid is not None
        assert control.poll(90)
        key, port = control.recv()
        devices.engines.append(SimpleNamespace(key=key, port=port, data=_SAMPLE))
        rx = devices.open(
            False, max_pending_transfers=1, control_timeout_ms=2500, transfer_timeout_ms=5000, shutdown_grace_ms=1500
        )
        with ThreadPoolExecutor(1) as pool:
            devices.resume.clear()
            first = pool.submit(rx.get, 0, 1, "a")
            assert devices.started.wait(3)
            os.kill(pid, signal.SIGSTOP)
            devices.resume.set()
            assert first.result(timeout=2)[0].to_bytes() == _SAMPLE
            # One SDK slot. The verified read no longer occupies it while
            # exact RELEASE is being repaired across a temporary outage.
            devices.started.clear()
            devices.resume.clear()
            second = pool.submit(rx.get, 0, 1, "b")
            _wait(lambda: rx.health()["pending_reads"] == 1)
            time.sleep(0.85)
            assert rx.health()["pending_releases"] == 1
            assert devices.reads == 1 and not second.done()
            os.kill(pid, signal.SIGCONT)
            # The owner is now inside B's SDK call. The retry window
            # for A expires before the owner can service it again.
            try:
                assert devices.started.wait(2)
                time.sleep(1.6)
                assert rx.health()["pending_releases"] == 1
            finally:
                devices.resume.set()
            assert second.result(timeout=3)[0].to_bytes() == _SAMPLE
            _wait(lambda: not rx.health()["pending_releases"])
            control.send(True)
            assert control.poll(4) and control.recv() == (2, 2)
            assert not rx.health()["release_errors"]

            devices.started.clear()
            devices.resume.clear()
            last = pool.submit(rx.get, 0, 1, "c")
            assert devices.started.wait(3)
            os.kill(pid, signal.SIGSTOP)
            devices.resume.set()
            assert last.result(timeout=2)[0].to_bytes() == _SAMPLE
            producer.kill()
            producer.join(timeout=4)
            assert not producer.is_alive()
        rx.close()
        assert not rx.drain(timeout=4)
        assert rx.health()["release_errors"] == 1 and devices.reads == 3
        assert devices.engines[-1].closed == 1
    finally:
        devices.resume.set()
        control.close()
        if producer.is_alive():
            producer.kill()
            producer.join(timeout=5)


@pytest.mark.parametrize("action", ["error", "close"])
def test_registration_survives_in_flight_staging(devices, action, monkeypatch):
    sender = devices.open(True, max_pending_transfers=1)
    device = "npu:0" if devices.name == hw.YR else "cuda:0"
    tensor = type(torch.empty(1, device=device))
    copy = tensor.copy_
    staged, resume = threading.Event(), threading.Event()

    def pause(target, *args, **kwargs):
        value = copy(target, *args, **kwargs)
        staged.set()
        assert resume.wait(4)
        if action == "error":
            raise RuntimeError("injected staging fault")
        return value

    monkeypatch.setattr(tensor, "copy_", pause)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(sender.put, 0, 1, "staging", _SAMPLE)
        try:
            assert staged.wait(3)
            if action == "close":
                sender.close()
                assert not sender.drain()
            assert devices.engines[0].registered and sender.health()["held_entries"] == 1
            assert not sender.health()["pending_requests"]
        finally:
            resume.set()
        if action == "error":
            with pytest.raises(RuntimeError, match="injected staging fault"):
                pending.result(timeout=3)
        else:
            with pytest.raises(InterruptedError):
                pending.result(timeout=3)
    sender.close()
    assert not sender.health()["puts"] and not sender.health()["grants"]
    if action == "error":
        assert not sender.drain(timeout=2)
        assert devices.engines[0].registered and not devices.engines[0].closed
    else:
        assert sender.drain(timeout=2)
        assert devices.engines[0].closed == 1
