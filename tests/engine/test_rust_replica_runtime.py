# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real SHM Runtime processes behind checked local replica admissions."""

from __future__ import annotations

import multiprocessing as mp
import time
from contextlib import ExitStack
from uuid import uuid4

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _serve(pipe, scope, atomic, widths, stage, index, enrollment):
    import _omni_shm as native

    owner = native.ReplicaOwner(stage, index, enrollment, uuid4().hex, widths)
    rt = native.Runtime(scope, stage, atomic, 1, 1)
    pipe.send(owner.report())
    sequence = 0
    pending = None
    while True:
        action, *args = pipe.recv()
        if action == "close":
            assert pending is None
            pipe.send(rt.close(2))
            return
        if action == "cleanup":
            stream, gen = args
            removed = rt.cleanup(stream, gen)
            rt.retire(stream, gen)
            pipe.send(removed)
            continue
        if action == "ack":
            assert pending is not None
            assert rt.ack(pending) and rt.lookup(pending) == "acknowledged"
            pending = None
            pipe.send(True)
            continue
        if action == "foreign":
            pipe.send(rt.ack(args[0]))
            continue
        if action in {"claim", "cancel"}:
            assert pending is not None
            if action == "cancel":
                rt.cancel(args[0], pending[0])
            while True:
                events = rt.wait_events()
                assert events
                received = [e for e in events if e[3] == "recv"]
                if received:
                    [event] = received
                    assert event[0] == pending
                    pipe.send(event)
                    break
            continue
        stream, gen, key, stamp, *payload = args
        try:
            owner.check(stream, stamp)
        except ValueError:
            pipe.send("rejected")
            continue
        sequence += 1
        op = gen, sequence
        end = time.monotonic() + 10
        if action == "send":
            assert rt.try_send(op, stream, stage + 1, key, payload[0], end, 4) == "accepted"
            assert rt.wait_send(op)[0] == "published"
            assert rt.ack(op) and rt.lookup(op) == "acknowledged"
        else:
            assert action == "register" and pending is None
            assert rt.authorize_recv(op, stream, key, None, end) == "accepted"
            pending = op
        pipe.send(op)


class _Peer:
    def __init__(self, stack, scope, atomic, widths, stage, index):
        native = pytest.importorskip("_omni_shm")
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        enrollment = uuid4().hex
        self.worker = context.Process(target=_serve, args=(child, scope, atomic, widths, stage, index, enrollment))
        self.worker.start()
        child.close()
        stack.callback(self.close)
        report = self.read()
        assert report[:3] == (stage, index, enrollment)
        self.owner = native.ReplicaOwner(*report)

    def read(self):
        assert self.pipe.poll(15)
        return self.pipe.recv()

    def send(self, action, *args):
        self.pipe.send((action, *args))
        return self.read()

    def stop(self):
        self.worker.kill()
        self.worker.join(5)
        assert self.worker.exitcode is not None and self.worker.exitcode < 0

    def close(self):
        try:
            if self.worker.is_alive():
                assert self.send("close") == "clean"
                self.worker.join(5)
                assert self.worker.exitcode == 0
        finally:
            if self.worker.is_alive():
                self.stop()
            self.worker.close()
            self.pipe.close()


@pytest.mark.parametrize("widths", [(1, 2), (1, 1, 4), (1, 2, 2), (1, 3, 2), (1, 4, 1)])
@pytest.mark.parametrize("atomic", [False, True])
def test_interleaved_stage_wakes_do_not_authorize_an_unbound_consumer(widths, atomic):
    scope = uuid4().hex
    stage = len(widths) - 2
    with ExitStack() as stack:

        def members(side):
            return [_Peer(stack, scope, atomic, widths, side, index) for index in range(widths[side])]

        sources = members(stage)
        targets = members(stage + 1)
        commands = []
        for i in range(2 * max(widths)):
            tx = sources[i % len(sources)]
            rx = targets[i % len(targets)]
            stream = uuid4().hex
            key = f"{stream}_{stage}_0"
            payload = f"owner-{i}".encode()
            args = stream, i + 1, key
            commands.append((tx, rx, args, payload))
            # A delayed prewarm must always probe an already available key,
            # even if the peer saw the wake before it had any credit.
            tx.send("send", *args, tx.owner.stamp(stream), payload)

        for tx, rx, args, payload in reversed(commands):
            stream, generation, key = args
            stamp = rx.owner.stamp(stream)
            for other in targets:
                if other is not rx:
                    assert other.send("register", *args, stamp) == "rejected"
            for index in range(2):
                chunk = f"{stream}_{stage}_{index}"
                op = rx.send("register", stream, generation, chunk, stamp)
                if index:
                    tx.send("send", stream, generation, chunk, tx.owner.stamp(stream), payload * 2)
                event = rx.send("claim")
                assert event == (op, stream, chunk, "recv", "claimed", payload * (1 + index), None)
                # ACK is strictly local. The sender already settled its own op.
                assert not tx.send("foreign", op)
                assert rx.send("ack")
            tx.send("cleanup", stream, generation)
            rx.send("cleanup", stream, generation)


@pytest.mark.parametrize("after_claim", [False, True])
@pytest.mark.parametrize("atomic", [False, True])
def test_replica_death_before_or_after_claim_keeps_stale_grants_fenced(atomic, after_claim):
    native = pytest.importorskip("_omni_shm")
    scope = uuid4().hex
    with ExitStack() as stack:

        def launch(stage, index):
            return _Peer(stack, scope, atomic, (1, 2), stage, index)

        tx, old, survivor = launch(0, 0), launch(1, 0), launch(1, 1)
        wire = uuid4().hex
        key = f"{wire}_0_0"
        old_stamp = old.owner.stamp(wire)
        tx.send("send", wire, 1, key, tx.owner.stamp(wire), b"old")
        if after_claim:
            old.send("register", wire, 1, key, old_stamp)
            assert old.send("claim")[5] == b"old"
        old.stop()
        replacement = launch(1, 0)
        for peer in (survivor, replacement):
            assert peer.send("register", wire, 1, key, old_stamp) == "rejected"
        tx.send("cleanup", wire, 1)
        probe = native.ShmBackend(scope, 1, atomic)
        stack.callback(probe.close)
        assert probe.claim(key)[0] == "miss"
        fresh = uuid4().hex
        args = fresh, 2, f"{fresh}_0_0"
        survivor.send("register", *args, survivor.owner.stamp(fresh))
        tx.send("send", *args, tx.owner.stamp(fresh), b"new")
        assert survivor.send("claim")[5] == b"new"
        assert survivor.send("ack")
        tx.send("cleanup", fresh, 2)
        survivor.send("cleanup", fresh, 2)
        # Revocation with no publication leaves no phantom read.
        last = uuid4().hex
        survivor.send("register", last, 3, f"{last}_0_0", survivor.owner.stamp(last))
        assert survivor.send("cancel", last)[4] == "cancelled"
        assert survivor.send("ack")
        survivor.send("cleanup", last, 3)
