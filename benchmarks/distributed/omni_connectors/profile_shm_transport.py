# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Linux-only diagnostic wrapper for shm_transport.py, with the same CLI.

Regions overlap. The extra probes change the timings. Keep these results
separate from uninstrumented latency and throughput comparisons.
"""

import threading
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

from benchmarks.distributed.omni_connectors import shm_transport as bench

clock = time.monotonic_ns
cpu = time.thread_time_ns


def tasks():
    """Linux thread CPU and runnable-delay counters in ns, keyed by task ID."""
    names = {t.native_id: t.name for t in threading.enumerate()}
    sample = {}
    for path in Path("/proc/self/task").iterdir():
        try:
            name = names.get(int(path.name)) or (path / "comm").read_text().strip()
            running, delay, _ = map(int, (path / "schedstat").read_text().split())
            sample[path.name] = (name, running, delay)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sample


def copy_reference(size):
    # Separate allocation and copy reference after the measured transport.
    view = memoryview(bytearray(size))
    samples = []
    for _ in range(32):
        start = cpu()
        value = view.tobytes()
        samples.append(cpu() - start)
        del value
    return bench._quantiles(samples)


class Profile:
    def __init__(self, pipe, stage, warmup, waves):
        self.pipe = pipe
        self.stage = stage
        self.first = warmup - 1 if warmup else "ready"
        self.last = warmup + waves - 1
        self.active = False
        self.calls = defaultdict(list)
        self.required = set()
        self.queued = {}
        self.age = []
        self.backend = None

    def boundary(self, message):
        # The receiver sends, and the producer consumes, a wave fence.
        # Snapshot only while the MRv2 plane and its progress threads live.
        if message == self.first:
            self.before = tasks()
            self.stalls = self.backend.stalls if self.backend else 0
            self.stall_seconds = self.backend.stall_seconds if self.backend else 0
            self.active = True
        elif message == self.last:
            self.active = False
            self.native_stalls = self.backend.stalls - self.stalls if self.backend else None
            self.native_stall_s = self.backend.stall_seconds - self.stall_seconds if self.backend else None
            # This scan falls inside the original process CPU timer.
            scan_start = cpu()
            self.after = tasks()
            self.scan_cpu_ns = cpu() - scan_start

    def send(self, message):
        if self.stage:
            self.boundary(message)
        self.pipe.send(message)

    def recv(self):
        message = self.pipe.recv()
        if not self.stage:
            self.boundary(message)
        return message

    def install(self, patches, owner, method, region):
        if region is not None:
            self.required.add(region)
        original = getattr(owner, method)

        @wraps(original)
        def measured(*args, **kwargs):
            if method == "_submit":
                self.backend = args[0]
            if not self.active:
                return original(*args, **kwargs)
            if method == "__init__":
                result = original(*args, **kwargs)
                self.queued[args[0].put_key] = clock()
                return result
            if method == "mark_in_flight" or (method == "_submit" and not self.stage):
                key = args[0].put_key if method == "mark_in_flight" else args[4]
                if key in self.queued:
                    self.age.append(clock() - self.queued.pop(key))
            wall_start, cpu_start = clock(), cpu()
            try:
                return original(*args, **kwargs)
            finally:
                used = cpu() - cpu_start
                self.calls[region].append((clock() - wall_start, used))

        patches.enter_context(patch.object(owner, method, measured))

    def report(self, result, chunks):
        threads = {}
        for tid, (name, running, delay) in self.after.items():
            if tid in self.before:
                _, initial, queued = self.before[tid]
                threads[tid] = dict(
                    name=name,
                    cpu_us_chunk=(running - initial) / chunks / 1000,
                    runnable_delay_us_chunk=(delay - queued) / chunks / 1000,
                )
        regions = {}
        for name, samples in self.calls.items():
            wall, used = zip(*samples)
            regions[name] = dict(
                calls=len(samples),
                wall=bench._quantiles(wall),
                thread_cpu=bench._quantiles(used),
                cpu_us_chunk=sum(used) / chunks / 1000,
                wall_us_chunk=sum(wall) / chunks / 1000,
            )
        missing = self.required - regions.keys()
        if missing:
            raise RuntimeError(f"No measured calls for {sorted(missing)}. Check hooks and use at least two waves.")
        codec = "decode" if self.stage else "encode"
        if len(self.calls[codec]) != chunks or (not self.stage and len(self.age) != chunks):
            raise RuntimeError(
                f"Bad coverage for {chunks} chunks: {codec}={len(self.calls[codec])}, tickets={len(self.age)}"
            )
        return dict(
            regions=regions,
            threads=threads,
            ticket_age=bench._quantiles(self.age) if self.age else None,
            native_stalls=self.native_stalls,
            native_stall_s=self.native_stall_s,
            closing_scan_cpu_ns=self.scan_cpu_ns,
            copy_reference_thread_cpu=copy_reference(result["fixture_bytes"]),
            cpu_excluding_pulse_us_chunk=(result["cpu_ns"] - result["pulse_cpu_ns"] - self.scan_cpu_ns) / chunks / 1000,
        )


def profile(run, case, stage, pipe, warmup, waves, busy_us):
    from vllm_omni.distributed.omni_connectors.connectors import shm_connector as shm
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
    from vllm_omni.worker import rust_connector
    from vllm_omni.worker.delivery import DeliveryTicket
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    probe = Profile(pipe, stage, warmup, waves)
    with ExitStack() as patches:

        def watch(owner, method, label):
            probe.install(patches, owner, method, label)

        if stage:
            watch(OmniSerde, "deserialize", "decode")
            watch(OmniRunnerDataPlane, "_consume_stage_payload", "apply")
        else:
            watch(OmniSerde, "serialize", "encode")
            watch(OmniSerde, "serialize_into", "encode")
            watch(rust_connector.NativeDelivery if case["arm"] == "D" else DeliveryTicket, "__init__", None)
            if case["arm"] != "D":
                watch(DeliveryTicket, "mark_in_flight", "start")
                watch(DeliveryTicket, "wait", "wait")
        if case["arm"] == "D":
            watch(rust_connector.RustConnector, "_submit", "authorize" if stage else "submit")
            if not stage:
                watch(rust_connector.RustConnector, "_settle", "settle")
        elif case["arm"] == "C":
            import _omni_shm

            method = "claim_batch" if stage else "publish_batch"
            watch(_omni_shm, method, method)
        elif stage:
            watch(shm, "_claim_bytes", "claim")
        else:
            # Both modes link an anonymous file here. Locked publication
            # acquires the per-key lock before entering this region.
            watch(shm.SharedMemoryConnector, "_publish_atomic", "publish")

        result = run(case, stage, probe, warmup, waves, busy_us)
    result["diagnostic"] = probe.report(result, case["width"] * waves)
    return result


def worker(*args):
    run = bench._run
    with patch.object(bench, "_run", lambda *parts: profile(run, *parts)):
        bench._worker(*args)


if __name__ == "__main__":
    # The child imports a fresh module under spawn. Only this diagnostic
    # launch replaces the target function selected by the standard runner.
    with patch.object(bench, "_worker", worker):
        bench.main()
