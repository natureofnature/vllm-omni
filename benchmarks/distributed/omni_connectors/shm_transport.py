# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure an isolated MRv2 SHM edge in two processes, with a scheduler sink.

A wave contains one chunk per stream. The producer waits for all streams to
be consumed before starting another wave. This excludes the model and bounds
unread bytes independently of the transport. Throughput includes the control
pipe and validation. Send-to-ready latency excludes the return handshake.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import random
import sys
import tempfile
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

ARMS = {"A": "python", "B": "python_batch", "C": "rust_helper", "D": "rust"}


def identity(transfer_manager, request, pooling_output, **kwargs):
    return pooling_output


def _plane(case, stage):
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

    os.environ["VLLM_OMNI_CONNECTOR_BACKEND"] = ARMS[case["arm"]]
    model = SimpleNamespace(
        stage_id=stage,
        worker_type="ar",
        model_stage="talker" if stage else "thinker",
        use_v2_model_runner=True,
        async_chunk=True,
        custom_process_next_stage_input_func=None if stage else f"{__name__}.identity",
        stage_connector_config={
            "name": "SharedMemoryConnector",
            "extra": {
                "stage_id": stage,
                "role": "receiver" if stage else "sender",
                "wakeup_scope": case["scope"],
                "atomic_chunk_shm": case["mode"] == "atomic",
            },
        },
    )
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=case["width"]))
    plane = OmniRunnerDataPlane(config, model)
    selected = getattr(plane._connector_backend, "name", "python")
    if selected != ARMS[case["arm"]]:
        plane.close()
        raise RuntimeError(f"Unexpected backend {selected}")
    return plane


def _request(lane):
    return SimpleNamespace(
        request_id=f"i{lane}", req_id=f"i{lane}", external_req_id=f"e{lane}", additional_information=None
    )


def _payload(tensor, lane, seq, finished):
    return {
        "embed": {"decode": tensor},
        "meta": {
            "override_keys": [("embed", "decode"), ("meta", "override_keys")],
            "lane": lane,
            "seq": seq,
            "finished": finished,
        },
    }


def _receive(plane, events, expected, tensors, seq, finished):
    import torch

    remaining = set(expected)
    arrivals = []
    while remaining:
        ready, output = events.get(timeout=30)
        ids = output.chunk_ready_req_ids | output.chunk_finished_req_ids
        if not ids or not ids <= remaining:
            raise RuntimeError(f"Unexpected scheduler event at wave {seq}: {output}")
        for req_id in sorted(ids):
            data = plane.pop_local_stage_payload(req_id)
            lane = expected[req_id]
            if data is None or data["meta"]["lane"] != lane or data["meta"]["seq"] != seq:
                raise RuntimeError(f"Out of order delivery for {req_id} at wave {seq}")
            if finished != (req_id in output.chunk_finished_req_ids):
                raise RuntimeError(f"Wrong terminal state for {req_id} at wave {seq}")
            if not torch.equal(data["embed"]["decode"], tensors[lane]):
                raise RuntimeError(f"Tensor mismatch for {req_id} at wave {seq}")
            arrivals.append(ready)
            remaining.remove(req_id)
    return arrivals


@contextmanager
def _contender(busy_us):
    """Optional CPU-time pulse per millisecond of wall time, without catch-up."""
    counter = {"cpu_ns": 0}
    if not busy_us:
        yield counter
        return
    stop = threading.Event()

    def pulse():
        while not stop.is_set():
            end = time.monotonic() + 0.001
            start = time.thread_time_ns()
            target = start + busy_us * 1000
            while time.thread_time_ns() < target:
                pass
            counter["cpu_ns"] += time.thread_time_ns() - start
            stop.wait(max(0, end - time.monotonic()))

    thread = threading.Thread(target=pulse)
    thread.start()
    try:
        yield counter
    finally:
        stop.set()
        thread.join()


def _codec_calibration(sizes):
    """Single-threaded codec costs outside the transport measurement."""
    import torch

    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    codec = OmniSerde()
    results = {}
    for size in sizes:
        obj = _payload(torch.zeros((1, size // 2), dtype=torch.bfloat16), 0, 0, False)
        wire = codec.serialize(obj)
        scratch = bytearray()
        results[size] = {}
        for method, args in (
            (codec.serialize, (obj,)),
            (codec.serialize_into, (obj, scratch)),
            (codec.deserialize, (wire,)),
        ):
            samples = []
            for _ in range(110):
                start = time.monotonic_ns()
                method(*args)
                samples.append(time.monotonic_ns() - start)
            results[size][method.__name__] = _quantiles(samples[10:])
    return results


def _run(case, stage, pipe, warmup, waves, busy_us):
    import torch

    from vllm_omni.core.sched.output import OmniChunkRecvHandle
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    requests = [_request(i) for i in range(case["width"])]
    lanes = {req.request_id: i for i, req in enumerate(requests)}
    base = torch.arange(case["tensor_bytes"] // 2, dtype=torch.int32).remainder_(127).reshape(1, -1)
    tensors = [(base + i).to(torch.bfloat16) for i in range(len(requests))]
    fixture = OmniSerde().serialize(_payload(tensors[0], 0, 0, False))
    stamps = []
    with closing(_plane(case, stage)) as plane, _contender(busy_us) as pulse:
        if stage:
            events: queue.Queue = queue.Queue()
            plane.set_omni_connector_output_sink(lambda out: events.put((time.monotonic_ns(), out)))
            plane.register_receivers([OmniChunkRecvHandle(req.request_id, req.external_req_id) for req in requests])
        pipe.send("ready")
        if pipe.recv() != "ready":
            raise RuntimeError("Invalid peer handshake")
        for seq in range(warmup + waves):
            if seq == warmup:
                wall = time.monotonic_ns()
                cpu = time.process_time_ns()
                load = pulse["cpu_ns"]
            last = seq == warmup + waves - 1
            if stage:
                arrival = _receive(plane, events, lanes, tensors, seq, last)
                if seq >= warmup:
                    stamps.append(arrival)
                pipe.send(seq)
            else:
                entries = [(req, _payload(tensors[i], i, seq, last)) for i, req in enumerate(requests)]
                start = time.monotonic_ns()
                count = plane._publish_chunk_cohort(entries, wait_for_delivery=True)
                completion = time.monotonic_ns()
                if count != len(entries) or pipe.recv() != seq:
                    raise RuntimeError(f"Incomplete cohort at wave {seq}")
                if seq >= warmup:
                    stamps.append([start, completion])
        elapsed = time.monotonic_ns() - wall
        cpu_ns = time.process_time_ns() - cpu
        load_ns = pulse["cpu_ns"] - load
    return {
        "samples_ns": stamps,
        "cpu_ns": cpu_ns,
        "pulse_cpu_ns": load_ns,
        "elapsed_ns": elapsed,
        "affinity": sorted(os.sched_getaffinity(0)),
        "fixture_sha256": hashlib.sha256(fixture).hexdigest(),
        "fixture_bytes": len(fixture),
    }


def _worker(stage, pipe, plan, args, folder):
    if args.cores:
        os.sched_setaffinity(0, {args.cores[stage]})
    import torch

    torch.set_num_threads(1)
    with pipe, (folder / f"{stage}.jsonl").open("w") as out:
        for case in plan:
            result = _run(case, stage, pipe, args.warmup, args.waves, args.busy_us)
            print(json.dumps(result), file=out, flush=True)

    if not stage:
        import vllm

        metadata = {
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "codec": _codec_calibration(args.sizes),
        }
        if {"C", "D"}.intersection(args.arms):
            import _omni_shm

            metadata["extension_sha256"] = hashlib.sha256(Path(_omni_shm.__file__).read_bytes()).hexdigest()
        (folder / "environment.json").write_text(json.dumps(metadata))


def _measure(args, plan, folder):
    ctx = mp.get_context("spawn")
    pipes = ctx.Pipe()
    children = [ctx.Process(target=_worker, args=(stage, pipe, plan, args, folder)) for stage, pipe in enumerate(pipes)]
    try:
        for child, pipe in zip(children, pipes):
            child.start()
            pipe.close()
        deadline = time.monotonic() + args.timeout
        while any(child.is_alive() for child in children):
            if any(child.exitcode not in (None, 0) for child in children):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Measurement deadline exceeded")
            time.sleep(0.1)
        if any(child.exitcode != 0 for child in children):
            raise RuntimeError(f"Endpoint exit codes {[child.exitcode for child in children]}")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(3)
            if child.is_alive():
                child.kill()
                child.join(3)


def _quantiles(ns):
    ordered = sorted(ns)
    return {f"p{p}_us": ordered[math.ceil(len(ns) * p / 100) - 1] / 1000 for p in (50, 95, 99)}


def _result(case, sender, receiver):
    if sender["fixture_sha256"] != receiver["fixture_sha256"]:
        raise RuntimeError("Endpoints disagree on serialized input")
    sent, arrivals = sender["samples_ns"], receiver["samples_ns"]
    delays = [end - start for (start, _), times in zip(sent, arrivals, strict=True) for end in times]
    if min(delays) < 0:
        raise RuntimeError("Invalid timestamps")
    return {
        **case,
        "count": len(delays),
        "ready": _quantiles(delays),
        "cohort_completion": _quantiles([ack - start for start, ack in sent]),
        "chunks_s": len(delays) * 1e9 / sender["elapsed_ns"],
        "cpu_us_chunk": (sender["cpu_ns"] + receiver["cpu_ns"]) / len(delays) / 1000,
        "sender": sender,
        "receiver": receiver,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--modes", nargs="+", choices=("atomic", "locked"), default=["atomic", "locked"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 65536, 1048576])
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--waves", type=int, default=200)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cores", nargs=2, type=int, metavar=("TX", "RX"))
    parser.add_argument("--busy-us", type=int, default=0, help="Synthetic Python CPU per 1 ms period per endpoint")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.cores and (len(set(args.cores)) != 2 or not set(args.cores) <= os.sched_getaffinity(0)):
        parser.error("Specify two different available CPU cores")
    if not 0 <= args.busy_us < 1000:
        parser.error("--busy-us must be between 0 and 999")
    if min(args.waves, args.blocks, args.timeout, *args.sizes, *args.widths) <= 0 or args.warmup < 0:
        parser.error("Counts must be positive and warmup non-negative")
    if any(size % 2 for size in args.sizes):
        parser.error("Tensor sizes must be even byte counts")
    rng = random.Random(args.seed)
    plan = []
    for block, mode, size, width in itertools.product(range(args.blocks), args.modes, args.sizes, args.widths):
        for arm in rng.sample(args.arms, len(args.arms)):
            plan.append(dict(block=block, mode=mode, tensor_bytes=size, width=width, arm=arm, scope=uuid.uuid4().hex))
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root)
        _measure(args, plan, folder)
        environment = json.loads((folder / "environment.json").read_text())
        with (folder / "0.jsonl").open() as tx, (folder / "1.jsonl").open() as rx:
            runs = [_result(case, json.loads(a), json.loads(b)) for case, a, b in zip(plan, tx, rx, strict=True)]
    report = {
        **environment,
        "command": sys.argv[1:],
        "kernel": platform.release(),
        "python": platform.python_version(),
        "runs": runs,
    }
    args.output.write_text(json.dumps(report) + "\n")
    print(f"Validated {sum(run['count'] for run in runs)} chunks across {len(runs)} cases")


if __name__ == "__main__":
    main()
