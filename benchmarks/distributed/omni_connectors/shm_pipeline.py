# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure a host-output to scheduler-ready SHM edge in two worker processes.

Use replay for real Qwen3 host snapshots, synthetic for controlled Thinker
decode sizes, and transport for the already-built packet control.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
import platform
import queue
import random
import subprocess
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import qwen3_campaign as campaign
    from . import qwen3_replay as fixture
    from . import shm_transport as transport
else:
    import qwen3_campaign as campaign
    import qwen3_replay as fixture
    import shm_transport as transport


ARMS = {**transport.ARMS, "E": "rust_full"}


def _plane(case, side, replay):
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane
    from vllm_omni.worker.rust_full import RustFullDataPlane

    arm = case["arm"]
    os.environ["VLLM_OMNI_CONNECTOR_BACKEND"] = ARMS[arm]
    if case["profile"] == "transport" and arm != "E":
        return transport._plane(case, side)
    cfg = fixture.config(case, side, replay)
    if arm != "E":
        return OmniRunnerDataPlane(cfg, cfg.model_config)
    plane = RustFullDataPlane(cfg, cfg.model_config)
    plane.start()
    return plane


def _identity(case, side, plane):
    from vllm_omni.worker.mixins import OmniWorkerMixin

    worker = object.__new__(OmniWorkerMixin)
    worker.model_runner = SimpleNamespace(_omni_data_plane=plane)
    runtime = worker.get_omni_connector_runtime()
    expected = case["stage"] + side, ARMS[case["arm"]], case["scope"], case["mode"] == "atomic"
    if runtime != expected:
        raise RuntimeError(f"Unexpected data plane {runtime}, expected {expected}")
    return worker, runtime


def _settled(worker, native):
    deadline = time.monotonic() + 5
    while True:
        report = worker.get_omni_connector_coverage()
        if report and report["quiescent"]:
            if native:
                campaign.validate_settled_native(report)
            else:
                campaign.validate_idle(report)
            return report
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Endpoint did not settle: {report}")
        time.sleep(0.001)


class _TaggedRows:
    """Reuse bulk storage, tagging each row after the preceding wave's ack."""

    def __init__(self, size, width, steps):
        import torch

        # Every byte 0..255 is represented exactly in a bfloat16 cell.
        digits = max(1, ((steps * width - 1).bit_length() + 7) // 8)
        if size // 2 < digits:
            raise ValueError("Tensor too small for unique sequence and lane tags")
        self.data = torch.arange(size // 2, dtype=torch.int32).remainder_(127).to(torch.bfloat16).repeat(width, 1)
        self.rows = list(self.data.split(1))
        self.prefix = self.data[:, :digits]
        self.tags = torch.tensor(
            [list(i.to_bytes(digits, "little")) for i in range(steps * width)], dtype=torch.bfloat16
        ).reshape(steps, width, digits)
        self.sha = fixture.digest((self.data, self.tags))

    def stamp(self, seq):
        self.prefix.copy_(self.tags[seq])


def _inputs(case, replay, requests, proof, warmup, waves):
    """Prepare materialized host outputs before the clock starts."""

    if replay:
        from copy import deepcopy

        actions = [fixture.output(requests, deepcopy(row)) for row in replay.outputs] + [None]
        cohorts, first = [], 0
        for step in proof["steps"]:
            cohorts.append(actions[first : step + 1])
            first = step + 1
        if first < len(actions):
            # A trailing terminal command can be a no-op after EOS.
            cohorts[-1].extend(actions[first:])
        return cohorts, None, replay.fixture_sha256

    tensors = _TaggedRows(case["tensor_bytes"], len(requests), warmup + waves)
    cohorts = []
    if case["profile"] == "transport":
        for seq in range(warmup + waves):
            last = seq == warmup + waves - 1
            entries = [(req, transport._payload(tensors.rows[i], i, seq, last)) for i, req in enumerate(requests)]
            cohorts.append(entries)
    else:

        def thinker(seq):
            # An initial prompt and its first decode row are coalesced by
            # Qwen3. Only steady-state single-row decodes are timed.
            hidden = tensors.rows
            if seq < 0:
                hidden = [t.repeat(len(requests[0].prompt_token_ids), 1) for t in hidden]
            values = [{"hidden_states": {"layers": {0: row, 24: row}}} for row in hidden]
            return fixture.output(
                requests,
                dict(inter_stage_outputs=values, sampled_token_ids=[[1000 + seq]], sampled_token_ids_materialized=True),
            )

        cohorts = [[thinker(i)] for i in range(warmup + waves)]
        cohorts[0].insert(0, thinker(-1))
    return cohorts, tensors, tensors.sha


def _direct_send(plane, entries, seq, epochs):
    if not epochs:
        sent = plane._publish_chunk_cohort(entries, wait_for_delivery=True)
        if sent != len(entries):
            raise RuntimeError(f"Only sent {sent} of {len(entries)} transport packets")
        return
    # E has no identity builder. This transport-only control crosses the
    # standalone Python bytes API. Raw-output runs never use this path.
    import _omni_shm

    items = [
        (req.req_id, epochs[req.req_id], f"{req.external_req_id}_0_{seq}", _omni_shm.encode_payload(payload), None)
        for req, payload in entries
    ]
    decisions = plane._endpoint.deliver(items)
    if decisions != [("delivered", None)] * len(items):
        raise RuntimeError(f"Transport failure: {decisions}")


def _full_signal(plane):
    # In full mode the scheduler materializes completed host inputs before
    # publishing readiness. Poll identically in all arms, yielding the GIL.
    deadline = time.monotonic() + 30
    delay = 0.00001
    while not plane.recv_full_payload_inputs(None):
        if time.monotonic() > deadline:
            raise TimeoutError("Full payload never became scheduler-ready")
        time.sleep(delay)
        delay = min(0.0005, delay * 2)
    state = plane.get_omni_connector_output()
    return time.monotonic_ns(), state


def _receive(case, plane, events, lanes, seq, streaming, finished, tensors, retained):
    import torch

    stamps = [0] * len(lanes)
    remaining = set(lanes)
    received = []
    while remaining:
        now, state = events.get(timeout=30) if streaming else _full_signal(plane)
        ids = (state.chunk_ready_req_ids | state.chunk_finished_req_ids) if streaming else state.stage_recv_req_ids
        if state.permanent_recv_failures or state.permanent_send_failures or not ids or not ids <= remaining:
            raise RuntimeError(f"Unexpected scheduler signal at step {seq}: {state}")
        for req in ids:
            lane = lanes[req]
            stamps[lane] = now
            received.append((req, lane, plane.pop_local_stage_payload(req), state))
            remaining.remove(req)

    # No comparison or expected-row generation can delay a later lane.
    if streaming and case["stage"] == 1:
        plane.update_pending_generation_recv_hold(list(lanes), set())
    if tensors is not None and (case["profile"] == "transport" or not finished):
        tensors.stamp(seq)
    for req, lane, payload, state in received:
        if not payload or finished != (req in state.chunk_finished_req_ids):
            raise RuntimeError(f"Missing payload or wrong terminal for {req} at step {seq}")
        if case["profile"] == "replay":
            update = state.request_metadata.get(req)
            retained.append((payload, vars(update) if update else None, req in state.chunk_ready_req_ids, finished))
            continue
        if case["profile"] == "transport":
            if payload["meta"]["lane"] != lane or payload["meta"]["seq"] != seq:
                raise RuntimeError(f"Out of order transport packet for {req} at step {seq}")
        elif finished or seq == 0:
            if not finished and "prefill" not in payload["embed"]:
                raise RuntimeError("Expected Thinker prefill during warmup")
            continue
        if not torch.equal(payload["embed"]["decode"], tensors.rows[lane]):
            raise RuntimeError(f"Wrong decode row for {req} at step {seq}")
    return stamps


def _handshake(pipe, value):
    pipe.send(value)
    if pipe.recv() != value:
        raise RuntimeError("Worker disagreement on case or fixture")


def _run(case, side, pipe, args, replay, proof):
    from vllm_omni.core.sched.output import OmniChunkRecvHandle

    entered = time.monotonic_ns()
    direct = case["profile"] == "transport"
    native = case["arm"] == "E"
    streaming = replay is None or replay.streaming
    requests = [fixture.request(i, replay) for i in range(case["width"])]
    lanes = {req.req_id: i for i, req in enumerate(requests)}
    ids = list(lanes)
    warmup = 0 if replay else args.warmup
    cohorts, tensors, sha = _inputs(case, replay, requests, proof, warmup, args.waves)
    retained, samples = [], []
    events: queue.Queue = queue.Queue()
    epochs = {}
    with closing(_plane(case, side, replay)) as plane, transport._contender(args.busy_us) as pulse:
        worker, runtime = _identity(case, side, plane)
        if native and (side or direct):
            # With no downstream model runner or upstream identity builder,
            # the harness owns these epochs through the terminal drain.
            epochs = {req.req_id: plane._endpoint.activate(req.req_id, req.external_req_id) for req in requests}
        if side:
            if streaming:
                plane.set_omni_connector_output_sink(lambda sig: events.put((time.monotonic_ns(), sig)))
            plane.register_receivers([OmniChunkRecvHandle(req.req_id, req.external_req_id) for req in requests])
        elif not direct:
            for req in requests:
                plane.register_request(req)
        _handshake(pipe, (case["scope"], sha, len(cohorts)))
        for seq, entries in enumerate(cohorts):
            if seq == warmup:
                if not side and pipe.recv() != "armed":
                    raise RuntimeError("Receiver failed to start timing")
                start = time.monotonic_ns()
                cpu = time.process_time_ns()
                load = pulse["cpu_ns"]
                if side:
                    pipe.send("armed")
            if side:
                finished = streaming and case["profile"] != "synthetic" and seq == len(cohorts) - 1
                arrival = _receive(case, plane, events, lanes, seq, streaming, finished, tensors, retained)
                if seq >= warmup:
                    samples.append(arrival)
                pipe.send(seq)
            else:
                if tensors is not None:
                    tensors.stamp(seq)
                stamp = time.monotonic_ns()
                if direct:
                    _direct_send(plane, entries, seq, epochs)
                else:
                    for item in entries:
                        fixture.publish(plane, native, item, ids)
                    fixture.settle(plane)
                complete = time.monotonic_ns()
                if pipe.recv() != seq:
                    raise RuntimeError(f"Invalid consumer acknowledgement at step {seq}")
                if seq >= warmup:
                    samples.append([stamp, complete, time.monotonic_ns()])
        end = time.monotonic_ns()
        cpu_ns = time.process_time_ns() - cpu
        pulse_ns = pulse["cpu_ns"] - load
        # Capture counters off the clock with a peer barrier on both sides.
        _handshake(pipe, "done")
        if case["profile"] == "synthetic":
            if side:
                _receive(case, plane, events, lanes, len(cohorts), True, True, tensors, retained)
            else:
                plane.request_terminal(set(ids))
                fixture.settle(plane)
        _handshake(pipe, "terminal")
        for req, epoch in epochs.items():
            if not plane._endpoint.retire(req, epoch):
                raise RuntimeError(f"Lost endpoint epoch for {req}")
        coverage = _settled(worker, native)
        _handshake(pipe, "retired")
        if not events.empty():
            raise RuntimeError("Unexpected trailing scheduler signal")
    return dict(
        runtime=runtime,
        samples_ns=samples,
        start_ns=start,
        end_ns=end,
        enter_ns=entered,
        exit_ns=time.monotonic_ns(),
        cpu_ns=cpu_ns,
        pulse_cpu_ns=pulse_ns,
        affinity=sorted(os.sched_getaffinity(0)),
        fixture_sha256=sha,
        coverage=coverage,
        delivered_sha256=fixture.digest(retained) if retained else None,
    )


def _orders(arms, rng):
    """Williams design, including the reverse rows for an odd number of arms."""
    n = len(arms)
    sequence = [-(i // 2) if i % 2 == 0 else (i + 1) // 2 for i in range(n)]
    while True:
        labels = rng.sample(arms, n)
        rows = [[labels[(i + k) % n] for i in sequence] for k in range(n)]
        if n % 2:
            rows += [row[::-1] for row in rows]
        rng.shuffle(rows)
        yield from rows


def geometries(settings):
    for profile, mode in itertools.product(settings["profiles"], settings["modes"]):
        if profile == "replay":
            for src, stage in itertools.product(range(len(settings["capture"])), range(2)):
                yield dict(profile=profile, mode=mode, width=1, tensor_bytes=None, stage=stage, source=src)
        else:
            for size, width in itertools.product(settings["sizes"], settings["widths"]):
                yield dict(profile=profile, mode=mode, width=width, tensor_bytes=size, stage=0, source=None)


def plan(settings):
    rng = random.Random(settings["seed"])
    sets = [(geometry, _orders(settings["arms"], rng)) for geometry in geometries(settings)]
    for block in range(1, settings["blocks"] + 1):
        rng.shuffle(sets)
        for geometry, orders in sets:
            for position, arm in enumerate(next(orders), 1):
                yield dict(geometry, block=block, position=position, arm=arm)


def _worker(side, pipe, cases, args, folder):
    if args.cores:
        os.sched_setaffinity(0, {args.cores[side]})
    import _omni_shm
    import torch
    import vllm

    import vllm_omni

    torch.set_num_threads(1)
    if Path(vllm_omni.__file__).resolve().parents[1] != Path(__file__).resolve().parents[3]:
        raise RuntimeError("Worker imported a different checkout")
    extension = campaign.sha(Path(_omni_shm.__file__))
    info = dict(
        torch=torch.__version__,
        vllm=vllm.__version__,
        extension_sha256=extension,
        native_policy_abi=getattr(_omni_shm, "POLICY_API_VERSION", None),
    )
    replays = {(i, s): fixture.load(Path(path), s) for i, path in enumerate(args.capture) for s in range(2)}
    proofs = {}
    with pipe, (folder / f"{side}.jsonl").open("x") as out:
        _handshake(pipe, info)
        # Separate, untimed SHM claims check real builder output against the
        # recorded Python packets. Warm both live workers before block one.
        for case in cases:
            if case["block"] > 1:
                break
            if case["profile"] != "replay":
                continue
            replay = replays[case["source"], case["stage"]]
            if not side:
                proof = fixture.qualify(_plane, dict(case, scope=uuid.uuid4().hex), replay)
                proof.update(
                    streaming=replay.streaming,
                    fixture_sha256=replay.fixture_sha256,
                    outputs=len(replay.outputs),
                    registrations=replay.registrations,
                )
                scope = uuid.uuid4().hex
                pipe.send((proof, scope))
            else:
                proof, scope = pipe.recv()
            proofs[proof_key(case)] = proof
            _run(dict(case, scope=scope), side, pipe, args, replay, proof)
        (folder / f"worker{side}.json").write_text(json.dumps(dict(info, proofs=proofs)))
        for case in cases:
            replay = replays.get((case["source"], case["stage"]))
            try:
                result = _run(case, side, pipe, args, replay, proofs.get(proof_key(case)))
            except BaseException:
                print(f"Worker {side} failed {case}", file=sys.stderr, flush=True)
                raise
            print(json.dumps(result, allow_nan=False), file=out, flush=True)


def proof_key(case):
    return f"{case['source']}/{case['stage']}/{case['mode']}/{case['arm']}"


def _measure(args, cases, folder):
    ctx = mp.get_context("spawn")
    children = []
    try:
        for side, pipe in enumerate(ctx.Pipe()):
            child = ctx.Process(target=_worker, args=(side, pipe, cases, args, folder))
            child.start()
            pipe.close()
            children.append(child)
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


def _source(args, root):
    if (root / ".git").exists():
        git = ["git", "-C", str(root)]
        revision, tree = subprocess.check_output([*git, "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
        paths = ["vllm_omni", "rust", "benchmarks/distributed/omni_connectors"]
        changes = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=all", "--", *paths])
        source = "dirty" if changes else "checkout"
    else:
        revision, tree = ((root / name).read_text().strip() for name in ("REV", "TREE"))
        source = "archive"
    if args.release and source == "dirty":
        raise ValueError("Release measurements require a clean source tree")
    hashes = {Path(module.__file__).name: campaign.sha(Path(module.__file__)) for module in (transport, fixture)}
    hashes[Path(__file__).name] = campaign.sha(Path(__file__))
    origin = dict(
        source=source,
        args=dict(revision=revision, tree=tree),
        driver_sha256=hashes,
        kernel=platform.release(),
        python=platform.python_version(),
        **campaign.provenance(root, True),
    )
    if args.release:
        spec = importlib.util.find_spec("_omni_shm")
        if (
            not spec
            or not spec.origin
            or not campaign.valid_build(dict(origin, extension_sha256=campaign.sha(Path(spec.origin))))
        ):
            raise ValueError("Run qwen3_campaign.py --record-build for the loaded extension first")
    return origin


def _options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profiles", nargs="+", choices=("synthetic", "transport", "replay"), default=["synthetic", "transport"]
    )
    parser.add_argument(
        "--capture", nargs="+", default=[], help="Trusted c1 capture directories, last request measured"
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--modes", nargs="+", choices=("atomic", "locked"), default=["atomic", "locked"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 65536, 1048576])
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--waves", type=int, default=200)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cores", nargs=2, type=int, metavar=("TX", "RX"))
    parser.add_argument("--busy-us", type=int, default=0, help="Synthetic Python CPU per 1 ms per endpoint")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--release", action="store_true", help="Require balanced ten-block cycles and a verified build")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    if args.cores and (len(set(args.cores)) != 2 or not set(args.cores) <= os.sched_getaffinity(0)):
        parser.error("Supply two distinct available CPUs")
    if (
        not 0 <= args.busy_us < 1000
        or min(args.warmup, args.waves, args.blocks, args.timeout, *args.sizes, *args.widths) <= 0
    ):
        parser.error("Use positive sizes/counts and 0 <= busy-us < 1000")
    if any(size % 2 for size in args.sizes):
        parser.error("bfloat16 requires even byte sizes")
    if any(
        len(set(seq)) != len(seq)
        for seq in (args.capture, args.profiles, args.modes, args.arms, args.widths, args.sizes)
    ):
        parser.error("Remove duplicate settings")
    if bool(args.capture) != ("replay" in args.profiles):
        parser.error("Specify --capture exactly when replay is selected")
    if args.release and (args.blocks % 10 or set(args.arms) != set(ARMS) or not args.cores or args.busy_us):
        parser.error("Release needs all five arms, complete ten-block cycles, --cores and no contention pulse")
    if os.getenv("OMNI_FIXED_FIXTURE_DIR") or os.getenv("VLLM_OMNI_CONNECTOR_TRIPWIRES") == "1":
        parser.error("Remove capture hooks and tripwires before timing")
    return args


def main():
    if __package__:
        from .summarize_shm_pipeline import summarize
    else:
        from summarize_shm_pipeline import summarize

    args = _options()
    root = Path(__file__).resolve().parents[3]
    settings = {name: value for name, value in vars(args).items() if name != "output"}
    cases = [dict(case, scope=uuid.uuid4().hex) for case in plan(settings)]
    origin = _source(args, root)
    folder = args.output.with_name(args.output.name + ".parts")
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps(dict(origin, settings=settings, cases=cases)))
    _measure(args, cases, folder)
    sender, receiver = (json.loads((folder / f"worker{side}.json").read_text()) for side in range(2))
    if sender != receiver or _source(args, root) != origin:
        raise RuntimeError("Source or worker identity changed")
    with (folder / "0.jsonl").open() as tx, (folder / "1.jsonl").open() as rx:
        runs = [
            dict(case, sender=json.loads(a), receiver=json.loads(b)) for case, a, b in zip(cases, tx, rx, strict=True)
        ]
    data = dict(**origin, **sender, settings=settings, runs=runs)
    report = summarize(data)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "xt") as dst:
        json.dump(data, dst, allow_nan=False, separators=(",", ":"))
        dst.write("\n")
    for name in ("plan.json", "worker0.json", "worker1.json", "0.jsonl", "1.jsonl"):
        (folder / name).unlink()
    folder.rmdir()
    print(f"Validated {report['count']} timed packets across {len(runs)} launches")


if __name__ == "__main__":
    main()
