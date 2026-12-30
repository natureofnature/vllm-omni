# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Low frequency CPU telemetry for the campaign's process tree."""

import collections
import importlib.metadata
import json
import os
import signal
import sys
import time
from pathlib import Path

import psutil


def linux_cpu_list(spec):
    cpus = set()
    for group in spec.strip().split(","):
        start, _, stop = group.partition("-")
        a, b = int(start), int(stop or start)
        if not 0 <= a <= b < 1_000_000:
            raise ValueError("Invalid CPU range")
        cpus.update(range(a, b + 1))
    return sorted(cpus)


def mask():
    cores = linux_cpu_list(os.environ["OMNI_BENCH_CPUS"])
    usable = os.sched_getaffinity(0)
    if not set(cores) < usable:
        raise ValueError("Choose a subset of CPUs and leave one core for observation")
    siblings = {
        c: linux_cpu_list(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text())
        for c in cores
    }
    if not all(set(v) & set(cores) == {c} for c, v in siblings.items()):
        raise ValueError("Pin only one hardware thread per physical core")
    spare = sorted(usable - set().union(*siblings.values()))
    if not spare:
        raise ValueError("Observer needs an unused physical core")
    packages = sorted(set((str(d.metadata["Name"]), d.version) for d in importlib.metadata.distributions()))
    return {
        "expected": cores,
        "eligible": sorted(usable),
        "smt": siblings,
        "observer": spare[0],
        "packages": packages,
        "python": sys.version,
    }


def watch(ppid, folder):
    parent = psutil.Process(ppid)
    myself = os.getpid()
    layout = mask()
    cores = layout["expected"]
    os.sched_setaffinity(0, [layout["observer"]])
    running = True

    def stop(*a):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    psutil.cpu_percent(percpu=True)
    while running and parent.is_running():
        try:
            arm = (folder / "current").read_text().strip()
        except FileNotFoundError:
            arm = None
        masks = collections.Counter()
        for p in parent.children(recursive=True):
            if p.pid == myself:
                continue
            try:
                if p.name().startswith(("python", "VLLM", "StageEngine", "EngineCore", "Worker")):
                    masks[tuple(p.cpu_affinity())] += 1
            except psutil.Error:
                pass
        busy = psutil.cpu_percent(percpu=True)
        obs = {
            "t": time.monotonic(),
            "utc": time.time(),
            "arm": arm,
            "load": list(os.getloadavg()),
            "cpu_pct": [busy[c] for c in cores],
            "masks": [[list(k), v] for k, v in sorted(masks.items())],
        }
        print(json.dumps(obs, separators=(",", ":")), flush=True)
        for i in range(8):
            if not running:
                break
            time.sleep(0.5)


if __name__ == "__main__":
    if sys.argv[1] == "env":
        print(json.dumps(mask(), sort_keys=True))
    else:
        watch(int(sys.argv[1]), Path(sys.argv[2]))


def validate(folder, manifest):
    import hashlib
    import statistics

    def check(ok, msg):
        if not ok:
            raise ValueError(msg)

    def fp(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for p in sorted(Path(__file__).resolve().parent.iterdir()):
        if p.suffix not in (".sh", ".py"):
            continue
        check(manifest.get("harness/" + p.name) == fp(p), "harness hash " + p.name)
    check(
        (folder / "environment.json").read_bytes() == (folder / "environment.after.json").read_bytes(),
        "program versions, affinity or topology changed",
    )
    env = json.loads((folder / "environment.json").read_bytes())
    cores = env["expected"]
    check(
        cores == sorted(set(cores))
        and cores
        and {int(k) for k in env["smt"]} == set(cores)
        and all(set(v) & set(cores) == {int(k)} and env["observer"] not in v for k, v in env["smt"].items()),
        "unexpected SMT layout",
    )
    check(len(env["packages"]) > 30, "package manifest")
    check(fp(Path(__file__)) in (folder / "env.sha").read_text(), "observer identity")
    check((folder / "watch.stderr").stat().st_size == 0, "observer failed")
    by = collections.defaultdict(list)
    times = []
    for line in (folder / "host.jsonl").read_text().splitlines():
        row = json.loads(line)
        times.append(row["t"])
        check(len(row["cpu_pct"]) == len(cores) and all(0 <= v <= 100 for v in row["cpu_pct"]), "load evidence")
        if row["arm"]:
            by[row["arm"]].append(row)
    check(all(b > a for a, b in zip(times, times[1:])), "sampling clock")
    output = {}
    for d in sorted(folder.glob("*/results.jsonl")):
        k = d.parent.name
        rows = by.get(k)
        check(rows and len(rows) >= 2, "missing host observations for " + k)
        rec = [json.loads(line) for line in d.read_text().splitlines()]
        start = rec[0]["time"]
        stop = rec[-1]["time"]
        check(start < stop and rec[0]["cpus"] == cores, "capture bounds")
        window = [r for r in rows if start <= r["t"] <= stop]
        phases = [r for r in rec if r["kind"] == "summary"]
        active = [r for r in window if phases[0]["origin"] <= r["t"] <= phases[-1]["time"]]
        check(len(window) >= 2 and active, "sampling outside driver interval " + k)
        gaps = [start, *[r["t"] for r in window], stop]
        maxgap = max(b - a for a, b in zip(gaps, gaps[1:]))
        check(maxgap <= 12, "host sample gap " + k)
        pinned = []
        for sample in active:
            total = 0
            for m, n in sample["masks"]:
                check(m and m == sorted(set(m)) and set(m) <= set(cores), "off-mask process " + k)
                check(type(n) is int and n > 0, "process count")
                total += n
            check(total >= 3, "driver and workers not observed " + k)
            pinned.append(total)
        output[k] = {
            "samples": len(window),
            "service_samples": len(active),
            "max_gap_s": maxgap,
            "peak_processes_in_mask": max(pinned),
            "minimum_processes_in_mask": min(pinned),
            "median_load_1min": statistics.median(r["load"][0] for r in active),
            "median_cores_busy_pct": statistics.median(statistics.mean(r["cpu_pct"]) for r in active),
        }
    check(set(output) == set(by), "extra launch in host log")
    return output
