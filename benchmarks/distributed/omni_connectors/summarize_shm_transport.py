# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Write Markdown tables from one or more shm_transport.py JSON reports."""

import argparse
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def measurements(row):
    """Recompute each run from the two endpoints' clocks, before taking block medians."""
    sender, receiver = row["sender"], row["receiver"]
    pairs = zip(sender["samples_ns"], receiver["samples_ns"], strict=True)
    delays = []
    for (start, ack), ready in pairs:
        if len(ready) != row["width"] or min(ready) < start or ack < start:
            raise ValueError("Invalid wave or timestamps")
        delays.extend(t - start for t in ready)
    count = len(delays)
    if not count or count != row["count"] or sender["fixture_sha256"] != receiver["fixture_sha256"]:
        raise ValueError("Invalid count or payload mismatch")
    delays.sort()
    p50, p99 = [delays[math.ceil(count * p / 100) - 1] / 1000 for p in (50, 99)]
    if (p50, p99) != (row["ready"]["p50_us"], row["ready"]["p99_us"]):
        raise ValueError("Ready percentiles disagree with timestamps")
    cpu = sender["cpu_ns"] + receiver["cpu_ns"]
    pulses = sender["pulse_cpu_ns"] + receiver["pulse_cpu_ns"]
    return p50, p99, count * 1e9 / sender["elapsed_ns"], cpu / count / 1000, (cpu - pulses) / count / 1000


def summarize(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    # Use the runner's argparse semantics for split, joined and abbreviated flags.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--busy-us", type=int, default=0)
    options, _ = parser.parse_known_args(data["command"])
    busy = options.busy_us
    runs = data["runs"]
    blocks = {r["block"] for r in runs}
    arms = {r["arm"] for r in runs}
    waves = {len(r["sender"]["samples_ns"]) for r in runs}
    if len(waves) != 1:
        raise ValueError("Expected the same number of measured waves in every run")
    cells = defaultdict(dict)
    fixtures = {}
    for r in runs:
        key = (r["mode"], r["tensor_bytes"], r["width"])
        pair = (r["arm"], r["block"])
        if pair in cells[key]:
            raise ValueError(f"Duplicate measurement for {key} {pair}")
        cells[key][pair] = measurements(r)
        fixture = r["sender"]["fixture_sha256"]
        if fixtures.setdefault(r["tensor_bytes"], fixture) != fixture:
            raise ValueError("Inconsistent fixture for the same tensor size")

    print(f"## Python pulse target of {busy} µs per millisecond\n" if busy else "## No synthetic load\n")
    print(
        f"{len(runs)} runs in {len(blocks)} blocks with {waves.pop()} measured waves per run. "
        f"The receiver validated {sum(r['count'] for r in runs):,} chunks.\n"
    )
    print(f"Linux `{data['kernel']}`, Python {data['python']}, torch {data['torch']}, vLLM {data['vllm']}.\n")
    print(f"Uncompressed JSON SHA-256 `{hashlib.sha256(raw).hexdigest()}`\n")
    if "extension_sha256" in data:
        print(f"Extension SHA-256 `{data['extension_sha256']}`\n")
    if busy:
        tx, rx = [median(r[k]["pulse_cpu_ns"] / r[k]["elapsed_ns"] for r in runs) for k in ("sender", "receiver")]
        print(f"Median pulse CPU as a fraction of elapsed time was {tx:.1%} on send and {rx:.1%} on receive.\n")
    print(
        "| Mode | Tensor bytes | Width | Arm | p50 µs | p99 µs | Chunks/s | CPU µs/chunk | CPU less pulses µs/chunk |"
    )
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for (mode, size, width), group in sorted(cells.items()):
        for arm in sorted(arms):
            samples = [group[arm, b] for b in blocks]
            numbers = " | ".join(f"{median(v):.2f}" for v in zip(*samples, strict=True))
            print(f"| {mode} | {size} | {width} | {arm} | {numbers} |")
    print("\n### Codec timing under separate calibration\n" if busy else "\n### Codec timing\n")
    methods = ("serialize", "serialize_into", "deserialize")
    print("| Tensor bytes | " + " | ".join(f"`{m}` p50 / p99 µs" for m in methods) + " |")
    print("| ---: | ---: | ---: | ---: |")
    for size, stats in sorted(data["codec"].items(), key=lambda item: int(item[0])):
        timing = " | ".join(f"{stats[m]['p50_us']:.3f} / {stats[m]['p99_us']:.3f}" for m in methods)
        print(f"| {size} | {timing} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    for index, report in enumerate(args.reports):
        if index:
            print()
        summarize(report)
