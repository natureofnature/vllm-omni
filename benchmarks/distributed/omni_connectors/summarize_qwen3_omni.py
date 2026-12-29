# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plan randomized launches or summarize Qwen3-Omni JSONL measurements."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import t

ARMS = ("python", "python_batch", "rust_helper", "rust")
FIELDS = ("text", "samples", "lengths", "sr", "audio_sha256")
METRICS = ("gap_p99", "ttfa_p99", "e2e_p99", "throughput", "cpu_per_success", "sampled_peak_rss", "sampled_peak_unread")


def plan(blocks, seed):
    rng = random.Random(seed)
    for block in range(1, blocks + 1):
        arms = list(ARMS)
        rng.shuffle(arms)
        for position, arm in enumerate(arms, 1):
            yield dict(block=block, position=position, backend=arm)


def divergence(a, b):
    shared = a.keys() & b.keys()
    result = {k: sum(a[i][k] != b[i][k] for i in shared) for k in FIELDS}
    return dict(compared=len(shared), unpaired=len(a.keys() ^ b.keys()), differing=result)


def predicted_p99(requests, delay):
    gaps = []
    for r in requests.values():
        previous = None
        for arrival, inject in zip(r["arrivals"], r["delayed"], strict=True):
            delivered = max(arrival, previous or 0.0) + inject * delay
            if previous is not None:
                gaps.append(delivered - previous)
            previous = delivered
    return float(np.percentile(gaps, 99)) if gaps else None


def interval(ratios):
    values = np.log(ratios)
    n = len(values)
    half = t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n)
    center = np.mean(values)
    return dict(blocks=n, ratio=float(np.exp(center)), ci95=np.exp([center - half, center + half]).tolist())


def valid_delivery(args, event):
    arrivals, delivered, mask = (event[name] for name in ("arrivals", "delivered", "delayed"))
    if not arrivals or not len(arrivals) == len(delivered) == len(mask) == len(event["lengths"]):
        return False
    rng = random.Random(args["seed"] + event["index"])
    previous = 0.0
    for at, output, flagged in zip(arrivals, delivered, mask, strict=True):
        expected = event["phase"] == "c1" and rng.random() < 0.2
        if flagged != expected or not previous <= at <= output or not math.isfinite(output):
            return False
        delay = args["inject_ms"] / 1000 if expected else 0
        elapsed = output - at
        # Account for scheduling jitter while requiring the consumer
        # to actually hold every delayed event for the requested time.
        if delay:
            if not delay * 0.99 <= elapsed <= delay + max(0.002, delay * 0.10):
                return False
        elif elapsed != 0:
            return False
        previous = output
    return True


def validate_records(args, records, requests, summaries):
    if not records[0].get("scope") or args["warmup"] <= 0 or args["c1"] + args["c8"] <= 0:
        yield "missing scope or workload"
    counts = {p: args[p] for p in ("warmup", "c1", "c8") if args[p]}
    phases = counts.keys() - {"warmup"}
    if set(requests) != set(counts) or set(summaries) != phases:
        yield "missing or extra phase"
    for phase, count in counts.items():
        if count <= 0 or requests.get(phase, {}).keys() != set(range(count)):
            yield "missing or extra request index"
        if phase in phases and phase in summaries:
            summary = summaries[phase]
            if (
                summary["offered"] != count
                or summary["ok"] != count
                or summary["failures"] != 0
                or summary["cancellations"] != 0
                or len(summary["start_lag_s"]) != count
            ):
                yield "requested count or failure mismatch"
    expected = Counter(start=1, verified=1, complete=1, request=sum(counts.values()), summary=len(phases))
    if Counter(r["kind"] for r in records) != expected:
        yield "missing, duplicate or failed record"
    times = [r.get("t") for r in records]
    if any(t is None or not math.isfinite(t) for t in times) or times != sorted(times) or times[-1] <= times[0]:
        yield "invalid launch times"
    if (args["label"] == "injected") != (args["inject_ms"] > 0) or any(
        not valid_delivery(args, r) for r in records if r["kind"] == "request"
    ):
        yield "invalid delivery trace or injection"


def check_launches(runs):
    # time.monotonic() is shared across processes on one Linux host.
    for a, b in combinations(sorted(runs, key=lambda r: r["start"] or 0), 2):
        if a["scope"] == b["scope"]:
            a["issues"].add("reused scope")
            b["issues"].add("reused scope")
        if a["end"] is not None and b["start"] is not None and a["end"] > b["start"]:
            a["issues"].add("overlapping launches")
            b["issues"].add("overlapping launches")
        x, y = a["args"], b["args"]
        if (
            x["label"] == y["label"] == "main"
            and x["release"]
            and y["release"]
            and x["mode"] == y["mode"]
            and x["full_payload"] == y["full_payload"]
            and (x["block"], x["position"]) > (y["block"], y["position"])
        ):
            a["issues"].add("launch order reversed")
            b["issues"].add("launch order reversed")


def load(path):
    with path.open() as src:
        records = [json.loads(line) for line in src if line.strip()]
    if not records:
        return None
    start = records[0]
    args = start["args"]
    if "label" not in args:
        args.update(label="unverified", block=None, position=None, release=False)
    verified = next((r for r in records if r["kind"] == "verified"), {})
    requests = defaultdict(dict)
    summaries = {}
    for r in records:
        if r["kind"] == "request":
            requests[r["phase"]][r["index"]] = r
        elif r["kind"] == "summary":
            summaries[r["phase"]] = r
    issues = set(validate_records(args, records, requests, summaries))
    # Preserve environment and effective workload equality separately
    # from the observed outputs, which can legitimately diverge.
    signature = [
        args.get(k)
        for k in ("model", "model_revision", "vllm_revision", "tree", "revision", "seed", "warmup", "c1", "c8", "rate")
    ]
    signature.extend(
        start.get(k) for k in ("driver_sha256", "deployment_sha256", "cpus", "visible", "cards", "versions", "question")
    )
    signature.append(verified.get("sampling"))
    if verified.get("reports"):
        expected = [[[i, args["backend"], start["scope"], args["mode"] == "atomic"]] for i in range(3)]
        if verified["reports"] != expected:
            raise ValueError(f"Worker identity mismatch in {path}")
    for phase, summary in summaries.items():
        events = requests[phase].values()
        gaps = [g for r in events for g in np.diff(r["delivered"])]
        if (
            len(events) != summary["ok"]
            or len(gaps) != summary["gaps"]
            or (gaps and not np.isclose(np.percentile(gaps, 99), summary["gap_p99"]))
        ):
            issues.add(f"{phase} raw events disagree with summary")
    return dict(
        path=str(path),
        scope=start.get("scope"),
        start=start.get("t"),
        end=records[-1].get("t"),
        issues=issues,
        args=args,
        requests=requests,
        summaries=summaries,
        signature=signature,
        verified=bool(verified.get("reports")),
        pinned=bool(
            start.get("source")
            and start.get("deployment_sha256")
            and args.get("model_revision")
            and args.get("vllm_revision")
        ),
        extension=start.get("extension_sha256"),
        complete=records[-1]["kind"] == "complete",
        errors=sum(r["kind"] == "error" for r in records),
    )


def describe(run):
    args = run["args"]
    phases = {}
    for phase, summary in run["summaries"].items():
        phases[phase] = {
            k: summary.get(k)
            for k in (
                *METRICS,
                "ok",
                "offered",
                "failures",
                "cancellations",
                "saturated_arrivals",
                "gaps",
                "exploratory",
            )
        }
        phases[phase]["max_start_lag_s"] = max(summary["start_lag_s"], default=None)
    return dict(
        path=run["path"],
        scope=run["scope"],
        start=run["start"],
        end=run["end"],
        issues=sorted(run["issues"]),
        block=args["block"],
        position=args["position"],
        backend=args["backend"],
        label=args["label"],
        verified=run["verified"],
        pinned=run["pinned"],
        complete=run["complete"],
        errors=run["errors"],
        phases=phases,
    )


def calibrate(report, runs, reference):
    signature, extension = reference if reference else (None, None)
    matched = [r for r in runs if r["pinned"] and (signature is None or r["signature"] == signature)]
    controls = [r for r in matched if r["args"]["label"] == "AA"]
    injections = [r for r in matched if r["args"]["label"] == "injected"]
    calibrations = []
    for a in controls:
        if not (a["verified"] and a["complete"]):
            continue
        baseline = a["summaries"].get("c1", {}).get("gap_p99")
        if not baseline:
            continue
        for b in controls + injections:
            if not (b["verified"] and b["complete"]):
                continue
            if a is b or b["signature"] != a["signature"] or b["args"]["backend"] != a["args"]["backend"]:
                continue
            measured = b["summaries"].get("c1", {}).get("gap_p99")
            if measured is None:
                continue
            delay = b["args"]["inject_ms"] / 1000
            differences = divergence(a["requests"]["c1"], b["requests"]["c1"])
            native_mismatch = a["args"]["backend"] in ("rust", "rust_helper") and (
                not a["extension"]
                or a["extension"] != b["extension"]
                or (reference is not None and a["extension"] != extension)
            )
            comparable = not (
                native_mismatch
                or a["issues"]
                or b["issues"]
                or a["summaries"]["c1"]["gaps"] < 100
                or b["summaries"]["c1"]["gaps"] < 100
                or differences["unpaired"]
                or any(differences["differing"].values())
            )
            calibrations.append(
                dict(
                    reference=a["path"],
                    divergence=differences,
                    comparable=comparable,
                    other=b["path"],
                    delay_s=delay,
                    baseline=baseline,
                    predicted=predicted_p99(a["requests"]["c1"], delay) if comparable else None,
                    actual=measured,
                    relative_change=measured / baseline - 1,
                )
            )
    report["calibration"] = calibrations
    noise = max((abs(c["relative_change"]) for c in calibrations if not c["delay_s"] and c["comparable"]), default=None)
    probes = [c for c in calibrations if c["delay_s"]]
    report["sensitivity"] = dict(
        max_aa_noise=noise,
        detected=bool(
            noise is not None
            and probes
            and all(c["comparable"] for c in calibrations)
            and all(0.08 <= c["delay_s"] / c["baseline"] <= 0.12 for c in probes)
            and all(c["relative_change"] > noise and c["predicted"] > c["baseline"] for c in probes)
        ),
    )


def summarize(runs, seed):
    runs = [dict(r, issues=set(r["issues"])) for r in runs]
    check_launches(runs)
    report = {"runs": [describe(r) for r in runs], "paired": {}, "divergence": {}, "excluded_blocks": {}}
    primary = [r for r in runs if r["args"]["label"] == "main"]
    blocks = defaultdict(list)
    for r in primary:
        blocks[r["args"]["block"]].append(r)
    max_block = max((b for b in blocks if b is not None), default=0)
    expected = {(row["block"], row["backend"]): row["position"] for row in plan(max_block, seed)}
    ratios = defaultdict(list)
    reference = None
    for block, group in blocks.items():
        arm = {r["args"]["backend"]: r for r in group}
        if "rust" in arm:
            for phase, requests in arm["rust"]["requests"].items():
                if phase == "warmup":
                    continue
                for name in arm.keys() - {"rust"}:
                    report["divergence"][f"{block}/{phase}/{name}"] = divergence(requests, arm[name]["requests"][phase])
        reasons = sorted(set().union(*(r["issues"] for r in group)))
        if len(group) != 4 or set(arm) != set(ARMS):
            reasons.append("incomplete or duplicate arm")
        if not block or any(expected.get((block, k)) != r["args"]["position"] for k, r in arm.items()):
            reasons.append("order differs from the randomized plan")
        if any(
            not (r["verified"] and r["pinned"] and r["complete"] and r["args"]["release"]) or r["errors"] for r in group
        ):
            reasons.append("incomplete, failed or exploratory launch")
        if any(r["signature"] != group[0]["signature"] for r in group):
            reasons.append("environment or input mismatch")
        native = {r["extension"] for k, r in arm.items() if k in ("rust", "rust_helper")}
        if None in native or len(native) > 1:
            reasons.append("missing or mismatched native extension")
        c1 = {k: r["summaries"].get("c1", {}) for k, r in arm.items()}
        if any(s.get("gaps", 0) < 100 or not s.get("gap_p99") for s in c1.values()):
            reasons.append("fewer than 100 c1 gaps or missing p99")
        if not reasons:
            signature = (group[0]["signature"], arm["rust"]["extension"])
            if reference is not None and signature != reference:
                raise ValueError("Separate measurement sets with different hardware, builds or inputs")
            reference = signature
        if reasons:
            report["excluded_blocks"][str(block)] = reasons
            continue
        for name in ARMS[:-1]:
            ratios[name].append(c1["rust"]["gap_p99"] / c1[name]["gap_p99"])
    # Standalone calibration is useful before launching any paired block.
    # Once a campaign is present, only eligible blocks define its signature.
    controls = runs if reference or not primary else []
    calibrate(report, controls, reference)
    for name, sample in ratios.items():
        if len(sample) >= 5:
            report["paired"][name] = interval(sample)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--plan", type=int)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(list(plan(args.plan, args.order_seed)), indent=2))
        return
    if not args.directory:
        parser.error("Supply a run directory or --plan")
    groups = defaultdict(list)
    empty = []
    for path in sorted(args.directory.rglob("results.jsonl")):
        run = load(path)
        if run is None:
            empty.append(str(path))
            continue
        a = run["args"]
        groups[a["mode"] + ("/full" if a["full_payload"] else "/stream")].append(run)
    if not groups and not empty:
        parser.error("No results.jsonl files")
    check_launches([r for group in groups.values() for r in group])
    report = {k: summarize(v, args.order_seed) for k, v in groups.items()}
    if empty:
        report["empty_logs"] = empty
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
