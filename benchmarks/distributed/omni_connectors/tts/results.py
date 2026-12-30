# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Verify one TTS campaign and compare launch-level observations."""

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import yaml
from attest import verify_coverage

ARMS = {"A": "python", "D": "rust", "E": "rust_full"}
ORDERS = ("ADE", "EDA", "DEA", "AED", "EAD", "DAE")


def check(test, detail):
    if not test:
        raise ValueError(detail)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def num(v):
    return type(v) in (int, float) and math.isfinite(v)


def near(a, b):
    return num(a) and num(b) and math.isclose(a, b, abs_tol=2e-8, rel_tol=1e-9)


def seq_ok(values):
    return all(map(num, values)) and all(a <= b for a, b in zip(values, values[1:]))


def clock(row):
    return row["time"]


def service(summary, n):
    sample = summary["service"]
    digests = sample["process_digests"]
    counts = sample["process_counts"]
    rss = sample["rss_bytes"]
    cpu = sample["cpu_seconds"]
    reason = sample["invalid"]
    check(len(counts) == len(digests) == len(rss) == 2, "process observations")
    for procs, digest, value in zip(counts, digests, rss, strict=True):
        check(type(procs) is int and procs >= 0, "process count")
        if procs:
            check(type(value) is int and value > 0 and is_digest(digest), "process sample")
        else:
            check(value is None and digest is None, "empty process sample")
    if reason is None:
        check(digests[0] == digests[1] and counts[0] == counts[1] and counts[0] >= 3, "unstable worker set")
        check(num(cpu) and cpu > 0, "CPU cost")
    else:
        check(
            cpu is None
            and reason in {"snapshot_unavailable", "clock_regressed", "process_set_changed", "child_exited"},
            "CPU validity",
        )
        check((not all(counts)) == (reason == "snapshot_unavailable"), "missing snapshot")
        if all(counts):
            check((digests[0] != digests[1]) == (reason == "process_set_changed"), "changed worker set")
    return {
        "cpu_invalid": reason,
        "cpu_ms_per_request": None if reason else 1000 * cpu / n,
        "rss_end_mib": None if not rss[1] else rss[1] / (1 << 20),
        "service_samples": sample,
    }


def is_digest(s):
    return isinstance(s, str) and len(s) == 64 and all(ch in "0123456789abcdef" for ch in s)


def interval(changes):
    """Pointwise 95% paired t interval using six log ratios."""
    check(len(changes) == 6, "incomplete set of blocks")
    logs = np.log1p(np.asarray(changes) / 100)
    center = float(np.mean(logs))
    delta = 2.570581835636305 * float(np.std(logs, ddof=1)) / math.sqrt(6)
    return dict(
        zip(
            ("geomean_pct", "lo95", "hi95"),
            [100 * math.expm1(v) for v in (center, center - delta, center + delta)],
            strict=True,
        )
    )


def compute(rx, q, n, limit, coverage_t, meta):
    check(len(rx) == n and [r["index"] for r in rx] == list(range(n)), "request indices")
    check(q["count"] == n and q["limit"] == q["peak"] == limit, "count, concurrency")
    lengths = [120960] if meta["args"]["full"] else [1920, 48000, 48000, 24960]
    origin = q["origin"]
    wall = q["wall"]
    samples = sum(lengths)
    sr = 24000
    d = samples / sr
    check(coverage_t <= origin < origin + wall <= q["time"] and wall > 0, "phase bounds")
    check(near(q["seconds"], n * d) and near(q["throughput"], n * d / wall), "phase throughput")
    spans = []
    ttfa = []
    gaps = []
    dur = []
    hashes = []
    for r in rx:
        t = r["start"]
        end = r["end"]
        a = r["arrivals"]
        check(r["prompt"] == r["index"] % 8 and r["seed"] == 42 + r["index"], "seed or prompt")
        check(
            r["finishes"] == 1 and r["samples"] == samples and r["sr"] == sr and r["lengths"] == lengths, "shape/finish"
        )
        check(
            len(a) == len(lengths)
            and seq_ok([0] + a + [end])
            and a[0] > 0
            and a[0] == r["ttfa"]
            and origin <= t < t + end <= origin + wall <= r["time"],
            "request clock",
        )
        check(
            near(r["duration"], d)
            and near(r["rtf"], end / d)
            and num(r["rms"])
            and r["rms"] > 0
            and is_digest(r["hash"]),
            "PCM",
        )
        spans.append((t, t + end))
        ttfa.append(a[0] * 1e3)
        gaps.extend(np.diff(a) * 1e3)
        dur.append(end)
        hashes.append(r["hash"])
    busy = 0
    peak = 0
    for _, diff in sorted((p, a) for span in spans for p, a in zip(span, (1, -1))):
        busy += diff
        peak = max(peak, busy)
    check(peak == limit and busy == 0, "actual concurrency")
    row = dict(
        n=n,
        wall_s=wall,
        occupancy=sum(dur) / wall,
        req_per_s=n / wall,
        audio_s_per_s=n * d / wall,
        rtf_p50=float(np.median(dur) / d),
    )
    for key, arr in [("ttfa_ms", ttfa), ("gap_ms", gaps), ("latency_ms", np.array(dur) * 1e3)]:
        if key == "gap_ms" and not gaps:
            continue
        for pc in [50, 95, 99]:
            row[key + f"_p{pc}"] = float(np.percentile(arr, pc))
    if limit > 1 and n > 2 * limit:
        ends = sorted(b for _, b in spans)
        row["trimmed_req_per_s"] = (n - 2 * limit) / (ends[-limit - 1] - ends[limit - 1])
    row.update(service(q, n))
    return row, hashes


def load(root, key, arm, proof):
    p = root / key
    check((p / "fatal.txt").stat().st_size == 0, "fatal logs")
    check((p / "status").read_text().strip() == "0", key + " failed")
    rows = list(map(json.loads, (p / "results.jsonl").read_text().splitlines()))
    check(seq_ok(list(map(clock, rows))), key + " time reversed")
    start = rows[0]
    args = start["args"]
    verified = rows[1]
    check(start["kind"] == "start" and verified["kind"] == "verified" and rows[-1]["kind"] == "complete", "envelope")
    check(
        start["backend"] == args["arm"] == ARMS[arm]
        and args["proof"] is proof
        and args["smoke"] is proof
        and type(args["full"]) is bool
        and not args["dry"]
        and args["sampling"] == "fixed",
        "mode",
    )
    check(
        len(verified["sampling"]) == 2
        and verified["sampling"][0]["min_tokens"] == verified["sampling"][0]["max_tokens"] == 64,
        "sampling",
    )
    check(
        all(q["seed"] == 42 and q["output_kind"] == "RequestOutputKind.DELTA" for q in verified["sampling"]),
        "sampling seed",
    )
    check(verified["reports"] == [[i, ARMS[arm], start["scope"], True] for i in (0, 1)], "startup identity")
    raw = (p / "deploy.yaml").read_bytes()
    c = json.loads((p / "cleanup.json").read_text())
    check(
        c["scope"] == start["scope"]
        and c["hash"] == sha(start["scope"].encode())[:24]
        and c["after"] == []
        and c["deploy_sha256"] == sha(raw),
        "leak/deployment",
    )
    deploy = yaml.safe_load(raw)
    e = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    check(
        e["wakeup_scope"] == start["scope"] and e["atomic_chunk_shm"] and deploy["async_chunk"] is not args["full"],
        "SHM settings",
    )
    e["wakeup_scope"] = "<launch>"
    check(
        all(t["enable_prefix_caching"] is False for t in deploy["stages"])
        and start["deploy"] == sha(yaml.safe_dump(deploy, sort_keys=True).encode()),
        "deployment",
    )
    check(rows[2]["kind"] == "coverage" and rows[2]["phase"] == "startup", "missing initial coverage")
    prev = rows[2]
    verify_coverage(prev["reports"], None, start, proof, 0)
    metrics = {}
    hashes = {}
    k = 3
    for label, n, limit in [
        ("warm1", 1, 1),
        ("warm8", 8, 8),
        ("c1", 2 if proof else 8, 1),
        ("c8", 8 if proof else 32, 8),
    ]:
        rx = rows[k : k + n]
        q = rows[k + n]
        nextc = rows[k + n + 1]
        check(
            all(x["kind"] == "request" for x in rx)
            and q["kind"] == "summary"
            and nextc["kind"] == "coverage"
            and all(x["phase"] == label for x in rx + [q, nextc]),
            "phase",
        )
        metrics[label], hashes[label] = compute(rx, q, n, limit, prev["time"], start)
        verify_coverage(nextc["reports"], prev["reports"], start, proof, n)
        prev = nextc
        k += n + 2
    check(k + 1 == len(rows), "extra records")
    signature = {k: v for k, v in start.items() if k not in ["args", "backend", "time", "scope"]}
    signature["sampling"] = verified["sampling"]
    signature["full_payload"] = args["full"]
    return dict(
        key=key,
        arm=arm,
        proof=proof,
        metrics=metrics,
        hashes=hashes,
        signature=signature,
        scope=start["scope"],
        start=start["time"],
        end=rows[-1]["time"],
    )


def cases(verify, full):
    if verify:
        yield ("full-" if full else "stream-") + "rust", "D", True
        yield ("full-" if full else "stream-") + "python", "A", True
        yield ("full-" if full else "stream-") + "rust_full", "E", True
    else:
        for letter in ARMS:
            yield "p" + letter.lower(), letter, True
        yield "ctl1", "A", False
        for block, order in enumerate(ORDERS, 1):
            for pos, letter in enumerate(order, 1):
                yield f"b{block}-p{pos}", letter, False
        yield "ctl2", "A", False


def campaign(root, verify=False, full=False):
    for status in ("status", "gpu.status") if (root / "gpu.status").exists() else ("status",):
        check((root / status).read_text().strip() == "0", status + " error")
    before, after = ((root / q).read_bytes() for q in ("manifest.json", "manifest.after.json"))
    check(before == after, "source, model or driver changed")
    manifest = json.loads(before)
    from watch import validate

    observed = validate(root, manifest)
    keys = list(cases(verify, full))
    check({p.parent.name for p in root.glob("*/results.jsonl")} == {x[0] for x in keys}, "launch set")
    runs = [load(root, *a) for a in keys]
    ref = runs[0]["signature"]
    check(ref["cpus"] == json.loads((root / "environment.json").read_bytes())["expected"], "driver affinity")
    check(ref["full_payload"] is full, "collection mode")
    check(all(a["signature"] == ref for a in runs), "mixed campaign")
    check(len(set(a["scope"] for a in runs)) == len(runs), "duplicate scope")
    check(all(a["end"] < b["start"] for a, b in zip(runs, runs[1:])), "unordered launches")
    check(
        manifest["harness/speech.py"] == ref["script"]
        and manifest["code/_omni_shm.so"] == ref["extension"]
        and manifest["model/config.json"] == ref["model_config"],
        "manifest identity",
    )
    check(
        sha((ref["revision"] + "\n").encode()) == manifest["code/REV"]
        and sha((ref["tree"] + "\n").encode()) == manifest["code/TREE"],
        "commit provenance",
    )
    devices = []
    for a in runs:
        for point in ("initial", "final"):
            data = (root / a["key"] / (point + ".txt")).read_text().splitlines()
            check(len(data) >= 4 and data[3].startswith("GPU-"), "telemetry")
            check(int(data[3].split(",")[5].strip().split()[0]) <= 512, "GPU occupancy")
            devices.append(data[3].split(",")[0])
            check(not [q for q in data[4:] if q.strip()], "unidentified GPU activity")
    check(len(set(devices)) == 1, "placement")

    def norm(value):
        return str(value).lower().removeprefix("gpu-").replace("-", "")

    check(norm(ref["gpu_uuid"]) == norm(devices[0]) and len(norm(devices[0])) == 32, "CUDA hardware UUID mismatch")
    runmap = {a["key"]: a for a in runs}
    report = dict(
        host_evidence=observed,
        manifest_sha=sha(before),
        signature=ref,
        device=devices[0],
        orders=list(ORDERS) if not verify else [],
        launches=runs,
    )
    if verify:
        return report
    blocks = [{letter: runmap[f"b{i}-p{j}"] for j, letter in enumerate(order, 1)} for i, order in enumerate(ORDERS, 1)]
    metrics = [
        "ttfa_ms_p50",
        "ttfa_ms_p95",
        "latency_ms_p50",
        "latency_ms_p95",
        "gap_ms_p99",
        "audio_s_per_s",
        "req_per_s",
        "rtf_p50",
        "occupancy",
    ]
    if full:
        metrics.remove("gap_ms_p99")

    def stats(v):
        return {"n": len(v), "values": v, "median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}

    def by_metric(name, phase, letter):
        return [a[letter]["metrics"][phase][name] for a in blocks]

    def hashes(a, b, p):
        return sum(int(q == w) for q, w in zip(a["hashes"][p], b["hashes"][p], strict=True))

    paired = {}
    tab = {}
    hashes_table = {}
    drift = {}
    for ph in ("c1", "c8"):
        tab[ph] = {}
        paired[ph] = {}
        service_metrics = [
            k
            for k in ["cpu_ms_per_request", "rss_end_mib"]
            if all(a["metrics"][ph][k] is not None for a in runs if not a["proof"])
        ]
        for name in metrics + service_metrics + (["trimmed_req_per_s"] if ph == "c8" else []):
            m = {letter: by_metric(name, ph, letter) for letter in ARMS}
            tab[ph][name] = {k: stats(v) for k, v in m.items()}
            paired[ph][name] = {
                b + "/" + a: stats([100 * (x / y - 1) for x, y in zip(m[b], m[a])])
                for a, b in itertools.combinations(ARMS, 2)
            }
            for series in paired[ph][name].values():
                series.update(interval(series["values"]))
        hashes_table[ph] = {
            b + "/" + a: [hashes(w[a], w[b], ph) for w in blocks] for a, b in itertools.combinations(ARMS, 2)
        }
        control = runmap["ctl1"]
        drift[ph] = [
            dict(
                key=a["key"],
                pcm_equal=hashes(control, a, ph),
                **{m: a["metrics"][ph][m] for m in metrics + service_metrics},
            )
            for a in runs
            if not a["proof"] and a["arm"] == "A"
        ]
    report.update(metrics=tab, paired_pct=paired, pcm_counts=hashes_table, drift=drift)
    return report


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--full", action="store_true")
    opts = cli.parse_args()
    root = opts.root
    report = campaign(root, opts.verify, opts.full)
    out = root / "report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["signature"]["revision"], report["device"], len(report["launches"]), out)
    if "metrics" in report:
        for p in ("c1", "c8"):
            for metric in ("ttfa_ms_p50", "latency_ms_p50", "gap_ms_p99", "audio_s_per_s", "occupancy"):
                if metric not in report["metrics"][p]:
                    continue
                print(p, metric, *(f"{arm}={report['metrics'][p][metric][arm]['median']:.6g}" for arm in ARMS))
