# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Recompute blocked SHM comparisons directly from paired endpoint clocks."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import qwen3_campaign as campaign
    from . import shm_pipeline as pipeline
    from . import shm_transport as transport
else:
    import qwen3_campaign as campaign
    import shm_pipeline as pipeline
    import shm_transport as transport


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _source(data):
    settings = data["settings"]
    _check(set(pipeline.ARMS) >= set(settings["arms"]) and settings["arms"], "invalid arms")
    _check(set(settings["profiles"]) <= {"transport", "synthetic", "replay"}, "invalid profiles")
    _check(set(settings["modes"]) <= {"atomic", "locked"}, "invalid SHM modes")
    for key in ("arms", "profiles", "modes", "widths", "sizes", "capture"):
        _check(len(set(settings[key])) == len(settings[key]), f"duplicate {key}")
    _check(("replay" in settings["profiles"]) == bool(settings["capture"]), "capture mismatch")
    _check(
        min(settings["blocks"], settings["warmup"], settings["waves"], *settings["widths"], *settings["sizes"]) > 0,
        "nonpositive counts",
    )
    _check(
        all(
            campaign.digest(data[field])
            for field in (
                "extension_sha256",
                "host_boot_sha256",
                "rust_sha256",
                "lock_sha256",
                "protocol_sha256",
                "tripwire_sha256",
            )
        ),
        "missing source or extension identity",
    )
    _check(
        set(data["module_sha256"]) == set(campaign.MODULES)
        and all(map(campaign.digest, data["module_sha256"].values())),
        "unverified worker modules",
    )
    _check(
        set(data["driver_sha256"]) == {"shm_pipeline.py", "shm_transport.py", "qwen3_replay.py"}
        and all(map(campaign.digest, data["driver_sha256"].values())),
        "unverified scripts",
    )
    if settings["release"]:
        _check(
            data["source"] in ("checkout", "archive") and campaign.valid_build(data),
            "missing or mismatched native release build",
        )
        _check(
            settings["blocks"] % 10 == 0
            and set(settings["arms"]) == set(pipeline.ARMS)
            and len(set(settings["cores"] or ())) == 2
            and not settings["busy_us"],
            "incomplete release design",
        )


def _coverage(data, case, state, side, total):
    _check(isinstance(state, dict), "missing worker coverage")
    _check(
        state["runtime"] == case[("sender", "receiver")[side]]["runtime"]
        and state["tripwires"] == {"enabled": False, "counts": {}},
        "wrong coverage report or enabled hooks",
    )
    if case["arm"] in ("D", "E"):
        _check(state["extension_sha256"] == data["extension_sha256"], "runtime extension mismatch")
    if case["arm"] == "D" and (data["settings"]["release"] or "transport" in state):
        counts = state.get("transport")
        _check(
            isinstance(counts, dict)
            and type(counts.get("accepted")) is int
            and counts["accepted"] == total
            and type(counts.get("discarded_claims")) is int
            and counts["discarded_claims"] == 0,
            "missing or incorrect D transport counters",
        )
    if case["arm"] != "E":
        campaign.validate_idle(state)
        return
    campaign.validate_settled_native(state)
    stage = case["stage"] + side
    proof = data["proofs"][pipeline.proof_key(case)] if case["profile"] == "replay" else None
    streaming = proof["streaming"] if proof else True
    _check(
        state["owners"] == campaign.native_owners(stage)
        and state["snapshot_abi"] == 1
        and state["processor"] == campaign.processor(stage, streaming)
        and state["async_chunk"] is streaming
        and state["sink_bound"] is bool(side and streaming),
        "incorrect E runtime, policy or hooks",
    )
    producer, endpoint = state["producer"], state["endpoint"]
    sent, received = (0, total) if side else (total, 0)
    encoded = 0 if case["profile"] == "transport" else sent
    if "policy_abi" in state:
        execution = state["execution"]
        if stage > 0:
            _check(execution["inbound"]["source"] == stage - 1, "wrong Qwen3 source")
        if stage < 2:
            _check(execution["outbound"]["target"] == stage + 1, "wrong Qwen3 target")
        # The producer can turn a buffered terminal build into one marker
        # per stream. Full payloads, including both replay edges, emit once.
        markers = encoded - producer["emitted"]
        _check(
            0 <= markers <= min(case["width"] if streaming else 0, producer["buffered"]),
            "unexpected policy emissions or extra terminal markers",
        )
        if encoded and not streaming:
            _check(producer["emitted"] == 1, "expected one full policy emission")
    built = deferred = 0
    if encoded:
        if not proof:
            built = encoded + case["width"]  # withheld prefill, decode waves, terminal
        elif not streaming:
            built = 1  # full accumulation feeds one terminal build
        else:
            # Talker can defer a frame without calling build. Compare
            # against the untimed single-output cadence on this capture.
            built = proof["native"]["built"]
            deferred = proof["native"]["deferred_frames"]
            _check(encoded <= built and built + deferred <= proof["outputs"] + 1, "impossible replay builds")
    _check(
        producer["encoded"] == encoded
        and producer["built"] == built
        and producer["deferred_frames"] == deferred
        and endpoint["submitted"] == endpoint["sent"] == sent
        and endpoint["decoded"] == endpoint["received"] == received,
        "incorrect E counter totals",
    )


def _trace(data, case, side, count):
    settings = data["settings"]
    row = case[("sender", "receiver")[side]]
    runtime = [case["stage"] + side, pipeline.ARMS[case["arm"]], case["scope"], case["mode"] == "atomic"]
    _check(list(row["runtime"]) == runtime, "worker identity mismatch")
    _check(
        row["enter_ns"] <= row["start_ns"] < row["end_ns"] <= row["exit_ns"]
        and 0 <= row["pulse_cpu_ns"] <= row["cpu_ns"]
        and row["cpu_ns"] > 0,
        "invalid worker clock",
    )
    _check(
        row["affinity"] and (not settings["cores"] or row["affinity"] == [settings["cores"][side]]),
        "CPU affinity mismatch",
    )
    _check(len(row["samples_ns"]) == count, "wrong number of raw observations")
    warmup = 0 if case["profile"] == "replay" else settings["warmup"]
    # Synthetic steady-state timing excludes the final marker. Both
    # endpoints account for it before their off-clock counter snapshot.
    terminal = int(case["profile"] == "synthetic")
    _coverage(data, case, row["coverage"], side, (warmup + count + terminal) * case["width"])
    return row


def _metrics(data, case, fixtures):
    replay = case["profile"] == "replay"
    proof = data["proofs"][pipeline.proof_key(case)] if replay else None
    count = len(proof["steps"]) if proof else data["settings"]["waves"]
    tx, rx = (_trace(data, case, side, count) for side in range(2))
    sha = tx["fixture_sha256"]
    _check(campaign.digest(sha) and sha == rx["fixture_sha256"], "workers disagree on inputs")
    identity = (case["source"], case["stage"], case["tensor_bytes"], case["width"])
    materials = (sha,)
    if proof:
        steps = proof["steps"]
        _check(
            steps
            and steps == sorted(set(steps))
            and 0 <= steps[0] <= steps[-1] <= proof["outputs"]
            and len(proof["packet_sha256"]) == len(proof["packet_sizes"]) == len(proof["captured_sizes"]) == count
            and min(*proof["packet_sizes"], *proof["captured_sizes"]) > 0
            and all(map(campaign.digest, proof["packet_sha256"]))
            and proof["fixture_sha256"] == sha
            and proof["registrations"] > 0
            and campaign.digest(rx["delivered_sha256"])
            and (proof["streaming"] or count == 1),
            "invalid replay proof",
        )
        materials += (
            steps,
            proof["streaming"],
            proof["outputs"],
            proof["registrations"],
            proof["packet_sha256"],
            proof["captured_sizes"],
            rx["delivered_sha256"],
        )
    _check(fixtures.setdefault(identity, materials) == materials, "delivery or input mismatch across arms")
    latency, drain = [], []
    floor = max(tx["start_ns"], rx["start_ns"])
    for (stamp, settled, ack), ready in zip(tx["samples_ns"], rx["samples_ns"], strict=True):
        _check(
            len(ready) == case["width"]
            and floor <= stamp <= settled <= ack <= tx["end_ns"]
            and stamp <= min(ready) <= max(ready) <= min(ack, rx["end_ns"]),
            "invalid or overlapping cohort",
        )
        floor = ack
        latency.extend(at - stamp for at in ready)
        drain.append(settled - stamp)
    n = len(latency)
    cpu = [(r["cpu_ns"] / n / 1000) for r in (tx, rx)]
    metrics = dict(
        mean_ready_us=stats.mean(latency) / 1000,
        **transport._quantiles(latency),
        mean_sender_settle_us=stats.mean(drain) / 1000,
        chunks_s=n * 1e9 / (floor - tx["samples_ns"][0][0]),
        cpu_us_chunk=sum(cpu),
        tx_cpu_us_chunk=cpu[0],
        rx_cpu_us_chunk=cpu[1],
    )
    _check(all(math.isfinite(v) and v > 0 for v in metrics.values()), "nonpositive or invalid timing")
    return n, metrics


def _interval(ratios):
    from scipy.stats import t

    values = [math.log(x) for x in ratios]
    center = stats.mean(values)
    half = t.ppf(0.975, len(values) - 1) * stats.stdev(values) / math.sqrt(len(values))
    return dict(blocks=len(values), ratio=math.exp(center), ci95=[math.exp(center - half), math.exp(center + half)])


def _compare(group, settings, polling):
    _check(
        set(group) == set(settings["arms"]) and all(len(rows) == settings["blocks"] for rows in group.values()),
        "missing or repeated arm",
    )
    metrics = next(iter(group.values()))[0].keys()
    medians = {arm: {k: stats.median(r[k] for r in rows) for k in metrics} for arm, rows in group.items()}
    paired = {}
    if settings["release"]:
        for arm, base in (("B", "A"), ("C", "A"), ("D", "A"), ("E", "A"), ("E", "D")):
            paired[f"{arm}/{base}"] = {
                k: _interval([a[k] / b[k] for a, b in zip(group[arm], group[base], strict=True)])
                for k in metrics
                if not (polling and "cpu" in k)
            }
    return dict(medians=medians, paired=paired, polling=polling)


def summarize(data):
    settings = data["settings"]
    _source(data)
    seen = set()
    fixtures = {}
    groups = defaultdict(lambda: defaultdict(list))
    _check(type(settings["release"]) is bool, "invalid release flag")
    policy_version = data.get("native_policy_abi")
    evidence = "no E arm"
    if "E" in settings["arms"]:
        _check("native_policy_abi" in data, "missing native policy ABI declaration")
        if policy_version is None:
            _check(not settings["release"], "release requires native policy ABI 1")
            evidence = "legacy diagnostic without edge evidence"
        else:
            _check(type(policy_version) is int and policy_version == 1, "invalid native policy ABI")
            evidence = "policy ABI 1"
    count = previous = 0
    d_presence = set()
    for case, expected in zip(data["runs"], pipeline.plan(settings), strict=True):
        _check(all(case[k] == value for k, value in expected.items()), "launch differs from blocked plan")
        _check(campaign.digest(case["scope"], 32) and case["scope"] not in seen, "reused or missing scope")
        seen.add(case["scope"])
        workers = (case["sender"], case["receiver"])
        _check(all(isinstance(row.get("coverage"), dict) for row in workers), "missing worker coverage")
        if case["arm"] == "D":
            d_presence.update("transport" in row["coverage"] for row in workers)
            _check(len(d_presence) == 1, "inconsistent D transport counters across peers or cases")
        if case["arm"] == "E":
            for worker in workers:
                report = worker["coverage"]
                _check(
                    ("policy_abi" not in report and "execution" not in report)
                    if policy_version is None
                    else report.get("policy_abi") == 1 and "execution" in report,
                    "inconsistent native policy ABI across peers or cases",
                )
        _check(previous <= min(row["start_ns"] for row in workers), "reversed or overlapping launch")
        previous = max(row["end_ns"] for row in workers)
        n, metrics = _metrics(data, case, fixtures)
        count += n
        if case["profile"] == "replay":
            proof = data["proofs"][pipeline.proof_key(case)]
            mode = "stream" if proof["streaming"] else "full"
            label = f"replay/{case['source']}/{mode}/edge{case['stage']}"
        else:
            label = f"{case['profile']}/{case['tensor_bytes']}/w{case['width']}"
        groups[f"{label}/{case['mode']}"][case["arm"]].append(metrics)
    _check(count, "empty campaign")
    changes = sorted(name for name, sha in campaign.CONTROL.items() if data["module_sha256"][name] != sha)
    return dict(
        count=count,
        release=settings["release"],
        policy_evidence=evidence,
        transport_counters=d_presence == {True},
        changed_control_modules_since_m5=changes,
        rust_sha256=data["rust_sha256"],
        groups={name: _compare(group, settings, "/full/" in name) for name, group in sorted(groups.items())},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.records.suffix == ".gz" else open
    with opener(args.records, "rt") as src:
        print(json.dumps(summarize(json.load(src)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
