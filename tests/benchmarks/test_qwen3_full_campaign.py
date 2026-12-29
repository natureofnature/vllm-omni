# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Balanced full-campaign measurements, launch identity and worker evidence."""

import asyncio
import hashlib
import itertools
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks.distributed.omni_connectors import benchmark_qwen3_omni as driver
from benchmarks.distributed.omni_connectors import qwen3_campaign as full
from benchmarks.distributed.omni_connectors.summarize_qwen3_omni import load, main, plan, summarize

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]
SHA = "a" * 64


def _coverage(args, scope, count):
    reports = []
    for stage in range(3):
        counts = {}
        if args["tripwires"]:
            counts = {name: count if args["backend"] == "python" else 0 for name in full.TRIPWIRES}
        report: dict[str, object] = {
            "runtime": [stage, args["backend"], scope, args["mode"] == "atomic"],
            "quiescent": True,
            "outstanding": {"reserved": 0},
            "tripwires": {"enabled": args["tripwires"], "counts": counts},
        }
        if args["backend"] == "rust":
            report["extension_sha256"] = SHA
            report["transport"] = dict(accepted=(1, 2, 1)[stage] * count, discarded_claims=0)
        if args["backend"] == "rust_full":
            sent = ((1, 1, 0) if args["full_payload"] else (23, 4, 0))[stage] * count
            received = ((0, 1, 1) if args["full_payload"] else (0, 23, 4))[stage] * count
            report.update(
                processor=full.processor(stage, not args["full_payload"]),
                owners=full.native_owners(stage),
                snapshot_abi=1,
                extension_sha256=SHA,
                async_chunk=not args["full_payload"],
                sink_bound=True,
                producer=dict(
                    built=sent,
                    encoded=sent,
                    running=1,
                    active=0,
                    queued=0,
                    reserved=0,
                    processing=0,
                    pending_commits=0,
                    closed=0,
                    fault=0,
                    withheld_full_payloads=0,
                    deferred_frames=0,
                ),
                endpoint=dict(
                    sequence=sent + received,
                    sent=sent,
                    submitted=sent,
                    authorized=received,
                    decoded=received,
                    received=received,
                    recv_errors=0,
                    send_errors=0,
                    cleanup_errors=0,
                    discarded_claims=0,
                    active=0,
                    retiring=0,
                    deferred_releases=0,
                    closed=0,
                    quarantined=0,
                    stale=0,
                    stalls=0,
                ),
            )
            _with_policy(report)
        reports.append(report)
    return reports


def _records(
    number, backend, label="main", block=None, position=None, *, full_payload=False, mode="atomic", smoke=False
):
    scope = f"{number:032x}"
    start = number * 100
    proof = label == "proof"
    delay = 0.01 if label == "injected" else 0
    args = dict(
        campaign="full",
        tripwires=proof,
        smoke=smoke,
        rate=None,
        request_timeout=240,
        release=label == "main" and not full_payload and not smoke,
        backend=backend,
        block=block,
        position=position,
        label=label,
        seed=42,
        mode=mode,
        full_payload=full_payload,
        model="checkpoint",
        model_revision="e" * 40,
        vllm_revision="v0.36.0",
        tree="c" * 40,
        revision="b" * 40,
        warmup=1 if proof else 2,
        c1=1 if proof or smoke else 8 if full_payload else 36,
        c8=0 if smoke else 8 if proof or full_payload else 24,
        inject_ms=1000 * delay,
    )
    modules = dict.fromkeys(full.MODULES, SHA)
    modules.update(full.CONTROL)
    manifest = dict(
        revision=args["revision"],
        tree=args["tree"],
        extension_sha256=SHA,
        profile="release",
        rust_sha256=SHA,
        lock_sha256=SHA,
        cargo="cargo",
        rustc="rustc",
    )
    records = [
        dict(
            kind="start",
            t=start,
            args=args,
            scope=scope,
            source="archive",
            cards=["gpu", "gpu"],
            versions={"vllm": "0.36.0"},
            visible="0,1",
            cpus=[5, 6],
            driver_sha256=SHA,
            deployment_sha256=SHA,
            extension_sha256=SHA if backend != "python" else None,
            module_sha256=modules,
            protocol_sha256=SHA,
            tripwire_sha256=SHA,
            record_type="full_payload" if full_payload else "streaming",
            rust_sha256=SHA,
            lock_sha256=SHA,
            build=manifest if backend != "python" else None,
            build_sha256=hashlib.sha256((json.dumps(manifest, sort_keys=True) + "\n").encode()).hexdigest()
            if backend != "python"
            else None,
            host_boot_sha256=SHA,
            question="fixed prompt",
            python="3.12.3",
            kernel="kernel",
        ),
        dict(
            kind="verified",
            t=start + 1,
            reports=[[[i, backend, scope, mode == "atomic"]] for i in range(3)],
            sampling=[{"seed": 42, "output_kind": "RequestOutputKind.DELTA"} for _ in range(3)],
        ),
    ]
    cumulative = 0

    def coverage(phase):
        if full.need_coverage(args):
            records.append(
                dict(
                    kind="coverage",
                    phase=phase,
                    polls=1,
                    t=records[-1]["t"] + 0.1,
                    reports=_coverage(args, scope, cumulative),
                    issues=[],
                )
            )

    coverage("startup")
    for phase, limit in (("warmup", 1), ("c1", 1), ("c8", 8)):
        count = args[phase]
        if not count:
            continue
        origin = records[-1]["t"] + 0.1
        step = {"python": 0.1, "rust": 0.11, "rust_full": 0.08}[backend]
        gaps = []
        for index in range(count):
            at = origin + (index // limit) * 0.7 + index % limit * 0.001
            rng = random.Random(42 + index)
            arrivals = [step * (i + 1) for i in range(1 if full_payload else 4)]
            selected = [phase == "c1" and rng.random() < 0.2 for _ in arrivals]
            delivered = [a + (delay if flag else 0) for a, flag in zip(arrivals, selected)]
            gaps.extend(np.diff(delivered))
            records.append(
                dict(
                    kind="request",
                    index=index,
                    phase=phase,
                    t=at + 0.55,
                    start=at,
                    id=f"{phase}-{index}-{scope[:8]}",
                    arrivals=arrivals,
                    delivered=delivered,
                    delayed=selected,
                    lengths=[[1]] * len(arrivals),
                    samples=len(arrivals),
                    sr=24000,
                    audio_sha256=SHA,
                    text="text",
                    e2e=0.5,
                )
            )
        if phase != "warmup":
            wall = records[-1]["t"] - origin + 0.01
            records.append(
                dict(
                    kind="summary",
                    phase=phase,
                    t=origin + wall + 0.1,
                    origin=origin,
                    wall=wall,
                    throughput=count / wall,
                    limit=limit,
                    peak_inflight=min(limit, count),
                    load_model="closed_loop",
                    saturated_arrivals=0,
                    offered=count,
                    ok=count,
                    failures=0,
                    cancellations=0,
                    start_lag_s=[0.0] * count,
                    gaps=len(gaps),
                    gap_p99=float(np.percentile(gaps, 99)) if gaps else None,
                    gap_reason=None if gaps else "not_applicable",
                    e2e_p99=0.5,
                    ttfa_p99=float(
                        np.percentile(
                            [r["delivered"][0] for r in records if r["kind"] == "request" and r["phase"] == phase], 99
                        )
                    ),
                    cpu_s={"7": 1.0},
                    cpu_per_success=1 / count,
                    pss_before=101,
                    pss_after=102,
                    samples=10,
                    sampled_peak_rss=123,
                    sampled_peak_unread=0,
                )
            )
        cumulative += count
        coverage(phase)
    records.append(dict(kind="complete", t=records[-1]["t"] + 0.01))
    return records


def _load(tmp_path, number, records):
    path = tmp_path / f"{number}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return load(path)


@pytest.fixture(scope="module")
def launches(tmp_path_factory):
    folder = tmp_path_factory.mktemp("campaign")
    ordered = [
        _records(1, "python", "proof"),
        _records(2, "rust_full", "proof"),
        _records(3, "python", "AA"),
        *[_records(i, **arm) for i, arm in enumerate(plan(6, 42, "full"), 4)],
        _records(22, "python", "AA"),
        _records(23, "python", "injected"),
    ]
    return [_load(folder, i, rows) for i, rows in enumerate(ordered, 1)]


def test_launch_times_take_precedence_over_position_labels(launches):
    runs = [dict(row) for row in launches]
    first, second = runs[3:5]
    for field in ("start", "end"):
        first[field], second[field] = second[field], first[field]
    assert second["end"] <= first["start"]
    assert (first["args"]["position"], second["args"]["position"]) == (1, 2)
    report = summarize(runs, 42, "full")
    assert not report["eligible"] and not report["paired"]
    assert "launch order reversed" in report["excluded_blocks"]["1"]
    assert "overlapping launches" not in report["excluded_blocks"]["1"]


def test_full_randomization_is_balanced():
    expected = set(itertools.permutations(full.ARMS))
    result = list(plan(6, 42, "full"))
    assert len(result) == 18
    assert {tuple(r["backend"] for r in result if r["block"] == b) for b in range(1, 7)} == expected
    assert set(Counter((r["position"], r["backend"]) for r in result).values()) == {2}
    assert result == list(plan(6, 42, "full")) != list(plan(6, 8, "full"))
    with pytest.raises(ValueError, match="six"):
        list(plan(5, 42, "full"))


def test_full_primary_and_control_gate(launches):
    report = summarize(launches[::-1], 42, "full")
    assert not report["excluded_blocks"]
    assert report["eligible"] and report["coverage_gate"]["passed"]
    assert report["paired"]["E/A"]["ratio"] == pytest.approx(0.8)
    assert report["paired"]["D/A"]["ratio"] == pytest.approx(1.1)
    assert report["paired"]["E/D"]["ratio"] == pytest.approx(0.8 / 1.1)
    assert report["primary"]["upper_bound_at_most_0.90"]
    assert report["metrics"]["E/A"]["c8"]["throughput"]["blocks"] == 6
    assert not report["changed_control_modules_since_m5"]
    assert report["rust_sources_changed_since_m5"]
    assert report["sensitivity"]["detected"]
    assert not any(s["unpaired"] for s in report["divergence"].values())


@pytest.mark.parametrize(
    "change", ["missing", "wrong_positions", "control_identity", "overlap", "digest", "proof", "instrumented"]
)
def test_full_rejects_ineligible_launches(launches, change):
    group = [dict(r, args=dict(r["args"])) for r in launches]
    if change == "missing":
        del group[4]
    elif change == "wrong_positions":
        group[4]["args"]["position"] = 3
    elif change == "control_identity":
        group[-1]["signature"] = ["different"]
    elif change == "overlap":
        group[3]["end"] = group[4]["start"] + 1
    elif change == "digest":
        next(r for r in group if r["args"]["backend"] == "rust")["extension"] = "b" * 64
    elif change == "proof":
        del group[0]
    else:
        group[1]["identity"] = ["other build"]
    report = summarize(group, 42, "full")
    assert not report["eligible"]
    if change != "control_identity":
        assert not report["paired"]
    with pytest.raises(ValueError, match="separate"):
        summarize(group, 42)


@pytest.mark.parametrize(
    "change",
    [
        "late",
        "owner",
        "extension",
        "no_build",
        "no_encode",
        "lost",
        "unused_credit",
        "discard",
        "discard_with_credit",
        "outside_launch",
        "warmup_before_startup",
        "outside_phase",
        "stale",
        "active",
        "mixed",
        "missing",
        "trip",
        "open_loop",
        "fake_peak",
        "cpu",
        "wall",
        "source",
    ],
)
def test_full_rejects_false_coverage_and_load(tmp_path, change):
    rows = _records(1, "rust_full", block=1, position=2)
    coverage = rows[-2]["reports"]
    producer = coverage[0]["producer"]
    endpoint = coverage[1]["endpoint"]
    if change == "late":
        rows[-2], rows[-3] = rows[-3], rows[-2]
    elif change == "owner":
        coverage[1]["owners"]["aggregate"] = "python"
    elif change == "extension":
        coverage[0]["extension_sha256"] = "b" * 64
    elif change == "no_build":
        producer["built"] = 0
    elif change == "no_encode":
        producer["encoded"] = 0
    elif change == "lost":
        endpoint["received"] -= 1
    elif change in {"discard", "discard_with_credit", "unused_credit"}:
        if change != "unused_credit":
            endpoint["discarded_claims"] += 1
        if change != "discard":
            endpoint["sequence"] += 1
            endpoint["authorized"] += 1
    elif change == "outside_launch":
        phase = next(r for r in rows if r["kind"] == "summary" and r["phase"] == "c1")
        phase["origin"] -= 30
        phase["wall"] += 30
        phase["throughput"] = phase["ok"] / phase["wall"]
    elif change == "warmup_before_startup":
        event = next(r for r in rows if r["kind"] == "request" and r["phase"] == "warmup")
        event["start"] = rows[0]["t"]
    elif change == "outside_phase":
        event = next(r for r in rows if r["kind"] == "request" and r["phase"] == "c8")
        event["start"] -= 0.05
    elif change == "stale":
        endpoint["stale"] = 1
    elif change == "active":
        producer["reserved"] = 1
    elif change == "mixed":
        coverage[2]["runtime"][1] = "rust"
    elif change == "missing":
        del rows[-2]
    elif change == "trip":
        coverage[1]["tripwires"]["enabled"] = True
    elif change == "open_loop":
        rows[-3]["load_model"] = "open_loop"
    elif change == "fake_peak":
        rows[-3]["peak_inflight"] = 7
    elif change == "cpu":
        rows[-3]["cpu_per_success"] = 3
    elif change == "wall":
        rows[-3]["wall"] *= 2
    else:
        del rows[0]["module_sha256"]["worker/rust_full.py"]
    run = _load(tmp_path, 1, rows)
    assert run["issues"], change


def test_concurrency_measures_sustained_occupancy_beyond_the_initial_peak(tmp_path):
    rows = _records(1, "rust_full", block=1, position=2)
    phase = rows[-3]
    events = [r for r in rows if r["kind"] == "request" and r["phase"] == "c8"]
    normal = full.concurrency(phase, events)
    for index, event in enumerate(events[8:]):
        event["start"] = phase["origin"] + 0.7 * (index + 1)
        event["t"] = event["start"] + 0.55
    phase["wall"] = events[-1]["t"] - phase["origin"] + 0.01
    phase["throughput"] = len(events) / phase["wall"]
    for offset, row in enumerate(rows[-3:], 1):
        row["t"] = events[-1]["t"] + 0.1 * offset
    run = _load(tmp_path, 1, rows)
    assert not run["issues"]
    active = summarize([run], 42, "full")["runs"][0]["phases"]["c8"]["concurrency"]
    assert active["cap"] == active["peak"] == normal["peak"] == 8
    assert active["mean"] == pytest.approx(24 * 0.55 / phase["wall"])
    assert active["fraction_at_cap"] == pytest.approx((0.55 - 0.007) / phase["wall"])
    assert active["mean"] < normal["mean"] / 3


@pytest.mark.parametrize("arm", ["python", "rust_full"])
def test_tripwire_requires_both_untimed_controls(tmp_path, arm):
    rows = _records(1, arm, "proof")
    rows[-2]["reports"][0]["tripwires"]["counts"]["python_builder"] = int(arm == "rust_full")
    assert _load(tmp_path, 1, rows)["issues"]


def test_actual_rpc_waits_for_quiescence_off_clock():
    records = _records(1, "rust_full")
    args = SimpleNamespace(**records[0]["args"])
    prior = records[2]["reports"]
    current = next(r["reports"] for r in records if r["kind"] == "coverage" and r["phase"] == "warmup")
    calls = []

    async def rpc(name, timeout, stage_ids):
        assert name == "get_omni_connector_coverage" and timeout > 0 and stage_ids == [0, 1, 2]
        calls.append(name)
        reports = [json.loads(json.dumps(v)) for v in current]
        if len(calls) == 1:
            reports[1]["producer"]["queued"] = 1
        return [[r] for r in reports]

    logs = []
    observed = asyncio.run(
        driver.attest(
            SimpleNamespace(collective_rpc=rpc), args, records[0], "warmup", prior, lambda *a, **k: logs.append(k)
        )
    )
    assert observed == current and logs[0]["polls"] == 2


@pytest.mark.parametrize("missing", [False, True])
def test_timeout_keeps_last_unsettled_worker_evidence(missing):
    records = _records(1, "rust_full")
    args = SimpleNamespace(**records[0]["args"])
    reports = records[2]["reports"]
    if missing:
        reports[1] = None
    else:
        reports[0]["producer"]["queued"] = 1
    calls: list[bool] = []
    logs = []

    async def rpc(*args, **kwargs):
        if calls:
            raise TimeoutError("stalled")
        calls.append(True)
        return [[r] for r in reports]

    with pytest.raises(TimeoutError, match="stalled"):
        asyncio.run(
            driver.attest(
                SimpleNamespace(collective_rpc=rpc), args, records[0], "startup", None, lambda *a, **k: logs.append(k)
            )
        )
    assert logs[0]["reports"] == reports and logs[0]["polls"] == 2
    assert ("one worker report" if missing else "outstanding output work") in logs[0]["issues"][0]
    assert "timed out" in logs[0]["issues"][1]


@pytest.mark.parametrize("backend", ["python", "rust", "rust_full"])
def test_missing_plane_during_collection_is_ineligible(tmp_path, backend):
    rows = _records(1, backend, block=1, position=2)
    rows[2]["reports"][1] = None
    assert "one worker report" in str(_load(tmp_path, backend, rows)["issues"])


def test_removing_all_d_transport_evidence_from_one_release_launch(launches, tmp_path):
    runs = list(launches)
    i = next(i for i, run in enumerate(runs) if run["args"]["backend"] == "rust")
    args = runs[i]["args"]
    rows = _records(i + 1, "rust", block=args["block"], position=args["position"])
    for row in rows:
        if row["kind"] == "coverage":
            for report in row["reports"]:
                del report["transport"]
    runs[i] = _load(tmp_path, "stripped", rows)
    result = summarize(runs, 42, "full")
    assert not result["eligible"] and not result["paired"]
    assert "missing D transport counters" in str(result["excluded_blocks"][str(args["block"])])


@pytest.mark.parametrize("change", ["discard", "stale", "removed", "partial", "legacy"])
def test_transport_admissions_and_legacy_d_archives(tmp_path, change):
    rows = _records(1, "rust", block=1, position=2, smoke=change == "legacy")
    snapshots = [row["reports"] for row in rows if row["kind"] == "coverage"]
    assert not _load(tmp_path, "clean", rows)["issues"]
    if change == "discard":
        snapshots[-1][1]["transport"]["discarded_claims"] = 1
    elif change == "stale":
        snapshots[-1][1]["transport"]["accepted"] -= 1
    elif change == "partial":
        del snapshots[-1][1]["transport"]
    else:
        for reports in snapshots if change == "legacy" else snapshots[-1:]:
            for report in reports:
                del report["transport"]
    issues = _load(tmp_path, change, rows)["issues"]
    if change == "legacy":
        assert not issues
    else:
        assert "transport" in str(issues)


@pytest.mark.parametrize("label", ["main", "proof"])
def test_missing_policy_evidence_across_every_stage_and_phase(tmp_path, label):
    rows = _records(1, "rust_full", label, block=1, position=2)
    for row in rows:
        if row["kind"] == "coverage":
            for report in row["reports"]:
                del report["policy_abi"]
                del report["execution"]
                del report["producer"]["build_errors"]
    rows[-2]["reports"][0]["producer"]["built"] += 1
    assert "requires policy ABI 1" in str(_load(tmp_path, label, rows)["issues"])


def test_cli_has_distinct_plans_and_untimed_probes(monkeypatch):
    def parse(*flags):
        monkeypatch.setattr(
            sys, "argv", ["driver", "--output-dir", "out", "--backend", "rust_full", "--campaign", "full", *flags]
        )
        return driver.parse_args()

    args = parse()
    assert (args.c1, args.c8, args.rate) == (36, 24, None)
    proof = parse("--tripwires", "--smoke")
    assert proof.label == "proof" and not proof.release
    with pytest.raises(SystemExit):
        parse("--rate", "2")
    with pytest.raises(SystemExit):
        parse("--tripwires", "--release")


@pytest.mark.parametrize("mode", ["atomic", "locked"])
@pytest.mark.parametrize("backend", full.ARMS)
def test_full_payload_is_descriptive_and_has_no_latency_gap(tmp_path, mode, backend):
    rows = _records(1, backend, full_payload=True, mode=mode)
    run = _load(tmp_path, 1, rows)
    assert not run["issues"]
    assert run["summaries"]["c1"]["gaps"] == 0
    assert run["summaries"]["c1"]["gap_p99"] is None
    assert run["summaries"]["c1"]["gap_reason"] == "not_applicable"
    report = summarize([run], 42, "full")
    assert report["descriptive_only"] and "paired" not in report and not report["eligible"]
    assert report["runs"][0]["phases"]["c1"]["gap_reason"] == "not_applicable"


@pytest.mark.parametrize("backend", full.ARMS)
def test_all_arms_require_quiescent_phase_boundaries(tmp_path, backend):
    rows = _records(1, backend, block=1, position=1)
    final = rows[-2]["reports"][0]
    final["outstanding"]["reserved"] = 1
    assert "unsettled" in str(_load(tmp_path, 1, rows)["issues"])
    final["outstanding"]["reserved"] = 0
    final["quiescent"] = False
    assert "unsettled" in str(_load(tmp_path, 2, rows)["issues"])


@pytest.mark.parametrize("stage,hook", [(0, "python_snapshot"), (1, "python_snapshot"), (2, "python_receive")])
def test_python_probe_requires_each_stage_to_move_during_c8(tmp_path, stage, hook):
    rows = _records(1, "python", "proof")
    observations = [r["reports"] for r in rows if r["kind"] == "coverage"]
    observations[-1][stage]["tripwires"]["counts"][hook] = observations[-2][stage]["tripwires"]["counts"][hook]
    run = _load(tmp_path, 1, rows)
    assert "c8" in str(run["issues"]) and hook in str(run["issues"])
    rows = _records(1, "python", "proof")
    observations = [r["reports"] for r in rows if r["kind"] == "coverage"]
    for report in observations:
        report[stage]["tripwires"]["counts"][hook] = 7
    assert hook in str(_load(tmp_path, 2, rows)["issues"])


def test_quick_probes_cannot_attest_to_closed_loop_timing(tmp_path, launches):
    quick = [
        _load(tmp_path, i, _records(i, backend, "proof", smoke=True))
        for i, backend in enumerate(("python", "rust_full"), 1)
    ]
    assert all(not run["issues"] for run in quick)
    report = summarize([*quick, *launches[2:]], 42, "full")
    assert not report["coverage_gate"]["passed"] and not report["paired"]


@pytest.mark.parametrize("field", ["tree", "extension_sha256", "lock_sha256", "rust_sha256", "revision"])
def test_extension_manifest_binds_source_and_loaded_artifact(tmp_path, field):
    rows = _records(1, "rust_full", block=1, position=2)
    start = rows[0]
    start["build"][field] = "0" * len(start["build"][field])
    start["build_sha256"] = hashlib.sha256((json.dumps(start["build"], sort_keys=True) + "\n").encode()).hexdigest()
    assert "manifest" in str(_load(tmp_path, 1, rows)["issues"])


def _build_archive(root, monkeypatch):
    """Install a small CPU fixture with the same archive layout as the build job."""
    (root / "REV").write_text("b" * 40)
    (root / "TREE").write_text("c" * 40)
    for name in (
        *["vllm_omni/" + f for f in full.MODULES],
        "benchmarks/distributed/omni_connectors/worker_tripwires.py",
        "rust/Cargo.toml",
        "rust/Cargo.lock",
        "rust/crates/test/src/lib.rs",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    artifact = root / "release/lib_omni_shm.so"
    artifact.parent.mkdir()
    installed = root / "_omni_shm.so"
    artifact.write_bytes(b"test artifact")
    installed.write_bytes(b"wrong artifact")
    with pytest.raises(ValueError, match="differs"):
        full.record_build(root, artifact)
    installed.write_bytes(artifact.read_bytes())

    def command(args, **kwargs):
        if args[0] == "nvidia-smi":
            return "0, TEST\n1, TEST\n"
        assert args[0] in ("rustc", "cargo")
        return args[0] + " test"

    monkeypatch.setattr(full.subprocess, "check_output", command)
    full.record_build(root, artifact)
    return installed


@pytest.mark.parametrize("arm", ["python", "rust", "rust_full"])
def test_driver_generated_proof_or_control_roundtrip(tmp_path, monkeypatch, arm):
    """Real CLI, sampling verification, request loop, JSONL and analyzer on CPU."""
    import torch
    from vllm.sampling_params import RequestOutputKind

    import vllm_omni

    installed = _build_archive(tmp_path, monkeypatch)
    monkeypatch.setattr(vllm_omni, "__file__", str(tmp_path / "vllm_omni/__init__.py"))
    monkeypatch.setitem(sys.modules, "_omni_shm", SimpleNamespace(__file__=str(installed)))
    monkeypatch.setattr(driver.importlib.metadata, "version", lambda name: "0.36.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    scope = "1234" * 8
    monkeypatch.setattr(driver.uuid, "uuid4", lambda: SimpleNamespace(hex=scope))
    monkeypatch.setattr(driver, "deployment", lambda *args: ("config", SHA))
    proof = arm != "rust"
    options = ["--tripwires", "--c1", "1", "--c8", "8"] if proof else []
    profile = _records(1, arm, "proof" if proof else "main")[0]["args"]
    output = tmp_path / "run"
    argv = [
        "benchmark",
        "--campaign",
        "full",
        "--backend",
        arm,
        "--output-dir",
        str(output),
        "--warmup",
        "1",
        "--revision",
        "b" * 40,
        "--tree",
        "c" * 40,
        "--model-revision",
        "e" * 40,
        "--vllm-revision",
        "v0.36.0",
        *options,
    ]
    monkeypatch.setattr(sys, "argv", argv)

    class Engine:
        completed = 0

        def __init__(self, **kwargs):
            pass

        async def collective_rpc(self, name, **kwargs):
            if name == "get_omni_connector_runtime":
                return [[(stage, arm, scope, True)] for stage in range(3)]
            assert name == "get_omni_connector_coverage"
            reports = _coverage(profile, scope, self.completed)
            for report in reports:
                if arm != "python":
                    report["extension_sha256"] = full.sha(installed)
            return [[report] for report in reports]

        def resolve_sampling_params_list(self, *args, **kwargs):
            return [SimpleNamespace(seed=42, output_kind=RequestOutputKind.DELTA) for _ in range(3)]

        async def generate(self, **kwargs):
            for _ in range(4):
                await asyncio.sleep(0)
                out = SimpleNamespace(multimodal_output={"audio": torch.ones(8)})
                yield SimpleNamespace(final_output_type="audio", outputs=[out])
            self.completed += 1

        def shutdown(self):
            pass

    class Meter:
        def __init__(self, *args):
            self.count = 0

        def cpu(self):
            self.count += 1
            return {1: self.count}

        def pss(self):
            return 101

        def finish(self):
            return dict(sampled_peak_rss=102, sampled_peak_unread=0, samples=5)

    monkeypatch.setitem(sys.modules, "vllm_omni.entrypoints.async_omni", SimpleNamespace(AsyncOmni=Engine))
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.model_extras.multimodal_chat",
        SimpleNamespace(build_multimodal_prompt=lambda *a, **k: {}),
    )
    monkeypatch.setattr(driver, "Meter", Meter)
    keys = ("VLLM_OMNI_CONNECTOR_TRIPWIRES", "VLLM_OMNI_CONNECTOR_BACKEND", "VLLM_WORKER_MULTIPROC_METHOD")
    original = {name: os.getenv(name) for name in keys}
    with patch.dict(os.environ):
        for name in keys:
            os.environ.pop(name, None)
        driver.main()
    assert {name: os.getenv(name) for name in keys} == original
    run = load(output / "results.jsonl")
    assert not run["issues"], run["issues"]
    assert run["summaries"]["c8"]["peak_inflight"] == 8
    assert set(run["coverage"]) == {"startup", "warmup", "c1", "c8"}
    assert (output / "sample.wav").stat().st_size > 0


def test_c1_divergence_disallows_claims_without_hiding_the_intervals(launches):
    selected = next(i for i, r in enumerate(launches) if r["args"]["backend"] == "rust_full" and r["args"]["release"])
    runs = list(launches)
    run = runs[selected]
    requests = dict(run["requests"])
    requests["c1"] = {**requests["c1"], 0: dict(requests["c1"][0], audio_sha256="b" * 64)}
    runs[selected] = dict(run, requests=requests)
    report = summarize(runs, 42, "full")
    assert report["paired"]
    assert not report["eligible"] and not report["c1_outputs_match"]


def test_analyzer_cli_roundtrip(tmp_path, monkeypatch, capsys, launches):
    for i, run in enumerate(launches):
        folder = tmp_path / str(i)
        folder.mkdir()
        (folder / "results.jsonl").write_bytes(Path(run["path"]).read_bytes())
    rows = _records(24, "rust_full", full_payload=True)
    rows[-2]["reports"][0]["quiescent"] = False
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(sys, "argv", ["summarize_qwen3_omni.py", "--campaign", "full", str(tmp_path)])
    main()
    reports = json.loads(capsys.readouterr().out)
    assert set(reports) == {"atomic/stream", "atomic/full"}
    streamed = reports["atomic/stream"]
    assert len(streamed["runs"]) == 23 and streamed["eligible"]
    assert streamed["primary"]["upper_bound_at_most_0.90"] is True
    per_request = reports["atomic/full"]
    assert "paired" not in per_request and per_request["descriptive_only"]
    assert "unsettled" in str(per_request["runs"][0]["issues"])


@pytest.mark.parametrize(("backend", "label"), [("rust_full", "main"), ("python", "AA"), ("python", "proof")])
def test_unlabelled_injection_is_invalid(tmp_path, backend, label):
    rows = _records(1, backend, label, block=1, position=1)
    rows[0]["args"]["inject_ms"] = 10
    assert "invalid full campaign mode" in _load(tmp_path, 1, rows)["issues"]


def test_untracked_rust_module_invalidates_manifest(tmp_path, monkeypatch):
    artifact = tmp_path / "release/lib_omni_shm.so"
    (tmp_path / ".git").mkdir()
    extra = tmp_path / "rust/crates/crate/src/untracked.rs"
    extra.parent.mkdir(parents=True)
    extra.touch()
    tracked = [f for f in full.rust_sources(tmp_path) if f != extra]

    def fake_git(cmd, **kwargs):
        if "rev-parse" in cmd:
            return "b" * 40 + "\n" + "c" * 40 + "\n"
        assert "ls-files" in cmd
        return "\0".join(str(path.relative_to(tmp_path)) for path in tracked)

    monkeypatch.setattr(full.subprocess, "check_output", fake_git)
    monkeypatch.setattr(full.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="Untracked Rust"):
        full.record_build(tmp_path, artifact)


def _with_policy(report):
    producer, endpoint = report["producer"], report["endpoint"]
    producer.update(emitted=producer["encoded"], buffered=0, build_errors=0, defer_errors=0, request_errors=0)
    stage = report["runtime"][0]
    report["policy_abi"] = 1
    report["execution"] = dict(
        processor=report["processor"],
        policy={
            k: producer[k]
            for k in (
                "built",
                "emitted",
                "buffered",
                "deferred_frames",
                "request_errors",
                "build_errors",
                "defer_errors",
            )
        },
        inbound=dict(
            source=stage - 1,
            target=stage,
            **{k: endpoint[k] for k in ("received", "authorized", "decoded", "recv_errors")},
        )
        if stage
        else None,
        outbound=dict(
            source=stage,
            target=stage + 1,
            encoded=producer["encoded"],
            request_errors=0,
            **{k: endpoint[k] for k in ("submitted", "sent", "send_errors")},
        )
        if report["owners"]["publish"] == "rust"
        else None,
    )
    return report


@pytest.mark.parametrize(
    "change",
    [
        "defer_errors",
        "request_errors",
        "build_errors",
        "policy",
        "outbound",
        "missing",
        "new_abi",
        "stage",
        "legacy_error",
    ],
)
def test_worker_policy_failures_and_new_abi_require_complete_evidence(tmp_path, change):
    rows = _records(1, "rust_full", block=1, position=2)
    report = rows[-2]["reports"][1]
    if change == "legacy_error":
        report["producer"]["request_errors"] = 1
    else:
        _with_policy(report)
        full.validate_settled_native(report)
        if change == "policy":
            report["execution"]["policy"]["defer_errors"] = 1
        elif change == "outbound":
            report["execution"]["outbound"]["request_errors"] = 1
        elif change == "missing":
            del report["producer"]["request_errors"]
        elif change == "new_abi":
            report["policy_abi"] = 2
        elif change == "stage":
            report["execution"]["inbound"]["target"] = 0
        else:
            report["producer"][change] = 1
    assert _load(tmp_path, 1, rows)["issues"]


@pytest.mark.parametrize("stage", [1, 2])
def test_final_stage_validity_depends_on_declared_owners(stage):
    final = _coverage(dict(backend="rust_full", full_payload=False, tripwires=False, mode="locked"), "scope", 1)[2]
    final["runtime"][0] = stage
    full.validate_settled_native(_with_policy(final))


@pytest.mark.parametrize(
    "fault",
    [
        "loop",
        "missing_source",
        "other_source",
        "other_target",
        "zero",
        "rebalance",
        "decreasing_emitted",
        "decreasing_buffered",
        "decreasing_deferred",
        "missing_abi",
        "mixed_abi",
    ],
)
def test_abi_one_edge_identity_and_policy_conservation(tmp_path, fault):
    rows = _records(1, "rust_full", block=1, position=2)
    snapshots = [[_with_policy(r) for r in row["reports"]] for row in rows if row["kind"] == "coverage"]
    assert not _load(tmp_path, "clean", rows)["issues"]

    def update(report, **changes):
        report["producer"].update(changes)
        report["execution"]["policy"].update(changes)

    current, previous = snapshots[-1][1], snapshots[-2][1]
    if fault == "loop":
        current["execution"]["outbound"]["target"] = 1
    elif fault == "missing_source":
        del current["execution"]["inbound"]["source"]
    elif fault == "other_source":
        snapshots[-1][2]["execution"]["inbound"]["source"] = 0
    elif fault == "other_target":
        snapshots[-1][0]["execution"]["outbound"]["target"] = 2
    elif fault == "zero":
        update(current, emitted=0)
    elif fault == "rebalance":
        update(current, emitted=0, buffered=current["producer"]["built"])
    elif fault == "decreasing_emitted":
        n = previous["producer"]["emitted"] - 1
        update(current, emitted=n, buffered=current["producer"]["built"] - n)
    elif fault == "decreasing_buffered":
        update(previous, buffered=1, built=previous["producer"]["built"] + 1)
    elif fault == "decreasing_deferred":
        update(previous, deferred_frames=10)
    elif fault == "mixed_abi":
        del current["policy_abi"]
        del current["execution"]
    else:
        for report in snapshots[-1]:
            del report["policy_abi"]
            del report["execution"]
    issues = _load(tmp_path, fault, rows)["issues"]
    assert issues
    if fault.startswith("decreasing"):
        assert any(fault.replace("_", " ") in reason for reason in issues)


def test_native_stream_framing_adds_at_most_one_marker_per_request(tmp_path):
    rows = _records(1, "rust_full", block=1, position=2)
    for row in rows:
        if row["kind"] != "coverage":
            continue
        for report in row["reports"]:
            _with_policy(report)
        first = row["reports"][0]
        requests = first["producer"]["encoded"] // 23
        for counts in (first["producer"], first["execution"]["policy"]):
            counts.update(built=24 * requests, emitted=22 * requests, buffered=2 * requests)
    assert not _load(tmp_path, "real_shape", rows)["issues"]
    for counts in (first["producer"], first["execution"]["policy"]):
        counts["emitted"] -= 1
        counts["buffered"] += 1
    assert "policy emissions" in str(_load(tmp_path, "extra_marker", rows)["issues"])
