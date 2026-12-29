# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthetic event logs for the paired measurement eligibility rules."""

import json
import random

import numpy as np
import pytest

from benchmarks.distributed.omni_connectors.summarize_qwen3_omni import load, plan, summarize

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


def launch(tmp_path, number, *, label="main", fault="", injection=0.01, **arm):
    delay = injection if label == "injected" else 0.0
    args = dict(
        label=label,
        release=label == "main",
        backend="python",
        block=None,
        position=None,
        mode="atomic",
        full_payload=False,
        seed=42,
        model_revision="model",
        vllm_revision="v0.36.0",
        warmup=2,
        c1=36,
        c8=16,
        inject_ms=delay * 1000,
    )
    args.update(arm)
    scope = str(2 if fault == "scope" else number)
    reports = [[[i, args["backend"], scope, True]] for i in range(3)]
    records: list[dict] = [
        dict(
            kind="start", args=args, scope=scope, source="archive", deployment_sha256="config", extension_sha256="ext"
        ),
        dict(kind="verified", reports=reports),
    ]
    for phase in ("warmup", "c1", "c8"):
        if fault == "missing" and phase == "c8":
            continue
        count = 26 if phase == "c1" and fault == "short" else args[phase]
        gaps = []
        for i in range(count):
            rng = random.Random(42 + i)
            selected = [phase == "c1" and rng.random() < 0.2 for _ in range(5)]
            step = 0.15 if fault in {"undelayed", "diverged"} else 0.1
            arrivals = [step * (j + 1) for j in range(5)]
            delivered = [a + (delay if flag and fault != "undelayed" else 0.0) for flag, a in zip(selected, arrivals)]
            gaps.extend(np.diff(delivered))
            if fault == "mask" and phase == "c1":
                selected[0] = not selected[0]
            if fault == "unexpected" and phase == "c1":
                delivered[selected.index(False)] += 0.01
            records.append(
                dict(
                    kind="request",
                    phase=phase,
                    index=0 if fault == "warmup" and phase == "warmup" else i,
                    text="other" if fault == "diverged" else "test",
                    samples=5,
                    lengths=[[1]] * 5,
                    sr=24000,
                    audio_sha256="audio",
                    arrivals=arrivals,
                    delivered=delivered,
                    delayed=selected,
                )
            )
        if phase != "warmup":
            records.append(
                dict(
                    kind="summary",
                    phase=phase,
                    offered=count,
                    ok=count,
                    failures=int(fault == "failed"),
                    cancellations=0,
                    start_lag_s=[0] * count,
                    gaps=len(gaps),
                    gap_p99=float(np.percentile(gaps, 99)),
                )
            )
    records.append(dict(kind="complete"))
    start = number * 100
    if fault == "overlap":
        start = 150
    if fault == "reverse":
        start = 2200
    for i, r in enumerate(records):
        r["t"] = start + i
    path = tmp_path / f"{number}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return load(path)


@pytest.fixture
def campaign(tmp_path):
    return [launch(tmp_path, i, **arm) for i, arm in enumerate(plan(5, 42), 1)]


def test_five_independent_blocks_accept_unordered_files(campaign):
    report = summarize(campaign[::-1], 42)
    assert not report["excluded_blocks"]
    assert report["paired"]["python"]["blocks"] == 5
    assert report["paired"]["python"]["ratio"] == pytest.approx(1)


@pytest.mark.parametrize("fault", ["short", "missing", "warmup", "failed", "scope", "overlap", "reverse"])
def test_one_invalid_launch_prevents_a_five_block_interval(tmp_path, campaign, fault):
    campaign[0] = launch(tmp_path, 1, fault=fault, **next(plan(1, 42)))
    report = summarize(campaign, 42)
    assert report["excluded_blocks"]["1"]
    assert not report["paired"]


@pytest.mark.parametrize("fault", ["", "short", "undelayed", "mask", "unexpected", "diverged"])
def test_calibration_checks_actual_delays_and_outputs(tmp_path, campaign, fault):
    # An excluded pilot with a different workload cannot select the
    # calibration signature for the valid campaign.
    pilot = launch(tmp_path, 0, **next(plan(1, 42)))
    pilot["args"]["block"] = 0
    pilot["signature"] = ["other"]
    controls = [launch(tmp_path, i, label="AA") for i in (21, 22)]
    probe = launch(tmp_path, 23, label="injected", fault=fault)
    report = summarize([pilot, *campaign, *controls, probe], 42)
    assert report["sensitivity"]["detected"] is (not fault)
    if fault == "diverged":
        assert report["calibration"][-1]["divergence"]["differing"]["text"] == 36


def test_large_injection_does_not_establish_sensitivity(tmp_path, campaign):
    controls = [launch(tmp_path, i, label="AA") for i in (21, 22)]
    probe = launch(tmp_path, 23, label="injected", injection=0.05)
    report = summarize([*campaign, *controls, probe], 42)
    assert all(pair["comparable"] for pair in report["calibration"])
    assert not report["sensitivity"]["detected"]


@pytest.mark.parametrize("backend", ["rust", "rust_helper"])
def test_native_controls_require_the_campaign_extension(tmp_path, campaign, backend):
    controls = [launch(tmp_path, i, label="AA", backend=backend) for i in (21, 22)]
    probe = launch(tmp_path, 23, label="injected", backend=backend)
    runs = [*campaign, *controls, probe]
    assert summarize(runs, 42)["sensitivity"]["detected"]
    probe["extension"] = "other"
    assert not summarize(runs, 42)["sensitivity"]["detected"]
    for arm in controls:
        arm["extension"] = "other"
    assert not summarize(runs, 42)["sensitivity"]["detected"]
    for arm in [*controls, probe]:
        arm["extension"] = None
    assert not summarize([*controls, probe], 42)["sensitivity"]["detected"]
