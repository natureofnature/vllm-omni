"""Run one already-started AURA duplex profile on a fixed OmniInteract case list."""

import argparse
import os

# ffmpeg inherits stdin from the client. A background terminal read stops its entire process group.
if __name__ == "__main__" and os.isatty(0):
    with open(os.devnull, "rb") as no_input:
        os.dup2(no_input.fileno(), 0)

import asyncio
import bisect
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import replace
import json
import math
from pathlib import Path
import time
import urllib.request

from vllm_omni.benchmarks import omniinteract as oi
from vllm_omni.benchmarks.data_modules.omniinteract_dataset import OmniInteractCase
from vllm_omni.clients.duplex import AudioDelta, wrap_event

active_trace = ContextVar("active_trace")


class MeasuredSession(oi._RealtimeSession):
    async def commit(self):
        at = time.monotonic()
        await super().commit()
        active_trace.get()["commits"].append(at)

    async def get_session_stats(self, **kwargs):
        stats = await super().get_session_stats(**kwargs)
        trace = active_trace.get()
        for turn in stats.get("turns", []):
            for rid in turn.get("response_ids", []):
                trace["response_turns"][rid] = [turn.get("epoch"), turn.get("turn_id")]
        return stats

    async def __aexit__(self, *args):
        try:
            return await super().__aexit__(*args)
        finally:
            trace = active_trace.get()
            for event, at in zip(
                self.events.events, self.events.event_received_at_s, strict=True
            ):
                kind = event.get("type")
                rid = self.events.response_id(event)
                if kind == "input_audio_buffer.committed":
                    fields = event.get("event") or {}
                    trace["acks"].append(
                        [at, fields.get("epoch"), fields.get("turn_id")]
                    )
                if (
                    kind
                    in (
                        "response.output_audio_transcript.delta",
                        "response.text.delta",
                        "response.output_text.delta",
                    )
                    and rid
                    and event.get("delta")
                ):
                    trace.setdefault("last_text", {})[rid] = at
                    trace.setdefault("response_text", {}).setdefault(rid, []).append(
                        event["delta"]
                    )
                if kind == "response.created" and rid:
                    trace["created"].setdefault(rid, at)
                if (
                    isinstance(wrap_event(event), AudioDelta)
                    and rid
                    and (event.get("delta") or event.get("audio"))
                ):
                    trace["first_audio"].setdefault(rid, at)
                    packets = trace.setdefault("packets", {}).setdefault(rid, [])
                    pcm = self.events.response_audio[rid][len(packets)]
                    assert (
                        self.events.output_sample_rate_hz == 24000 and len(pcm) % 2 == 0
                    )
                    packets.append([at, len(pcm)])
                    if "_audio" in trace:
                        trace["_audio"].setdefault(rid, []).append(pcm)
                    onset = trace.setdefault("energy_onset", {})
                    if rid not in onset:
                        import numpy as np

                        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
                        # First 20ms block exceeding -40 dBFS, an energy proxy for leading silence.
                        windows = samples[: len(samples) // 480 * 480].reshape(-1, 480)
                        active = np.flatnonzero(
                            (windows * windows).mean(axis=1) > (32768 * 0.01) ** 2
                        )
                        if active.size:
                            onset[rid] = [len(packets) - 1, int(active[0]) * 20]
                if (
                    kind == "response.output_item.done"
                    and (event.get("item") or {}).get("type") == "function_call"
                ):
                    item = event["item"]
                    trace["tool_calls"].append(
                        {
                            "response_id": rid,
                            "name": item["name"],
                            "arguments": item["arguments"],
                        }
                    )


def commit_timing(trace):
    commits = trace["commits"]
    acks = trace.get("acks", [])
    by_turn = defaultdict(list)
    if len(acks) == len(commits):
        for sent, (ack, epoch, turn) in zip(commits, acks, strict=True):
            if sent <= ack and epoch is not None and turn is not None:
                by_turn[(epoch, turn)].append(sent)
    previous_created = float("-inf")
    timings = []
    for rid, created in sorted(trace["created"].items(), key=lambda e: e[1]):
        lo, hi = (
            bisect.bisect_right(commits, previous_created),
            bisect.bisect_right(commits, created),
        )
        previous_created = created
        if rid in trace["first_audio"]:
            audio_at = trace["first_audio"][rid]
            key = tuple(trace.get("response_turns", {}).get(rid, ()))
            if key in by_turn:
                # An overlapping commit can echo the prior server turn. A
                # commit sent after response.created cannot have caused it.
                candidates = [sent for sent in by_turn[key] if sent <= created]
                method = "ack_and_session_turn"
            else:
                candidates, method = commits[lo:hi], "single_commit_before_created"
            tied = len(candidates) == 1 and candidates[0] <= created <= audio_at
            timings.append(
                {
                    "response_id": rid,
                    "commit_candidates": len(candidates),
                    "method": method,
                    "ttfp_ms": (audio_at - candidates[0]) * 1000 if tied else None,
                }
            )
    return timings


def metrics_snapshot(base_url):
    try:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/metrics", timeout=10
        ) as response:
            lines = response.read().decode().splitlines()
        return [
            line
            for line in lines
            if not line.startswith("#") and "spec_decode_num_" in line
        ]
    except OSError as exc:
        return {"error": str(exc)}


def acceptance(before, after):
    if not isinstance(before, list) or not isinstance(after, list):
        return None

    def counts(snapshot):
        totals = defaultdict(float)
        for line in snapshot:
            name = line.split("{", 1)[0].split(" ", 1)[0]
            key = name.split(":")[-1]
            if key in (
                "spec_decode_num_drafts_total",
                "spec_decode_num_draft_tokens_total",
                "spec_decode_num_accepted_tokens_total",
            ):
                totals[key] += float(line.rsplit(" ", 1)[1])
        return totals

    left, right = counts(before), counts(after)
    if len(right) != 3 or not set(left).issubset(right):
        return None
    delta = {k: v - left[k] for k, v in right.items()}
    if min(delta.values()) < 0:
        raise RuntimeError("Speculation counters reset during benchmark")
    drafts, proposed, accepted = (
        delta[k]
        for k in (
            "spec_decode_num_drafts_total",
            "spec_decode_num_draft_tokens_total",
            "spec_decode_num_accepted_tokens_total",
        )
    )
    return {
        "drafts": drafts,
        "proposed": proposed,
        "accepted": accepted,
        "accept_rate": accepted / proposed if proposed else None,
        "accepted_per_draft": accepted / drafts if drafts else None,
    }


def distribution(values):
    values = sorted(
        v for v in values if isinstance(v, (int, float)) and math.isfinite(v)
    )

    def percentile(q):
        k = (len(values) - 1) * q
        frac = k - int(k)
        return values[int(k)] * (1 - frac) + values[math.ceil(k)] * frac

    return {
        "n": len(values),
        **({f"p{p}": percentile(p / 100) for p in (50, 90)} if values else {}),
    }


async def run(args):
    root = args.manifest.parent / "data" / "PR_correction"
    manifest = json.loads(args.manifest.read_text())
    cases = []
    for item in manifest["items"]:
        entry = item["entry"]
        cases.append(
            OmniInteractCase(
                "PR_correction",
                entry["video"],
                root / entry["video"],
                root / entry["annotation"],
                entry.get("scene_type", ""),
            )
        )
    if [c.video_path.stem for c in cases] != [f"{i:04d}" for i in range(1, 121)]:
        raise ValueError("Expected 120 distinct scored clips")
    args.output.mkdir(parents=True, exist_ok=False)
    oi._RealtimeSession = MeasuredSession
    config = oi.OmniInteractBenchmarkConfig(model=args.model, base_url=args.base_url)
    semaphore = asyncio.Semaphore(args.concurrency)

    audio_samples = {}

    async def one(case, key=None):
        key = key or case.video_path.stem
        async with semaphore:
            trace = {
                "commits": [],
                "acks": [],
                "response_turns": {},
                "created": {},
                "first_audio": {},
                "tool_calls": [],
            }
            if key in ("0001", "0002", "0003", "0080"):
                trace["_audio"] = audio_samples.setdefault(key, {})
            token = active_trace.set(trace)
            try:
                result = await oi.run_omniinteract_case(
                    case,
                    replace(config, output_root=args.output / key),
                    request_index=key,
                    capture_artifacts=False,
                )
            finally:
                trace.pop("_audio", None)
                active_trace.reset(token)
            row = dict(
                case=case.video_path.stem,
                result=result.as_dict(),
                commit_timing=commit_timing(trace),
                trace=trace,
            )
            (args.output / f"{key}.json").write_text(json.dumps(row, allow_nan=False))
            return row

    warmroot = args.media / "1q1a"
    warm = await one(
        OmniInteractCase(
            "1q1a",
            "videos/0001.mp4",
            warmroot / "videos/0001.mp4",
            warmroot / "annotations/0001.json",
            "nested",
        ),
        "warmup",
    )
    if not warm["result"]["success"]:
        raise RuntimeError(f"Unscored warmup session failed: {warm['result']['error']}")
    if not warm["commit_timing"]:
        raise RuntimeError("Unscored warmup failed to produce speech")
    from vllm_omni.core.sched.aura_bench_counts import snapshot, difference

    stage1_before = snapshot(args.output.parent)
    before = await asyncio.to_thread(metrics_snapshot, args.base_url)
    rows = await asyncio.gather(*(one(c) for c in cases))
    stage1_after = snapshot(args.output.parent)
    stage1_delta = difference(stage1_before, stage1_after)
    after = await asyncio.to_thread(metrics_snapshot, args.base_url)
    import wave

    for key, clips in audio_samples.items():
        for rid, parts in clips.items():
            assert all(c.isalnum() or c in "-_" for c in rid)
            with wave.open(str(args.output / f"{key}-{rid}.wav"), "wb") as f:
                f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                f.writeframes(b"".join(parts))
    timings = [t for row in rows for t in row["commit_timing"]]
    spoken = [
        m
        for row in rows
        for m in row["result"]["duplex_request_metrics"]
        if (m.get("audio_duration_ms") or 0) > 0
    ]
    failed = [row["case"] for row in rows if not row["result"]["success"]]
    unmatched = [t["response_id"] for t in timings if t["ttfp_ms"] is None]
    mismatched_responses = []
    for row in rows:
        audio_ids = set(row["trace"]["first_audio"])
        metric_ids = [
            m["response_id"]
            for m in row["result"]["duplex_request_metrics"]
            if (m.get("audio_duration_ms") or 0) > 0
        ]
        timing_ids = [t["response_id"] for t in row["commit_timing"]]
        if not (audio_ids == set(metric_ids) == set(timing_ids)) or len(
            metric_ids
        ) != len(set(metric_ids)):
            mismatched_responses.append(row["case"])
    summary = dict(
        concurrency=args.concurrency,
        clips=len(rows),
        failed=failed,
        unmatched=unmatched,
        mismatched_response_clips=mismatched_responses,
        commit_to_first_audio_ms=distribution(t["ttfp_ms"] for t in timings),
        client_rtf=distribution(m.get("client_rtf") for m in spoken),
        busy_rtf=distribution(m.get("busy_rtf") for m in spoken),
        stage1_tpot_ms=distribution(
            m.get("stages", {}).get("1", {}).get("tpot_ms")
            for m in spoken
            if m.get("stages", {}).get("1", {}).get("output_token_count", 0) > 1
            and (m["stages"]["1"].get("tpot_ms") or 0) > 0
        ),
        acceptance=stage1_delta,
        spec_counters_before=before,
        spec_counters_after=after,
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    if (
        failed
        or unmatched
        or mismatched_responses
        or not timings
        or len(spoken) != len(timings)
    ):
        raise RuntimeError(
            "Incomplete paired metrics; inspect individual clip artifacts"
        )
    if any(
        summary[key]["n"] == 0
        for key in (
            "commit_to_first_audio_ms",
            "client_rtf",
            "busy_rtf",
            "stage1_tpot_ms",
        )
    ):
        raise RuntimeError(
            "An expected metric has zero observations; inspect summary.json"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--media", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8091")
    p.add_argument("--model", default="aurateam/AURA_2")
    p.add_argument("--concurrency", type=int, required=True, choices=(1, 8, 16))
    asyncio.run(run(p.parse_args()))
