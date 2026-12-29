# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Blocked two-process replay, controls and raw timestamp validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import uuid
from collections import Counter
from unittest.mock import patch

import pytest

from benchmarks.distributed.omni_connectors import qwen3_campaign as campaign
from benchmarks.distributed.omni_connectors import qwen3_replay as fixture
from benchmarks.distributed.omni_connectors import shm_pipeline as bench
from benchmarks.distributed.omni_connectors import summarize_shm_pipeline as stats

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]
SHA = "a" * 64


def _settings():
    return dict(
        arms=list(bench.ARMS),
        profiles=["replay"],
        capture=["capture"],
        modes=["atomic"],
        sizes=[4096],
        widths=[1],
        cores=[10, 11],
        warmup=1,
        waves=2,
        blocks=10,
        seed=42,
        busy_us=0,
        release=True,
    )


def test_williams_design_balances_order_and_preceding_arm():
    settings = _settings()
    cases = list(bench.plan(settings))
    assert cases == list(bench.plan(settings))
    assert cases != list(bench.plan(dict(settings, seed=43)))
    for stage in (0, 1):
        rows = [r for r in cases if r["stage"] == stage]
        assert len(rows) == 50
        positions = Counter((r["position"], r["arm"]) for r in rows)
        assert len(positions) == 25 and set(positions.values()) == {2}
        previous = Counter(
            (a["arm"], b["arm"]) for a, b in zip(rows, rows[1:], strict=False) if a["block"] == b["block"]
        )
        assert len(previous) == 20 and set(previous.values()) == {2}


def _worker(case, side, origin):
    stage = case["stage"] + side
    worker = dict(
        runtime=[stage, bench.ARMS[case["arm"]], case["scope"], True],
        start_ns=origin + 1,
        end_ns=origin + 500,
        enter_ns=origin,
        exit_ns=origin + 600,
        cpu_ns=100,
        pulse_cpu_ns=0,
        fixture_sha256=SHA,
        delivered_sha256=SHA if side else None,
        affinity=[10 + side],
        coverage=None,
    )
    latency = 80 if case["arm"] == "E" else 100
    worker["samples_ns"] = [[origin + 10 + latency]] if side else [[origin + 10, origin + 50, origin + 200]]
    worker["coverage"] = dict(
        runtime=worker["runtime"],
        extension_sha256=SHA,
        quiescent=True,
        outstanding={"reserved": 0},
        tripwires=dict(enabled=False, counts={}),
    )
    if case["arm"] == "D":
        worker["coverage"]["transport"] = dict(accepted=1, discarded_claims=0)
    if case["arm"] == "E":
        sent = 1 - side
        worker["coverage"].update(
            snapshot_abi=1,
            owners=campaign.native_owners(stage),
            async_chunk=True,
            processor=campaign.processor(stage, True),
            sink_bound=bool(side),
            producer=dict(
                built=sent,
                encoded=sent,
                fault=0,
                active=0,
                running=1,
                closed=0,
                queued=0,
                reserved=0,
                processing=0,
                pending_commits=0,
                withheld_full_payloads=0,
                deferred_frames=0,
            ),
            endpoint=dict(
                active=0,
                retiring=0,
                deferred_releases=0,
                closed=0,
                stalls=0,
                authorized=side,
                received=side,
                decoded=side,
                submitted=sent,
                sent=sent,
                sequence=1,
                send_errors=0,
                recv_errors=0,
                cleanup_errors=0,
                stale=0,
                discarded_claims=0,
                quarantined=0,
            ),
        )
    return worker


def _data():
    from tests.benchmarks.test_qwen3_full_campaign import _with_policy

    settings = _settings()
    identity = dict(revision="b" * 40, tree="c" * 40)
    build = dict(
        identity,
        profile="release",
        cargo="cargo",
        rustc="rustc",
        rust_sha256=SHA,
        lock_sha256=SHA,
        extension_sha256=SHA,
    )
    raw = dict(
        settings=settings,
        args=identity,
        source="archive",
        build=build,
        build_sha256=hashlib.sha256((json.dumps(build, sort_keys=True) + "\n").encode()).hexdigest(),
        host_boot_sha256=SHA,
        extension_sha256=SHA,
        rust_sha256=SHA,
        lock_sha256=SHA,
        tripwire_sha256=SHA,
        protocol_sha256=SHA,
        module_sha256=dict.fromkeys(campaign.MODULES, SHA),
        driver_sha256=dict.fromkeys(("shm_pipeline.py", "qwen3_replay.py", "shm_transport.py"), SHA),
        runs=[],
        proofs={},
    )
    raw["native_policy_abi"] = 1
    for n, case in enumerate(bench.plan(settings)):
        case["scope"] = f"{n:032x}"
        raw["proofs"][bench.proof_key(case)] = dict(
            native=dict(built=1, deferred_frames=0) if case["arm"] == "E" else None,
            steps=[1],
            packet_sha256=[SHA],
            packet_sizes=[120],
            captured_sizes=[121],
            streaming=True,
            fixture_sha256=SHA,
            outputs=1,
            registrations=2,
        )
        raw["runs"].append(dict(case, sender=_worker(case, 0, n * 1000), receiver=_worker(case, 1, n * 1000)))
        if case["arm"] == "E":
            for side in ("sender", "receiver"):
                _with_policy(raw["runs"][-1][side]["coverage"])
    return raw


@pytest.mark.parametrize("compressed", [False, True])
def test_analyzer_reads_both_raw_formats(tmp_path, monkeypatch, capsys, compressed):
    path = tmp_path / ("runs.json.gz" if compressed else "runs.json")
    payload = json.dumps(_data()).encode()
    path.write_bytes(gzip.compress(payload) if compressed else payload)
    monkeypatch.setattr(sys, "argv", ["summarize", str(path)])
    stats.main()
    report = json.loads(capsys.readouterr().out)
    assert report["count"] == 100 and report["release"]
    for result in report["groups"].values():
        assert result["paired"]["E/A"]["mean_ready_us"]["ratio"] == pytest.approx(0.8)
        assert result["paired"]["E/D"]["cpu_us_chunk"]["blocks"] == 10
        assert result["medians"]["E"]["chunks_s"] == pytest.approx(1e9 / 190)


@pytest.mark.parametrize(
    "failure",
    [
        "scope",
        "affinity",
        "order",
        "overlap",
        "runtime",
        "artifact",
        "digest",
        "packet",
        "changed_step",
        "short",
        "ack",
        "credit",
        "discard",
        "bool",
        "fallback",
        "unbuilt",
        "withheld",
        "extra_build",
        "registrations",
        "outputs",
        "late_rx",
        "quiescent",
        "outstanding",
        "reserved",
        "retiring",
        "new_errors",
        "pulse",
    ],
)
def test_inconsistent_raw_evidence_fails(failure):
    data = _data()
    case = next(r for r in data["runs"] if r["arm"] == "E" and r["block"] == 2)
    tx, rx = case["sender"], case["receiver"]
    endpoint = rx["coverage"]["endpoint"]
    proof = data["proofs"][bench.proof_key(case)]
    if failure == "scope":
        case["scope"] = data["runs"][0]["scope"]
    elif failure == "affinity":
        rx["affinity"] = tx["affinity"]
    elif failure == "order":
        case["position"] = 0
    elif failure == "overlap":
        tx["enter_ns"] = tx["start_ns"] = 1
    elif failure == "runtime":
        tx["runtime"][1] = "python"
    elif failure == "artifact":
        data["extension_sha256"] = "d" * 64
    elif failure == "digest":
        rx["delivered_sha256"] = "c" * 64
    elif failure == "packet":
        proof["packet_sha256"] = ["f" * 64]
    elif failure == "changed_step":
        proof["steps"] = [0]
    elif failure == "short":
        rx["samples_ns"] = []
    elif failure == "ack":
        tx["samples_ns"][0][2] = tx["samples_ns"][0][1]
    elif failure == "credit":
        endpoint["sequence"] += 1
        endpoint["authorized"] += 1
    elif failure == "discard":
        endpoint["discarded_claims"] = 1
    elif failure == "bool":
        endpoint["decoded"] = True
    elif failure == "fallback":
        rx["coverage"]["tripwires"]["enabled"] = True
    elif failure == "unbuilt":
        tx["coverage"]["producer"]["built"] = 0
    elif failure == "withheld":
        tx["coverage"]["producer"]["withheld_full_payloads"] = 1
    elif failure == "extra_build":
        tx["coverage"]["producer"]["built"] += 1
    elif failure in {"registrations", "outputs"}:
        proof[failure] += 1
    elif failure == "late_rx":
        rx["start_ns"] = rx["end_ns"] - 1
    elif failure == "quiescent":
        tx["coverage"]["quiescent"] = False
    elif failure == "outstanding":
        rx["coverage"]["outstanding"]["streams"] = 1
    elif failure == "reserved":
        tx["coverage"]["producer"]["reserved"] = 1
    elif failure == "retiring":
        endpoint["retiring"] = 1
    elif failure == "new_errors":
        tx["coverage"]["producer"]["defer_errors"] = 1
    else:
        data["settings"]["busy_us"] = 100
    with pytest.raises(ValueError):
        stats.summarize(data)


def _capture(folder, streaming, error=None):
    import torch

    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    serde = OmniSerde()
    for stage in (1, 2):
        cfg = dict(
            event="config",
            model=dict(
                model_stage="talker" if stage == 1 else "code2wav",
                async_chunk=streaming,
                supports_resumable_speech=True,
                supports_pending_generation=stage == 2,
            ),
            static_weights=True,
            processor=campaign.processor(stage, streaming),
            uses_dflash=False,
            extra=dict(codec_chunk_frames=1),
        )
        rows = [cfg]
        late: list[dict] = []
        if stage == 1:
            for index in range(2):
                key, stream = str(index), f"s{index}"
                request = dict(
                    req_id=key,
                    external_req_id=stream,
                    prompt_token_ids=[1],
                    additional_information={},
                    sampling_params=dict(min_tokens=0),
                )
                sample = [index, index + 10]
                rows.append(dict(event="register", request=request))
                rows.extend(late)
                if error != "no_reserve":
                    rows.append(dict(event="reserve_outputs", req_ids=[key]))
                rows.append(
                    dict(
                        event="output",
                        req_ids=[key],
                        sampled_token_ids=[[index]],
                        sampled_token_ids_materialized=True,
                        inter_stage_outputs=[{"codes.audio": torch.tensor([sample]), "meta.owned_frame": True}],
                    )
                )
                rows.append(dict(event="request_terminal", req_ids=[key]))
                late = []
                terminal = dict(meta=dict(finished=torch.tensor(True)))
                if streaming:
                    packets = [
                        dict(
                            codes=dict(audio=torch.tensor(sample)),
                            meta=dict(
                                finished=torch.tensor(False), first_audio=torch.tensor(False), left_context_size=0
                            ),
                        ),
                        terminal,
                    ]
                else:
                    packets = [dict(terminal, codes=dict(audio=sample))]
                for chunk, packet in enumerate(packets):
                    value = serde.serialize(packet)
                    late.append(
                        dict(
                            event="wire",
                            stream=stream,
                            chunk=chunk,
                            key_suffix=["1", str(chunk)],
                            ok=True,
                            encoded=value,
                            size=len(value),
                            sha256=hashlib.sha256(value).hexdigest(),
                        )
                    )
            rows.extend(late)
            if error == "bad_hash":
                rows[-1]["sha256"] = "a" * 64
            elif error == "truncated":
                del rows[-1]
        for i, row in enumerate(rows):
            raw = serde.serialize(dict(row, stage=stage, sequence=i, time_ns=i))
            (folder / f"{stage}-{i:06}.msgpack").write_bytes(raw)


@pytest.mark.parametrize("error", ["no_reserve", "truncated", "bad_hash"])
def test_capture_validates_reservations_and_wire_packets(tmp_path, error):
    _capture(tmp_path, False, error)
    with pytest.raises(ValueError):
        fixture.load(tmp_path, 1)


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("mode", ["locked", "atomic"])
def test_replays_last_c1_request_and_checks_actual_publications(tmp_path, streaming, mode):
    pytest.importorskip("_omni_shm")
    _capture(tmp_path, streaming)
    replay = fixture.load(tmp_path, 1)
    assert replay.request["req_id"] == "1" and replay.registrations == 2
    with patch.dict(os.environ):
        for arm in bench.ARMS:
            case = dict(stage=1, width=1, profile="replay", arm=arm, mode=mode, scope=uuid.uuid4().hex)
            proof = fixture.qualify(bench._plane, case, replay)
            assert proof["steps"] == ([0, 1] if streaming else [1])
            assert proof["packet_sha256"] == replay.packets


def _thinker_capture(folder, streaming):
    import torch

    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde

    serde = OmniSerde()
    prompt = [151644, 8948, 151675, 151644, 872, 151655, 151675, 151656, 151644, 77091, 151675]
    req = dict(
        req_id="r",
        external_req_id="s",
        prompt_token_ids=prompt,
        additional_information={},
        sampling_params=dict(stop_token_ids=[151645], _all_stop_token_ids=[151645], min_tokens=0),
    )
    model = dict(
        model_stage="thinker",
        async_chunk=streaming,
        supports_resumable_speech=True,
        hf_config=dict(
            im_start_token_id=151644,
            user_token_id=872,
            talker_config=dict(accept_hidden_layer=24),
            thinker_config=dict(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
        ),
    )
    rows = [
        dict(
            event="config",
            model=model,
            extra={},
            uses_dflash=False,
            static_weights=True,
            processor=campaign.processor(0, streaming),
        ),
        dict(event="register", request=req),
    ]

    def hidden(start, n=1):
        return torch.arange(start, start + 4 * n, dtype=torch.bfloat16).reshape(n, 4)

    layers = [hidden(0, len(prompt)), hidden(1), hidden(2)]
    special = dict(tts_bos=hidden(101), tts_pad=hidden(102), tts_eos=hidden(103))
    for tensor, token in zip(layers, [12, 13, 151645], strict=True):
        data = {
            "hidden_states": {"layers": {0: tensor, 24: tensor + 1}},
            **{f"embed.{k}": v for k, v in special.items()},
        }
        rows.append(dict(event="reserve_outputs", req_ids=["r"]))
        rows.append(
            dict(
                event="output",
                req_ids=["r"],
                sampled_token_ids=[[token]],
                sampled_token_ids_materialized=True,
                inter_stage_outputs=[data],
            )
        )
    rows.append(dict(event="request_terminal", req_ids=["r"]))

    def finished(value):
        return dict(finished=torch.tensor(value))

    common = dict(ids=dict(prompt=prompt, all=prompt + [12, 13]), embed=dict(special, prefill=torch.cat(layers[:2])))
    if streaming:
        # User image/audio/video placeholders carry the accepted hidden
        # layer in streaming prefill. Full mode sends both layers intact.
        common["embed"]["prefill"][5:8] += 1
        packets = [
            dict(common, meta=dict(finished(False), prefill_holds_accept_hidden=True)),
            dict(embed=dict(decode=layers[-1]), meta=finished(False)),
            dict(meta=finished(True)),
        ]
    else:
        common["ids"]["all"].append(151645)
        common["embed"]["prefill"] = torch.cat(layers)
        packets = [dict(common, hidden_states=dict(output=torch.cat(layers) + 1), meta=finished(True))]
    for chunk, packet in enumerate(packets):
        value = serde.serialize(packet)
        rows.append(
            dict(
                event="wire",
                stream="s",
                chunk=chunk,
                key_suffix=["0", str(chunk)],
                ok=True,
                encoded=value,
                size=len(value),
                sha256=hashlib.sha256(value).hexdigest(),
            )
        )
    for i, row in enumerate(rows):
        (folder / f"0-{i:06}.msgpack").write_bytes(serde.serialize(dict(row, stage=0, sequence=i, time_ns=i)))


def test_spawned_two_process_matrix(tmp_path, monkeypatch):
    native = pytest.importorskip("_omni_shm")
    captures = []
    for streaming in (False, True):
        folder = tmp_path / ("stream" if streaming else "full")
        folder.mkdir()
        _capture(folder, streaming)
        _thinker_capture(folder, streaming)
        captures.append(str(folder))
    dst = tmp_path / "raw.json.gz"
    monkeypatch.delenv("VLLM_OMNI_CONNECTOR_TRIPWIRES", raising=False)
    monkeypatch.delenv("OMNI_FIXED_FIXTURE_DIR", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "shm_pipeline",
            "--profiles",
            "synthetic",
            "transport",
            "replay",
            "--capture",
            *captures,
            "--sizes",
            "4096",
            "--widths",
            "3",
            "--warmup",
            "2",
            "--waves",
            "3",
            "--blocks",
            "1",
            "--timeout",
            "150",
            "--output",
            str(dst),
        ],
    )
    bench.main()
    with gzip.open(dst, "rt") as src:
        raw = json.load(src)
    assert len(raw["runs"]) == 60
    assert raw["native_policy_abi"] == getattr(native, "POLICY_API_VERSION", None)
    assert stats.summarize(raw)["count"] == 250
    for row in raw["runs"]:
        assert row["receiver"]["start_ns"] <= row["sender"]["samples_ns"][0][0]
        assert row["receiver"]["coverage"]["quiescent"]
        assert row["sender"]["coverage"]["quiescent"]
    for profile in ("synthetic", "replay"):
        case = next(
            r
            for r in raw["runs"]
            if r["arm"] == "E"
            and r["profile"] == profile
            and (profile == "synthetic" or not raw["proofs"][bench.proof_key(r)]["streaming"])
        )
        report = case["sender"]["coverage"]
        # Keep duplicated policy counters and build conservation intact.
        # Only the timed count versus the untimed build cadence should fail.
        groups = [report["producer"]]
        if "policy_abi" in report:
            groups.append(report["execution"]["policy"])
        for group in groups:
            group["built"] += 1
            if "buffered" in group:
                group["buffered"] += 1
        with pytest.raises(ValueError, match="counter totals"):
            stats.summarize(raw)
        for group in groups:
            group["built"] -= 1
            if "buffered" in group:
                group["buffered"] -= 1


def test_tags_distinguish_stale_waves_and_lanes_and_validation_runs_last(monkeypatch):
    from queue import Queue
    from types import SimpleNamespace

    import torch

    from vllm_omni.outputs import OmniConnectorOutput

    tensors = bench._TaggedRows(64, 33, 10)
    tensors.stamp(2)
    stale = tensors.rows[0].clone()
    tensors.stamp(4)
    assert not torch.equal(stale, tensors.rows[0])
    assert not torch.equal(stale, tensors.rows[32])
    events: Queue = Queue()
    popped = []
    for i in (0, 32):
        events.put((100 + i, OmniConnectorOutput(chunk_ready_req_ids={str(i)})))

    def pop(req):
        popped.append(req)
        return {"embed": {"decode": stale if req == "0" else tensors.rows[32].clone()}}

    equal = torch.equal

    def checked(*args):
        assert popped == ["0", "32"]
        return equal(*args)

    monkeypatch.setattr(torch, "equal", checked)
    with pytest.raises(RuntimeError, match="Wrong decode"):
        bench._receive(
            {"profile": "synthetic", "stage": 0},
            SimpleNamespace(pop_local_stage_payload=pop),
            events,
            {"0": 0, "32": 1},
            4,
            True,
            False,
            tensors,
            [],
        )


def test_full_detection_uses_bounded_backoff(monkeypatch):
    from types import SimpleNamespace

    delays: list[float] = []
    monkeypatch.setattr(bench.time, "sleep", delays.append)
    plane = SimpleNamespace(
        recv_full_payload_inputs=lambda _: len(delays) >= 12, get_omni_connector_output=lambda: True
    )
    assert bench._full_signal(plane)[1]
    assert delays[0] > 0 and delays == sorted(delays) and max(delays) == 0.0005


@pytest.mark.parametrize(
    "change",
    [
        "source",
        "target",
        "idle",
        "receiver_downgrade",
        "both_downgrade",
        "all_downgrade",
        "extension",
        "markers",
        "full",
    ],
)
def test_isolated_policy_reports_bind_peers_and_emissions(change):
    from tests.benchmarks.test_qwen3_full_campaign import _with_policy

    data = _data()
    assert stats.summarize(data)["release"]
    stage = 1 if change == "source" else 0
    case = next(r for r in data["runs"] if r["arm"] == "E" and r["stage"] == stage)
    tx, rx = case["sender"]["coverage"], case["receiver"]["coverage"]
    if change in {"markers", "full"}:
        proof = data["proofs"][bench.proof_key(case)]
        if change == "markers":
            proof.update(outputs=24, native=dict(built=24, deferred_frames=0))
            tx["producer"].update(built=24, encoded=23)
            tx["endpoint"].update(submitted=23, sent=23, sequence=23)
            _with_policy(tx)
            for counts in (tx["producer"], tx["execution"]["policy"]):
                counts.update(emitted=22, buffered=2)
            stats._coverage(data, case, tx, 0, 23)
            for counts in (tx["producer"], tx["execution"]["policy"]):
                counts.update(emitted=1, buffered=23)
        else:
            proof["streaming"] = False
            tx.update(async_chunk=False, processor=campaign.processor(0, False))
            _with_policy(tx)
            stats._coverage(data, case, tx, 0, 1)
            for counts in (tx["producer"], tx["execution"]["policy"]):
                counts.update(emitted=0, buffered=1)
        with pytest.raises(
            ValueError, match="extra terminal markers" if change == "markers" else "without matching policy"
        ):
            stats._coverage(data, case, tx, 0, tx["producer"]["encoded"])
        return
    error = "inconsistent native policy ABI"
    if change == "source":
        rx["execution"]["inbound"]["source"] = 0
        error = "wrong Qwen3 source"
    elif change == "target":
        tx["execution"]["outbound"]["target"] = 2
        error = "wrong Qwen3 target"
    elif change == "idle":
        rx["execution"]["outbound"] = None
        error = "inconsistent outbound execution"
    elif change == "extension":
        data["native_policy_abi"] = None
        error = "release requires native policy ABI 1"
    elif change == "all_downgrade":
        for row in data["runs"]:
            if row["arm"] == "E":
                for side in ("sender", "receiver"):
                    del row[side]["coverage"]["execution"]
                    del row[side]["coverage"]["policy_abi"]
    else:
        for state in (rx, tx) if change == "both_downgrade" else (rx,):
            del state["execution"]
            del state["policy_abi"]
    with pytest.raises(ValueError, match=error):
        stats.summarize(data)


@pytest.mark.parametrize("release", [True, False])
@pytest.mark.parametrize("abi", ["missing", True, 0, 2])
def test_explicit_loaded_policy_abi_required(release, abi):
    data = _data()
    data["settings"]["release"] = release
    if abi == "missing":
        del data["native_policy_abi"]
    else:
        data["native_policy_abi"] = abi
    with pytest.raises(ValueError, match="(missing|invalid) native policy ABI"):
        stats.summarize(data)


@pytest.mark.parametrize("field", ["policy_abi", "execution"])
def test_explicit_legacy_is_diagnostic_only(field):
    data = _data()
    data["settings"]["release"] = False
    data["native_policy_abi"] = None
    peers = [case[side]["coverage"] for case in data["runs"] if case["arm"] == "E" for side in ("sender", "receiver")]
    for report in peers:
        del report["policy_abi"]
        del report["execution"]
    result = stats.summarize(data)
    assert not result["release"] and "without edge evidence" in result["policy_evidence"]
    data["settings"]["release"] = True
    with pytest.raises(ValueError, match="release requires native policy ABI"):
        stats.summarize(data)
    data["settings"]["release"] = False
    peers[-1][field] = None
    with pytest.raises(ValueError, match="inconsistent native policy ABI"):
        stats.summarize(data)


@pytest.mark.parametrize("side", ["sender", "receiver"])
@pytest.mark.parametrize("change", ["missing", "all_missing", "discard", "short", "extra", "partial", "boolean"])
def test_d_transport_counts_required_on_every_release_peer(change, side):
    data = _data()
    runs = [row for row in data["runs"] if row["arm"] == "D"]
    peer = runs[-1][side]["coverage"]
    if change == "all_missing":
        for row in runs:
            for name in ("sender", "receiver"):
                del row[name]["coverage"]["transport"]
    elif change == "missing":
        del peer["transport"]
    elif change == "partial":
        del peer["transport"]["discarded_claims"]
    elif change == "discard":
        peer["transport"]["discarded_claims"] = 1
    else:
        peer["transport"]["accepted"] = {"short": 0, "extra": 2, "boolean": True}[change]
    with pytest.raises(ValueError, match="D transport counters"):
        stats.summarize(data)
    if change == "all_missing":
        data["settings"]["release"] = False
        assert not stats.summarize(data)["transport_counters"]


@pytest.mark.parametrize("profile,total", [("synthetic", 12), ("transport", 9)])
def test_d_counts_include_warmup_and_synthetic_terminal(profile, total):
    data = _data()
    case = next(r for r in data["runs"] if r["arm"] == "D")
    case.update(profile=profile, width=3)
    for side, worker in enumerate(("sender", "receiver")):
        row = case[worker]
        row["samples_ns"] *= 2
        counts = row["coverage"]["transport"]
        counts["accepted"] = total
        stats._trace(data, case, side, 2)
        counts["accepted"] -= 3
        with pytest.raises(ValueError, match="D transport counters"):
            stats._trace(data, case, side, 2)
