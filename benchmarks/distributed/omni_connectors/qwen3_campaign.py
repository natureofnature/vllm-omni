# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Protocol for the six-block Qwen3-Omni A/D/E campaign.

The launcher checks the same worker evidence as the offline analyzer. Runtime
RPCs and the independent positive/negative fallback probes stay off the clock.
"""

import argparse
import hashlib
import itertools
import json
import platform
import random
import subprocess
from pathlib import Path

ARMS = ("python", "rust", "rust_full")
BLOCKS = 6
TRIPWIRES = (
    "python_builder",
    "python_codec",
    "python_publish",
    "python_receive",
    "python_accumulate",
    "python_snapshot",
    "python_io_loop",
)

# SHA-256 of the control modules at c9a28ab3fac1f8f77b68d782c43a0d7d459ba4d5.
# New campaigns retain actual hashes even if a module is later changed.
CONTROL = {
    "worker/omni_data_plane.py": "f18ea0521cd964cda8037c95e244fedd2305adb9cee01dfcac3838e380ec75b8",
    "worker/rust_connector.py": "89bfe73bea6e0d6d0bae5f414c36f6df199ffc29a70c4db4e21cfc82dbdb8be0",
    "worker/connector_backend.py": "0753f4f0d4b94516179e9791d3c1a3cb9cb5ccfe76f492e353f11f5723f7a0be",
    "worker/delivery.py": "016476a61d6aca7dd383630992dfb6d7d36dc46a082ee57c9018fa803704ca63",
    "distributed/omni_connectors/model_runner/omni_connector_runtime.py": (
        "f91d52134c2fb763302a058b1ab1ff33327b6f2c348e3ea2314376c15001ba27"
    ),
    "distributed/omni_connectors/model_runner/omni_connector_payload_transport.py": (
        "113c1cfb8b3fd1039ccb664b9aa7729533e43f955dbe7ed1a2a7a25ff6fd6fd2"
    ),
    "distributed/omni_connectors/connectors/shm_connector.py": (
        "ccc1d30fd7b3fee1d730297a3f14f9748d144d4d455270d06f88f4ce314f4b34"
    ),
    "distributed/omni_connectors/utils/serialization.py": (
        "f2dfa340b29ac80f8a45dcb9fe1428ee3af23ccd5653ef641023be809ff08878"
    ),
    "model_executor/stage_input_processors/qwen3_omni.py": (
        "8c138733e911ba76850882e89f0f93c54ca4cf295483b8e514cb741ad3a4c60b"
    ),
    "worker/omni_model_runner.py": "5cad61d59306e2d02c5bada66e31ef58709647bf90d28b7c82c199f884f506b1",
    "worker/omni_ar_model_runner.py": "e0fd2c2ed29a63ceb5989f21d1ef4377a084aea91932cf8860a7a53eb69b7f48",
    "worker/omni_generation_model_runner.py": "31f7670f3308b91d1322325cc21b4a259d82a5d484751012508ece157b8a46d9",
    "worker/native_output_worker.py": "127686cb1bb6da1d257155264c4135a0fd77bfe64723c01c3951fba447ba0c63",
    "worker/mixins.py": "2f53c59f12f11420998e1b9491c91176287273517bf8c987654699af3b1b4218",
}
MODULES = (*CONTROL, "worker/rust_full.py")
CONTROLLER_MODULES = (*MODULES, "engine/orchestrator.py", "engine/stage_engine_core_client.py")
M5_RUST = "b9508c1f968f46d5ad240ce63c28a6e5dfcde24cabf66d4cc0e8a7b46dbf0291"


def plan(seed):
    """Balance positions exactly, then randomize the order of complete blocks."""
    orders = list(itertools.permutations(ARMS))
    random.Random(seed).shuffle(orders)
    for block, arms in enumerate(orders, 1):
        for position, backend in enumerate(arms, 1):
            yield dict(block=block, position=position, backend=backend)


MANIFEST = "_omni_shm.build.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rust_sources(root):
    rust = root / "rust"
    files = [rust / "Cargo.lock", rust / "Cargo.toml"]
    files.extend((rust / "crates").rglob("Cargo.toml"))
    files.extend((rust / "crates").rglob("*.rs"))
    return sorted(files)


def rust_digest(root):
    blob = [(str(path.relative_to(root / "rust")), sha(path)) for path in rust_sources(root)]
    return hashlib.sha256(json.dumps(blob).encode()).hexdigest()


def record_build(root, artifact):
    """Run in the build job, directly after copying Cargo's release artifact."""
    if artifact.name != "lib_omni_shm.so" or artifact.parent.name != "release":
        raise ValueError("Expected Cargo's release/lib_omni_shm.so")
    if (root / ".git").exists():
        git = ["git", "-C", str(root)]
        revision, tree = subprocess.check_output([*git, "rev-parse", "HEAD", "HEAD^{tree}"], text=True).splitlines()
        subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "rust"], check=True)
        tracked = set(subprocess.check_output([*git, "ls-files", "-z", "--", "rust"], text=True).split("\0"))
        if any(str(path.relative_to(root)) not in tracked for path in rust_sources(root)):
            raise ValueError("Untracked Rust sources in release build")
    else:
        revision, tree = ((root / name).read_text().strip() for name in ("REV", "TREE"))
    if not digest(revision, 40) or not digest(tree, 40):
        raise ValueError("Invalid build revision/tree")
    extension = sha(root / "_omni_shm.so")
    if sha(artifact) != extension:
        raise ValueError("Installed extension differs from Cargo's release artifact")
    manifest = dict(
        revision=revision,
        tree=tree,
        profile="release",
        rust_sha256=rust_digest(root),
        lock_sha256=sha(root / "rust" / "Cargo.lock"),
        extension_sha256=extension,
        rustc=subprocess.check_output(["rustc", "-Vv"], cwd=root / "rust", text=True).strip(),
        cargo=subprocess.check_output(["cargo", "--version"], cwd=root / "rust", text=True).strip(),
    )
    path = root / MANIFEST
    path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return sha(path)


def provenance(root, extension, *, controller=False):
    modules = CONTROLLER_MODULES if controller else MODULES
    boot = Path("/proc/sys/kernel/random/boot_id").read_bytes()
    data = dict(
        host_boot_sha256=hashlib.sha256(platform.node().encode() + boot).hexdigest(),
        protocol_sha256=sha(Path(__file__)),
        module_sha256={name: sha(root / "vllm_omni" / name) for name in modules},
        tripwire_sha256=sha(root / "benchmarks/distributed/omni_connectors/worker_tripwires.py"),
        rust_sha256=rust_digest(root),
        lock_sha256=sha(root / "rust" / "Cargo.lock"),
    )
    path = root / MANIFEST
    if extension and path.is_file():
        data["build"] = json.loads(path.read_text())
        data["build_sha256"] = sha(path)
    return data


def valid_build(start):
    build = start.get("build")
    if not isinstance(build, dict):
        return False
    args = start["args"]
    return (
        start.get("build_sha256") == hashlib.sha256((json.dumps(build, sort_keys=True) + "\n").encode()).hexdigest()
        and build.get("revision") == args.get("revision")
        and build.get("tree") == args.get("tree")
        and all(
            build.get(k) == start.get(k) and digest(start.get(k))
            for k in ("rust_sha256", "lock_sha256", "extension_sha256")
        )
        and build.get("profile") == "release"
        and bool(build.get("cargo") and build.get("rustc"))
    )


def digest(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def native_owners(stage):
    send = "rust" if stage < 2 else "none"
    receive = "rust" if stage > 0 else "none"
    return dict(
        snapshot=send,
        build=send,
        encode=send,
        publish=send,
        receive=receive,
        decode=receive,
        aggregate=receive,
        output="rust",
    )


def processor(stage, streaming):
    if stage == 2:
        return None
    edge = ("thinker2talker", "talker2code2wav")[stage]
    suffix = "async_chunk" if streaming else "full_payload"
    return f"vllm_omni.model_executor.stage_input_processors.qwen3_omni.{edge}_{suffix}"


TOKEN_INPUT = "vllm_omni.model_executor.stage_input_processors.qwen3_omni.thinker2talker_token_only"


def check_controller_plan(verified, streaming):
    """Pin the two request handoffs independently of the worker telemetry."""
    expected = [
        dict(
            stage=i,
            model_stage=name,
            sources=[i - 1] if i else [],
            async_chunk=streaming,
            input=TOKEN_INPUT if i == 1 and not streaming else None,
            builder=processor(i, streaming),
            expand=None,
            prewarm=None,
        )
        for i, name in enumerate(("thinker", "talker", "code2wav"))
    ]
    # Missing is distinct from a declared null hook. Also reject bool/int aliases.
    if json.dumps(verified["controller_plan"], sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("unexpected Qwen3-Omni controller handoffs")
    if any(type(p["n"]) is not int or p["n"] != 1 for p in verified["sampling"]):
        raise ValueError("controller coverage requires one sample per request")


def controller_errors(args, start, current, previous, requests):
    """Require successful controller work on both edges in this phase.

    Streaming counters only prove placeholder sizing. coverage_errors()
    independently requires native builds, publications, reads and decodes.
    """
    try:
        backend = args["backend"]
        active = backend == "rust_full"
        if type(start["controller_pid"]) is not int or start["controller_pid"] <= 0:
            raise ValueError("invalid controller PID")
        if (
            not isinstance(current, dict)
            or type(current["pid"]) is not int
            or current["pid"] != start["controller_pid"]
        ):
            raise ValueError("controller process changed")
        if type(current["loaded"]) is not bool:
            raise ValueError("invalid controller module state")
        if previous is not None and current["loaded"] is not previous["loaded"]:
            raise ValueError("controller module state changed")
        if not current["loaded"]:
            if backend != "python" or set(current) != {"pid", "loaded"}:
                raise ValueError("missing or inconsistent controller extension")
            return []
        sha256 = current["extension_sha256"]
        if _counter(current, "abi") != 2 or not digest(sha256):
            raise ValueError("invalid controller counter ABI or extension")
        if (backend != "python" and sha256 != start["extension_sha256"]) or (
            previous is not None and sha256 != previous["extension_sha256"]
        ):
            raise ValueError("controller extension changed")
        full = active and args["full_payload"]
        count = requests if full else 0
        stream = requests if active and not full else 0
        expected = {
            "full_0_1_attempts": count,
            "full_0_1_succeeded": count,
            "full_0_1_errors": 0,
            "full_1_2_attempts": count,
            "full_1_2_succeeded": count,
            "full_1_2_errors": 0,
            "prewarm_0_1": stream,
            "prewarm_1_2": stream,
            "unattributed": 0,
            "other_inputs": 0,
        }
        counters = current["counts"]
        if not isinstance(counters, dict) or set(counters) != set(expected):
            raise ValueError("missing or unknown controller counters")
        for name, value in expected.items():
            observed = _counter(counters, name)
            if previous is None:
                if observed:
                    raise ValueError(f"nonzero controller startup counter {name}")
            elif observed - _counter(previous["counts"], name) != value:
                raise ValueError(f"unexpected controller delta {name}, expected {value}")
    except (KeyError, TypeError, ValueError) as exc:
        return [f"invalid controller coverage: {exc}"]
    return []


def need_coverage(args):
    return args.get("campaign") == "full"


def _counter(values, name):
    value = values[name]
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid counter {name}")
    return value


def validate_idle(report):
    stage = report["runtime"][0]
    outstanding = report["outstanding"]
    if report["quiescent"] is not True or not outstanding or any(_counter(outstanding, k) for k in outstanding):
        raise ValueError(f"stage {stage} has unsettled work")


def _execution(report):
    """Support pre-policy evidence. A declared ABI must provide every counter."""
    producer, endpoint = report["producer"], report["endpoint"]
    declared = "policy_abi" in report or "execution" in report
    if declared and _counter(report, "policy_abi") != 1:
        raise ValueError("unexpected worker policy ABI")
    execution = report["execution"] if declared else report.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("invalid worker execution record")
    policy = execution["policy"] if declared else execution.get("policy", {})
    for group in (producer, policy):
        for name in ("request_errors", "build_errors", "defer_errors"):
            if (declared or name in group) and _counter(group, name):
                raise ValueError(f"policy reported {name}")
    outbound = execution.get("outbound")
    if outbound is not None and (declared or "request_errors" in outbound) and _counter(outbound, "request_errors"):
        raise ValueError("outbound request failure")
    if not declared:
        return
    if execution["processor"] != report["processor"] or any(
        _counter(policy, k) != _counter(producer, k) for k in ("built", "emitted", "buffered", "deferred_frames")
    ):
        raise ValueError("wrong policy execution evidence")
    if producer["built"] != producer["emitted"] + producer["buffered"] + producer["build_errors"]:
        raise ValueError("unaccounted policy builds")
    if producer["emitted"] > producer["encoded"] or (producer["encoded"] and not producer["emitted"]):
        raise ValueError("encoded packets without matching policy emissions")
    # Only the local endpoint and the declared direction matter. A final
    # stage can be rank one or two, depending on the deployed pipeline.
    for direction, owner, local, names in (
        ("inbound", "receive", "target", ("authorized", "received", "decoded", "recv_errors")),
        ("outbound", "publish", "source", ("submitted", "sent", "send_errors")),
    ):
        edge = execution[direction]
        if report["owners"][owner] == "none":
            if edge is not None:
                raise ValueError(f"unexpected {direction} execution")
            continue
        if (
            edge is None
            or _counter(edge, "source") >= _counter(edge, "target")
            or _counter(edge, local) != report["runtime"][0]
            or any(_counter(edge, k) != _counter(endpoint, k) for k in names)
            or (direction == "outbound" and _counter(edge, "encoded") != producer["encoded"])
        ):
            raise ValueError(f"inconsistent {direction} execution")


def validate_settled_native(report):
    """A complete native work boundary, independent of pipeline length."""
    validate_idle(report)
    _execution(report)
    stage = report["runtime"][0]
    producer, endpoint = report["producer"], report["endpoint"]
    for field in ("built", "encoded", "deferred_frames"):
        _counter(producer, field)
    for field in ("sent", "received", "stalls"):
        _counter(endpoint, field)
    if _counter(producer, "running") != 1 or any(
        _counter(producer, k)
        for k in (
            "active",
            "queued",
            "reserved",
            "processing",
            "pending_commits",
            "closed",
            "fault",
            "withheld_full_payloads",
        )
    ):
        raise ValueError(f"stage {stage} failed or outstanding output work")
    if any(
        _counter(endpoint, k)
        for k in (
            "active",
            "retiring",
            "deferred_releases",
            "closed",
            "quarantined",
            "send_errors",
            "recv_errors",
            "cleanup_errors",
            "stale",
            "discarded_claims",
        )
    ):
        raise ValueError(f"stage {stage} failed or outstanding endpoint work")
    if _counter(endpoint, "sequence") != _counter(endpoint, "submitted") + _counter(endpoint, "authorized"):
        raise ValueError(f"stage {stage} inconsistent operation sequence")
    if not (_counter(endpoint, "authorized") == _counter(endpoint, "received") == _counter(endpoint, "decoded")):
        raise ValueError(f"stage {stage} unmatched receive authorization, claim or decode")


def _validate_workers(args, reports, scope, extension):
    if not isinstance(reports, list) or len(reports) != 3 or any(not isinstance(r, dict) for r in reports):
        raise ValueError("expected one worker report from each stage")
    native = args["backend"] == "rust_full"
    transport = args["backend"] == "rust"
    # The campaign includes the untimed probes that qualify a release.
    # All stages must account for errors even when no packets were sent.
    if native and any(report.get("policy_abi") != 1 or "execution" not in report for report in reports):
        raise ValueError("native campaign requires policy ABI 1 and execution evidence")
    for stage, report in enumerate(reports):
        runtime = [stage, args["backend"], scope, args["mode"] == "atomic"]
        if list(report["runtime"]) != runtime:
            raise ValueError(f"stage {stage} worker identity mismatch")
        if not native:
            validate_idle(report)
        trip = report["tripwires"]
        expected_labels = set(TRIPWIRES) if args["tripwires"] else set()
        if trip["enabled"] is not args["tripwires"] or set(trip["counts"]) != expected_labels:
            raise ValueError(f"stage {stage} missing or unexpected fallback instrumentation")
        counts = [_counter(trip["counts"], name) for name in expected_labels]
        if native and any(counts):
            raise ValueError(f"stage {stage} used a legacy Python path")
        if args["backend"] == "rust" and (not digest(extension) or report["extension_sha256"] != extension):
            raise ValueError(f"stage {stage} runtime extension mismatch")
        if transport:
            if not isinstance(report.get("transport"), dict):
                raise ValueError(f"stage {stage} missing D transport counters")
            _counter(report["transport"], "accepted")
            if _counter(report["transport"], "discarded_claims"):
                raise ValueError(f"stage {stage} transport discarded claims")
        if not native:
            continue
        if not digest(extension) or report["extension_sha256"] != extension:
            raise ValueError(f"stage {stage} native extension mismatch")
        streaming = not args["full_payload"]
        if (
            _counter(report, "snapshot_abi") != 1
            or report["async_chunk"] is not streaming
            or report["processor"] != processor(stage, streaming)
            or report["sink_bound"] is not True
            or report["owners"] != native_owners(stage)
        ):
            raise ValueError(f"stage {stage} wrong snapshot, processor, sink or owners")
        validate_settled_native(report)
        edges = report["execution"]
        if (stage > 0 and edges["inbound"]["source"] != stage - 1) or (
            stage < 2 and edges["outbound"]["target"] != stage + 1
        ):
            raise ValueError(f"unexpected Qwen3 edge at stage {stage}")


def coverage_errors(args, scope, extension, reports, previous, requests):
    """Check each complete phase, including the handoff between producer and receiver."""
    try:
        _validate_workers(args, reports, scope, extension)
        if previous is not None:
            _validate_workers(args, previous, scope, extension)
        if args["backend"] == "rust":
            # Each full payload is exactly one admission at either end.
            # Streaming packet counts vary with the generated output.
            for stage, directions in enumerate((1, 2, 1)):
                current = reports[stage]["transport"]["accepted"]
                if previous is None:
                    if current:
                        raise ValueError(f"stage {stage} nonzero D transport startup count")
                    continue
                accepted = current - previous[stage]["transport"]["accepted"]
                expected = directions * requests
                if accepted < expected or (args["full_payload"] and accepted != expected):
                    raise ValueError(f"stage {stage} unexpected D transport admissions: {accepted}")
            return []
        if previous is None:
            return []
        if not args["tripwires"] and args["backend"] != "rust_full":
            return []
        if args["backend"] == "python":
            for name in TRIPWIRES:
                if any(
                    cur["tripwires"]["counts"][name] < old["tripwires"]["counts"][name]
                    for cur, old in zip(reports, previous, strict=True)
                ):
                    return [f"decreasing tripwire {name}"]
            return list(_positive_probe(reports, previous))

        def delta(stage, section, name):
            value = _counter(reports[stage][section], name) - _counter(previous[stage][section], name)
            if value < 0:
                raise ValueError(f"stage {stage} decreasing {name} counter")
            return value

        for stage in range(3):
            if reports[stage].get("policy_abi") != previous[stage].get("policy_abi"):
                return [f"stage {stage} changed policy ABI"]
            deferred = delta(stage, "producer", "deferred_frames")
            if stage != 1 and deferred:
                return [f"unexpected stage {stage} frame deferral"]
            emitted = delta(stage, "producer", "emitted")
            buffered = delta(stage, "producer", "buffered")
            encoded = delta(stage, "producer", "encoded")
            # A non-resumable Qwen3 stream can add one terminal marker
            # when the builder returns None. Full mode has no such marker.
            if stage < 2 and (emitted < requests or not 0 <= encoded - emitted <= min(buffered, requests)):
                return [f"stage {stage} policy emissions disagree with encoded packets"]
            if args["full_payload"] and (buffered or deferred):
                return [f"unexpected stage {stage} buffering in full mode"]

        for stage in (0, 1):
            built = delta(stage, "producer", "built")
            encoded = delta(stage, "producer", "encoded")
            submitted = delta(stage, "endpoint", "submitted")
            sent = delta(stage, "endpoint", "sent")
            received = delta(stage + 1, "endpoint", "received")
            decoded = delta(stage + 1, "endpoint", "decoded")
            if not built >= encoded == submitted == sent == received == decoded >= requests:
                return [
                    f"edge {stage} native counts disagree: {built}/{encoded}/{submitted}/{sent}/{received}/{decoded}"
                ]
            if args["full_payload"] and sent != requests:
                return [f"edge {stage} expected one full payload per request"]
        if any(delta(2, "producer", k) for k in ("built", "encoded")) or delta(2, "endpoint", "sent"):
            return ["unexpected final stage production"]
        if delta(0, "endpoint", "received") or delta(0, "endpoint", "decoded"):
            return ["unexpected first stage receive"]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        return [f"invalid worker coverage: {error}"]
    return []


def concurrency(summary, events):
    """Measure occupancy across the entire wall interval, including fill and drain."""
    timeline = []
    for event in events:
        timeline.extend([(event["start"], 1), (event["t"], -1)])
    peak = active = 0
    weighted = saturated = 0.0
    previous = summary["origin"]
    for now, delta in sorted(timeline):
        duration = now - previous
        weighted += active * duration
        if active == summary["limit"]:
            saturated += duration
        active += delta
        peak = max(peak, active)
        previous = now
    return dict(
        cap=summary["limit"], peak=peak, mean=weighted / summary["wall"], fraction_at_cap=saturated / summary["wall"]
    )


def _resource_issues(summary, events, limit, boundary):
    """Reconstruct concurrency and bind the clock to the previous off-clock barrier."""
    import math

    import numpy as np

    count = len(events)
    origin, wall = summary["origin"], summary["wall"]
    if (
        wall <= 0
        or not math.isfinite(wall)
        or not math.isfinite(origin)
        or origin < boundary
        or origin + wall > summary["t"] + 1e-6
    ):
        yield "invalid phase clock"
        return
    for event in events:
        started = event["start"]
        if not origin <= started <= event["t"] <= origin + wall + 1e-6:
            yield "request outside phase"
            return
    peak = concurrency(summary, events)["peak"]
    if (
        summary["load_model"] != "closed_loop"
        or summary["limit"] != limit
        or summary["saturated_arrivals"] != 0
        or summary["peak_inflight"] != peak
        or peak != min(count, limit)
    ):
        yield "invalid closed-loop concurrency"
    cpu = list(summary["cpu_s"].values())
    if not cpu or any(not math.isfinite(v) or v < 0 for v in cpu) or sum(cpu) <= 0:
        yield "missing or invalid process CPU samples"
    if any(
        not math.isfinite(summary[k]) or summary[k] <= 0
        for k in ("samples", "pss_before", "pss_after", "sampled_peak_rss")
    ):
        yield "missing or invalid memory samples"
    if type(summary["sampled_peak_unread"]) is not int or summary["sampled_peak_unread"] < 0:
        yield "invalid unread-byte peak"
    for key, value in (
        ("throughput", count / wall),
        ("cpu_per_success", sum(cpu) / count),
        ("ttfa_p99", np.percentile([r["delivered"][0] for r in events], 99)),
        ("e2e_p99", np.percentile([r["e2e"] for r in events], 99)),
    ):
        if not 0 < summary[key] or not math.isclose(summary[key], value, rel_tol=1e-8, abs_tol=1e-9):
            yield f"raw events disagree with {key}"


def _positive_probe(reports, previous):
    # io_loop starts before the first snapshot. Evaluate it cumulatively,
    # while each exercised data path must also move during the probe.
    for stage, report in enumerate(reports):
        counts = report["tripwires"]["counts"]
        initial = previous[stage]["tripwires"]["counts"]
        expected = {"python_codec"}
        if stage < 2:
            expected.update(("python_builder", "python_publish", "python_snapshot"))
        if stage > 0:
            expected.update(("python_receive", "python_accumulate"))
        missed = sorted(k for k in expected if counts[k] <= initial[k])
        if counts["python_io_loop"] <= 0:
            missed.append("python_io_loop")
        if missed:
            yield f"stage {stage} Python positive control missed {missed}"


def _full_records(args, records, requests, summaries, verified):
    """Yield discrepancies on a single launch before considering any pair."""
    start = records[0]
    native = args["backend"] in ("rust", "rust_full")
    if (
        args["backend"] not in ARMS
        or args["label"] not in {"main", "AA", "injected", "proof"}
        or args["rate"] is not None
        or args["tripwires"] is not (args["label"] == "proof")
        or (args["tripwires"] and (args["release"] or args["backend"] == "rust"))
        or (args["label"] in {"AA", "injected"} and args["backend"] != "python")
        or (args["label"] != "injected" and args["inject_ms"] != 0)
    ):
        yield "invalid full campaign mode"
    if start["record_type"] != ("full_payload" if args["full_payload"] else "streaming"):
        yield "wrong record type"
    if args["full_payload"]:
        if args["release"] or args["label"] == "injected":
            yield "full payload is descriptive only"
    elif args["label"] != "proof" and not args["smoke"] and (args["c1"] != 36 or args["c8"] < 24):
        yield "full streaming timing requires c1=36 and c8>=24"
    if args["release"] and args["smoke"]:
        yield "smoke launches cannot qualify"
    if native and not args["smoke"] and not valid_build(start):
        yield "missing or mismatched native build manifest"
    modules = start["module_sha256"]
    if (
        start["source"] not in ("checkout", "archive")
        or not args["vllm_revision"]
        or not all(digest(args[k], 40) for k in ("revision", "tree", "model_revision"))
        or not all(
            digest(start[k])
            for k in (
                "driver_sha256",
                "protocol_sha256",
                "deployment_sha256",
                "host_boot_sha256",
                "rust_sha256",
                "lock_sha256",
                "tripwire_sha256",
            )
        )
        or set(modules) != set(CONTROLLER_MODULES)
        or not all(map(digest, modules.values()))
        or (native and not digest(start["extension_sha256"]))
        or (not native and start["extension_sha256"] is not None)
    ):
        yield "unverified source or extension"
    if not all(start[k] for k in ("cpus", "cards", "visible", "versions", "kernel", "python", "question")):
        yield "missing hardware or runtime identity"
    sampling = verified["sampling"]
    if (
        not verified.get("reports")
        or len(sampling) != 3
        or any(p["seed"] != args["seed"] or p["output_kind"] not in (1, "RequestOutputKind.DELTA") for p in sampling)
    ):
        yield "missing three seeded DELTA stages"
    check_controller_plan(verified, not args["full_payload"])
    cov = need_coverage(args)
    boundaries = {r["phase"]: r["t"] for r in records if r["kind"] == "coverage"}
    boundary = boundaries["startup"]
    expected = [("start", None), ("verified", None)]
    if cov:
        expected.append(("coverage", "startup"))
    for phase, limit in (("warmup", 1), ("c1", 1), ("c8", 8)):
        count = args[phase]
        if not count:
            continue
        expected.extend([("request", phase)] * count)
        events = list(requests[phase].values())
        if not events:
            yield f"empty {phase} phase"
            continue
        for event in events:
            if (
                event["id"] != f"{phase}-{event['index']}-{start['scope'][:8]}"
                or not boundary <= event["start"] <= event["t"] <= boundaries[phase]
                or not event["delivered"][-1] <= event["e2e"] <= event["t"] - event["start"] + 1e-6
                or not isinstance(event["text"], str)
                or not digest(event["audio_sha256"])
                or event["sr"] <= 0
                or any(not pieces or any(type(n) is not int or n <= 0 for n in pieces) for pieces in event["lengths"])
                or event["samples"] != sum(map(sum, event["lengths"]))
            ):
                yield f"invalid {phase} request evidence"
                break
        if phase != "warmup":
            expected.append(("summary", phase))
            if not summaries[phase]["gaps"] and (
                summaries[phase]["gap_p99"] is not None or summaries[phase].get("gap_reason") != "not_applicable"
            ):
                yield f"{phase} zero gaps must have a null p99"
            for issue in _resource_issues(summaries[phase], events, limit, boundary):
                yield f"{phase} {issue}"
        if cov:
            expected.append(("coverage", phase))
        boundary = boundaries[phase]
    expected.append(("complete", None))
    if [(r["kind"], r.get("phase")) for r in records] != expected:
        yield "phase or coverage order mismatch"
    previous = None
    earlier_controller = None
    for row in (r for r in records if r["kind"] == "coverage"):
        phase, reports = row["phase"], row["reports"]
        if row["issues"] or row["polls"] < 1:
            yield f"{phase} failed worker coverage"
        for issue in coverage_errors(
            args, start["scope"], start["extension_sha256"], reports, previous, args.get(phase, 0)
        ):
            yield f"{phase} {issue}"
        for issue in controller_errors(args, start, row["controller"], earlier_controller, args.get(phase, 0)):
            yield f"{phase} {issue}"
        previous = reports
        earlier_controller = row["controller"]


def validate(*args):
    try:
        yield from _full_records(*args)
    except (KeyError, ValueError, IndexError, TypeError, ArithmeticError) as exc:
        yield f"malformed full campaign record: {exc}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bind a release extension to the benchmark source archive")
    parser.add_argument("--record-build", required=True, type=Path, metavar="RELEASE_LIB")
    print(record_build(Path(__file__).resolve().parents[3], parser.parse_args().record_build))
