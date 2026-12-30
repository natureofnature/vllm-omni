# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Validate observed TTS handoffs both during launch and on independent replay."""

HOOKS = {
    "python_accumulate",
    "python_builder",
    "python_codec",
    "python_io_loop",
    "python_publish",
    "python_receive",
    "python_snapshot",
}
IO = {"python_io_loop", "python_publish", "python_receive"}
PY_IDLE = {"active", "batches", "deferred_releases", "loads", "release_after_save", "reserved", "saves", "terminal"}
NATIVE_IDLE = {
    "active",
    "queued",
    "reserved",
    "processing",
    "pending_commits",
    "streams",
    "provider_calls",
    "retiring",
    "deferred_releases",
}
PRODUCER_IDLE = {
    "active",
    "queued",
    "reserved",
    "processing",
    "pending_commits",
    "waiters",
    "closed",
    "fault",
    "withheld_full_payloads",
}
ENDPOINT_IDLE = {
    "discarded_claims",
    "cleanup_errors",
    "recv_errors",
    "send_errors",
    "stale",
    "quarantined",
    "active",
    "retiring",
    "deferred_releases",
    "closed",
}
TX = {"submitted", "sent"}
RX = {"authorized", "received", "decoded"}
PRODUCER_TOTALS = {"built", "buffered", "emitted", "deferred_frames", "encoded"}
POLICY_ERRORS = {
    "request_errors",
    "build_errors",
    "defer_errors",
    "placeholder_frames",
    "skipped_references",
    "rejected_audio",
}
POLICY = (PRODUCER_TOTALS - {"encoded"}) | POLICY_ERRORS


def need(ok, label):
    if not ok:
        raise ValueError("TTS coverage: " + label)


def counters(row, keys, *, old=None, zero=False):
    for k in keys:
        v = row.get(k)
        need(type(v) is int and v >= 0, k)
        if zero:
            need(v == 0, "unexpected " + k)
        if old is not None:
            need(v >= old[k], "reset " + k)


def hooks(row, old, arm, i, proof):
    trip = row["tripwires"]
    counts = trip["counts"]
    need(trip["enabled"] is proof, "tripwire mode")
    if not proof:
        need(counts == {}, "measured loop instrumented")
        return
    need(set(counts) == HOOKS, "hook set")
    before = old["tripwires"]["counts"] if old is not None else None
    counters(counts, HOOKS, old=before, zero=arm == "rust_full")
    if arm == "rust_full":
        return
    if arm == "rust":
        counters(counts, IO, zero=True)
    if before is None:
        return
    if arm == "python":
        need(counts["python_io_loop"] > 0, "no Python I/O loop")
    required = (
        {"python_builder", "python_codec", "python_publish", "python_snapshot"}
        if i == 0
        else {"python_receive", "python_codec", "python_accumulate"}
    )
    if arm == "rust":
        required -= IO
    for k in required:
        need(counts[k] > before[k], "silent " + k)


def ownership(row, i, full):
    for k, expected in (
        ("rank", 0),
        ("tp_size", 1),
        ("pumps", 2),
        ("provider_abi", 1),
        ("snapshot_abi", 1),
        ("policy_abi", 1),
    ):
        need(type(row[k]) is int and row[k] == expected, k)
    need(row["async_chunk"] is not full and row["sink_bound"] is True, "execution mode")
    owners = {"output", "encode", "build", "publish", "snapshot", "decode", "aggregate", "receive"}
    native = (
        {"output", "encode", "build", "publish", "snapshot"} if i == 0 else {"output", "decode", "aggregate", "receive"}
    )
    need(row["owners"] == {k: "rust" if k in native else "none" for k in owners}, "worker ownership")
    direction = ("outbound", "inbound")[i]
    known = row["providers"]
    need(set(known) == {direction}, "unexpected provider")
    provider = known[direction]
    need(provider["name"] == "SharedMemoryConnector" and provider["atomic"] is True, "provider identity")
    edge_id = provider["shared_sha256"]
    need(
        isinstance(edge_id, str) and len(edge_id) == 64 and all(c in "0123456789abcdef" for c in edge_id),
        "edge identity",
    )
    counters(provider, ("source", "target"))
    need((provider["source"], provider["target"]) == (0, 1), "provider direction")
    exe = row["execution"]
    expected = (
        (
            "vllm_omni.model_executor.stage_input_processors.qwen3_tts.talker2code2wav_"
            + ("full_payload" if full else "async_chunk")
        )
        if i == 0
        else None
    )
    need(row["processor"] == exe["processor"] == expected, "worker policy")
    need(exe[("inbound", "outbound")[i]] is None, "unexpected edge")
    return edge_id


def native_snapshot(row, old, i, packets):
    ep = row["endpoint"]
    prod = row["producer"]
    counters(ep, ENDPOINT_IDLE, zero=True)
    counters(prod, POLICY_ERRORS | PRODUCER_IDLE, zero=True)
    counters(prod, ["running"])
    need(prod["running"] == 1, "inactive producer")
    counters(prod, PRODUCER_TOTALS, old=old["producer"] if old else None, zero=not old or i == 1)
    counters(ep, TX | RX | {"sequence", "stalls", "stall_ns"}, old=old["endpoint"] if old else None, zero=not old)
    counters(ep, TX if i == 1 else RX, zero=True)
    need(prod["built"] == prod["buffered"] + prod["emitted"], "unaccounted policy builds")
    need(prod["emitted"] == prod["encoded"] == ep["sent"] == ep["submitted"], "outbound total")
    need(ep["authorized"] == ep["received"] == ep["decoded"], "inbound total")
    need(ep["sequence"] == ep["submitted"] + ep["authorized"], "operation sequence")
    prior = old["endpoint"]["sequence"] if old else 0
    need(ep["sequence"] - prior == packets, "packet count")
    exe = row["execution"]
    counters(exe["policy"], POLICY)
    need(all(exe["policy"][k] == prod[k] for k in POLICY), "policy copy")
    edge = exe[("outbound", "inbound")[i]]
    fields = TX | {"send_errors"} if i == 0 else RX | {"recv_errors"}
    counters(edge, fields | {"source", "target"})
    need((edge["source"], edge["target"]) == (0, 1) and all(edge[k] == ep[k] for k in fields), "traffic copy")
    if i == 0:
        counters(edge, {"encoded", "request_errors"})
        need(edge["encoded"] == prod["encoded"] and edge["request_errors"] == 0, "outbound encoder")


def verify_coverage(reports, previous, meta, proof, n):
    arm = meta["backend"]
    full = meta["args"]["full"]
    packets = n * (1 if full else 4)
    need(len(reports) == 2 and arm in {"python", "rust", "rust_full"}, "worker count or arm")
    identities = set()
    for i, row in enumerate(reports):
        old = previous[i] if previous is not None else None
        stage, backend, scope, bound = row["runtime"]
        need(
            type(stage) is int and stage == i and backend == arm and scope == meta["scope"] and bound is True, "runtime"
        )
        outstanding = row["outstanding"]
        need(row["quiescent"] is True and isinstance(outstanding, dict), "settlement")
        required = NATIVE_IDLE if arm == "rust_full" else PY_IDLE
        need(required <= set(outstanding), "missing idle counters")
        counters(outstanding, outstanding, zero=True)
        hooks(row, old, arm, i, proof)
        if arm != "python":
            need(row["extension_sha256"] == meta["extension"], "extension")
        if arm == "rust":
            transport = row["transport"]
            counters(transport, {"discarded_claims"}, zero=True)
            counters(transport, {"accepted"})
            prior = old["transport"]["accepted"] if old else 0
            need(transport["accepted"] - prior == packets, "Rust transport admissions")
        if arm == "rust_full":
            identities.add(ownership(row, i, full))
            if old:
                need(old["providers"] == row["providers"] and old["topology"] == row["topology"], "stage changed")
            native_snapshot(row, old, i, packets)
    if arm == "rust_full":
        need(len(identities) == 1, "peer mismatch")
