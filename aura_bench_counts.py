"""Run-local counters for single-replica AURA Stage 1 benchmark services."""

import json
import mmap
import os
from pathlib import Path
import tempfile

SIZE = 40  # sequence, draft steps, proposed tokens, verified tokens, accepted tokens


def select_service(folder, method):
    root = Path(os.environ["AURA_RUN_DIR"]).resolve()
    folder = Path(folder).resolve()
    if folder.parent.parent != root:
        raise ValueError(f"Unexpected benchmark folder {folder}")
    shm = tempfile.mkdtemp(prefix=f"aura-s1-{os.getuid()}-", dir="/dev/shm")
    selection = json.dumps({"folder": str(folder), "method": method, "shm": shm})
    (folder / "stage1-counter.json").write_text(selection)
    tmp = root / "stage1-counter.next"
    tmp.write_text(selection)
    tmp.replace(root / "stage1-counter.active")


def attach(scheduler, stats):
    if os.environ.get("AURA_GREEDY_TRACE"):
        return
    writer = getattr(scheduler, "_aura_bench_counts", None)
    if writer is None:
        config = scheduler.vllm_config
        model = config.model_config
        if model.stage_id != 1 or model.model_stage != "aura":
            scheduler._aura_bench_counts = False
            return
        selection = json.loads(
            (Path(os.environ["AURA_RUN_DIR"]) / "stage1-counter.active").read_text()
        )
        method = getattr(config.speculative_config, "method", None) or "baseline"
        if selection["method"] != method or (
            method != "baseline" and not scheduler.collect_stats
        ):
            raise RuntimeError(
                f"Stage 1 counter configuration mismatch: {method}, {selection}"
            )
        path = Path(selection["shm"]) / f"stage1-aura-{method}-{os.getpid()}.bin"
        with path.open("x+b") as f:
            f.truncate(SIZE)
            writer = memoryview(mmap.mmap(f.fileno(), SIZE)).cast("Q")
        scheduler._aura_bench_counts = writer
    if writer is False or stats is None:
        return
    # Single writer, x86_64 Linux. Naturally aligned 64-bit stores with an
    # even/odd sequence let readers detect torn or concurrent snapshots.
    writer[0] += 1
    writer[1] += stats.num_drafts
    writer[2] += stats.num_draft_tokens
    writer[3] += stats.num_verified_tokens
    writer[4] += stats.num_accepted_tokens
    writer[0] += 1


def snapshot(folder):
    folder = Path(folder).resolve()
    selection = json.loads((folder / "stage1-counter.json").read_text())
    if selection["folder"] != str(folder):
        raise RuntimeError("Stage 1 snapshot belongs to another service")
    files = list(
        Path(selection["shm"]).glob(f"stage1-aura-{selection['method']}-*.bin")
    )
    if len(files) != 1:
        raise RuntimeError(f"Expected one Stage 1 counter writer, found {files}")
    with (
        files[0].open("rb") as f,
        mmap.mmap(f.fileno(), SIZE, access=mmap.ACCESS_READ) as buf,
    ):
        with memoryview(buf).cast("Q") as words:
            for _ in range(1000):
                start = words[0]
                values = list(words[1:])
                end = words[0]
                if start == end and start % 2 == 0:
                    return dict(
                        file=str(files[0]),
                        method=selection["method"],
                        seq=end,
                        values=values,
                    )
    raise RuntimeError("Busy Stage 1 verification counters")


def difference(before, after):
    if (
        before["file"] != after["file"]
        or before["method"] != after["method"]
        or before["seq"] > after["seq"]
    ):
        raise RuntimeError("Stage 1 counter writer changed or reset during benchmark")
    drafts, proposed, verified, accepted = (
        b - a for a, b in zip(before["values"], after["values"], strict=True)
    )
    if (
        min(drafts, proposed, verified, accepted) < 0
        or accepted > verified
        or verified > proposed
    ):
        raise RuntimeError("Stage 1 counters reset or verification totals inconsistent")
    if before["method"] != "baseline" and not (proposed and drafts):
        raise RuntimeError("No speculative drafts during measured Stage 1 window")
    if before["method"] == "baseline" and (drafts or proposed or verified or accepted):
        raise RuntimeError("Baseline unexpectedly scheduled draft tokens")
    return dict(
        drafts=drafts,
        proposed=proposed,
        verified=verified,
        accepted=accepted,
        accept_rate=accepted / proposed if proposed else None,
        accepted_per_draft=accepted / drafts if drafts else None,
    )
