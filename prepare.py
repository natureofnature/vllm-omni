"""Adapt question-only PR correction media to AURA turn-commit input; no labels enter the request."""

import json, hashlib, wave, subprocess, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

x = Path(__file__).resolve().parent
dest = x / "pr"
p = dest / "data/PR_correction"
for name in ["videos", "audios", "annotations"]:
    (p / name).mkdir(exist_ok=True, parents=True)
ids = json.loads((x / "pr-ids.json").read_text())
assert ids["qwen8"] == ids["mini8"] and len(set(ids["mini8"])) == 120
selected = {id: f"{i:04d}" for i, id in enumerate(ids["mini8"], 1)}
base = Path(sys.argv[1]) / "data"
rows = {}
for shard in sorted(base.glob("PR_correction-*.parquet")):
    for batch in pq.ParquetFile(shard).iter_batches(
        batch_size=1,
        columns=["id", "question_audio", "video", "video_duration"],
        use_threads=False,
    ):
        r = batch.to_pylist()[0]
        k = str(r["id"])
        if k not in selected:
            continue
        assert k not in rows
        key = selected[k]
        raw = r["question_audio"]["bytes"]
        video = r["video"]["bytes"]
        assert raw and video
        wav = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-vn",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=raw,
            timeout=25,
        )
        a = np.frombuffer(wav, dtype="<i2")
        b = a[: len(a) // 320 * 320].reshape(-1, 320).astype(float)
        idx = np.flatnonzero(np.sqrt((b**2).mean(1)) > 327.68)
        assert len(idx) > 0, k
        start = max(0, int(idx[0]) - 8)
        stop = min(len(b), int(idx[-1]) + 9)
        trigger = stop / 50
        v = p / "videos" / f"{key}.mp4"
        v.write_bytes(video)
        audio = p / "audios" / f"{key}_0.wav"
        with wave.open(str(audio), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(wav[640 * start : 640 * stop])
        label = p / "annotations" / f"{key}.json"
        label.write_text(json.dumps([{"question_time": trigger}]))
        rows[k] = dict(
            id=k,
            stem=key,
            entry=dict(video=f"videos/{key}.mp4", annotation=f"annotations/{key}.json"),
            duration=r["video_duration"],
            start=start / 50,
            end=trigger,
            sha_video=hashlib.sha256(video).hexdigest(),
            sha_audio=hashlib.sha256(raw).hexdigest(),
            sha_question=hashlib.sha256(audio.read_bytes()).hexdigest(),
        )
    print(shard.name, len(rows), flush=True)
assert len(rows) == 120
subset = [rows[k] for k in ids["mini8"]]
(dest / "manifest.json").write_text(
    json.dumps(
        dict(
            items=subset, source=base.parent.name, mix="question", split="PR_correction"
        )
    )
)
print(
    "late slots",
    [
        (r["id"], r["duration"], r["end"])
        for r in subset
        if r["end"] >= r["duration"] - 1
    ][:8],
    "max utterance",
    max(r["end"] - r["start"] for r in subset),
)
