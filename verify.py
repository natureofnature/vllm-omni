"""Verify a successful single-clip session using only the Python standard library."""
import json, math, wave
from collections import defaultdict
from pathlib import Path
import sys
p = Path(sys.argv[1])
out = json.loads((p / "result.json").read_text())
events = [json.loads(s) for s in (p / "trace.jsonl").read_text().splitlines()]
meta, = [e for e in events if "appends" in e]
assert out["completed"] == 1 and out["failed"] == 0
assert events[-1]["type"] == "session.closed"
assert any(e.get("type") == "response.done" and e.get("status") == "completed" for e in events)
with wave.open(str(next(p.glob("output-*.wav")))) as w:
    assert w.getframerate() == meta["sample_rate"] and w.getnchannels() == 1
    assert w.getnframes() > 0
    print("WAV samples", w.getnframes(), "rate", w.getframerate())

def verify(metric, rows):
    rows = sorted(rows)
    assert len(rows) == out[metric]["count"] > 0
    for percentile in [50, 90, 99]:
        pos = percentile / 100 * (len(rows) - 1)
        low = int(pos)
        high = math.ceil(pos)
        value = rows[low] + (rows[high] - rows[low]) * (pos - low)
        assert math.isclose(out[metric][f"p{percentile}"], value, abs_tol=1e-8)
    print(metric, out[metric])

if "real_time_factor" in out:
    packets = defaultdict(list)
    for e in events:
        if e.get("_client_pcm_bytes", 0) > 0:
            packets[e["response_id"]].append((e["_client_packet_received_at_s"], e["_client_pcm_bytes"]))
    factors = [(r[-1][0] - r[0][0]) * 2 * meta["sample_rate"] / sum(n for _,n in r[:-1])
               for r in packets.values() if len(r) > 1]
    assert len(factors) == out["real_time_factor_coverage"]["measured"]
    verify("real_time_factor",factors)
    print("PCM packet counts", [len(r) for r in packets.values()])
else:
    expected = out["units_expected"]
    assert expected == 31
    lags = {}
    for e in events:
        if e.get("type") == "input_audio_buffer.processed":
            for u in e.get("units",[]):
                if u["decision"] not in ("listen","speak"):
                    continue
                i, remainder = divmod(u["end_ms"], 1000)
                if 1 <= i <= expected and not remainder:
                    lags.setdefault(i, e["received"] - meta["appends"][i-1])
    on_time = sum(0 <= t <= 1 for t in lags.values())
    assert len(lags) == out["units_completed"]
    assert out["units_on_time"] == on_time
    assert out["units_missed"] == expected - on_time
    assert math.isclose(out["unit_miss_rate"], (expected - on_time) / expected)
    verify("unit_lag_s",lags.values())
    print("on time", on_time, "of", expected)
