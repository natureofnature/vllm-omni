import json, statistics as stats, random
from pathlib import Path

d = Path(__file__).resolve().parent
data = json.loads((d / "run-data.json").read_text())


def median(rows, k="ttfp_ms"):
    return stats.median(t for row in rows for t in row[k])


def ci(x, y):
    rng = random.Random(42)
    scores = []
    for _ in range(5000):
        idx = rng.choices(range(120), k=120)
        scores.append(1 - median([y[i] for i in idx]) / median([x[i] for i in idx]))
    scores.sort()
    return (scores[125], scores[-126])


pairs = {}
for k in "efgh":
    b, a = [data[f"{k}_{arm}"] for arm in ("baseline", "dflash")]
    if not (b["pass_gate"] and a["pass_gate"]):
        print(
            k, "excluded", [(r["silent"], r["unmatched"], r["failed"]) for r in (b, a)]
        )
        continue
    x, y = b["clips"], a["clips"]
    for row in (b, a):
        assert (
            len(row["clips"]) == 120
            and not row["silent"]
            and not row["unmatched"]
            and not row["failed"]
        )
        for z in row["clips"]:
            assert (
                z["success"]
                and z["commits"] == z["acks"]
                and len(z["ttfp_ms"]) == len(z["busy_rtf"]) == len(z["client_rtf"]) > 0
            )

    def p(key):
        return 1 - a["metrics"][key]["p50"] / b["metrics"][key]["p50"]

    pairs[k] = dict(
        p50=1 - median(y) / median(x),
        p90=1
        - a["metrics"]["commit_to_first_audio_ms"]["p90"]
        / b["metrics"]["commit_to_first_audio_ms"]["p90"],
        ci=ci(x, y),
        wins=sum(median([r]) > median([s]) for r, s in zip(x, y)),
        client=p("client_rtf"),
        busy=p("busy_rtf"),
        acceptance=a["metrics"]["acceptance"]["accept_rate"],
    )
    v = pairs[k]
    print(
        k,
        f"{median(x):.2f} {median(y):.2f} {v['p50']:.2%} {v['p90']:.2%} {v['client']:.2%} {v['busy']:.2%} {v['acceptance']:.2%} {v['wins']}/120 {v['ci'][0]:.2%}..{v['ci'][1]:.2%}",
    )
    print(
        "stalls",
        [r["playback"]["0"]["replies_with_stall_over_5ms"] for r in (b, a)],
        "over-window",
        [
            round(
                sum(t["clipped_s"] for t in r["clips"])
                / sum(t["audio_s"] for t in r["clips"]),
                4,
            )
            for r in (b, a)
        ],
    )
print(json.dumps(pairs, indent=2))
