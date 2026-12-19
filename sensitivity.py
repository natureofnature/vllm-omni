"""Secondary only. Rank a missing response or ambiguous time last without changing the pass gate."""

from pathlib import Path
import statistics as st, json, random

data = json.loads((Path(__file__).parent / "run-data.json").read_text())


def sample(arm):
    return [
        float("inf")
        if not r["ttfp_ms"] or None in r["ttfp_ms"]
        else st.median(r["ttfp_ms"])
        for r in arm["clips"]
    ]


for k in "efgh":
    x, y = [sample(data[k + "_" + a]) for a in ("baseline", "dflash")]
    assert len(x) == len(y) == 120
    rng = random.Random(42)
    boot = []
    for _ in range(5000):
        idx = rng.choices(range(len(x)), k=len(x))
        boot.append(1 - st.median(y[j] for j in idx) / st.median(x[j] for j in idx))
    boot.sort()
    print(
        k,
        "complete" if data[k + "_dflash"]["pass_gate"] else "diagnostic",
        f"{st.median(x):.2f} {st.median(y):.2f} {1 - st.median(y) / st.median(x):.2%} {boot[125]:.2%}..{boot[-126]:.2%}",
        sum(b > a for b, a in zip(x, y)),
    )
