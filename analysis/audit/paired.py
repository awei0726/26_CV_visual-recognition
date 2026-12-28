"""Paired inference conditional on the four GRID speakers."""

import csv
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

P = Path(__file__).parent
rows = sorted(
    csv.DictReader((P.parent / "predictions.csv").open()), key=lambda r: r["id"]
)
assert len({r["id"] for r in rows}) == len(rows) == 4000
speakers = np.array([r["id"].split("/")[0] for r in rows])


def words(k):
    return np.array([r[k].split() for r in rows])


ref = words("ref")
assert ref.shape == (4000, 6)
t = words("Teacher") != ref
s = words("TF4") != ref
rng = np.random.default_rng(42)
with (P / "paired.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        "slot teacher_errors tf4_errors only_tf4_wrong only_teacher_wrong gap_pp low high sentence_p".split()
    )
    for i, name in enumerate(
        ["Command", "Color", "Prep", "Letter", "Digit", "Adverb", "All"]
    ):
        a, b = [x[:, i : i + 1] if i < 6 else x for x in (t, s)]
        delta = b.mean(1) - a.mean(1)
        boot = np.zeros(10000)
        for sp in np.unique(speakers):
            d = delta[speakers == sp]
            assert len(d) == 1000
            boot += rng.choice(d, (10000, len(d))).mean(1) / 4
        aa, bb = a.any(1), b.any(1)
        n, m = (bb & ~aa).sum(), (aa & ~bb).sum()
        w.writerow(
            [
                name,
                a.sum(),
                b.sum(),
                (b & ~a).sum(),
                (a & ~b).sum(),
                100 * delta.mean(),
                *np.percentile(100 * boot, [2.5, 97.5]),
                binomtest(n, n + m).pvalue if n + m else 1,
            ]
        )
