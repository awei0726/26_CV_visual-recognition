"""Rebuild P1 statistics and figures from the published CSV inputs."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).parent


def read(name):
    with (P / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, cols, rows):
    with (P / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)


def save(fig, name):
    fig.savefig(P / (name + ".png"), dpi=155, bbox_inches="tight")
    plt.close(fig)


names = ["Teacher", "TF4", "D"]
colors = ["#1f3852", "#d44729", "#00897a"]
slots = ["Command", "Color", "Prep.", "Letter", "Digit", "Adverb"]
words = read("words")
assert len(words) == 7200
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
fig2, (tx, ty) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
ax.plot([0, 1], [0, 1], ls=":", color="black")
cal = []
timing = []
bins = []
for m, (name, color) in enumerate(zip(names, colors)):
    part = [r for r in words if r["model"] == name]

    def get(k):
        return np.array([float(r[k]) for r in part])

    y = get("correct")
    p = get("confidence").clip(0, 1)
    q = get("true_probability").clip(1e-12, 1)
    slot = get("slot")
    offset = (get("first_ms") + get("last_ms") - get("start_ms") - get("end_ms")) / 2
    for group, mask in [("all", slot >= 0), ("letter", slot == 3)]:
        ece = 0
        points = []
        for i in range(10):
            ids = mask & (np.minimum((10 * p).astype(int), 9) == i)
            if not ids.any():
                continue
            conf = p[ids].mean()
            acc = y[ids].mean()
            points.append((conf, acc))
            bins.append([name, group, i, ids.sum(), conf, acc])
            ece += ids.sum() * abs(conf - acc) / mask.sum()
        cal.append(
            [
                name,
                group,
                100 * y[mask].mean(),
                100 * p[mask].mean(),
                100 * ece,
                -np.log(q[mask]).mean(),
            ]
        )
        if group == "all":
            ax.plot(*zip(*points), "o-", label=name, color=color, ms=4)
    # Fractional weighting at ties avoids dependence on row order.
    risk = []
    for n in range(240, 2401, 120):
        threshold = np.sort(p)[-n]
        above = p > threshold
        risk.append(
            100
            * (
                (1 - y[above]).sum()
                + (n - above.sum()) * (1 - y[p == threshold]).mean()
            )
            / n
        )
    bx.plot(np.arange(10, 101, 5), risk, label=name, color=color)
    for i in range(6):
        mask = slot == i
        assert mask.sum() == 400
        timing.append(
            [
                name,
                slots[i],
                offset[mask].mean(),
                abs(offset[mask]).mean(),
                abs(offset[mask & (y == 1)]).mean(),
                abs(offset[mask & (y == 0)]).mean()
                if np.any(mask & (y == 0))
                else np.nan,
            ]
        )
    for a, j in [(tx, 2), (ty, 3)]:
        a.bar(
            np.arange(6) + (m - 1) * 0.25,
            [v[j] for v in timing[-6:]],
            0.24,
            label=name,
            color=color,
        )
for a, title, x, ylabel in [
    (ax, "Word reliability", "Mean confidence", "Accuracy"),
    (bx, "Risk vs coverage", "Retained words (%)", "Word error (%)"),
]:
    a.set(title=title, xlabel=x, ylabel=ylabel)
    a.legend(frameon=False)
for a, title in [
    (tx, "Signed midpoint offset (ms)"),
    (ty, "Absolute midpoint error (ms)"),
]:
    a.set_xticks(range(6), slots)
    a.set_title(title)
    a.legend(
        frameon=False,
        ncol=3,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.24),
    )
write("calibration", "model group accuracy_pct confidence_pct ECE_pp NLL", cal)
write("bins", "model group decile n mean_conf accuracy", bins)
write("timing", "model slot offset_ms MAE_ms correct_MAE wrong_MAE", timing)
save(fig, "calibration")
save(fig2, "timing")
modes = [
    "clean",
    "dim",
    "noise5",
    "noise15",
    "size64",
    "size32",
    "shift4",
    "shift8",
    "repeat5",
    "repeat3",
    "blur",
]
r = read("robust")
matrix = np.array(
    [
        [
            float(
                next(t["WER"] for t in r if t["model"] == n and t["perturbation"] == v)
            )
            for v in modes
        ]
        for n in names
    ]
)
fig, a = plt.subplots(figsize=(12, 3), layout="constrained")
a.imshow(matrix, cmap="OrRd", aspect="auto", vmin=0)
for (i, j), v in np.ndenumerate(matrix):
    a.text(
        j,
        i,
        f"{v:.2f}",
        ha="center",
        va="center",
        color="white" if v > matrix.max() * 0.56 else "black",
    )
a.set_xticks(range(len(modes)), modes)
a.set_yticks(range(3), names)
a.set_title("WER (%) on 400 matched clips / one perturbation at a time")
save(fig, "robust")
f = read("forget")
assert len(f) == 96
out = []
for n in ["5", "10"]:
    for s in ["s1", "s2", "s20", "s22", "all"]:
        for own in [True, False]:
            rows = [
                t
                for t in f
                if t["shots"] == n
                and s in [t["target"], "all"]
                and (t["target"] == t["eval"]) == own
            ]

            def total(k):
                return sum(int(t[k]) for t in rows)

            base = total("base_errors") * 100 / total("words")
            after = total("adapted_errors") * 100 / total("words")
            out.append(
                [
                    n,
                    s,
                    "target" if own else "others",
                    base,
                    after,
                    after - base,
                    100
                    * (total("adapted_chars") - total("base_chars"))
                    / total("chars"),
                ]
            )
write("transfer", "shots target group base_WER after_WER delta_pp delta_CER_pp", out)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for i, a in enumerate(axes):
    for j, n in enumerate(["5", "10"]):
        rows = [t for t in out if t[0] == n][i::2]
        bars = a.bar(
            np.arange(5) + (j - 0.5) * 0.36,
            [v[5] for v in rows],
            0.36,
            label=n + " shots",
            color=colors[j],
        )
        a.bar_label(bars, fmt="%.2f", fontsize=8)
    a.axhline(0, color="black", lw=0.7)
    a.margins(y=0.22)
    a.set_xticks(range(5), [v[1] for v in rows])
    a.set(
        title=["Target speaker", "Other three speakers"][i],
        ylabel="WER change (pp)",
        xlabel="Adaptation speaker",
    )
    a.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.35))
save(fig, "transfer")
