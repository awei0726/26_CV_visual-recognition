"""Regenerate figures and summary tables from published measurements."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).parent


def read(name):
    with (P / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows, **where):
    return [r for r in rows if all(r[k] == str(v) for k, v in where.items())]


def values(rows, k):
    return np.array([float(r[k]) for r in rows])


names = ["Teacher", "TF4", "D"]
colors = ["#213954", "#cc4426", "#008074"]


def figure():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    return fig, axes.flat


fig, (a, b, c, d) = figure()
for i, (name, color) in enumerate(zip(names, colors)):
    rows = select(read("decode"), model=name)
    assert len(rows) == 4 and not values(rows, "empty").sum()
    a.plot(
        [r["method"] for r in rows], values(rows, "WER"), "o-", label=name, color=color
    )
    row = select(read("rank"), model=name)[0]
    b.plot(
        ["Top 1", "Top 3", "Top 5"],
        [float(row[k]) for k in ("top1", "top3", "top5")],
        "o-",
        color=color,
    )
    rows = select(read("calibration"), model=name)
    c.bar(np.arange(3) + (i - 1) * 0.23, values(rows, "ECE"), 0.22, color=color)
a.set_title("400 clips / WER (%)")
a.legend(ncol=3, fontsize=8)
b.set_title("Letter posterior recall (%)")
c.set_xticks(range(3), ["Raw", "Global", "Per slot"])
c.set_title("Held-out speaker calibration / ECE (pp)")
rows = read("interaction")
for k, color in zip(["greedy", "grammar"], colors):
    d.plot(values(rows, "alpha"), values(rows, k), "o-", color=color, label=k)
d.set(title="Historical student / WER (%)", xlabel="KD weight")
d.legend()
fig.savefig(P / "output.png", dpi=150)
fig, (a, b, c, d) = figure()
few = read("tf4_few")
assert len(few) == 144
speakers = sorted({r["speaker"] for r in few})
with (P / "tf4_adaptation.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["target", "group", "shots", "WER", "CER", "delta_WER_pp"])
    for s in speakers + ["all"]:
        for same in [True, False]:
            subset = [
                r
                for r in few
                if (s == "all" or s == r["speaker"])
                and (r["speaker"] == r["eval"]) == same
            ]
            for n in [0, 5, 10]:
                t = select(subset, shots=n)
                wer = values(t, "WER").mean()
                if n == 0:
                    base = wer
                w.writerow(
                    [
                        s,
                        "self" if same else "other",
                        n,
                        wer,
                        values(t, "CER").mean(),
                        wer - base,
                    ]
                )
for j, n in enumerate([5, 10]):
    t = select(read("tf4_adaptation"), shots=n, group="self")
    c.bar(
        np.arange(5) + 0.34 * (j - 0.5),
        values(t, "delta_WER_pp"),
        0.33,
        label=str(n) + " shots",
        color=colors[j],
    )
c.set_xticks(range(5), speakers + ["All"])
c.axhline(0, color="black", lw=0.7)
c.set_title("TF4 / target WER change (pp, lower is better)")
c.legend()
cpu_names = ["Teacher", "TF4"]
left = np.zeros(len(cpu_names))
with (P / "cpu.csv").open("w", newline="") as f:
    w = csv.writer(f)
    parts = "read mesh crop setup forward decode".split()
    w.writerow(["model", *parts, "mean", "median", "p95"])
    latency = read("latency")
    for i, (name, color) in enumerate(zip(names, colors)):
        rows = select(read("stress"), model=name)
        noise = select(rows, condition="noise")
        mask = select(rows, condition="mask")
        assert len(noise) == 7 and len(mask) == 6
        a.plot(
            values(noise, "level"), values(noise, "WER"), "o-", label=name, color=color
        )
        b.bar(
            np.arange(6) + (i - 1) * 0.24,
            values(mask, "WER") - float(noise[0]["WER"]),
            0.23,
            color=color,
        )
        t = select(latency, model=name)
        total = values(t, "total")
        assert len(t) == 20 and np.allclose(total, sum(values(t, k) for k in parts))
        w.writerow(
            [
                name,
                *[values(t, k).mean() for k in parts],
                total.mean(),
                *np.percentile(total, [50, 95]),
            ]
        )
    for k, color in zip(
        parts, ["#4e7894", "#86b8ba", "#d3af78", "#cccccc", "#cc4426", "#182f42"]
    ):
        x = np.array(
            [values(select(latency, model=name), k).mean() for name in cpu_names]
        )
        d.barh(cpu_names, x, left=left, label=k, color=color)
        left += x
a.set(title="Gaussian pixel noise / WER (%)", xlabel="Standard deviation")
a.legend()
b.set_xticks(range(6), ["Cmd", "Color", "Prep", "Letter", "Digit", "Adv"])
b.set_title("5-frame mask / WER increase (pp)")
d.set_title("CPU per clip / mean milliseconds")
d.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.savefig(P / "deployment.png", dpi=150)

# Keep the ROI benchmark separate from the historical video timings.
roi = read("cpu_roi")
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ids = []
for j, model in enumerate(["Teacher", "TF4-original"]):
    clips = select(roi, model=model)
    ids.append([row["id"] for row in clips])
    durations = values(clips, "total_ms")
    stats = [*np.percentile(durations, [50, 95]), durations.mean()]
    bars = ax.barh(
        np.arange(3) + (j - 0.5) * 0.36, stats, 0.34, label=model, color=colors[j]
    )
    ax.bar_label(bars, fmt="%.2f", padding=4)
assert ids[0] == ids[1] and len(set(ids[0])) == 100
ax.set_yticks(range(3), ["P50", "P95", "Mean"])
ax.invert_yaxis()
ax.set(
    xlim=(0, 570),
    xlabel="Milliseconds per 75-frame clip",
    title="GRID   /   CPU latency from mouth ROI to text",
)
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(P / "cpu_roi.png", dpi=150)
