"""Regenerate all figures from the CSV files, with no model or GPU."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from student.tf4_utils import ErrorTotals

P = Path(__file__).parent


def read(name):
    with (P / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, header, data):
    with (P / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)


def save(fig, name):
    fig.savefig(P / (name + ".png"), dpi=145, bbox_inches="tight")
    plt.close(fig)


def chart(ax, labels, series, colors):
    for i, (name, y) in enumerate(series.items()):
        step = 0.8 / len(series)
        bars = ax.bar(
            np.arange(len(y)) + (i - (len(series) - 1) / 2) * step,
            y,
            step,
            label=name,
            color=colors[i],
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


models = ["Teacher", "TF4", "D"]
colors = ["#193B56", "#E35335", "#00887C"]
rows = read("predictions")
assert len(set(r["id"] for r in rows)) == len(rows) == 4000
speakers = sorted(set(r["id"].split("/")[0] for r in rows))
assert speakers == ["s1", "s2", "s20", "s22"]
tokens = {k: np.array([r[k].split() for r in rows]) for k in ["ref"] + models}
slots = [set(s) for s in tokens["ref"].T]
assert sum(map(len, slots)) == len(set.union(*slots))
for t in tokens.values():
    assert t.shape == (4000, 6) and all(
        set(col) <= slot for col, slot in zip(t.T, slots)
    )
errors = {k: tokens[k] != tokens["ref"] for k in models}
summary = []
for k in models:
    for sp in ["all"] + speakers:
        ix = [
            i for i, r in enumerate(rows) if sp == "all" or r["id"].startswith(sp + "/")
        ]
        assert len(ix) == (4000 if sp == "all" else 1000)
        s = ErrorTotals()
        for i in ix:
            s.add(rows[i]["ref"], rows[i][k])
        assert s.word_errors == errors[k][ix].sum()
        summary.append(
            [
                k,
                sp,
                len(ix),
                s.word_errors,
                100 * s.word_errors / s.words,
                100 * s.char_errors / s.chars,
                100 * errors[k][ix, 3].mean(),
            ]
        )
write("speaker", "model speaker n word_errors WER CER letter_error", summary)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), layout="constrained")
for ax, j, title in zip(axes, [4, 6], ["Word error (%)", "Letter error (%)"]):
    chart(
        ax,
        speakers,
        {k: [r[j] for r in summary if r[0] == k and r[1] != "all"] for k in models},
        colors,
    )
    ax.set_title(title, loc="left")
save(fig, "speakers")
over = []
for k in models[1:]:
    for group, sl in [("all", slice(None)), ("letter", 3)]:
        a, b = errors["Teacher"][:, sl], errors[k][:, sl]
        same = tokens["Teacher"][:, sl] == tokens[k][:, sl]
        over.append(
            [
                k,
                group,
                (~a & ~b).sum(),
                (~a & b).sum(),
                (a & ~b).sum(),
                (a & b).sum(),
                (a & b & same).sum(),
            ]
        )
write(
    "overlap", "student group correct student_only teacher_only both same_wrong", over
)
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
chart(
    ax,
    models[1:],
    {
        name: [r[j] for r in over[::2]]
        for j, name in enumerate(["Student only", "Teacher only", "Both wrong"], 3)
    },
    colors,
)
ax.set_title("Errors across 24,000 aligned words", loc="left")
save(fig, "overlap")
letters = sorted(slots[3])
fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
for k, ax in zip(models, axes):
    m = np.zeros((len(letters), len(letters)), int)
    for a, b in zip(tokens["ref"][:, 3], tokens[k][:, 3]):
        m[letters.index(a), letters.index(b)] += 1
    write(
        k + "_counts",
        "ref " + " ".join(letters),
        [[a, *line] for a, line in zip(letters, m)],
    )
    rate = m / m.sum(1, keepdims=True) * 100
    write(
        k + "_recall",
        "letter support recall_pct",
        zip(letters, m.sum(1), rate.diagonal()),
    )
    print(
        k,
        sorted(
            [
                (m[i, j], a + ">" + b)
                for i, a in enumerate(letters)
                for j, b in enumerate(letters)
                if i != j
            ],
            reverse=True,
        )[:5],
    )
    np.fill_diagonal(rate, np.nan)
    im = ax.imshow(rate, vmin=0, vmax=25, cmap="Reds")
    ax.set_xticks(range(len(letters)), letters, fontsize=8)
    ax.set_yticks(range(len(letters)), letters, fontsize=8)
    ax.set(xlabel="Prediction", ylabel="Reference", title=k)
fig.colorbar(
    im, ax=axes, label="Row % (correct diagonal hidden)", extend="max", shrink=0.8
)
save(fig, "confusion")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for i, k in enumerate(["CTC", "KD"]):
    part = [
        r
        for r in read("history")
        if r["model"] == k and r["checkpoint"].startswith("epoch")
    ]
    axes[0].plot(
        [int(r["epoch"]) for r in part],
        [float(r["wer_pct"]) for r in part],
        "-o",
        label=k,
        color=colors[i],
    )
for i, k in enumerate(["greedy", "grammar"]):
    part = [r for r in read("panel") if r["decoder"] == k]
    axes[1].plot(
        [float(r["alpha"]) for r in part],
        [float(r["wer"]) for r in part],
        "-o",
        label=k,
        color=colors[i],
    )
for ax, title, x in zip(
    axes,
    ["Early student / training", "Unseen panel / 1,900 clips"],
    ["Epoch", "KD weight"],
):
    ax.set(title=title, xlabel=x, ylabel="WER (%)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
save(fig, "kd")
cpu = []
for k in models:
    samples = read(k + "_ms")
    assert len(samples) == 100
    p, q = [
        np.percentile([float(r[c]) for r in samples], [50, 95])
        for c in ("forward", "total")
    ]
    cpu.append([k, *p, *q, q[0] / 3000, *read(k + "_resources")[0].values()])
write(
    "cpu", "model forward50 forward95 total50 total95 RTF peak_MiB counted_GFLOP", cpu
)
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
chart(ax, models, {"Median": [r[3] for r in cpu], "P95": [r[4] for r in cpu]}, colors)
ax.set_title("CPU latency (ms) / ROI to text / 4 threads", loc="left")
save(fig, "cpu")
video = read("video_ms")
assert len(video) == 20
q = np.percentile(
    [[float(r[k]) for k in ["roi", *models]] for r in video], [50, 95], axis=0
)
print("Video median and P95", q)
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
chart(ax, ["ROI extraction", *models], {"Median": q[0], "P95": q[1]}, colors)
ax.set_title(
    "CPU time (ms) / extraction alone vs full path from video to text", loc="left"
)
save(fig, "video")
