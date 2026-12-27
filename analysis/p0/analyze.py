"""Run from repository root. CPU only, reuses the feature cache."""

from pathlib import Path
from itertools import combinations
from math import comb
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent


def read(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(file, header, rows):
    with (P / file).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


names = ["Teacher", "TF4", "D"]
rows = read(P.parent / "predictions.csv")
assert len({r["id"] for r in rows}) == len(rows) == 4000
sp = np.array([r["id"].split("/")[0] for r in rows])
err = {
    k: np.array([r[k].split() for r in rows])
    != np.array([r["ref"].split() for r in rows])
    for k in names
}
speakers = sorted(set(sp))
assert len(speakers) == 4 and all((sp == s).sum() == 1000 for s in speakers)
stats = []
oracle = []
rng = np.random.default_rng(42)
for a, b in combinations(names, 2):
    delta = err[b].sum(1) - err[a].sum(1)
    # Stratified paired resampling of sentences via multinomial difference counts
    draws = np.zeros(20000)
    for s in speakers:
        values, counts = np.unique(delta[sp == s], return_counts=True)
        draws += rng.multinomial(1000, counts / 1000, len(draws)) @ values
    lo, hi = np.percentile(draws / 240, [2.5, 97.5])
    first, second = err[a].any(1), err[b].any(1)
    u, v = int((first & ~second).sum()), int((second & ~first).sum())
    p = min(1.0, 2 * sum(comb(u + v, i) for i in range(min(u, v) + 1)) / 2 ** (u + v))
    stats.append(
        [
            a,
            b,
            delta.sum() / 240,
            lo,
            hi,
            u,
            v,
            p,
            *[delta[sp != s].mean() * 100 / 6 for s in speakers],
        ]
    )
write(
    "paired.csv",
    "A B B_minus_A_pp low high only_A_failed only_B_failed sentence_p "
    + " ".join("omit_" + s for s in speakers),
    stats,
)
for size in [1, 2, 3]:
    for group in combinations(names, size):
        stack = np.stack([err[n] for n in group])
        common = stack.all(0)
        oracle.append(
            [
                "+".join(group),
                common.sum(),
                100 * common.mean(),
                100 * stack.sum(2).min(0).mean() / 6,
                100 * common[:, 3].mean(),
            ]
        )
write(
    "oracle.csv",
    "models residual_errors slot_WER sentence_choice_WER letter_error",
    oracle,
)
labels = ["TF4 vs Teacher", "D vs Teacher", "D vs TF4"]
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for i, row in enumerate(stats):
    a.plot(row[3:5], [i, i], lw=3, color="#136c71")
    a.scatter(row[2], i, color="black", zorder=3)
a.set_yticks(range(3), labels)
a.axvline(0, color="gray", ls=":")
a.set(title="Paired WER difference / 95% CI", xlabel="Percentage points")
for j, color in [(3, "#162d47"), (2, "#cb4424")]:
    b.barh(
        [r[0] for r in oracle],
        [r[j] for r in oracle],
        color=color,
        label="Whole sentence" if j == 3 else "Per slot",
    )
b.set(title="Oracle WER (%)", xlabel="Lower is better")
b.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.19), ncol=2)
fig.savefig(P / "paired.png", dpi=155)
kd = read(P / "kd.csv")
fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
for r, label, c in zip(
    kd,
    ["TF2 dual teacher", "TF2 triple KD", "TF4 triple KD"],
    ["#cb4424", "#162d47", "#136c71"],
):
    ax.plot(
        ["Attention", "CTC Viterbi", "CTC TTA", "Hybrid TTA"],
        [
            float(r[k + "_wer"])
            for k in ("att_greedy", "ctc_viterbi", "ctc_tta", "hybrid_tta")
        ],
        "o-",
        color=c,
        label=label,
    )
ax.set(ylabel="WER (%)", title="Historical Student-C / epoch 40 / 64 px")
ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=9)
ax.set_ylim(10, 11.7)
fig.savefig(P / "kd.png", dpi=155)
selection = read(P / "selection.csv")
data = np.load("output/p0.npz")
s, letter_ids = [
    np.unique([r[key] for r in selection], return_inverse=True)[1].reshape(-1)
    for key in ("speaker", "letter")
]
assert len(set(r["id"] for r in selection)) == 2000 and np.all(
    np.bincount(s * 25 + letter_ids) == 20
)


def probe(x, y, groups):
    # Standardize inside each fold. Ridge penalty fixed to 1 on mean squared loss.
    targets = np.eye(y.max() + 1)[y]
    scores = []
    for g in np.unique(groups):
        tr = groups != g
        z = (x - x[tr].mean(0)) / np.maximum(x[tr].std(0), 1e-6)
        a = z[tr]
        w = np.linalg.solve(
            a.T @ a / len(a) + np.eye(a.shape[1]), a.T @ targets[tr] / len(a)
        )
        scores.append(100 * np.mean((z[~tr] @ w).argmax(1) == y[~tr]))
    return scores


def centered(x, within):
    x = x.copy()
    for mask in [s == j for j in range(4)] if within else [s >= 0]:
        x[mask] -= x[mask].mean(0)
    return x


def cka(x, y):
    return np.linalg.norm(x.T @ y) ** 2 / (
        np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    )


stages = [
    ["Vision", "L4", "L8", "L12"],
    ["Vision", "TCN", "TF2", "TF4"],
    ["Vision", "L2", "L5", "L8"],
]
probe_rows = []
alignment = []
features = {}
fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
for k, name in enumerate(names):
    for j, stage in enumerate(stages[k]):
        x = data[name + str(j)].astype(float)
        features[name, j] = x.mean(1)
        speaker = probe(x.mean(1), s, letter_ids % 5)
        letter = probe(x[:, 1:4].reshape(len(x), -1), letter_ids, s)
        probe_rows.append(
            [name, stage, np.mean(speaker), np.mean(letter), *speaker, *letter]
        )
    x = centered(features[name, 3], False)
    u, sv, _ = np.linalg.svd(x, full_matrices=False)
    u *= sv
    for row, y in enumerate([s, letter_ids]):
        ax = axes[row, k]
        points = ax.scatter(
            u[:, 0], u[:, 1], c=y, cmap="tab10" if not row else "turbo", s=4, alpha=0.6
        )
        if k == 2:
            cb = fig.colorbar(points, ax=ax, shrink=0.85)
            ticks = [0, 1, 2, 3] if not row else [0, 5, 10, 15, 20, 24]
            cb.set_ticks(
                ticks,
                labels=[
                    speakers[t]
                    if not row
                    else sorted(set(r["letter"] for r in selection))[t]
                    for t in ticks
                ],
            )
        ax.set(
            xticks=[],
            yticks=[],
            title=name + " / " + ("speaker" if not row else "letter"),
        )
fig.savefig(P / "pca.png", dpi=145)
write(
    "probes.csv",
    "model stage speaker letter sp0 sp1 sp2 sp3 sp4 " + " ".join(speakers),
    probe_rows,
)
fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
for k in (1, 2):
    for within in (0, 1):
        matrix = np.array(
            [
                [
                    cka(
                        centered(features[names[k], j], within),
                        centered(features["Teacher", i], within),
                    )
                    for i in range(4)
                ]
                for j in range(4)
            ]
        )
        ax = axes[within, k - 1]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (j, i), v in np.ndenumerate(matrix):
            alignment.append([names[k], stages[k][j], stages[0][i], within, v])
            ax.text(
                i,
                j,
                f"{v:.3f}",
                ha="center",
                va="center",
                color="white" if v > 0.57 else "black",
            )
        ax.set_xticks(range(4), stages[0])
        ax.set_yticks(range(4), stages[k])
        ax.set_title(
            names[k] + " vs Teacher / " + ("within speaker" if within else "global")
        )
write("cka.csv", "student stage teacher_stage within_speaker linear_CKA", alignment)
fig.savefig(P / "cka.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
for ax, name in zip(axes, names):
    part = [r for r in probe_rows if r[0] == name]
    for j, c, label in [(2, "#cd4c36", "Speaker"), (3, "#146478", "Letter")]:
        ax.plot([r[1] for r in part], [r[j] for r in part], "o-", color=c, label=label)
    ax.set_title(name)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="center left")
axes[0].set_ylabel("Held-out accuracy (%)")
fig.savefig(P / "probes.png", dpi=150)
