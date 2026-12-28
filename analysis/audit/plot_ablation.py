from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "ablation_comparison.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
names = ["A  GT", "B  Logit", "C  Feature", "D  Both (archive)"]
epochs = [10, 15, 22, 30]
fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
for key, name, color in zip(
    "ABCD", names, ["#666666", "#2764a0", "#02866d", "#d25835"]
):
    series = [
        next(
            r
            for r in rows
            if r["ablation"] == key
            and "EMA" not in r["run"]
            and r["run"].endswith(f"_ep{e}")
        )
        for e in epochs
    ]
    for ax, metric in zip(axes, ["wer", "cer"]):
        ax.plot(
            epochs,
            [float(r["ctc_viterbi_" + metric]) for r in series],
            "o-",
            label=name,
            color=color,
        )
        ax.set(xticks=epochs, xlabel="Epoch", title=metric.upper() + " (%)")
    sp = ["s1", "s2", "s20", "s22"]
    axes[2].plot(
        sp,
        [float(series[-1]["ctc_viterbi_wer_" + s]) for s in sp],
        "o",
        ms=7,
        color=color,
    )
axes[2].set(title="Epoch 30 WER (%)", xlabel="Speaker")
axes[0].legend(frameon=False, fontsize=9)
for ax in axes:
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig(root / "tf4_ablation.png", dpi=170)
