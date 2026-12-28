from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
out = root
out.mkdir(exist_ok=True)


def load(folder):
    with (root / folder).open() as f:
        return {r["run"]: r for r in csv.DictReader(f)}


teacher = load("teacher_modules.csv")
student = load("student_modules.csv")
assert len(teacher) == 7 and len(student) == 9
levels = [10, 20, 50]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
for i, key in enumerate(["viterbi_wer", "viterbi_cer"]):
    name = key[-3:].upper()
    ax = axes[i, 0]
    for prefix, color, label in [
        ("V", "#cc452a", "Visual"),
        ("T", "#146478", "Temporal"),
    ]:
        y = [float(teacher[prefix + str(v)][key]) for v in levels] + [
            float(teacher["Baseline"][key])
        ]
        ax.plot(levels + [100], y, "o-", color=color, label=label, linewidth=2)
    ax.set(
        xticks=levels + [100],
        xlabel="Retained module parameters (%)",
        ylabel=name + " (%)",
    )
    ax.set_title("Teacher architecture / " + name, loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.spines[["right", "top"]].set_visible(False)
    ax = axes[i, 1]
    data = np.array(
        [[float(student[f"V{v}_T{t}"][key]) for t in levels] for v in levels]
    )
    print(name, "V means", data.mean(1), "T means", data.mean(0))
    ax.imshow(data, cmap="OrRd", aspect="auto")
    for (a, b), val in np.ndenumerate(data):
        ax.text(
            b,
            a,
            f"{val:.3f}",
            ha="center",
            va="center",
            weight="bold",
            color="white" if val > (data.max() + data.min()) / 2 else "black",
        )
    ax.set_xticks(range(3), ["T10", "T20", "T50"])
    ax.set_yticks(range(3), ["V10", "V20", "V50"])
    ax.set_title(
        "First-generation Student / " + name + " (%)", loc="left", weight="bold"
    )
fig.savefig(out / "scaling.png", dpi=170)
with (out / "efficiency.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "family",
            "run",
            "params_M",
            "WER",
            "CER",
            "letter_errors",
            "other_errors",
            "pareto_size_wer",
        ]
    )
    for family, runs in [("Teacher-arch", teacher), ("Student", student)]:
        best = float("inf")
        for k, r in sorted(runs.items(), key=lambda x: float(x[1]["total_params_m"])):
            wer = float(r["viterbi_wer"])
            le = round((100 - float(r["letter_acc"])) * 40)
            total = round(wer * 240)
            assert total == sum(
                round((100 - float(v)) * 40) for n, v in r.items() if n.endswith("_acc")
            )
            w.writerow(
                [
                    family,
                    k,
                    r["total_params_m"],
                    wer,
                    r["viterbi_cer"],
                    le,
                    total - le,
                    wer < best,
                ]
            )
            best = min(best, wer)
