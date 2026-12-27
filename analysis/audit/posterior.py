import csv
from pathlib import Path
import numpy as np
import torch
from analysis.p1.score import decode, g, refs, sample, NAMES

P = Path(__file__).parent


def write(name, header, rows):
    with (P / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def scale(p, t):
    q = p ** (1 / t)
    return q / q.sum(1, keepdims=True)


def stats(p, y):
    # Rows are word predictions. Share boundary ties proportionally.
    c = p.max(1)
    ok = p.argmax(1) == y
    nll = -np.log(p[np.arange(len(y)), y]).mean()
    brier = (1 + (p * p).sum(1) - 2 * p[np.arange(len(y)), y]).mean()
    bins = np.minimum(9, (c * 10).astype(int))
    ece = abs(np.bincount(bins, weights=c - ok)).sum() / len(c)
    n = int(0.8 * len(y))
    cut = np.sort(c)[-n]
    risk = 1 - (ok[c > cut].sum() + (n - (c > cut).sum()) * ok[c == cut].mean()) / n
    return 100 * ece, nll, brier, 100 * risk


def main():
    torch.set_num_threads(3)
    pack = np.load("output/p1/clean.npz")
    ids = pack["ids"]
    assert np.array_equal(ids, sample())
    speakers = np.array([i.split("/")[0] for i in ids])
    div, cal, top, temps = [], [], [], []
    teacher = None
    for name in NAMES:
        z = pack[name]
        q = torch.from_numpy(z).double().softmax(-1).numpy()
        if teacher is None:
            teacher = q
        u = (q + teacher) / 2

        def kl(a, b):
            return (a * np.log(a / b)).sum(-1)

        for label, mask in [
            ("all", np.ones(z.shape[:2], bool)),
            ("blank", teacher.argmax(-1) == 0),
            ("nonblank", teacher.argmax(-1) != 0),
        ]:
            div.append(
                [
                    name,
                    label,
                    mask.sum(),
                    kl(teacher, q)[mask].mean(),
                    (0.5 * (kl(teacher, u) + kl(q, u)))[mask].mean(),
                    -(q * np.log(q)).sum(-1)[mask].mean(),
                    100 * (q.argmax(-1)[mask] == 0).mean(),
                ]
            )
        occ = np.concatenate(
            [decode(z[j : j + 32], True)[1] for j in range(0, len(z), 32)]
        )
        pooled = {k: [] for k in ["raw", "global", "slot"]}
        ys = []
        slots = []
        grid = np.arange(0.5, 8.01, 0.1)
        for j, starts in enumerate(g.word_starts):
            words = list(starts)
            p = scale(np.maximum(occ[:, list(starts.values())].astype(float), 1e-12), 1)
            y = np.array([words.index(refs[i].split()[j]) for i in ids])
            if j == 3:
                rank = 1 + (p > p[np.arange(len(y)), y, None]).sum(1)
                top.append(
                    [
                        name,
                        *[100 * (rank <= k).mean() for k in (1, 3, 5)],
                        (1 / rank).mean(),
                    ]
                )
            losses = np.array(
                [-np.log(scale(p, t)[np.arange(len(y)), y]) for t in grid]
            )
            slots.append((p, y, losses))
        for s in sorted(set(speakers)):
            test = speakers == s
            global_t = grid[
                np.mean([loss[:, ~test].mean(1) for _, _, loss in slots], 0).argmin()
            ]
            for j, (p, y, loss) in enumerate(slots):
                local = grid[loss[:, ~test].mean(1).argmin()]
                temps.append([name, s, j, global_t, local])
                ys.extend(y[test])
                for kind, t in [("raw", 1), ("global", global_t), ("slot", local)]:
                    pooled[kind].extend(
                        np.pad(scale(p[test], t), ((0, 0), (0, 25 - p.shape[1])))
                    )
        for k, a in pooled.items():
            cal.append([name, k, *stats(np.array(a), np.array(ys))])
    write("calibration", "model method ECE NLL Brier risk80", cal)
    write("temps", "model heldout slot global_T slot_T", temps)
    write("divergence", "model frames count KL JS entropy blank_pct", div)
    write("rank", "model top1 top3 top5 MRR", top)
    panel = list(csv.DictReader((P.parent / "panel.csv").open(encoding="utf-8-sig")))
    rows = []
    for a in sorted({float(r["alpha"]) for r in panel}):
        d = {r["decoder"]: float(r["wer"]) for r in panel if float(r["alpha"]) == a}
        gain = d["greedy"] - d["grammar"]
        if a == 0:
            base = gain
        rows.append([a, d["greedy"], d["grammar"], gain, gain - base])
    write("interaction", "alpha greedy grammar gain interaction", rows)


if __name__ == "__main__":
    main()
