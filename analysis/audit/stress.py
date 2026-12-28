import sys
import csv
from pathlib import Path
import numpy as np
import torch
from analysis.measure import load, forward, NAMES, normalize_per_clip
from analysis.p1.score import refs, decode, g, VOCAB, ErrorTotals, sample, timings

P = Path(__file__).parent


def score(z, ids):
    m = ErrorTotals()
    errors = 0
    for j in range(0, len(ids), 64):
        paths, _ = decode(z[j : j + 64], False)
        for i, path in zip(ids[j:], paths):
            pred = VOCAB.decode_ids(g.labels[path])
            m.add(refs[i], pred)
            errors += pred.split()[3] != refs[i].split()[3]
    return [
        100 * m.word_errors / m.words,
        100 * m.char_errors / m.chars,
        100 * errors / len(ids),
    ]


def data(ids):
    return torch.from_numpy(
        np.stack([np.load(Path(sys.argv[1]) / (i + ".npy")) for i in ids])
    ).float()


@torch.no_grad()
def stress(ids):
    x = data(ids)
    align = timings(ids)
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(42))
    nets = {k: load(k, "cuda") for k in NAMES}
    with (P / "stress.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("condition level model WER CER letter_error".split())
        for kind, levels in [("noise", range(0, 31, 5)), ("mask", range(6))]:
            for level in levels:
                if kind == "noise":
                    y = (x + level * noise).clamp(0, 255)
                else:
                    y = x.clone()
                    for i, key in enumerate(ids):
                        a, b, _ = align[key][level]
                        t = int(np.clip((a + b) / 80, 2, 72))
                        y[i, t - 2 : t + 3] = x[i].mean(0)
                for k, m in nets.items():
                    with torch.autocast(
                        "cuda",
                        dtype=torch.float16 if k == "Teacher" else torch.bfloat16,
                    ):
                        z = torch.cat(
                            [forward(k, m, v.cuda()).float().cpu() for v in y.split(16)]
                        ).numpy()
                    w.writerow([kind, level, k, *score(z, ids)])
                f.flush()
                print(kind, level, flush=True)


def adapt(ids):
    import copy

    model = "D" if "D" in sys.argv else "TF4"
    net = load(model, "cuda").encoder
    with (P / ("few.csv" if model == "D" else "tf4_few.csv")).open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow("speaker eval seed shots WER CER letter_error".split())
        for s in sorted({i.split("/")[0] for i in ids}):
            q = list(ids)
            pool = sorted(
                i
                for i in refs
                if i.startswith(s + "/")
                and i not in q
                and np.load(Path(sys.argv[1]) / (i + ".npy"), mmap_mode="r").shape[0]
                == 75
            )
            sets = [
                np.random.default_rng(seed).choice(pool, 10, replace=False)
                for seed in range(42, 45)
            ]
            allids = q + list(np.concatenate(sets))
            with torch.no_grad():
                features = []
                for x in data(allids).split(8):
                    mask = torch.ones(x.shape[:2], device="cuda", dtype=torch.bool)
                    h = net.encode(
                        normalize_per_clip(x.cuda()[:, :, None] / 255, mask), mask
                    )
                    features.append(h)
                h = torch.cat(features)
            for j, seed in enumerate(range(42, 45)):
                for n in [0, 5, 10]:
                    head = copy.deepcopy(net.ctc_head).train()
                    if n:
                        opt = torch.optim.AdamW(
                            head.parameters(), lr=0.001, weight_decay=0
                        )
                        targets = [VOCAB.encode_text(refs[i]) for i in sets[j][:n]]
                        for _ in range(10):
                            z = head(h[len(q) + 10 * j : len(q) + 10 * j + n])
                            loss = torch.nn.functional.ctc_loss(
                                z.log_softmax(-1).transpose(0, 1),
                                torch.tensor(sum(targets, []), device="cuda"),
                                [75] * n,
                                list(map(len, targets)),
                            )
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                    with torch.no_grad():
                        z = head.eval()(h[: len(q)]).cpu().numpy()
                        for target in sorted({i.split("/")[0] for i in q}):
                            select = np.array([i.startswith(target + "/") for i in q])
                            w.writerow(
                                [s, target, seed, n, *score(z[select], ids[select])]
                            )
                    f.flush()


if __name__ == "__main__":
    torch.set_num_threads(4)
    ids = sample()
    if "few" in sys.argv or len(sys.argv) == 2:
        adapt(ids)
    if "stress" in sys.argv or len(sys.argv) == 2:
        stress(ids)
