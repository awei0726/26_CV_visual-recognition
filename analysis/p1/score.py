"""Score cached logits, compute grammar-conditioned word marginals and emission spans."""

import csv
import zipfile
import numpy as np
import torch
from analysis.p1.extract import cache, P, sample
from student.tf4_utils import GridCorrector, build_slot_vocab, read_jsonl, ErrorTotals
from student.student_d import VOCAB
from analysis.measure import NAMES
from pathlib import Path

refs = {r["id"]: r["text"] for r in read_jsonl(Path("data/tf4/grid_test.jsonl"))}
slots = build_slot_vocab(read_jsonl(Path("data/tf4/grid_train.jsonl")))[0]
g = GridCorrector(slots)
device = "cuda"
labels = torch.as_tensor(g.labels, device=device)
ends = torch.as_tensor(g.ends, device=device)
parents = [[] for _ in g.labels]
for nodes, edges in g.edges:
    for n, e in zip(nodes, edges):
        parents[n] = list(e)
idx = torch.zeros(len(parents), max(map(len, parents)), dtype=torch.long, device=device)
valid = torch.zeros_like(idx, dtype=torch.bool)
for i, e in enumerate(parents):
    idx[i, : len(e)] = torch.tensor(e, device=device)
    valid[i, : len(e)] = True
entry = valid & (idx != torch.arange(len(parents), device=device)[:, None])


def decode(logits, details):
    # Derivative of log Z wrt a transition bonus equals expected traversals.
    # Every path enters exactly one word-start state per slot once.
    x = torch.tensor(logits, device=device)
    b = len(x)
    alpha = x.new_full((b, len(parents)), -1e20)
    alpha[:, 0] = 0
    score = alpha
    bonus = torch.zeros_like(alpha, requires_grad=True)
    cost = bonus[:, :, None] * entry
    back = []
    for frame in x.unbind(1):
        emit = frame[:, labels]
        best, p = score[:, idx].masked_fill(~valid, -1e20).max(-1)
        score = best + emit
        back.append(idx.expand(b, -1, -1).gather(2, p[:, :, None]).squeeze(2))
        if details:
            alpha = (alpha[:, idx] + cost).masked_fill(~valid, -1e20).logsumexp(
                2
            ) + emit
    state = ends[score[:, ends].argmax(1)]
    path = []
    for prev in reversed(back):
        path.append(state)
        state = prev.gather(1, state[:, None]).squeeze(1)
    states = torch.stack(path[::-1], 1).cpu().numpy()
    if not details:
        return states, None
    occ = torch.autograd.grad(alpha[:, ends].logsumexp(1).sum(), bonus)[0].cpu().numpy()
    for starts in g.word_starts:
        assert np.allclose(occ[:, list(starts.values())].sum(1), 1, atol=0.001)
    return states, occ


def timings(ids):
    z = zipfile.ZipFile("output/alignments.zip")
    result = {}
    for sp in sorted({i.split("/")[0] for i in ids}):
        files = [i.split("/")[1] for i in refs if i.startswith(sp + "/")]
        candidates = [
            s
            for s in range(1, 35)
            if all(f"alignments/s{s}/{i}.align" in z.NameToInfo for i in files)
        ]
        assert len(files) == 1000 and len(candidates) == 1
        print(sp, candidates)
        for i in ids:
            if not i.startswith(sp + "/"):
                continue
            records = [
                line.split()
                for line in z.read(
                    f"alignments/s{candidates[0]}/{i.split('/')[1]}.align"
                )
                .decode()
                .splitlines()
            ]
            words = [
                (int(a) / 25, int(b) / 25, w.upper())
                for a, b, w in records
                if w not in ("sil", "sp")
            ]
            assert [r[2] for r in words] == refs[i].split(), (i, words)
            result[i] = words
    return result


def main():
    ids = sample()
    align = timings(ids)
    with (
        (P / "words.csv").open("w", newline="") as a,
        (P / "robust.csv").open("w", newline="") as b,
    ):
        w = csv.writer(a)
        r = csv.writer(b)
        w.writerow(
            "model id slot correct confidence true_probability start_ms end_ms first_ms last_ms".split()
        )
        r.writerow("model perturbation WER CER letter_error".split())
        for f in sorted(cache.glob("*.npz")):
            pack = np.load(f)
            assert np.array_equal(pack["ids"], ids)
            for k in NAMES:
                metric = ErrorTotals()
                letters = 0
                z = pack[k]
                for start in range(0, len(ids), 64):
                    paths, occ = decode(z[start : start + 64], f.stem == "clean")
                    for j, path in enumerate(paths):
                        i = ids[start + j]
                        text = VOCAB.decode_ids(g.labels[path])
                        metric.add(refs[i], text)
                        pred = text.split()
                        assert len(pred) == 6
                        letters += pred[3] != refs[i].split()[3]
                        if occ is None:
                            continue
                        for slot, (word, (left, right, truth)) in enumerate(
                            zip(pred, align[i])
                        ):
                            starts = g.word_starts[slot]
                            first = starts[word]
                            frames = np.flatnonzero(
                                (path >= first)
                                & (path < first + 2 * len(word))
                                & (g.labels[path] != VOCAB.blank_id)
                            )
                            prob = occ[j] / occ[j, list(starts.values())].sum()
                            w.writerow(
                                [
                                    k,
                                    i,
                                    slot,
                                    int(word == truth),
                                    prob[first],
                                    prob[starts[truth]],
                                    left,
                                    right,
                                    40 * frames[0],
                                    40 * (frames[-1] + 1),
                                ]
                            )
                r.writerow(
                    [
                        k,
                        f.stem,
                        100 * metric.word_errors / metric.words,
                        100 * metric.char_errors / metric.chars,
                        letters / 4,
                    ]
                )
            print(f.stem, flush=True)


if __name__ == "__main__":
    main()
