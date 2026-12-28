import csv
from collections import defaultdict
from pathlib import Path
from math import exp, log1p
import numpy as np
from student.student_d import VOCAB
from student.tf4_utils import ErrorTotals, read_jsonl, build_slot_vocab, GridCorrector

P = Path(__file__).parent
neg = -float("inf")


def add(a, b):
    if a < b:
        a, b = b, a
    return a if b == neg else a + log1p(exp(b - a))


def beam(z, lex=False, width=10):
    # Keep separate masses for paths ending in a blank and a symbol.
    active = {("", -1): (0.0, neg)}
    for frame in z.tolist():
        top = sorted(range(1, len(frame)), key=frame.__getitem__, reverse=True)[:8]
        new = defaultdict(lambda: [neg, neg])
        for (s, last), (a, b) in active.items():
            total = add(a, b)
            cur = new[s, last]
            cur[0] = add(cur[0], total + frame[0])
            if last > 0:
                cur[1] = add(cur[1], b + frame[last])
            for c in top:
                val = a if last == c else total
                if val == neg:
                    continue
                char = chars[c]
                if lex:
                    if not char:
                        continue
                    tail = s.rsplit(" ", 1)[-1]
                    if (
                        tail not in words
                        if char == " "
                        else tail + char not in prefixes
                    ):
                        continue
                item = new[s + char, c]
                item[1] = add(item[1], val + frame[c])
        active = dict(
            sorted(new.items(), key=lambda r: add(*r[1]), reverse=True)[:width]
        )
    return next(
        (s.strip() for s, c in active if not lex or s.strip().split(" ")[-1] in words),
        "",
    )


chars = [
    " " if i == VOCAB.space_id else VOCAB.decode_ids([i])
    for i in range(VOCAB.vocab_size)
]
slots = build_slot_vocab(read_jsonl(Path("data/tf4/grid_train.jsonl")))[0]
words = set().union(*slots)
prefixes = {w[: j + 1] for w in words for j in range(len(w))}
g = GridCorrector(slots)
if __name__ == "__main__":
    refs = {r["id"]: r["text"] for r in read_jsonl(Path("data/tf4/grid_test.jsonl"))}
    pack = np.load("output/p1/clean.npz")
    with (P / "decode.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("model method WER CER empty".split())
        for name in ["Teacher", "TF4", "D"]:
            z = pack[name]
            for label, fn in [
                ("Greedy", lambda a: VOCAB.decode_ids(a.argmax(1))),
                ("Beam", beam),
                ("Lexicon", lambda a: beam(a, True)),
                ("GRID", g.decode),
            ]:
                m = ErrorTotals()
                empty = 0
                for i, x in zip(pack["ids"], z):
                    pred = fn(x)
                    empty += not pred
                    m.add(refs[i], pred)
                w.writerow(
                    [
                        name,
                        label,
                        100 * m.word_errors / m.words,
                        100 * m.char_errors / m.chars,
                        empty,
                    ]
                )
                f.flush()
