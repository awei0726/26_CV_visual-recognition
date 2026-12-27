"""Replay original 64px TF4 and saved personal checkpoints on disjoint queries."""

from pathlib import Path
import sys
import csv
import numpy as np
import torch
from student.tf4 import StudentCTripleKD
from student.student_d import normalize_per_clip
from student.tf4_utils import (
    GridCorrector,
    BatchedViterbi,
    build_slot_vocab,
    read_jsonl,
    ErrorTotals,
)


@torch.inference_mode()
def main(root):
    torch.set_num_threads(3)
    rng = np.random.default_rng(42)
    p = Path(__file__).parent
    hist = root / "trainingresult"
    few = hist / "student_c_fewshot"
    rows = {
        r["id"]: r for r in read_jsonl(root / "data/student_grid/official/test.jsonl")
    }
    split = list(csv.DictReader((few / "split.csv").open()))
    support = {r["id"] for r in split if r["role"] == "support"}
    speakers = sorted({r["speaker"] for r in split})
    batches = {}
    query = []
    for sp in speakers:
        pool = [
            r["id"]
            for r in split
            if r["role"] == "query"
            and r["speaker"] == sp
            and rows[r["id"]]["length"] == 63
        ]
        ids = rng.choice(pool, 64, replace=False)
        assert not set(ids) & support
        query.extend(ids)
        x = (
            torch.from_numpy(np.stack([np.load(root / rows[i]["roi"]) for i in ids]))
            .cuda()
            .float()[:, :, None]
            / 255
        )
        mask = torch.ones(64, 63, device="cuda", dtype=torch.bool)
        batches[sp] = normalize_per_clip(x, mask), mask, [rows[i]["text"] for i in ids]
    (p / "queries.txt").write_text("\n".join(query) + "\n", encoding="utf8")
    decoder = BatchedViterbi(
        GridCorrector(
            build_slot_vocab(
                read_jsonl(root / "data/student_grid/official/train.jsonl")
            )[0]
        )
    )
    m = StudentCTripleKD()
    m.load_state_dict(
        torch.load(
            hist / "exp_phase1_student_c_triple_kd/final.pt",
            map_location="cpu",
            weights_only=True,
        )["model"]
    )
    enc = m.encoder.eval().cuda()

    def evaluate():
        metrics = {}
        for s, (x, mask, refs) in batches.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = enc(x, mask)
            preds = decoder.decode(z.float())
            scores = ErrorTotals()
            for ref, pred in zip(refs, preds):
                scores.add(ref, pred)
            metrics[s] = scores
        return metrics

    base = evaluate()
    with (p / "forget.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "target shots seed eval samples base_errors adapted_errors words base_chars adapted_chars chars".split()
        )
        for target in speakers:
            for shots in (5, 10):
                for seed in (42, 43, 44):
                    enc.load_state_dict(
                        torch.load(
                            few / f"ctc_kd_{shots}_{seed}_{target}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                    )
                    for sp, r in evaluate().items():
                        w.writerow(
                            [
                                target,
                                shots,
                                seed,
                                sp,
                                r.samples,
                                base[sp].word_errors,
                                r.word_errors,
                                r.words,
                                base[sp].char_errors,
                                r.char_errors,
                                r.chars,
                            ]
                        )
            print(target, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
