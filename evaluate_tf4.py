"""Score a TF4 checkpoint on all 4,000 unseen GRID clips."""
import argparse
import json
from pathlib import Path

import torch

from train_tf4 import (ROOT, DEFAULT_GRID_ROI_DIR, StudentCTripleKD, GridCorrector,
                       BatchedViterbi, build_slot_vocab, read_jsonl,
                       build_eval_batches_cpu_uint8, evaluate_strict_0shot_stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/tf4/final.pt")
    parser.add_argument("--grid-roi-dir", type=Path, default=DEFAULT_GRID_ROI_DIR)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train = read_jsonl(ROOT / "data/tf4/grid_train.jsonl")
    test = read_jsonl(ROOT / "data/tf4/grid_test.jsonl")
    assert len(test) == 4000 and len({r["id"] for r in test}) == 4000
    slots, _ = build_slot_vocab(train)
    model = StudentCTripleKD(num_tf_layers=4)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"])
    batches = build_eval_batches_cpu_uint8(test, args.grid_roi_dir)
    row = evaluate_strict_0shot_stream(args.checkpoint.stem, model.cuda(), batches,
                                       BatchedViterbi(GridCorrector(slots)), list(map(set, slots)))
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
