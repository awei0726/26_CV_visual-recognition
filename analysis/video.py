"""Paired CPU video benchmark. Decode each video and share its ROI across models."""

import csv
import sys
import time
from pathlib import Path
import cv2
import torch
from analysis.measure import NAMES, OUT, load, forward
from student.roi88 import extract_roi
from student.tf4_utils import GridCorrector, build_slot_vocab, read_jsonl


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    nets = {name: load(name, "cpu") for name in NAMES}
    grammar = GridCorrector(
        build_slot_vocab(read_jsonl(Path("data/tf4/grid_train.jsonl")))[0]
    )
    rows = read_jsonl(Path("data/tf4/grid_test.jsonl"))
    batch = [
        [r["id"] for r in rows if r["id"].startswith(sp + "/") and r["length"] == 75][
            :6
        ]
        for sp in ["s1", "s2", "s20", "s22"]
    ]
    with open(OUT / "video_ms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "roi", *NAMES])
        for i, ids in enumerate(zip(*batch)):
            for j, clip in enumerate(ids):
                t = time.perf_counter()
                x = torch.from_numpy(extract_roi(Path(sys.argv[1]) / (clip + ".mpg")))[
                    None
                ]
                roi = (time.perf_counter() - t) * 1000
                times = {}
                for k in range(3):
                    name = NAMES[(i + j + k) % 3]
                    t = time.perf_counter()
                    grammar.decode(forward(name, nets[name], x)[0].numpy())
                    times[name] = roi + (time.perf_counter() - t) * 1000
                if i:
                    w.writerow([clip, roi, *[times[n] for n in NAMES]])


if __name__ == "__main__":
    main()
