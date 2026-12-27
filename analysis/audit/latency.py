import csv
import sys
import time
from pathlib import Path
import cv2
import torch
from student import roi88
from student.tf4_utils import GridCorrector, build_slot_vocab, read_jsonl
from analysis.measure import load, forward, NAMES


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    nets = {k: load(k, "cpu") for k in NAMES}
    g = GridCorrector(
        build_slot_vocab(read_jsonl(Path("data/tf4/grid_train.jsonl")))[0]
    )
    P = Path(__file__).parent
    ids = [r["id"] for r in csv.DictReader((P.parent / "video_ms.csv").open())]
    clock = time.perf_counter
    times = {}

    def wrap(name):
        fn = getattr(roi88, name)

        def timed(*args, **kwargs):
            start = clock()
            out = fn(*args, **kwargs)
            times[name] = (clock() - start) * 1000
            return out

        return timed

    parts = ["read_video_rgb", "_detect_facemesh_28", "crop_aligned_88"]
    for name in parts:
        setattr(roi88, name, wrap(name))
    with (P / "latency.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("id model read mesh crop setup forward decode total".split())
        for j, key in enumerate(ids[:2] + ids):
            t = clock()
            x = torch.from_numpy(roi88.extract_roi(Path(sys.argv[1]) / (key + ".mpg")))[
                None
            ]
            roi = (clock() - t) * 1000
            for name in NAMES[j % 3 :] + NAMES[: j % 3]:
                t = clock()
                z = forward(name, nets[name], x)[0].numpy()
                mid = clock()
                g.decode(z)
                end = clock()
                if j >= 2:
                    w.writerow(
                        [
                            key,
                            name,
                            *[times[p] for p in parts],
                            roi - sum(times.values()),
                            1000 * (mid - t),
                            1000 * (end - mid),
                            roi + 1000 * (end - t),
                        ]
                    )


if __name__ == "__main__":
    main()
