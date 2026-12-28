"""Run from repo root with python -m analysis.measure ROI_DIR."""

import argparse
import csv
import time
from pathlib import Path
import torch
import numpy as np
from student.tf4 import StudentCTripleKD
from student.student_d import StudentDALBERTConformer, normalize_per_clip
from student.tf4_utils import GridCorrector, build_slot_vocab, read_jsonl
from pipelines.model import AVSR
from extract_tf4 import forward_teacher_multilayer

OUT = Path(__file__).parent
NAMES = ["Teacher", "TF4", "D"]


def load(name, device):
    if name == "Teacher":
        path = "models/GRID_V_WER4.8/"
        net = AVSR(
            "video", path + "model.pth", path + "model.json", device=device
        ).model
    else:
        net = (
            StudentCTripleKD()
            if name == "TF4"
            else StudentDALBERTConformer(include_train_heads=False)
        )
        path = "models/" + ("tf4" if name == "TF4" else "student_d") + "/final.pt"
        net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["model"]
        )
    return net.to(device).eval()


def forward(name, m, x):
    x = x.float() / 255
    mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
    if name == "Teacher":
        return forward_teacher_multilayer(
            m, ((x - 0.421) / 0.165)[:, None], mask[:, None]
        )[-1]
    return m.encoder(normalize_per_clip(x[:, :, None], mask), mask)


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("roi", type=Path)
    parser.add_argument("--bench", choices=NAMES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = read_jsonl(Path("data/tf4/grid_test.jsonl"))
    slots = build_slot_vocab(read_jsonl(Path("data/tf4/grid_train.jsonl")))[0]
    grammar = GridCorrector(slots)

    def clip(r):
        a = np.load(args.roi / (r["id"] + ".npy"))
        assert a.shape == (r["length"], 88, 88) and a.dtype == np.uint8
        return a

    if args.bench:
        name = args.bench
        m = load(name, "cpu")
        inputs = torch.from_numpy(
            np.stack([clip(r) for r in rows if r["length"] == 75][:120])
        )
        import psutil
        from torch.utils.flop_counter import FlopCounterMode

        process = psutil.Process()
        times = []
        for x in inputs:
            start = time.perf_counter()
            z = forward(name, m, x[None])[0].numpy()
            mid = time.perf_counter()
            grammar.decode(z)
            times.append([(mid - start) * 1000, (time.perf_counter() - start) * 1000])
        np.savetxt(
            OUT / (name + "_ms.csv"),
            times[20:],
            delimiter=",",
            header="forward,total",
            comments="",
            fmt="%.4f",
        )
        peak = process.memory_info().peak_wset / 2**20
        with FlopCounterMode(display=False) as counter:
            forward(name, m, inputs[:1])
        with open(OUT / (name + "_resources.csv"), "w") as f:
            print("peak_process_MiB,counted_GFLOP", file=f)
            print(peak, counter.get_total_flops() / 1e9, sep=",", file=f)
        print(name, np.percentile(times[20:], [50, 95], axis=0))
        return
    from student.tf4_utils import BatchedViterbi

    decode = BatchedViterbi(grammar)
    nets = {n: load(n, "cuda:0") for n in NAMES}
    with open(OUT / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "ref", *NAMES])
        for length in sorted(set(r["length"] for r in rows)):
            group = [r for r in rows if r["length"] == length]
            for i in range(0, len(group), 16):
                batch = group[i : i + 16]
                x = torch.from_numpy(np.stack(list(map(clip, batch)))).cuda()
                preds = []
                for n, m in nets.items():
                    with torch.autocast(
                        "cuda",
                        dtype=torch.float16 if n == "Teacher" else torch.bfloat16,
                    ):
                        z = forward(n, m, x)
                    preds.append(decode.decode(z.float().contiguous()))
                for r, *texts in zip(batch, *preds, strict=True):
                    writer.writerow([r["id"], r["text"], *texts])
                if i % 400 == 0:
                    print(length, i, flush=True)


if __name__ == "__main__":
    run()
