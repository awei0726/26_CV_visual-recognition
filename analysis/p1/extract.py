"""Shared logit cache for the three frozen models."""

from pathlib import Path
import csv
import sys
import torch
import torch.nn.functional as F
import numpy as np
from analysis.measure import load, forward, NAMES

P = Path(__file__).parent
cache = Path("output/p1")


def sample():
    rows = list(csv.DictReader((P.parent / "p0/selection.csv").open()))
    cells = {}
    for r in rows:
        cells.setdefault((r["speaker"], r["letter"]), []).append(r["id"])
    ids = np.array([v[:4] for v in cells.values()]).flatten()
    assert len(set(ids)) == 400
    return ids


def variants(x):
    yield "clean", x
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(42))
    for d in (5, 15):
        yield "noise" + str(d), (x + noise * d).clamp(0, 255)
    for d in (64, 32):
        yield (
            "size" + str(d),
            F.interpolate(
                F.interpolate(x, d, mode="area"),
                88,
                mode="bilinear",
                align_corners=False,
            ),
        )
    for d in (4, 8):
        yield "shift" + str(d), F.pad(x, (d, 0, 0, 0), mode="replicate")[..., :88]
    for d in (5, 3):
        y = x.clone()
        y[:, 1::d] = x[:, 0::d][:, : y[:, 1::d].shape[1]]
        yield "repeat" + str(d), y
    yield "dim", x * 0.6
    yield "blur", F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), 7, 1)


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cache.mkdir(exist_ok=True, parents=True)
    ids = sample()
    x = torch.from_numpy(
        np.stack([np.load(Path(sys.argv[1]) / (i + ".npy")) for i in ids])
    ).float()
    nets = {n: load(n, "cuda:0") for n in NAMES}
    for mode, v in variants(x):
        path = cache / (mode + ".npz")
        logits = {}
        for name, m in nets.items():
            with torch.autocast(
                "cuda", dtype=torch.float16 if name == "Teacher" else torch.bfloat16
            ):
                logits[name] = torch.cat(
                    [forward(name, m, a.cuda()).float().cpu() for a in v.split(16)]
                ).numpy()
        np.savez(path, ids=ids, **logits)
        print(mode, flush=True)


if __name__ == "__main__":
    main()
