"""Run with python -m analysis.p0.features ROI_DIR."""

from pathlib import Path
import csv
import sys
from collections import defaultdict
import numpy as np
import torch
from analysis.measure import (
    load,
    NAMES,
    forward_teacher_multilayer,
    normalize_per_clip,
    read_jsonl,
)


@torch.inference_mode()
def main():
    rng = np.random.default_rng(42)
    cells = defaultdict(list)
    for r in read_jsonl(Path("data/tf4/grid_test.jsonl")):
        if r["length"] == 75:
            cells[(r["id"].split("/")[0], r["text"].split()[3])].append(r["id"])
    assert len(cells) == 100
    selected = [
        (str(i), s, letter_ids)
        for (s, letter_ids), v in sorted(cells.items())
        for i in rng.choice(v, 20, replace=False)
    ]
    rng.shuffle(selected)
    with Path(__file__).with_name("selection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "speaker", "letter"])
        w.writerows(selected)
    nets = [load(n, "cuda:0") for n in NAMES]
    out = defaultdict(list)
    for start in range(0, len(selected), 16):
        x = (
            torch.from_numpy(
                np.stack(
                    [
                        np.load(Path(sys.argv[1]) / (i + ".npy"))
                        for i, _, _ in selected[start : start + 16]
                    ]
                )
            )
            .cuda()
            .float()
            / 255
        )
        b, t = x.shape[:2]
        mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
        teacher = forward_teacher_multilayer(
            nets[0], ((x - 0.421) / 0.165)[:, None], mask[:, None]
        )[:4]
        v = normalize_per_clip(x[:, :, None], mask)
        e = nets[1].encoder
        h = e.frontend3d(v.transpose(1, 2).contiguous()).transpose(1, 2).flatten(0, 1)
        vis = e.spatial_pool(e.spatial_cnn(h)).view(b, t, -1)
        temporal = e.tcn(vis.transpose(1, 2).contiguous()).transpose(1, 2)
        h = e.pos_enc(temporal)
        c = [vis, temporal]
        for j, layer in enumerate(e.transformer.layers):
            h = layer(h)
            if j == 1:
                c.append(h)
        c.append(e.transformer.norm(h) if e.transformer.norm else h)
        d, dvis, saved = nets[2].encoder.encode(v, mask, return_intermediates=True)
        for name, states in zip(NAMES, [teacher, c, [dvis, saved[2], saved[5], d]]):
            for j, z in enumerate(states):
                out[name + str(j)].append(z.reshape(b, 5, 15, -1).mean(2).cpu().numpy())
        if start % 400 == 0:
            print(start, flush=True)
    Path("output").mkdir(exist_ok=True)
    np.savez("output/p0.npz", **{k: np.concatenate(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
