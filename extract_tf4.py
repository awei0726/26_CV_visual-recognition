"""Rebuild Teacher L12, CTC and attention targets on the training splits only."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from configparser import ConfigParser
from pathlib import Path

import numpy as np
import torch

from espnet.nets.pytorch_backend.transformer.mask import target_mask
from student.student_d import ROOT, VOCAB
from pipelines.model import AVSR

GRID_ROI_ROOT = ROOT / "data/grid_68pt"
LOMBARD_ROI_ROOT = ROOT / "data/lombard_68pt"
OUT_ROOT = ROOT / "data/tf4_kd"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ids_to_text_raw(ids):
    chars = []
    for idx in ids:
        idx = int(idx)
        if idx == VOCAB.eos_id:
            break
        if idx in (VOCAB.blank_id, VOCAB.unk_id):
            continue
        if idx == VOCAB.space_id:
            chars.append(" ")
        elif 0 <= idx < len(VOCAB.char_list):
            chars.append(VOCAB.char_list[idx])
    return "".join(chars).strip()


def load_teacher():
    cfg = ConfigParser()
    cfg.read(str(ROOT / "configs/GRID_V_WER4.8.ini"))
    weight = ROOT / cfg.get("model", "model_path")
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    if digest != "f37817772c6e475c6fa39b27a5df54a7e7050cb7b6f3617a72b39204586a094f":
        raise ValueError(f"Expected GRID_V_WER4.8 model.pth, got SHA-256 {digest}")
    avsr = AVSR("video", str(ROOT / cfg.get("model", "model_path")), str(ROOT / cfg.get("model", "model_conf")), device="cuda:0")
    net = avsr.model.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.inference_mode()
def forward_teacher_multilayer(net, tin: torch.Tensor, mask: torch.Tensor):
    """Single-pass Teacher forward returning (V_T, L4, L8, L12, ctc_logits)."""
    enc = net.encoder
    v_t = enc.frontend(tin)
    xs = enc.embed(v_t)
    l4 = l8 = None
    for idx, layer in enumerate(enc.encoders):
        xs, mask = layer(xs, mask)
        if idx == 3:
            l4 = xs[0] if isinstance(xs, tuple) else xs
        elif idx == 7:
            l8 = xs[0] if isinstance(xs, tuple) else xs
    h = xs[0] if isinstance(xs, tuple) else xs
    if enc.normalize_before:
        h = enc.after_norm(h)
    ctc = net.ctc.ctc_lo(h)
    return v_t, l4, l8, h, ctc


def _is_valid_cache(path: Path, expected_len: int) -> bool:
    if not path.is_file():
        return False
    try:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return (
            isinstance(d, dict)
            and d.get("length") == expected_len
            and d["L12"].shape == (expected_len, 256)
            and d["ctc_logits"].shape == (expected_len, 41)
        )
    except Exception:
        return False


@torch.inference_mode()
def extract_split(net, rows, roi_root: Path, feat_out_dir: Path, att_dict: dict, batch_size: int = 32, label: str = "grid"):
    feat_out_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for r in rows:
        sp, st = r["id"].split("/")
        f_dst = feat_out_dir / sp / f"{st}.pt"
        need_feat = not _is_valid_cache(f_dst, int(r["length"]))
        need_att = r["id"] not in att_dict
        if need_feat or need_att:
            pending.append((r, need_feat, need_att))

    print(f"[{label}] total={len(rows)} | done={len(rows)-len(pending)} | pending={len(pending)}", flush=True)
    if not pending:
        return

    groups = defaultdict(list)
    for item in pending:
        groups[int(item[0]["length"])].append(item)

    t0 = time.perf_counter()
    done = tok_ok = tok_tot = 0

    for length, grp in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        for start in range(0, len(grp), batch_size):
            batch = grp[start : start + batch_size]
            bsz = len(batch)
            b_rows = [it[0] for it in batch]

            clips = []
            for r in b_rows:
                sp, st = r["id"].split("/")
                arr = np.load(roi_root / sp / f"{st}.npy", allow_pickle=False)
                if arr.shape != (length, 88, 88):
                    raise ValueError(f"Bad ROI shape for {r['id']}: {arr.shape} != ({length}, 88, 88)")
                clips.append(torch.from_numpy(arr))

            x = torch.stack(clips).cuda(non_blocking=True).float().div_(255.0)
            tin = ((x - 0.421) / 0.165).unsqueeze(1).contiguous()
            mask = torch.ones(bsz, 1, length, dtype=torch.bool, device="cuda")

            with torch.autocast("cuda", dtype=torch.float16):
                v_t, l4, l8, l12, ctc = forward_teacher_multilayer(net, tin, mask)

            y_seqs = [VOCAB.encode_text(r["text"]) for r in b_rows]
            max_s = max(len(y) for y in y_seqs) + 1
            ys_in = torch.full((bsz, max_s), VOCAB.blank_id, dtype=torch.long)
            ys_out = torch.full((bsz, max_s), -1, dtype=torch.long)
            for i, y in enumerate(y_seqs):
                n = len(y)
                ys_in[i, 0] = VOCAB.eos_id
                ys_in[i, 1 : n + 1] = torch.tensor(y, dtype=torch.long)
                ys_out[i, :n] = torch.tensor(y, dtype=torch.long)
                ys_out[i, n] = VOCAB.eos_id
            ys_in = ys_in.cuda(non_blocking=True)
            ys_out = ys_out.cuda(non_blocking=True)
            ys_mask = target_mask(ys_in, VOCAB.blank_id)

            with torch.autocast("cuda", dtype=torch.float16):
                att_pad, _ = net.decoder(ys_in, ys_mask, l12, mask)

            valid = ys_out != -1
            tok_ok += int((att_pad.argmax(dim=-1)[valid] == ys_out[valid]).sum().item())
            tok_tot += int(valid.sum().item())

            l12_cpu = l12.half().cpu()
            ctc_cpu = ctc.half().cpu()
            att_cpu = att_pad.half().cpu()

            for i, (r, need_feat, need_att) in enumerate(batch):
                if need_feat:
                    sp, st = r["id"].split("/")
                    dst = feat_out_dir / sp / f"{st}.pt"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_suffix(".pt.tmp")
                    torch.save(
                        {
                            "L12": l12_cpu[i].clone(),
                            "ctc_logits": ctc_cpu[i].clone(),
                            "length": length,
                        },
                        tmp,
                    )
                    tmp.replace(dst)
                if need_att:
                    att_dict[r["id"]] = att_cpu[i, : len(y_seqs[i]) + 1].clone()

            done += bsz
            if done % 2000 < batch_size or done == len(pending):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (len(pending) - done) / max(rate, 1e-6)
                print(
                    f"  [{label}] {done}/{len(pending)} ({rate:.1f} vid/s, elapsed {dt:.1f}s, ETA {eta:.1f}s) | "
                    f"Teacher Att TF-Acc={100.0*tok_ok/max(tok_tot,1):.2f}%",
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grid-roi-root", type=Path, default=GRID_ROI_ROOT)
    ap.add_argument("--lombard-roi-root", type=Path, default=LOMBARD_ROI_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    torch.set_num_threads(2)
    grid_train = read_jsonl(args.grid_roi_root / "train.jsonl")
    grid_test = read_jsonl(args.grid_roi_root / "test.jsonl")
    lg_all = read_jsonl(args.lombard_roi_root / "all.jsonl")

    # Strict zero-leakage assertion against Official GRID Unseen Test (s1, s2, s20, s22)
    test_ids = {r["id"] for r in grid_test}
    assert len(grid_train) == 28870 and len(grid_test) == 4000 and len(lg_all) == 5265
    assert test_ids.isdisjoint({r["id"] for r in grid_train}), "Test leaked into GRID train!"
    assert test_ids.isdisjoint({r["id"] for r in lg_all}), "Test leaked into Lombard!"
    print(f"Verified manifests: GRID train={len(grid_train)} | GRID test={len(grid_test)} | Lombard={len(lg_all)} (0 test leakage)", flush=True)

    net = load_teacher()
    dummy = torch.zeros(1, 1, 10, 88, 88, device="cuda")
    dmask = torch.ones(1, 1, 10, dtype=torch.bool, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        v_t, l4, l8, l12, ctc = forward_teacher_multilayer(net, dummy, dmask)
        ref_v = net.encoder(dummy, dmask, extract_resnet_feats=True)
        ref_h, _ = net.encoder(dummy, dmask)
    assert (v_t - ref_v).abs().max().item() < 1e-4, "V_T mismatch!"
    assert (l12 - ref_h).abs().max().item() < 1e-4, "L12 mismatch!"
    print(f"Teacher hook check PASSED: V_T={tuple(v_t.shape)}, L4={tuple(l4.shape)}, L8={tuple(l8.shape)}, L12={tuple(l12.shape)}, ctc={tuple(ctc.shape)}", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    att_path = args.out_root / "att_logits_fp16.pt"
    if att_path.is_file():
        att_bundle = torch.load(att_path, map_location="cpu", weights_only=True)
        att_grid = att_bundle.get("grid", {})
        att_lg = att_bundle.get("lombard", {})
    else:
        att_grid, att_lg = {}, {}

    extract_split(net, lg_all, args.lombard_roi_root, args.out_root / "lombard", att_lg, batch_size=args.batch_size, label="lombard")
    extract_split(net, grid_train, args.grid_roi_root, args.out_root / "grid", att_grid, batch_size=args.batch_size, label="grid")

    assert len(att_grid) == len(grid_train) and len(att_lg) == len(lg_all)
    tmp_att = att_path.with_suffix(".pt.tmp")
    torch.save({"grid": att_grid, "lombard": att_lg}, tmp_att)
    tmp_att.replace(att_path)
    print(f"Saved compact single-file att_logits_fp16.pt ({att_path.stat().st_size/(1024*1024):.1f} MB): grid={len(att_grid)}, lombard={len(att_lg)}", flush=True)


if __name__ == "__main__":
    main()
