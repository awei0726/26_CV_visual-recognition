"""Train and evaluate the 75-frame StudentC-TF4 with offline triple KD."""
import argparse
import copy
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from student.tf4 import StudentCTripleKD
from student.student_d import ROOT, VOCAB, normalize_per_clip
from student.tf4_loss import FrameLevelCTCKDLoss
from student.tf4_utils import (
    lr_cosine, read_jsonl, save_atomic, _score_preds, compute_att_kd_loss,
    compute_feat_kd_loss, update_ema, beam_decode_batch, build_att_targets,
    score_hyps_att_and_ctc, build_slot_vocab, GridCorrector, BatchedViterbi,
    greedy_decode_batch,
)

PARAM_CAP = 3_200_000
EXPECTED_INFER_PARAMS = 3_152_115
TEACHER_PARAMS = 52_494_610

DEFAULT_GRID_ROI_DIR = ROOT / "data/grid_68pt"
DEFAULT_LG_ROI_DIR = ROOT / "data/lombard_68pt"
DEFAULT_KD_DIR = ROOT / "data/tf4_kd"
DEFAULT_OUT_DIR = ROOT / "models/runs/tf4"


def augment_clip_strong_88(video01: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact Phase 1 augment_clip_strong scaled proportionally to 88x88 (cutout 11..22px vs 8..16px at 64x64)."""
    bsz, t_len, _, h, w = video01.shape
    device = video01.device

    def unif(lo, hi, shape=(bsz,)):
        return torch.empty(shape, device=device).uniform_(lo, hi)

    # 1. Random gamma before per-clip z-score
    gamma = unif(0.75, 1.35)[:, None, None, None, None]
    x = video01.clamp(1e-4, 1.0).pow(gamma)
    x = normalize_per_clip(x, mask)

    # 2. Spatial affine (consistent across all frames in clip)
    clips = x.squeeze(2)  # [B, T, H, W]
    angle = unif(-0.10, 0.10)
    scale = unif(0.88, 1.12)
    flip = unif(0.0, 1.0).ge(0.5).float() * 2.0 - 1.0
    c, s = scale * angle.cos(), scale * angle.sin()
    theta = torch.stack(
        [flip * c, -s, unif(-0.08, 0.08), flip * s, c, unif(-0.08, 0.08)],
        dim=1,
    ).reshape(bsz, 2, 3)
    grid = F.affine_grid(theta, clips.shape, align_corners=False)
    clips = F.grid_sample(clips, grid, padding_mode="border", align_corners=False)

    # 3. Mild gain/bias/noise after z-score
    clips = clips * unif(0.85, 1.15)[:, None, None, None] + unif(-0.15, 0.15)[:, None, None, None]
    noise_mask = (unif(0.0, 1.0) < 0.30).float()[:, None, None, None]
    clips = clips + noise_mask * torch.randn_like(clips) * 0.05

    # 4. Spatial Cutout (p=0.5, 1-2 rects scaled cleanly for 88x88: 11..22px = exact 12.5%..25% of H/W)
    min_c = max(8, int(round(h * 0.125)))   # 11 px at 88
    max_c = max(16, int(round(h * 0.25)))   # 22 px at 88
    for b in range(bsz):
        if random.random() < 0.5:
            for _ in range(random.randint(1, 2)):
                ch = random.randint(min_c, max_c)
                cw = random.randint(min_c, max_c)
                y0 = random.randint(0, h - ch)
                x0 = random.randint(0, w - cw)
                clips[b, :, y0 : y0 + ch, x0 : x0 + cw] = 0.0

    # 5. Adaptive Time Masking (p=0.6, 1-2 spans of 4%..12% length)
    lengths = mask.sum(dim=1).tolist()
    for b in range(bsz):
        tl = int(lengths[b])
        if tl >= 12 and random.random() < 0.6:
            for _ in range(random.randint(1, 2)):
                span = max(2, int(tl * random.uniform(0.04, 0.12)))
                t0 = random.randint(0, max(0, tl - span))
                clips[b, t0 : t0 + span] = 0.0

    return clips.clamp_(-4.0, 4.0).masked_fill_(~mask[:, :, None, None], 0.0).unsqueeze(2)


def resolve_roi_path(roi_root: Path, clip_id: str) -> Path:
    spk, stem = clip_id.split("/", 1)
    for cand in (roi_root / spk / f"{stem}.npy", roi_root / "roi88" / spk / f"{stem}.npy"):
        if cand.is_file():
            return cand
    return roi_root / spk / f"{stem}.npy"


class StudentCStreamDataset(Dataset):
    """RAM-safe NVMe streaming dataset reading 88x88 uint8 ROIs + L12 H_T & ctc_logits from data/tf4_kd."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        frames = torch.from_numpy(np.load(r["roi_path"], allow_pickle=False))  # [T, 88, 88] uint8
        kd_obj = torch.load(r["kd_path"], map_location="cpu", weights_only=True)
        feat_t = kd_obj["L12"] if "L12" in kd_obj else kd_obj["feats"]
        ctc_t = kd_obj["ctc_logits"] if "ctc_logits" in kd_obj else kd_obj["logits"]
        t_len = frames.shape[0]
        assert t_len == feat_t.shape[0] == ctc_t.shape[0], (
            f"Length mismatch for {r['id']}: roi={t_len}, L12={feat_t.shape[0]}, ctc={ctc_t.shape[0]}"
        )
        targets = torch.tensor(r["targets"], dtype=torch.long)
        return r["id"], frames, targets, feat_t.half(), ctc_t.half()


def collate_student_c(batch):
    clip_ids, vids, targets, feat_ts, ctc_ts = zip(*batch)
    lengths = torch.tensor([v.shape[0] for v in vids], dtype=torch.long)
    max_t = int(lengths.max().item())
    # Quantize pad length to multiples of 8 (56,64,72,80,88,96) to prevent Windows CUDA allocator fragmentation
    pad_t = ((max_t + 7) // 8) * 8
    bsz = len(vids)
    h, w = vids[0].shape[1], vids[0].shape[2]

    video_u8 = torch.zeros((bsz, pad_t, h, w), dtype=torch.uint8)
    feat_t = torch.zeros((bsz, pad_t, feat_ts[0].shape[-1]), dtype=torch.float16)
    ctc_t = torch.zeros((bsz, pad_t, ctc_ts[0].shape[-1]), dtype=torch.float16)
    for i in range(bsz):
        tl = vids[i].shape[0]
        video_u8[i, :tl] = vids[i]
        feat_t[i, :tl] = feat_ts[i]
        ctc_t[i, :tl] = ctc_ts[i]

    mask = torch.arange(pad_t)[None, :] < lengths[:, None]
    targets_cat = torch.cat(targets)
    tlen = torch.tensor([len(y) for y in targets], dtype=torch.long)
    return clip_ids, video_u8, lengths, targets_cat, tlen, mask, feat_t, ctc_t


class LengthBucketBatchSampler(Sampler):
    def __init__(self, epoch_indices, item_lengths, batch_size: int, seed: int = 42):
        self.epoch_indices = list(epoch_indices)
        self.item_lengths = item_lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 9973)
        keyed = [(self.item_lengths[i] + rng.uniform(-1.5, 1.5), rng.random(), i) for i in self.epoch_indices]
        keyed.sort(key=lambda x: (x[0], x[1]))
        ordered = [x[2] for x in keyed]
        batches = [ordered[s : s + self.batch_size] for s in range(0, len(ordered), self.batch_size)]
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return (len(self.epoch_indices) + self.batch_size - 1) // self.batch_size


def build_eval_batches_cpu_uint8(rows, roi_root: Path, batch_size: int = 32):
    t0 = time.perf_counter()
    frames_list = [torch.from_numpy(np.load(resolve_roi_path(roi_root, r["id"]), allow_pickle=False)) for r in rows]
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[int(frames_list[i].shape[0])].append(i)
    batches = []
    for idxs in groups.values():
        for start in range(0, len(idxs), batch_size):
            sub = idxs[start : start + batch_size]
            vid_u8 = torch.stack([frames_list[i] for i in sub])
            refs = [rows[i]["text"] for i in sub]
            spks = [rows[i].get("speaker") or rows[i]["id"].split("/")[0].split("_")[0] for i in sub]
            batches.append((vid_u8, refs, spks))
    mb = sum(b[0].numel() for b in batches) / (1024 * 1024)
    print(f"Loaded {len(rows)} eval clips (CPU uint8 {mb:.0f} MB, {batches[0][0].shape[-2]}x{batches[0][0].shape[-1]}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return batches


@torch.inference_mode()
def evaluate_strict_0shot_stream(tag: str, model: StudentCTripleKD, eval_batches, viterbi: BatchedViterbi, slots_sets):
    t0 = time.perf_counter()
    model.eval()
    all_refs, all_spks = [], []
    preds = {k: [] for k in ("att_greedy", "att_beam5", "att_tta_beam5", "ctc_viterbi", "ctc_tta", "hybrid_tta")}

    for vid_u8, refs, spks in eval_batches:
        all_refs.extend(refs)
        all_spks.extend(spks)
        video01 = vid_u8.cuda(non_blocking=True).unsqueeze(2).float().div_(255.0)
        mask = torch.ones((video01.size(0), video01.size(1)), dtype=torch.bool, device="cuda")
        video = normalize_per_clip(video01, mask)
        mem_pad = ~mask
        in_lens = mask.sum(dim=1).long()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc1 = model.encoder.encode(video, mask)
            enc2 = model.encoder.encode(torch.flip(video, dims=[-1]), mask)
            ctc1 = model.encoder.ctc_head(enc1)
            ctc2 = model.encoder.ctc_head(enc2)
            mem1 = model.decoder.project_memory(enc1)
            mem2 = model.decoder.project_memory(enc2)

        lp1 = ctc1.float().log_softmax(-1)
        lp2 = ctc2.float().log_softmax(-1)
        lp_tta = torch.logaddexp(lp1, lp2) - math.log(2.0)

        v_ctc = viterbi.decode(lp1)
        t_ctc = viterbi.decode(lp_tta)
        preds["ctc_viterbi"].extend(v_ctc)
        preds["ctc_tta"].extend(t_ctc)

        preds["att_greedy"].extend(greedy_decode_batch(model.decoder, mem1, mem_pad))
        b1_txt, _ = beam_decode_batch(model.decoder, mem1, mem_pad, mem_flip=None, beam_size=5)
        b_tta_txt, b_tta_hyps = beam_decode_batch(model.decoder, mem1, mem_pad, mem_flip=mem2, beam_size=5)
        preds["att_beam5"].extend(b1_txt)
        preds["att_tta_beam5"].extend(b_tta_txt)

        cand_lists = []
        for hyps_b, ctc_txt in zip(b_tta_hyps, t_ctc, strict=True):
            seen = set()
            cands = []
            for seq, _ in hyps_b:
                key = tuple(seq)
                if key not in seen:
                    seen.add(key)
                    cands.append(seq)
            ctc_seq = VOCAB.encode_text(ctc_txt)
            if tuple(ctc_seq) not in seen:
                cands.append(ctc_seq)
            cand_lists.append(cands)
        preds["hybrid_tta"].extend(
            score_hyps_att_and_ctc(model.decoder, mem1, mem2, mem_pad, lp_tta, in_lens, cand_lists, ctc_weight=0.25)
        )

    dt = time.perf_counter() - t0
    row = {"run": tag}
    for mode, plist in preds.items():
        m = _score_preds(plist, all_refs, all_spks, slots_sets)
        for k, v in m.items():
            row[f"{mode}_{k}"] = v

    print(
        f">>> [{tag:22s}] ({dt:.1f}s) STRICT 0-SHOT GRID(4000):\n"
        f"    AttGreedy={row['att_greedy_wer']:5.2f}% (V6={row['att_greedy_valid6_pct']:5.1f}%) | "
        f"AttBeam5={row['att_beam5_wer']:5.2f}% (Let={row['att_beam5_letter_acc']:5.2f}%) | "
        f"AttTTA={row['att_tta_beam5_wer']:5.2f}% (CER={row['att_tta_beam5_cer']:4.2f}%, Let={row['att_tta_beam5_letter_acc']:5.2f}%)\n"
        f"    HybridTTA={row['hybrid_tta_wer']:5.2f}% (CER={row['hybrid_tta_cer']:4.2f}%, Let={row['hybrid_tta_letter_acc']:5.2f}%, Pre={row['hybrid_tta_prep_acc']:5.1f}%) | "
        f"CTC_Vit={row['ctc_viterbi_wer']:5.2f}% / TTA={row['ctc_tta_wer']:5.2f}% (Let={row['ctc_tta_letter_acc']:5.2f}%)\n"
        f"    Per-spk(CTC_TTA): s1={row['ctc_tta_wer_s1']:5.2f}% | s2={row['ctc_tta_wer_s2']:5.2f}% | "
        f"s20={row['ctc_tta_wer_s20']:5.2f}% | s22={row['ctc_tta_wer_s22']:5.2f}%",
        flush=True,
    )
    return row


@torch.no_grad()
def refresh_bn_on_train_t75(model: StudentCTripleKD, records, rng: random.Random, n_batches: int = 120, batch_size: int = 32):
    """Refresh EMA BatchNorm stats strictly using equal-length T=75 CLEAN TRAINING clips (zero test data!)."""
    model.eval()
    orig_mom = {}
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            orig_mom[m] = m.momentum if m.momentum is not None else 0.1
            m.reset_running_stats()
            m.momentum = None
            m.train()

    eq_indices = [i for i, r in enumerate(records) if r["id"].startswith("grid::") and int(r["length"]) == 75]
    picks = rng.sample(eq_indices, min(len(eq_indices), n_batches * batch_size))
    for s in range(0, len(picks), batch_size):
        sub = [records[i] for i in picks[s : s + batch_size]]
        vids = [torch.from_numpy(np.load(r["roi_path"], allow_pickle=False)) for r in sub]
        if len({v.shape[0] for v in vids}) != 1:
            continue
        vid01 = torch.stack(vids).cuda(non_blocking=True).unsqueeze(2).float().div_(255.0)
        mask = torch.ones((vid01.size(0), vid01.size(1)), dtype=torch.bool, device="cuda")
        video = normalize_per_clip(vid01, mask)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model.encoder.encode(video, mask)

    for m, mom in orig_mom.items():
        m.momentum = mom
    model.eval()


def dry_run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StudentCTripleKD(num_tf_layers=4, dropout=0.15).to(device)
    pb = model.param_breakdown()
    print("[DRY-RUN] StudentC-TF4 (88x88, 75f ablation) param breakdown:")
    for k, v in pb.items():
        print(f"  {k:22s}: {v:>10,} ({v/1e6:.3f}M)")
    assert pb["inference_total"] == EXPECTED_INFER_PARAMS, (
        f"Expected exact {EXPECTED_INFER_PARAMS:,}, got {pb['inference_total']:,}"
    )
    assert pb["inference_total"] <= PARAM_CAP

    vid01 = torch.rand(4, 75, 1, 88, 88, device=device)
    mask = torch.ones(4, 75, dtype=torch.bool, device=device)
    mask[3, 58:] = False
    aug = augment_clip_strong_88(vid01, mask)
    tgt_in = torch.full((4, 18), VOCAB.eos_id, dtype=torch.long, device=device)
    tgt_out = torch.randint(4, 30, (4, 18), dtype=torch.long, device=device)
    tgt_pad = torch.zeros(4, 18, dtype=torch.bool, device=device)
    att_t = torch.randn(4, 18, VOCAB.vocab_size, device=device)
    ctc_t = torch.randn(4, 75, VOCAB.vocab_size, device=device)
    feat_t = torch.randn(4, 75, 256, device=device)
    targets = torch.randint(4, 30, (4 * 12,), device=device)
    tlen = torch.full((4,), 12, dtype=torch.long)
    lens = mask.sum(dim=1).long().cpu()

    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctc, att, feat = model(aug, mask, tgt_in, tgt_pad)
    else:
        ctc, att, feat = model(aug, mask, tgt_in, tgt_pad)
    assert ctc.shape == (4, 75, 41) and att.shape == (4, 18, 41) and feat.shape == (4, 75, 256)

    att_loss, _, _ = compute_att_kd_loss(att.float(), att_t, tgt_out, temp=2.0)
    ctc_kd_fn = FrameLevelCTCKDLoss(mode="kd", kd_weight=0.3, temperature=2.0)
    ctc_loss, _ = ctc_kd_fn(ctc.float(), targets, lens, tlen, mask, ctc_t)
    feat_loss = compute_feat_kd_loss(feat.float(), feat_t, mask)
    loss = 0.50 * att_loss + 0.30 * ctc_loss + 0.50 * feat_loss
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(
        f"[DRY-RUN] PASSED! Exact StudentC-TF4 infer={pb['inference_total']:,} "
        f"({pb['inference_total']/1e6:.3f}M, {100.0*pb['inference_total']/TEACHER_PARAMS:.2f}% Teacher) | "
        f"88x88 shapes OK | loss={loss.item():.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--grid-roi-dir", type=Path, default=DEFAULT_GRID_ROI_DIR)
    parser.add_argument("--lg-roi-dir", type=Path, default=DEFAULT_LG_ROI_DIR)
    parser.add_argument("--kd-dir", type=Path, default=DEFAULT_KD_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--mem-frac", type=float, default=0.82)
    parser.add_argument("--eval-epochs", type=str, default="10,15,22,30")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lg-repeat", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--stop-after", type=int, help="Pause after this epoch without shortening the LR schedule")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
        return

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 75-frame FaceMesh manifests & enforce strict ZERO leakage
    grid_train_rows = read_jsonl(args.grid_roi_dir / "train.jsonl")
    grid_test_rows = read_jsonl(args.grid_roi_dir / "test.jsonl")
    lg_raw = read_jsonl(args.lg_roi_dir / "all.jsonl")
    seen_lg, lg_all_rows = set(), []
    for r in lg_raw:
        if r["id"] not in seen_lg:
            seen_lg.add(r["id"])
            lg_all_rows.append(r)

    test_ids = {r["id"] for r in grid_test_rows}
    assert test_ids.isdisjoint({r["id"] for r in grid_train_rows}), "LEAKAGE: test_ids intersect GRID train!"
    assert test_ids.isdisjoint({r["id"] for r in lg_all_rows}), "LEAKAGE: test_ids intersect Lombard!"
    test_spks = {r["id"].split("/")[0] for r in grid_test_rows}
    train_spks = {r["id"].split("/")[0] for r in grid_train_rows}
    assert test_spks.isdisjoint(train_spks), f"SPEAKER LEAKAGE: {test_spks & train_spks}"

    slots, _ = build_slot_vocab(grid_train_rows)
    slots_sets = [set(s) for s in slots]
    viterbi = BatchedViterbi(GridCorrector(slots))

    # 2. Load compact single-file Teacher Att-Decoder soft logits (~78 MB)
    att_path = args.kd_dir / "att_logits_fp16.pt"
    print(f"Loading Att-KD cache: {att_path}", flush=True)
    raw_att = torch.load(att_path, map_location="cpu", weights_only=True)
    att_lookup = {}
    for k, v in raw_att["grid"].items():
        att_lookup[f"grid::{k}"] = v
    for k, v in raw_att["lombard"].items():
        att_lookup[f"lg::{k}"] = v
    del raw_att

    # 3. Build NVMe streaming records
    records = []
    for r in grid_train_rows:
        spk, stem = r["id"].split("/", 1)
        records.append(
            {
                "id": f"grid::{r['id']}",
                "roi_path": str(resolve_roi_path(args.grid_roi_dir, r["id"])),
                "kd_path": str(args.kd_dir / "grid" / spk / f"{stem}.pt"),
                "targets": VOCAB.encode_text(r["text"]),
                "length": int(r["length"]),
            }
        )
    n_grid = len(records)
    for r in lg_all_rows:
        spk, stem = r["id"].split("/", 1)
        records.append(
            {
                "id": f"lg::{r['id']}",
                "roi_path": str(resolve_roi_path(args.lg_roi_dir, r["id"])),
                "kd_path": str(args.kd_dir / "lombard" / spk / f"{stem}.pt"),
                "targets": VOCAB.encode_text(r["text"]),
                "length": int(r["length"]),
            }
        )
    n_lg = len(lg_all_rows)
    for idx in range(len(records)):
        assert Path(records[idx]["roi_path"]).is_file(), f"Missing ROI: {records[idx]['roi_path']}"
        assert Path(records[idx]["kd_path"]).is_file(), f"Missing KD cache: {records[idx]['kd_path']}"
        assert records[idx]["id"] in att_lookup, f"Missing att_logits for {records[idx]['id']}"

    item_lengths = [r["length"] for r in records]
    epoch_indices = list(range(n_grid)) + [n_grid + i for _ in range(args.lg_repeat) for i in range(n_lg)]
    n_epoch = len(epoch_indices)
    print(f"StudentC-TF4 (75f 88x88) Train Pool: GRID={n_grid} + {args.lg_repeat}x Lombard={n_lg} -> {n_epoch} clips/epoch", flush=True)

    eval_batches = build_eval_batches_cpu_uint8(grid_test_rows, args.grid_roi_dir, batch_size=32)

    ds = StudentCStreamDataset(records)
    sampler = LengthBucketBatchSampler(epoch_indices, item_lengths, batch_size=args.batch_size, seed=42)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
        collate_fn=collate_student_c,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    rng = random.Random(42)

    model = StudentCTripleKD(num_tf_layers=4, dropout=0.15).cuda()
    pb = model.param_breakdown()
    assert pb["inference_total"] == EXPECTED_INFER_PARAMS, f"Unexpected param count: {pb['inference_total']}"
    assert pb["inference_total"] <= PARAM_CAP
    print(
        f"StudentC-TF4 (88x88, 75f): Inference={pb['inference_total']:,} ({pb['inference_total']/1e6:.3f}M, "
        f"{100.0*pb['inference_total']/TEACHER_PARAMS:.2f}% Teacher) | TrainOnlyProj={pb['train_only_feat_proj']:,} | "
        f"bs={args.batch_size} x accum={args.grad_accum} (eff={args.batch_size*args.grad_accum})",
        flush=True,
    )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ctc_kd_fn = FrameLevelCTCKDLoss(mode="kd", kd_weight=0.3, temperature=2.0)
    grad_accum = max(1, args.grad_accum)
    micro_per_ep = len(sampler)
    opt_steps_per_ep = math.ceil(micro_per_ep / grad_accum)
    total_steps = opt_steps_per_ep * args.epochs
    warmup_steps = opt_steps_per_ep * 3

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)

    start_ep = 1
    history = []
    summary_rows = []
    latest_path = args.out_dir / "latest.pt"
    resume_path = args.resume_ckpt if args.resume_ckpt is not None else (latest_path if args.resume else None)
    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        if "ema_model" in ck:
            ema_model.load_state_dict(ck["ema_model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            for pg in opt.param_groups:
                pg["initial_lr"] = args.lr
        start_ep = args.start_epoch if args.start_epoch > 0 else (int(ck["epoch"]) + 1)
        history = [h for h in ck.get("history", []) if int(h.get("epoch", 0)) < start_ep]
        summary_rows = list(ck.get("summary_rows", []))
        completed_opt_steps = (start_ep - 1) * opt_steps_per_ep
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: lr_cosine(s, warmup_steps, total_steps, min_ratio=0.015),
            last_epoch=completed_opt_steps - 1,
        )
        print(
            f"Resumed from {resume_path} -> starting Epoch {start_ep}/{args.epochs} "
            f"(preserved {len(history)} history rows, {len(summary_rows)} eval rows, smooth cosine LR={opt.param_groups[0]['lr']:.2e})",
            flush=True,
        )
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda s: lr_cosine(s, warmup_steps, total_steps, min_ratio=0.015)
        )

    eval_epochs = {int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()}
    eval_epochs.add(args.epochs)
    csv_path = args.out_dir / "summary.csv"
    hist_path = args.out_dir / "history.json"

    def flush_csv():
        if not summary_rows:
            return
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        sampler.set_epoch(ep)

        lsum = asum = acesum = aklsum = csum = ksum = fsum = 0.0
        skipped_steps = 0
        ema_initialized = (ep > 10)
        opt.zero_grad(set_to_none=True)

        for mb_idx, (clip_ids, video_u8, lengths, targets, tlen, mask, feat_t, ctc_t) in enumerate(loader):
            video01 = video_u8.cuda(non_blocking=True).unsqueeze(2).float().div_(255.0)
            mask = mask.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            feat_t = feat_t.cuda(non_blocking=True).float()
            ctc_t = ctc_t.cuda(non_blocking=True).float()
            att_t = torch.nn.utils.rnn.pad_sequence(
                [att_lookup[cid] for cid in clip_ids], batch_first=True
            ).cuda(non_blocking=True).float()

            video = augment_clip_strong_88(video01, mask)
            tgt_in, tgt_out, tgt_pad = build_att_targets(targets, tlen, video.device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctc_logits, att_logits, feat_pred = model(video, mask, tgt_in, tgt_pad_mask=tgt_pad)

            att_loss, att_ce, att_kl = compute_att_kd_loss(att_logits.float(), att_t, tgt_out, temp=2.0)
            ctc_kd_loss, stats = ctc_kd_fn(ctc_logits.float(), targets, lengths, tlen, mask, ctc_t)
            feat_loss = compute_feat_kd_loss(feat_pred.float(), feat_t, mask)

            loss = 0.50 * att_loss + 0.30 * ctc_kd_loss + 0.50 * feat_loss

            win_start = (mb_idx // grad_accum) * grad_accum
            win_len = min(grad_accum, micro_per_ep - win_start)
            (loss / float(win_len)).backward()

            bs_cur = len(clip_ids)
            lsum += float(loss.item()) * bs_cur
            asum += float(att_loss.item()) * bs_cur
            acesum += att_ce * bs_cur
            aklsum += att_kl * bs_cur
            csum += stats["ctc_loss"] * bs_cur
            ksum += stats["kd_loss"] * bs_cur
            fsum += float(feat_loss.item()) * bs_cur

            is_step = ((mb_idx + 1) % grad_accum == 0) or ((mb_idx + 1) == micro_per_ep)
            if is_step:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                if not torch.isfinite(gn):
                    skipped_steps += 1
                    print(f"[WARN] Ep {ep:02d} non-finite grad norm ({gn}); skipping step ({skipped_steps} total).", flush=True)
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    continue
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()

                if ep >= 10:
                    if not ema_initialized:
                        ema_model.load_state_dict(model.state_dict())
                        ema_initialized = True
                    else:
                        update_ema(ema_model, model, decay=0.9985)

        dt = time.perf_counter() - t0
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
        rec = {
            "epoch": ep,
            "loss": round(lsum / n_epoch, 4),
            "att_loss": round(asum / n_epoch, 4),
            "att_ce": round(acesum / n_epoch, 4),
            "att_kl": round(aklsum / n_epoch, 4),
            "ctc_loss": round(csum / n_epoch, 4),
            "ctc_kd": round(ksum / n_epoch, 4),
            "feat_kd": round(fsum / n_epoch, 4),
            "lr": opt.param_groups[0]["lr"],
            "sec": round(dt, 1),
            "peak_vram_gb": round(peak_res_gb, 2),
        }
        history.append(rec)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"[StudentC_88_75f] Ep {ep:02d}/{args.epochs} | loss={rec['loss']:.4f} "
            f"(att={rec['att_loss']:.3f}[ce={rec['att_ce']:.3f},kl={rec['att_kl']:.3f}], "
            f"ctc={rec['ctc_loss']:.3f}, feat={rec['feat_kd']:.3f}) | lr={rec['lr']:.1e} | "
            f"{dt:.1f}s | VRAM={peak_alloc_gb:.2f}/{peak_res_gb:.2f}GB",
            flush=True,
        )

        save_atomic(
            {
                "arch": "StudentC_TF4_88_75f",
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "params": pb,
                "history": history,
                "summary_rows": summary_rows,
            },
            latest_path,
        )

        if ep in eval_epochs:
            save_atomic(
                {"arch": "StudentC_TF4_88_75f", "model": model.state_dict(), "epoch": ep, "params": pb},
                args.out_dir / f"epoch_{ep}.pt",
            )
            summary_rows.append(
                evaluate_strict_0shot_stream(f"StudentC_88_ep{ep}", model, eval_batches, viterbi, slots_sets)
            )
            flush_csv()
        if args.stop_after == ep and ep < args.epochs:
            print(f"Paused after epoch {ep}. Resume from {latest_path}")
            return

    save_atomic(
        {"arch": "StudentC_TF4_88_75f", "model": model.state_dict(), "epoch": args.epochs, "params": pb},
        args.out_dir / "final.pt",
    )

    refresh_bn_on_train_t75(ema_model, records, rng, n_batches=120, batch_size=32)
    save_atomic(
        {"arch": "StudentC_TF4_88_75f", "model": ema_model.state_dict(), "epoch": args.epochs, "params": pb, "ema": True},
        args.out_dir / "final_ema.pt",
    )
    summary_rows.append(
        evaluate_strict_0shot_stream(f"StudentC_88_EMA_ep{args.epochs}", ema_model, eval_batches, viterbi, slots_sets)
    )
    flush_csv()
    print(f"\nStudentC-TF4 (88x88, 75f) ablation complete! Results saved to {csv_path}", flush=True)


if __name__ == "__main__":
    main()
