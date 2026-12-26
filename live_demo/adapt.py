"""CPU inference, incremental Multi-Clip SoftAdaBN, and V4_clean few-shot adaptation."""

import copy
import logging
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval

from student.student_d import VOCAB, normalize_per_clip
from student.tf4_utils import edit_distance

MIN_SHOTS = 3
BLOCK = MIN_SHOTS
REFIT_SCHEDULE = (3, 5, 8, 12, 16, 20)
REPLAY_LIMIT = 40
POISON_CTC_LOSS = 4.0
SHADOW_WINDOW = 5
SHADOW_MIN = 3
ADABN_BLENDS = (0.25, 0.30, 0.35, 0.40, 0.45)
ADABN_CLIPS = len(ADABN_BLENDS)
ADABN_BLEND = ADABN_BLENDS[-1]
ADABN_MIN_FRAMES = 45
LOG = logging.getLogger(__name__)


def _fuse_sequential_conv_bn(root: nn.Module) -> None:
    for seq in list(root.modules()):
        if not isinstance(seq, nn.Sequential):
            continue
        for i in range(len(seq) - 1):
            if isinstance(seq[i], (nn.Conv2d, nn.Conv3d)) and isinstance(
                seq[i + 1], (nn.BatchNorm2d, nn.BatchNorm3d)
            ):
                seq[i] = fuse_conv_bn_eval(seq[i], seq[i + 1])
                seq[i + 1] = nn.Identity()


def optimize_cpu(model):
    """Fold frozen conv/BN pairs once while keeping an unfused visual template for SoftAdaBN."""
    model.cpu().eval().requires_grad_(False)
    # Plain tuple keeps templates out of model._modules / model.state_dict().
    model._visual_template = (
        copy.deepcopy(model.encoder.frontend3d).cpu().eval().requires_grad_(False),
        copy.deepcopy(model.encoder.spatial_cnn).cpu().eval().requires_grad_(False),
    )
    _fuse_sequential_conv_bn(model)
    model.encoder.spatial_cnn.to(memory_format=torch.channels_last)
    model.encoder.frontend3d.to(memory_format=torch.channels_last_3d)
    return model


@torch.no_grad()
def calibrate_visual(model, rois, blend: float = ADABN_BLENDS[0]):
    """Zero-label multi-clip SoftAdaBN on real camera ROIs, re-fused for full CPU speed."""
    template = getattr(model, "_visual_template", None)
    if template is None:
        return None
    if isinstance(rois, np.ndarray):
        rois_list = [rois]
    else:
        rois_list = list(rois)
    valid = [r[-75:] if len(r) > 75 else r for r in rois_list if len(r) >= ADABN_MIN_FRAMES]
    if not valid:
        return None

    f3d = copy.deepcopy(template[0])
    scnn = copy.deepcopy(template[1])
    orig = {}
    for mod in list(f3d.modules()) + list(scnn.modules()):
        if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm3d)) and mod.running_mean is not None:
            orig[id(mod)] = (mod.running_mean.clone(), mod.running_var.clone())
            mod.running_mean.zero_()
            mod.running_var.zero_()
            mod.num_batches_tracked.zero_()
            # Exact cumulative moving average across all K camera clips.
            mod.momentum = None

    f3d.train()
    scnn.train()
    for clip in valid:
        x = torch.from_numpy(clip)[None, :, None].float() / 255.0
        x = normalize_per_clip(x, torch.ones(1, len(clip), dtype=torch.bool))
        h = f3d(x.transpose(1, 2).contiguous())
        b, c, t, height, width = h.shape
        h = h.permute(0, 2, 1, 3, 4).reshape(b * t, c, height, width)
        _ = scnn(h)

    for mod in list(f3d.modules()) + list(scnn.modules()):
        if id(mod) in orig:
            om, ov = orig[id(mod)]
            mod.running_mean.copy_((1.0 - blend) * om + blend * mod.running_mean)
            mod.running_var.copy_((1.0 - blend) * ov + blend * mod.running_var.clamp_min(1e-5))

    f3d.eval().requires_grad_(False)
    scnn.eval().requires_grad_(False)
    _fuse_sequential_conv_bn(f3d)
    _fuse_sequential_conv_bn(scnn)
    f3d.to(memory_format=torch.channels_last_3d)
    scnn.to(memory_format=torch.channels_last)
    return f3d, scnn


@torch.no_grad()
def stage2_features(enc, arr, visual=None):
    """Shared visual stem (frontend3d + spatial_cnn[:3]) over orig + hflip -> [2, T, 128, 6, 6]."""
    f3d, scnn = visual if visual is not None else (enc.frontend3d, enc.spatial_cnn)
    x = torch.from_numpy(arr)[None, :, None].float() / 255.0
    x = torch.cat((x, x.flip(-1)))
    x = normalize_per_clip(x, torch.ones(2, len(arr), dtype=torch.bool))
    x = f3d(x.transpose(1, 2).contiguous())
    b, c, t, height, width = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, height, width)
    x = x.contiguous(memory_format=torch.channels_last)
    s2 = scnn[2](scnn[1](scnn[0](x)))
    return s2.contiguous().view(b, t, s2.shape[1], s2.shape[2], s2.shape[3])


def _apply_vis_head(s2: torch.Tensor, conv: nn.Module, bn: nn.Module, act: nn.Module, pool: nn.Module) -> torch.Tensor:
    b, t, c, hh, ww = s2.shape
    flat = s2.reshape(b * t, c, hh, ww)
    return pool(act(bn(conv(flat)))).view(b, t, -1)


@torch.no_grad()
def visual_features(enc, arr, visual=None):
    """Post-spatial-pool features [2, T, 224] sharing stage2_features."""
    scnn = visual[1] if visual is not None else enc.spatial_cnn
    s2 = stage2_features(enc, arr, visual=visual)
    return _apply_vis_head(s2, scnn[3], scnn[4], scnn[5], enc.spatial_pool)


@torch.no_grad()
def features(enc, arr, visual=None):
    """Full visual + base TCN + positional encoding features [2, T, 224]."""
    pooled = visual_features(enc, arr, visual=visual)
    x = enc.tcn(pooled.transpose(1, 2).contiguous())
    return enc.pos_enc(x.transpose(1, 2).contiguous())


def fit(enc, samples, *, visual=None, lr_scale: float = 1.0, l2_anchor: float = 0.08):
    """V4_clean: adapt private Visual Head (1x1 Conv + SpatialPool) + TCN BN-affine + TF LayerNorms.

    Uses both orig & hflip views per step with cosine LR decay and L2 anchoring.
    Keeps ctc_head strictly frozen and avoids TimeMask/SpeedJitter/Noise (verified #91).
    """
    scnn_src = visual[1] if visual is not None else enc.spatial_cnn
    vis_head = nn.ModuleDict(
        {
            "conv": copy.deepcopy(scnn_src[3]).eval().requires_grad_(True),
            "bn": copy.deepcopy(scnn_src[4]).eval().requires_grad_(False),
            "act": copy.deepcopy(scnn_src[5]),
            "pool": copy.deepcopy(enc.spatial_pool).eval().requires_grad_(True),
        }
    )
    tcn = copy.deepcopy(enc.tcn).eval().requires_grad_(False)
    tf = copy.deepcopy(enc.transformer).eval().requires_grad_(False)

    vis_params = list(vis_head["conv"].parameters()) + list(vis_head["pool"].parameters())
    if isinstance(vis_head["bn"], nn.BatchNorm2d):
        vis_head["bn"].requires_grad_(True)
        vis_params.extend(vis_head["bn"].parameters())

    tcn_params = []
    for blk in tcn:
        for bn_name in ("bn1", "bn2"):
            bn = getattr(blk, bn_name, None)
            if bn is not None:
                bn.requires_grad_(True)
                tcn_params.extend(bn.parameters())

    ln_params = []
    for layer in tf.modules():
        if isinstance(layer, nn.LayerNorm):
            ln_params.extend(layer.requires_grad_(True).parameters())

    all_params = ln_params + tcn_params + vis_params
    anchors = [p.detach().clone() for p in all_params]
    base_lrs = (2.5e-3 * lr_scale, 8.0e-4 * lr_scale, 4.0e-4 * lr_scale)
    opt = torch.optim.AdamW(
        [
            {"params": ln_params, "lr": base_lrs[0]},
            {"params": tcn_params, "lr": base_lrs[1]},
            {"params": vis_params, "lr": base_lrs[2]},
        ],
        weight_decay=0.0,
    )
    rng = torch.Generator().manual_seed(42)
    n = len(samples)
    steps = min(max(16, n * 2), 26)
    bsz = min(n, 5)
    total_numel = max(1, sum(p.numel() for p in all_params))

    for step in range(steps):
        mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for group, blr in zip(opt.param_groups, base_lrs):
            group["lr"] = blr * mult
        idxs = torch.randperm(n, generator=rng)[:bsz].tolist()
        xs, targets, lengths = [], [], []
        for idx in idxs:
            _, s2_feat, tokens = samples[idx][:3]
            for view_i in range(s2_feat.shape[0]):
                xs.append(s2_feat[view_i : view_i + 1])
                targets.extend(tokens)
                lengths.append(len(tokens))
        s2_batch = torch.cat(xs, dim=0)
        pooled = _apply_vis_head(
            s2_batch, vis_head["conv"], vis_head["bn"], vis_head["act"], vis_head["pool"]
        )
        tcn_out = tcn(pooled.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        h = tf(enc.pos_enc(tcn_out))
        # The shared CTC head stays strictly frozen to prevent unseen-letter bias.
        logits = enc.ctc_head(h)
        loss = F.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            torch.tensor(targets, dtype=torch.long),
            torch.full((s2_batch.shape[0],), h.shape[1], dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long),
            blank=VOCAB.blank_id,
            zero_infinity=True,
        )
        if l2_anchor > 0.0:
            reg = sum(((p - a) ** 2).sum() for p, a in zip(all_params, anchors)) / total_numel
            loss = loss + l2_anchor * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True)
        opt.step()

    vis_head.eval().requires_grad_(False)
    tcn.eval().requires_grad_(False)
    tf.eval().requires_grad_(False)
    return vis_head, tcn, tf


def _run_session_update(
    model,
    adabn_rois,
    adabn_blend,
    current_visual,
    samples_snapshot,
    need_fit,
    lr_scale,
    l2_anchor,
):
    """Unified background update: optional SoftAdaBN + Stage-2 re-extraction + V4_clean fit."""
    enc = model.encoder
    visual = current_visual
    reextracted = None
    fit_samples = list(samples_snapshot)

    if adabn_rois:
        cal = calibrate_visual(model, adabn_rois, blend=adabn_blend)
        if cal is not None:
            visual = cal
            reextracted = {}
            refreshed = []
            for lbl, s2_feat, tokens, raw_roi in samples_snapshot:
                if raw_roi is not None:
                    s2_feat = stage2_features(enc, raw_roi, visual=visual)
                    reextracted[lbl] = s2_feat
                refreshed.append((lbl, s2_feat, tokens, raw_roi))
            fit_samples = refreshed

    active = None
    if need_fit and len(fit_samples) >= MIN_SHOTS:
        active = fit(
            enc,
            fit_samples,
            visual=visual,
            lr_scale=lr_scale,
            l2_anchor=l2_anchor,
        )
    return visual, reextracted, active


@dataclass
class Prediction:
    text: str
    base: str
    adapted: bool = False
    adapted_text: str | None = None
    base_ctc_lp: torch.Tensor | None = None
    feature: torch.Tensor | None = None
    raw_roi: np.ndarray | None = None


class Personal:
    """Single-owner session with incremental Multi-Clip SoftAdaBN and V4_clean Few-Shot."""

    def __init__(self, model, grammar, trainer=None, *, enable_adabn: bool = True):
        self.model = model
        self.enc = model.encoder
        self.grammar = grammar
        self.trainer = trainer
        self.enable_adabn = enable_adabn
        # Each sample: (label, s2_feat [2, T, 128, 6, 6], tokens, raw_roi_or_None)
        self.samples = deque(maxlen=REPLAY_LIMIT)
        self.seen = set()
        self.pending: Prediction | None = None
        # active: (vis_head, tcn, tf)
        self.active: tuple[nn.Module, nn.Module, nn.Module] | None = None
        self.future = None
        self._future_fits = False
        self._dirty = False
        self.visual = None
        self.adabn_rois: list[np.ndarray] = []
        self.adabn_calibrated_count = 0
        self.shadow: deque[tuple[int, int]] = deque(maxlen=SHADOW_WINDOW)
        self.use_adapted = True
        self.base_errors_total = 0
        self.base_words_total = 0
        self.last_fit_shots = 0
        self.skipped_poison = 0
        self._gen = 0
        self._future_gen = -1

    @property
    def is_adapted(self) -> bool:
        return self.active is not None and self.use_adapted

    @property
    def shots(self) -> int:
        return len(self.samples)

    @property
    def state(self) -> str:
        if self.future is not None and self._future_fits:
            return "adapting"
        if self.active is not None:
            return "active" if self.use_adapted else "fallback"
        if self.samples:
            return "collecting"
        return "idle"

    def _apply_update_result(self, visual, reextracted, active, target_adabn_n):
        if visual is not None:
            self.visual = visual
            self.adabn_calibrated_count = max(self.adabn_calibrated_count, target_adabn_n)
        if reextracted:
            keep_raw = self.adabn_calibrated_count < ADABN_CLIPS
            updated = deque(maxlen=REPLAY_LIMIT)
            for lbl, s2_feat, tokens, raw_roi in self.samples:
                if lbl in reextracted:
                    s2_feat = reextracted[lbl]
                updated.append((lbl, s2_feat, tokens, raw_roi if keep_raw else None))
            self.samples = updated
        if active is not None:
            self.active = active
            self.shadow.clear()
            self.use_adapted = True

    def poll(self) -> bool:
        """Collect finished background SoftAdaBN/fit job. Returns True if visible state changed."""
        before = (self.state, self.is_adapted, self.adabn_calibrated_count)
        if self.future is not None and self.future.done():
            fut, gen, target_adabn_n = self.future, self._future_gen, self._future_adabn_n
            self.future = None
            self._future_fits = False
            if gen == self._gen:
                try:
                    visual, reextracted, active = fut.result()
                    self._apply_update_result(visual, reextracted, active, target_adabn_n)
                except Exception:
                    LOG.exception("Ignoring a failed session adaptation update")
                if self._dirty:
                    self._dirty = False
                    self._schedule()
        return (self.state, self.is_adapted, self.adabn_calibrated_count) != before

    @torch.no_grad()
    def _decode_from_s2(self, s2, conv, bn, act, pool, tcn, tf):
        pooled = _apply_vis_head(s2, conv, bn, act, pool)
        tcn_out = tcn(pooled.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        logits = self.enc.ctc_head(tf(self.enc.pos_enc(tcn_out)))
        lp = logits.log_softmax(-1)
        scores = (lp.logsumexp(0) - math.log(lp.shape[0])) if lp.shape[0] > 1 else lp[0]
        return self.grammar.decode(scores.numpy()), scores

    @torch.no_grad()
    def decode(self, tf, h):
        """Legacy helper decoding post-TCN features with a given Transformer."""
        scores = self.enc.ctc_head(tf(h)).log_softmax(-1).logsumexp(0)
        return self.grammar.decode(scores.numpy())

    @torch.no_grad()
    def predict_pair(self, arr, *, trainable=True, guided=True) -> Prediction:
        if guided and self.pending is not None:
            raise ValueError("A result is awaiting confirmation")
        self.poll()
        s2 = stage2_features(self.enc, arr, visual=self.visual)
        scnn = self.visual[1] if self.visual is not None else self.enc.spatial_cnn
        base_text, base_ctc_lp = self._decode_from_s2(
            s2, scnn[3], scnn[4], scnn[5], self.enc.spatial_pool, self.enc.tcn, self.enc.transformer
        )
        if self.active is not None:
            vis_head, tcn_a, tf_a = self.active
            adapt_text, _ = self._decode_from_s2(
                s2, vis_head["conv"], vis_head["bn"], vis_head["act"], vis_head["pool"], tcn_a, tf_a
            )
            served = adapt_text if self.use_adapted else base_text
            adapted = self.use_adapted
        else:
            adapt_text = base_text
            served = base_text
            adapted = False

        keep_raw = (
            guided
            and trainable
            and self.enable_adabn
            and len(self.adabn_rois) < ADABN_CLIPS
            and len(arr) >= ADABN_MIN_FRAMES
        )
        pred = Prediction(
            text=served,
            base=base_text,
            adapted=adapted,
            adapted_text=adapt_text,
            base_ctc_lp=base_ctc_lp if guided else None,
            feature=s2.clone() if (guided and trainable) else None,
            raw_roi=arr.copy() if keep_raw else None,
        )
        if guided:
            self.pending = pred
        return pred

    @torch.no_grad()
    def predict(self, arr, *, trainable=True, guided=True) -> str:
        return self.predict_pair(arr, trainable=trainable, guided=guided).text

    def _adaptive_hyperparams(self) -> tuple[float, float]:
        """Scale adaptation gentler when base model is already highly accurate for this speaker."""
        if self.base_words_total == 0:
            return 1.0, 0.08
        base_wer = self.base_errors_total / float(self.base_words_total)
        if base_wer < 0.08:
            return 0.40, 0.25
        if base_wer < 0.16:
            return 0.85, 0.10
        return 1.0, 0.08

    @staticmethod
    def _base_ctc_loss(base_ctc_lp: torch.Tensor | None, tokens: list[int]) -> float | None:
        if base_ctc_lp is None or not tokens:
            return None
        val = float(
            F.ctc_loss(
                base_ctc_lp.unsqueeze(1),
                torch.tensor(tokens, dtype=torch.long),
                torch.tensor([len(base_ctc_lp)], dtype=torch.long),
                torch.tensor([len(tokens)], dtype=torch.long),
                blank=VOCAB.blank_id,
                reduction="mean",
                zero_infinity=True,
            ).item()
        )
        return val

    def _should_fit(self, n: int) -> bool:
        if n < MIN_SHOTS or n == self.last_fit_shots:
            return False
        if self.active is None and n >= MIN_SHOTS:
            return True
        if n in REFIT_SCHEDULE:
            return True
        return n > REFIT_SCHEDULE[-1] and (n - REFIT_SCHEDULE[-1]) % 4 == 0

    def _schedule(self):
        self.poll()
        n = len(self.samples)
        need_adabn = (
            self.enable_adabn
            and getattr(self.model, "_visual_template", None) is not None
            and len(self.adabn_rois) > self.adabn_calibrated_count
        )
        need_fit = self._should_fit(n)
        if not need_adabn and not need_fit:
            return
        if self.future is not None:
            self._dirty = True
            return

        adabn_snap = tuple(self.adabn_rois) if need_adabn else None
        target_adabn_n = len(self.adabn_rois) if need_adabn else self.adabn_calibrated_count
        adabn_blend = ADABN_BLENDS[min(len(self.adabn_rois), ADABN_CLIPS) - 1] if need_adabn else 0.0
        samples_snap = tuple(self.samples)
        lr_scale, l2_anchor = self._adaptive_hyperparams()
        if need_fit:
            self.last_fit_shots = n

        if self.trainer is None:  # Deterministic offline replay.
            visual, reextracted, active = _run_session_update(
                self.model,
                adabn_snap,
                adabn_blend,
                self.visual,
                samples_snap,
                need_fit,
                lr_scale,
                l2_anchor,
            )
            self._apply_update_result(visual, reextracted, active, target_adabn_n)
        else:
            self._future_gen = self._gen
            self._future_fits = need_fit
            self._future_adabn_n = target_adabn_n
            self.future = self.trainer.submit(
                _run_session_update,
                self.model,
                adabn_snap,
                adabn_blend,
                self.visual,
                samples_snap,
                need_fit,
                lr_scale,
                l2_anchor,
            )

    def learn(self, label):
        if self.pending is None or label in self.seen:
            raise ValueError("Missing prediction or repeated prompt")
        pred, self.pending = self.pending, None
        self.seen.add(label)

        ref_words = label.split()
        base_err = edit_distance(ref_words, pred.base.split())
        adapt_hyp = pred.adapted_text if pred.adapted_text is not None else pred.text
        adapt_err = edit_distance(ref_words, adapt_hyp.split())
        self.base_errors_total += base_err
        self.base_words_total += len(ref_words)

        # Rolling shadow comparison: immediately roll back if adapted trails base.
        if self.active is not None:
            self.shadow.append((base_err, adapt_err))
            if len(self.shadow) >= SHADOW_MIN:
                sum_base = sum(b for b, _ in self.shadow)
                sum_adapt = sum(a for _, a in self.shadow)
                self.use_adapted = sum_adapt <= sum_base

        if pred.feature is not None:
            tokens = VOCAB.encode_text(label)
            loss_val = self._base_ctc_loss(pred.base_ctc_lp, tokens)
            if loss_val is not None and (
                not math.isfinite(loss_val) or loss_val > POISON_CTC_LOSS
            ):
                self.skipped_poison += 1
            else:
                self.samples.append((label, pred.feature, tokens, pred.raw_roi))
                if (
                    self.enable_adabn
                    and pred.raw_roi is not None
                    and len(self.adabn_rois) < ADABN_CLIPS
                ):
                    self.adabn_rois.append(pred.raw_roi)
                self._schedule()

    def discard(self):
        self.pending = None

    def cancel(self):
        self._gen += 1
        if self.future is not None:
            self.future.cancel()
        self.future = None
        self._future_fits = False
        self._dirty = False
        self.pending = None
        self.active = None
        self.visual = None
        self.adabn_rois.clear()
        self.adabn_calibrated_count = 0
        self.samples.clear()
        self.seen.clear()
        self.shadow.clear()
        self.use_adapted = True
        self.base_errors_total = 0
        self.base_words_total = 0
        self.last_fit_shots = 0
        self.skipped_poison = 0

    def forget(self, label):
        """Remove all adaptation decisions involving this example, even if a fit was in flight."""
        samples = [item for item in self.samples if item[0] != label]
        seen = self.seen - {label}
        visual = self.visual
        adabn_rois = [item[3] for item in samples if item[3] is not None][:ADABN_CLIPS]
        calibrated_n = self.adabn_calibrated_count
        self.cancel()
        self.seen = seen
        self.visual = visual
        self.adabn_rois = adabn_rois
        self.adabn_calibrated_count = min(calibrated_n, len(adabn_rois)) if visual is not None else 0
        self.samples.extend(samples)
        self._schedule()
