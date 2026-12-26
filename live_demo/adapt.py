"""CPU inference, zero-label SoftAdaBN, and guarded classroom few-shot adaptation."""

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
ADABN_BLEND = 0.25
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
def calibrate_visual(model, arr: np.ndarray, blend: float = ADABN_BLEND):
    """Zero-label SoftAdaBN calibration on real camera ROIs, re-fused for full CPU speed."""
    template = getattr(model, "_visual_template", None)
    if template is None or len(arr) < ADABN_MIN_FRAMES:
        return None
    f3d = copy.deepcopy(template[0])
    scnn = copy.deepcopy(template[1])
    orig = {}
    for mod in list(f3d.modules()) + list(scnn.modules()):
        if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm3d)) and mod.running_mean is not None:
            orig[id(mod)] = (mod.running_mean.clone(), mod.running_var.clone())
            mod.momentum = 1.0

    clip = arr[-75:] if len(arr) > 75 else arr
    x = torch.from_numpy(clip)[None, :, None].float() / 255.0
    x = normalize_per_clip(x, torch.ones(1, len(clip), dtype=torch.bool))
    f3d.train()
    scnn.train()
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
def visual_features(enc, arr, visual=None):
    """Share a single visual pass (orig + hflip) before temporal TCN + Transformer."""
    f3d, scnn = visual if visual is not None else (enc.frontend3d, enc.spatial_cnn)
    x = torch.from_numpy(arr)[None, :, None].float() / 255.0
    x = torch.cat((x, x.flip(-1)))
    x = normalize_per_clip(x, torch.ones(2, len(arr), dtype=torch.bool))
    x = f3d(x.transpose(1, 2).contiguous())
    b, c, t, height, width = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, height, width)
    x = enc.spatial_pool(scnn(x.contiguous(memory_format=torch.channels_last)))
    return x.view(b, t, -1)


@torch.no_grad()
def features(enc, arr, visual=None):
    """Full visual + base TCN + positional encoding features [2, T, 224]."""
    pooled = visual_features(enc, arr, visual=visual)
    x = enc.tcn(pooled.transpose(1, 2).contiguous())
    return enc.pos_enc(x.transpose(1, 2).contiguous())


def fit(enc, samples, *, lr_scale: float = 1.0, l2_anchor: float = 0.05):
    """Fit private TCN BN-affine + Transformer LayerNorms with frozen CTC head and L2 anchoring."""
    tcn = copy.deepcopy(enc.tcn).eval().requires_grad_(False)
    tf = copy.deepcopy(enc.transformer).eval().requires_grad_(False)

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

    all_params = ln_params + tcn_params
    anchors = [p.detach().clone() for p in all_params]
    opt = torch.optim.AdamW(
        [
            {"params": ln_params, "lr": 2.5e-3 * lr_scale},
            {"params": tcn_params, "lr": 8.0e-4 * lr_scale},
        ],
        weight_decay=0.0,
    )
    rng = torch.Generator().manual_seed(42)
    n = len(samples)
    steps = min(max(12, n * 2), 20)
    bsz = min(n, 5)
    total_numel = max(1, sum(p.numel() for p in all_params))

    for _ in range(steps):
        idxs = torch.randperm(n, generator=rng)[:bsz].tolist()
        xs, targets, lengths = [], [], []
        for idx in idxs:
            _, feat, tokens = samples[idx]
            view_i = int(torch.randint(0, feat.shape[0], (1,), generator=rng).item())
            xs.append(feat[view_i : view_i + 1])
            targets.extend(tokens)
            lengths.append(len(tokens))
        x = torch.cat(xs, dim=0)
        tcn_out = tcn(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        h = tf(enc.pos_enc(tcn_out))
        # The shared CTC head stays frozen to prevent unseen-letter bias.
        logits = enc.ctc_head(h)
        loss = F.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            torch.tensor(targets, dtype=torch.long),
            torch.full((len(idxs),), h.shape[1], dtype=torch.long),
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

    return tcn.eval().requires_grad_(False), tf.eval().requires_grad_(False)


@dataclass
class Prediction:
    text: str
    base: str
    adapted: bool = False
    adapted_text: str | None = None
    base_ctc_lp: torch.Tensor | None = None
    feature: torch.Tensor | None = None


class Personal:
    """Single-owner session with shared-feature Base vs Few-Shot evaluation and safety guards."""

    def __init__(self, model, grammar, trainer=None, *, enable_adabn: bool = True):
        self.model = model
        self.enc = model.encoder
        self.grammar = grammar
        self.trainer = trainer
        self.enable_adabn = enable_adabn
        self.samples = deque(maxlen=REPLAY_LIMIT)
        self.seen = set()
        self.pending: Prediction | None = None
        self.active: tuple[nn.Module, nn.Module] | None = None
        self.future = None
        self.visual = None
        self.visual_future = None
        self.shadow: deque[tuple[int, int]] = deque(maxlen=SHADOW_WINDOW)
        self.use_adapted = True
        self.base_errors_total = 0
        self.base_words_total = 0
        self.last_fit_shots = 0
        self.skipped_poison = 0
        self._gen = 0
        self._future_gen = -1
        self._visual_gen = -1

    @property
    def is_adapted(self) -> bool:
        return self.active is not None and self.use_adapted

    @property
    def shots(self) -> int:
        return len(self.samples)

    @property
    def state(self) -> str:
        if self.future is not None:
            return "adapting"
        if self.active is not None:
            return "active" if self.use_adapted else "fallback"
        if self.samples:
            return "collecting"
        return "idle"

    def poll(self) -> bool:
        """Collect finished background adaptation or SoftAdaBN jobs. Returns True if status changed."""
        before = (self.state, self.is_adapted, self.visual is not None)
        if self.future is not None and self.future.done():
            fut, gen = self.future, self._future_gen
            self.future = None
            if gen == self._gen:
                try:
                    self.active = fut.result()
                    self.shadow.clear()
                    self.use_adapted = True
                except Exception:
                    LOG.exception("Ignoring a failed few-shot adaptation update")
        if self.visual_future is not None and self.visual_future.done():
            vfut, vgen = self.visual_future, self._visual_gen
            self.visual_future = None
            if vgen == self._gen:
                try:
                    cal = vfut.result()
                    if cal is not None:
                        self.visual = cal
                except Exception:
                    LOG.exception("Ignoring a failed SoftAdaBN calibration")
        return (self.state, self.is_adapted, self.visual is not None) != before

    @torch.no_grad()
    def _decode_temporal(self, tcn, tf, pooled):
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

    def _maybe_calibrate_visual(self, arr: np.ndarray):
        if (
            not self.enable_adabn
            or self.visual is not None
            or self.visual_future is not None
            or len(arr) < ADABN_MIN_FRAMES
            or getattr(self.model, "_visual_template", None) is None
        ):
            return
        clip_copy = arr.copy()
        if self.trainer is None:
            self.visual = calibrate_visual(self.model, clip_copy, ADABN_BLEND)
        else:
            self._visual_gen = self._gen
            self.visual_future = self.trainer.submit(
                calibrate_visual, self.model, clip_copy, ADABN_BLEND
            )

    @torch.no_grad()
    def predict_pair(self, arr, *, trainable=True, guided=True) -> Prediction:
        if guided and self.pending is not None:
            raise ValueError("A result is awaiting confirmation")
        self.poll()
        pooled = visual_features(self.enc, arr, visual=self.visual)
        base_text, base_ctc_lp = self._decode_temporal(
            self.enc.tcn, self.enc.transformer, pooled
        )
        if self.active is not None:
            adapt_text, _ = self._decode_temporal(self.active[0], self.active[1], pooled)
            served = adapt_text if self.use_adapted else base_text
            adapted = self.use_adapted
        else:
            adapt_text = base_text
            served = base_text
            adapted = False

        if trainable:
            self._maybe_calibrate_visual(arr)

        pred = Prediction(
            text=served,
            base=base_text,
            adapted=adapted,
            adapted_text=adapt_text,
            base_ctc_lp=base_ctc_lp if guided else None,
            feature=pooled.clone() if (guided and trainable) else None,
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
            return 1.0, 0.05
        base_wer = self.base_errors_total / float(self.base_words_total)
        if base_wer < 0.08:
            return 0.5, 0.15
        if base_wer < 0.16:
            return 0.8, 0.08
        return 1.0, 0.05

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
        if self.future is not None or not self._should_fit(n):
            return
        snapshot = tuple(self.samples)
        lr_scale, l2_anchor = self._adaptive_hyperparams()
        self.last_fit_shots = n
        if self.trainer is None:  # Deterministic offline replay.
            self.active = fit(self.enc, snapshot, lr_scale=lr_scale, l2_anchor=l2_anchor)
            self.shadow.clear()
            self.use_adapted = True
        else:
            self._future_gen = self._gen
            self.future = self.trainer.submit(
                fit, self.enc, snapshot, lr_scale=lr_scale, l2_anchor=l2_anchor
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
                self.samples.append((label, pred.feature, tokens))
                self._schedule()

    def discard(self):
        self.pending = None

    def cancel(self):
        self._gen += 1
        if self.future is not None:
            self.future.cancel()
        if self.visual_future is not None:
            self.visual_future.cancel()
        self.future = None
        self.visual_future = None
        self.pending = None
        self.active = None
        self.visual = None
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
        self.cancel()
        self.seen = seen
        self.visual = visual
        self.samples.extend(samples)
        self._schedule()
