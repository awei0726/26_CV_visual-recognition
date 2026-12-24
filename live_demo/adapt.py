"""Session-local TF4 adaptation. Targets enter only after both decodes."""

import copy
import numpy as np
import torch
from torch import nn
from student.student_d import normalize_per_clip, VOCAB
from student.tf4_utils import edit_distance


class Personal:
    def __init__(self, model, grammar):
        self.enc = model.encoder
        self.grammar = grammar
        self.samples = []
        self.transformer = None
        self.shots = 0
        self.pending = None
        self.seen = set()

    @torch.no_grad()
    def features(self, arr):
        v = torch.from_numpy(arr)[None, :, None].float() / 255
        x = normalize_per_clip(v, torch.ones(1, len(arr), dtype=torch.bool))
        e = self.enc
        x = e.frontend3d(x.transpose(1, 2).contiguous())[0].transpose(0, 1).contiguous()
        x = e.spatial_pool(e.spatial_cnn(x)).view(1, len(arr), -1)
        return e.pos_enc(
            e.tcn(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        )

    @torch.no_grad()
    def predict(self, arr):
        if self.pending is not None:
            raise ValueError("Unconfirmed prediction")
        h = self.features(arr)

        def decode(tf):
            logits = self.enc.ctc_head(tf(h))[0]
            return self.grammar.decode(logits.numpy())

        base = decode(self.enc.transformer)
        personal = decode(self.transformer) if self.transformer is not None else base
        self.pending = h
        return dict(base=base, personal=personal, shots=self.shots)

    def learn(self, label):
        if self.pending is None or label in self.seen:
            raise ValueError("Invalid training sample")
        self.samples.append((self.pending, VOCAB.encode_text(label)))
        self.pending = None
        self.seen.add(label)
        if len(self.samples) % 5 == 0:
            adapted = self.fit()
            self.transformer = adapted
            self.shots = len(self.samples)

    def fit(self):
        # Restart from frozen weights to avoid accumulating drift. Bound the replay cost.
        tf = copy.deepcopy(self.enc.transformer).eval().requires_grad_(False)
        params = []
        for block in tf.modules():
            if isinstance(block, nn.LayerNorm):
                block.requires_grad_(True)
                params.extend(block.parameters())
        opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.0)
        rng = torch.Generator().manual_seed(42)
        n = len(self.samples)
        for step in range(min(n, 20)):
            batch = [
                self.samples[i] for i in torch.randperm(n, generator=rng)[:5].tolist()
            ]
            x = torch.cat([v for v, _ in batch])
            y = torch.tensor([t for _, seq in batch for t in seq])
            lengths = torch.tensor([len(seq) for _, seq in batch])
            head = self.enc.ctc_head
            logits = nn.functional.linear(
                tf(x), head.weight.detach(), head.bias.detach()
            )
            loss = nn.functional.ctc_loss(
                logits.log_softmax(-1).transpose(0, 1),
                y,
                torch.full((len(batch),), x.shape[1]),
                lengths,
                blank=VOCAB.blank_id,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        return tf.requires_grad_(False)


def sample_clip(frames):
    if len(frames) < 45:
        return None, "有效人脸帧不足，请保持正脸并改善光线"
    times = np.array([f[0] for f in frames])
    if times[0] > 250 or times[-1] < 2750 or np.diff(times).max() > 240:
        return None, "画面中断，请保持嘴部可见"
    motion = np.array([f[2] for f in frames])
    if np.ptp(motion[:, 0]) < 0.018 and np.ptp(motion[:, 1]) < 0.035:
        return None, "嘴部活动不足，请完整读出六个词"
    ix = np.abs(times[:, None] - np.arange(75) * 40).argmin(0)
    return np.stack([frames[i][1] for i in ix]), None
