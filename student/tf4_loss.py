import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameLevelCTCKDLoss(nn.Module):
    """
    支持两种模式：
    - mode="ctc": 纯 CTC 基线损失
    - mode="kd" : CTC 损失 + 有效帧掩码上的标准温度缩放 KL 散度蒸馏损失
    """

    def __init__(
        self,
        blank_id: int = 0,
        mode: str = "ctc",
        kd_weight: float = 0.5,
        temperature: float = 2.0,
    ):
        super().__init__()
        if mode not in ("ctc", "kd", "entropy", "blank"):
            raise ValueError(f"不支持的训练模式: {mode}")
        self.blank_id = blank_id
        self.mode = mode
        self.kd_weight = float(kd_weight)
        self.temperature = float(temperature)
        self.ctc = nn.CTCLoss(blank=blank_id, reduction="mean", zero_infinity=True)

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        valid_mask: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # student_logits: [B, T, C] -> CTCLoss 需要 [T, B, C]
        log_probs = F.log_softmax(student_logits.float(), dim=-1).transpose(0, 1)
        ctc_loss = self.ctc(log_probs, targets, input_lengths, target_lengths)

        if self.mode == "ctc":
            return ctc_loss, {
                "loss": float(ctc_loss.detach().item()),
                "ctc_loss": float(ctc_loss.detach().item()),
                "kd_loss": 0.0,
            }

        if teacher_logits is None:
            raise ValueError("mode='kd' 时必须提供 teacher_logits")

        t = self.temperature
        s_log_probs_t = F.log_softmax(student_logits.float() / t, dim=-1)
        t_probs_t = F.softmax(teacher_logits.float() / t, dim=-1)

        # 按帧计算 KL(P_T || P_S): [B, T]
        kl_per_frame = F.kl_div(s_log_probs_t, t_probs_t, reduction="none").sum(dim=-1)
        mask_f = valid_mask.to(dtype=kl_per_frame.dtype)
        if self.mode in ("entropy", "blank"):
            # Estimate confidence at T=1, independently of KL softening.
            log_p = teacher_logits.detach().float().log_softmax(-1)
            p = log_p.exp()
            entropy = -(p * log_p).sum(-1)
            confidence = (1 - entropy / math.log(p.size(-1))).clamp(0, 1)
            if self.mode == "blank":
                confidence = confidence * (1 - p[..., self.blank_id])
            mask_f = mask_f * (0.1 + 0.9 * confidence)
        denom = mask_f.sum().clamp_min(1e-8)
        kd_loss = (kl_per_frame * mask_f).sum() / denom * (t * t)

        total_loss = (1.0 - self.kd_weight) * ctc_loss + self.kd_weight * kd_loss
        return total_loss, {
            "loss": float(total_loss.detach().item()),
            "ctc_loss": float(ctc_loss.detach().item()),
            "kd_loss": float(kd_loss.detach().item()),
        }
