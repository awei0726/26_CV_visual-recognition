"""StudentC-TF4 for native 88x88 inputs."""
from __future__ import annotations

import torch
import torch.nn as nn

from .student_d import LightTransformerDecoder, SinusoidalPositionalEncoding, VOCAB



class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        residual = x
        out = self.act1(self.bn1(self.dw(x)))
        out = self.dropout(self.bn2(self.pw(out)))
        return self.act2(out + residual)



class ResBlock2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DownResStage2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.res = ResBlock2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class SpatialAttentionPool(nn.Module):
    """Learns scalar attention weights over the 4x4=16 spatial positions per frame."""

    def __init__(self, channels: int):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*T, C, 4, 4]
        w = self.score(x).flatten(2).softmax(dim=-1)  # [B*T, 1, 16]
        return (x.flatten(2) * w).sum(dim=-1)          # [B*T, C]



class StudentCEncoder(nn.Module):
    """Lean-Visual + Deep-4L-Temporal Encoder (~2.713M params)."""

    def __init__(
        self,
        d_model: int = 224,
        num_tf_layers: int = 4,
        nhead: int = 4,
        ffn_dim: int = 416,
        dropout: float = 0.15,
        num_classes: int = 41,
    ):
        super().__init__()
        self.d_model = d_model
        self.frontend3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(5, 5, 5), stride=(1, 2, 2), padding=(2, 2, 2), bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
        )
        self.spatial_cnn = nn.Sequential(
            DownResStage2d(32, 64),
            DownResStage2d(64, 128),
            DownResStage2d(128, 128),
            nn.Conv2d(128, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=True),
        )
        self.spatial_pool = SpatialAttentionPool(d_model)
        self.tcn = nn.Sequential(
            *[DepthwiseSeparableConv1d(d_model, kernel_size=5, dilation=2 ** i, dropout=dropout) for i in range(4)]
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_tf_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.ctc_head = nn.Linear(d_model, num_classes)

    def encode(self, roi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _, _, _ = roi.shape
        x = roi.permute(0, 2, 1, 3, 4).contiguous()
        x = self.frontend3d(x)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        x = x.view(bsz * seq_len, 32, x.shape[3], x.shape[4])
        x = self.spatial_cnn(x)
        x = self.spatial_pool(x).view(bsz, seq_len, -1)

        tcn_out = self.tcn(x.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()
        pad_mask = (~mask) if mask is not None else None
        return self.transformer(self.pos_enc(tcn_out), src_key_padding_mask=pad_mask)

    def forward(self, roi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.ctc_head(self.encode(roi, mask))


class StudentCTripleKD(nn.Module):
    """<=3.20M Student-C: Lean-Visual + TCNx4 + TFxL + Dec-2L128 (inference) + train-only feat_proj."""

    def __init__(self, num_tf_layers: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_tf_layers = num_tf_layers
        self.encoder = StudentCEncoder(
            d_model=224,
            num_tf_layers=num_tf_layers,
            nhead=4,
            ffn_dim=416,
            dropout=dropout,
            num_classes=VOCAB.vocab_size,
        )
        self.decoder = LightTransformerDecoder(
            enc_dim=224,
            d_dec=128,
            num_layers=2,
            nhead=4,
            ffn_dim=256,
            vocab_size=VOCAB.vocab_size,
            dropout=dropout,
        )
        # Training-only projection to Teacher 256-dim Conformer feature space (0 inference params)
        self.feat_proj = nn.Linear(224, 256)

    def forward(self, video, mask, tgt_in, tgt_pad_mask=None):
        enc_out = self.encoder.encode(video, mask)
        ctc_logits = self.encoder.ctc_head(enc_out)
        att_logits = self.decoder(tgt_in, enc_out, memory_pad_mask=~mask, tgt_pad_mask=tgt_pad_mask)
        feat_pred = self.feat_proj(enc_out)
        return ctc_logits, att_logits, feat_pred

    def param_breakdown(self):
        vis = (
            sum(p.numel() for p in self.encoder.frontend3d.parameters())
            + sum(p.numel() for p in self.encoder.spatial_cnn.parameters())
            + sum(p.numel() for p in self.encoder.spatial_pool.parameters())
        )
        tcn = sum(p.numel() for p in self.encoder.tcn.parameters())
        tf = sum(p.numel() for p in self.encoder.transformer.parameters())
        ctc = sum(p.numel() for p in self.encoder.ctc_head.parameters())
        dec = sum(p.numel() for p in self.decoder.parameters())
        fproj = sum(p.numel() for p in self.feat_proj.parameters())
        infer_total = vis + tcn + tf + ctc + dec
        return {
            "visual": vis,
            "tcn": tcn,
            f"transformer_{self.num_tf_layers}L": tf,
            "ctc_head": ctc,
            "decoder_2L128": dec,
            "inference_total": infer_total,
            "train_only_feat_proj": fproj,
            "train_total": infer_total + fproj,
        }
