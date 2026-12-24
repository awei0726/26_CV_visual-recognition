from __future__ import annotations
"""Student-D GRID inference network and attention decoding."""
import math
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PARAM_CAP = 3_200_000


class GridCharVocab:
    """严格对齐 models/GRID_V_WER4.8/model.json 中的 41 类词表。"""

    def __init__(self, model_json_path: str | Path):
        with Path(model_json_path).open("r", encoding="utf-8") as f:
            conf = json.load(f)
        args = conf if isinstance(conf, dict) else conf[2]
        self.char_list: List[str] = list(args["char_list"])
        if len(self.char_list) != 41:
            raise ValueError(f"词表大小应为 41，实际为 {len(self.char_list)}")

        self.token_to_id = {tok: idx for idx, tok in enumerate(self.char_list)}
        self.blank_id: int = self.token_to_id["<blank>"]  # 0
        self.unk_id: int = self.token_to_id["<unk>"]      # 1
        self.space_id: int = self.token_to_id["<space>"]  # 13
        self.eos_id: int = self.token_to_id["<eos>"]      # 40

        if self.blank_id != 0 or self.space_id != 13:
            raise ValueError(
                f"特殊符号 ID 异常：blank_id={self.blank_id}, space_id={self.space_id}"
            )

    @property
    def vocab_size(self) -> int:
        return len(self.char_list)

    def encode_text(self, text: str) -> List[int]:
        """仅编码 text 中的字符（空格 -> <space>=13，不添加 <eos>）。"""
        ids: List[int] = []
        for ch in text.strip():
            if ch == " ":
                ids.append(self.space_id)
            else:
                ids.append(self.token_to_id.get(ch, self.unk_id))
        return ids

    def decode_ids(self, ids: Sequence[int]) -> str:
        """辅助调试：将 CTC 贪心解码后的 ID 序列还原为字符串。"""
        chars: List[str] = []
        prev = None
        for idx in ids:
            idx = int(idx)
            if idx == self.blank_id or idx == prev:
                prev = idx
                continue
            prev = idx
            if idx == self.space_id:
                chars.append(" ")
            elif idx in (self.unk_id, self.eos_id):
                continue
            elif 0 <= idx < len(self.char_list):
                chars.append(self.char_list[idx])
        return "".join(chars).strip()

VOCAB = GridCharVocab(ROOT / "models/GRID_V_WER4.8/model.json")


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


def decode_att_ids(ids) -> str:
    """Decode autoregressive token IDs (NO CTC duplicate collapse; stops at <eos>)."""
    chars = []
    for idx in ids:
        idx = int(idx)
        if idx == VOCAB.eos_id:
            break
        if idx == VOCAB.space_id:
            chars.append(" ")
        elif idx in (VOCAB.blank_id, VOCAB.unk_id):
            continue
        elif 0 <= idx < len(VOCAB.char_list):
            chars.append(VOCAB.char_list[idx])
    return "".join(chars).strip()


class LightTransformerDecoder(nn.Module):
    """Lightweight Pre-LN Autoregressive Transformer Decoder."""

    def __init__(
        self,
        enc_dim: int = 256,
        d_dec: int = 128,
        num_layers: int = 2,
        nhead: int = 4,
        ffn_dim: int = 256,
        vocab_size: int = 41,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_dec = d_dec
        self.scale = math.sqrt(d_dec)
        self.mem_proj = nn.Linear(enc_dim, d_dec) if d_dec != enc_dim else nn.Identity()
        self.embed = nn.Embedding(vocab_size, d_dec)
        self.pos_enc = SinusoidalPositionalEncoding(d_dec, max_len=128)
        self.emb_drop = nn.Dropout(dropout)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_dec,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_dec),
        )
        self.output_layer = nn.Linear(d_dec, vocab_size)

    def project_memory(self, enc_out: torch.Tensor) -> torch.Tensor:
        return self.mem_proj(enc_out)

    def forward_projected(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        memory_pad_mask: torch.Tensor | None = None,
        tgt_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s_len = tgt_in.size(1)
        x = self.emb_drop(self.pos_enc(self.embed(tgt_in) * self.scale))
        causal_mask = torch.triu(
            torch.ones((s_len, s_len), dtype=torch.bool, device=tgt_in.device),
            diagonal=1,
        )
        h = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=memory_pad_mask,
        )
        return self.output_layer(h)

    def forward(
        self,
        tgt_in: torch.Tensor,
        enc_out: torch.Tensor,
        memory_pad_mask: torch.Tensor | None = None,
        tgt_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_projected(tgt_in, self.project_memory(enc_out), memory_pad_mask, tgt_pad_mask)


def greedy_decode_batch(
    dec: LightTransformerDecoder,
    memory: torch.Tensor,
    mem_pad_mask: torch.Tensor,
    max_len: int = 38,
):
    bsz = memory.size(0)
    device = memory.device
    ys = torch.full((bsz, 1), VOCAB.eos_id, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    for _ in range(max_len):
        logits = dec.forward_projected(ys, memory, memory_pad_mask=mem_pad_mask)[:, -1, :]
        next_tok = logits.float().argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, VOCAB.eos_id), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished |= next_tok == VOCAB.eos_id
        if finished.all():
            break

    seqs = ys[:, 1:].cpu().tolist()
    return [decode_att_ids(s) for s in seqs]


def normalize_per_clip(video01: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Strict single-clip z-score normalization over each clip's own valid frames (100% inductive 0-shot).
    video01: [B, T, 1, H, W] in [0, 1], mask: [B, T] bool.
    """
    m = mask[:, :, None, None, None].float()
    hw = float(video01.size(3) * video01.size(4))
    denom = (m.sum(dim=(1, 2, 3, 4), keepdim=True) * hw).clamp_min(1.0)
    mean = (video01 * m).sum(dim=(1, 2, 3, 4), keepdim=True) / denom
    var = (((video01 - mean) ** 2) * m).sum(dim=(1, 2, 3, 4), keepdim=True) / denom
    std = var.sqrt().clamp_min(1e-3)
    out = ((video01 - mean) / std).clamp_(-4.0, 4.0)
    return out.masked_fill_(~mask[:, :, None, None, None], 0.0)


# ---------------------------------------------------------------------------
# 1. Visual Frontend: 88x88 + SE (r=8) + Optional IBN-a + MultiRegionSpatialPool
# ---------------------------------------------------------------------------
class IBN2d(nn.Module):
    """Optional 50% InstanceNorm2d + 50% BatchNorm2d (0 extra params vs BN2d)."""

    def __init__(self, channels: int):
        super().__init__()
        self.half = channels // 2
        self.inorm = nn.InstanceNorm2d(self.half, affine=True)
        self.bnorm = nn.BatchNorm2d(channels - self.half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.inorm(x[:, : self.half]), self.bnorm(x[:, self.half :])], dim=1)


class SEBlock2d(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResBlock2dSE(nn.Module):
    def __init__(self, channels: int, use_se: bool = True, use_ibn: bool = False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            IBN2d(channels) if use_ibn else nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = SEBlock2d(channels, reduction=8) if use_se else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.se(self.block(x)))


class DownResStage2dSE(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True, use_ibn: bool = False):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            IBN2d(out_ch) if use_ibn else nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.res = ResBlock2dSE(out_ch, use_se=use_se, use_ibn=use_ibn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class MultiRegionSpatialPool(nn.Module):
    """Multi-Region + 4-Head 2D-Pos-Aware Spatial Pool for 6x6 (88x88) feature maps.
    Preserves upper-lip / teeth-tongue aperture / lower-lip / corner geometry:
      1) 2x2 Quadrant AvgPool (4 * sub_ch)
      2) 3x1 Vertical Strip AvgPool (3 * sub_ch)
      3) 4-Head 2D-Pos-Aware Spatial Attention Pool (in_ch)
    """

    def __init__(self, in_ch: int = 128, d_model: int = 224, grid_hw: int = 6, attn_heads: int = 4, sub_ch: int = 24):
        super().__init__()
        assert in_ch % attn_heads == 0
        self.attn_heads = attn_heads
        self.pos2d = nn.Parameter(torch.zeros(1, in_ch, grid_hw, grid_hw))
        nn.init.trunc_normal_(self.pos2d, std=0.02)
        self.reg_reduce = nn.Sequential(
            nn.Conv2d(in_ch, sub_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(sub_ch),
            nn.SiLU(inplace=True),
        )
        self.attn_logits = nn.Conv2d(in_ch, attn_heads, kernel_size=1)
        fused_dim = 4 * sub_ch + 3 * sub_ch + in_ch
        self.fuse = nn.Sequential(
            nn.Linear(fused_dim, d_model, bias=False),
            nn.LayerNorm(d_model),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        pos = self.pos2d
        if pos.shape[2:] != (h, w):
            pos = F.interpolate(pos, size=(h, w), mode="bilinear", align_corners=False)
        xp = x + pos

        xr = self.reg_reduce(xp)
        q2x2 = F.adaptive_avg_pool2d(xr, (2, 2)).flatten(1)
        v3x1 = F.adaptive_avg_pool2d(xr, (3, 1)).flatten(1)

        w_attn = self.attn_logits(xp).flatten(2).softmax(dim=-1)  # [N, K, H*W]
        xh = xp.view(n, self.attn_heads, c // self.attn_heads, h * w)
        mha_pool = (xh * w_attn.unsqueeze(2)).sum(dim=-1).flatten(1)
        return self.fuse(torch.cat([q2x2, v3x1, mha_pool], dim=1))


class VisualFrontend88(nn.Module):
    """88x88 Visual Frontend with strict trailing-pad zeroing before Conv3d(k=5) and after pooling."""

    def __init__(self, d_model: int = 224, c3: int = 128, use_ibn: bool = False, use_se: bool = True, sub_ch: int = 24):
        super().__init__()
        self.frontend3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(5, 5, 5), stride=(1, 2, 2), padding=(2, 2, 2), bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
        )
        self.spatial_cnn = nn.Sequential(
            DownResStage2dSE(32, 64, use_se=use_se, use_ibn=use_ibn),
            DownResStage2dSE(64, 128, use_se=use_se, use_ibn=False),
            DownResStage2dSE(128, c3, use_se=use_se, use_ibn=False),
        )
        self.spatial_pool = MultiRegionSpatialPool(in_ch=c3, d_model=d_model, grid_hw=6, attn_heads=4, sub_ch=sub_ch)

    def forward(self, roi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _, _, _ = roi.shape
        if mask is not None:
            roi = roi.masked_fill(~mask[:, :, None, None, None], 0.0)
        x = roi.permute(0, 2, 1, 3, 4).contiguous()  # [B, 1, T, H, W]
        x = self.frontend3d(x)                        # [B, 32, T, H/2, W/2]
        x = x.permute(0, 2, 1, 3, 4).contiguous()     # [B, T, 32, H/2, W/2]
        x = x.view(bsz * seq_len, 32, x.shape[3], x.shape[4])
        x = self.spatial_cnn(x)                       # [B*T, 128, 6, 6]
        out = self.spatial_pool(x).view(bsz, seq_len, -1)
        if mask is not None:
            out = out.masked_fill(~mask.unsqueeze(-1), 0.0)
        return out


# ---------------------------------------------------------------------------
# 2. RoPE-MHA, SwiGLU FFN, DropPath, Per-Frame GroupNorm, ALBERT-Conf8L
# ---------------------------------------------------------------------------
def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_rot = torch.stack([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).flatten(-2)
    return q_rot, k_rot


class RotaryCache(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    def get(self, seq_len: int, dtype: torch.dtype):
        return self.cos[:, :, :seq_len].to(dtype), self.sin[:, :, :seq_len].to(dtype)


class RoPEMHA(nn.Module):
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.15):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = dropout
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None = None):
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope(q, k, cos, sin)
        # PyTorch SDPA boolean mask: True = attend, False = masked out
        attn_mask = mask[:, None, None, :] if mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj_drop(self.proj(out))


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.15):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=True)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(self.drop(F.silu(a) * b)))


class PerFrameGroupNorm1d(nn.Module):
    """Applies GroupNorm(num_groups, channels) independently at each frame t!
    Eliminates BOTH BatchNorm1d padding-stat contamination AND standard GroupNorm1d cross-time leakage.
    """

    def __init__(self, num_groups: int, num_channels: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        b, c, t = x.shape
        y = self.gn(x.transpose(1, 2).reshape(b * t, c))
        return y.view(b, t, c).transpose(1, 2)


def drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = x.new_empty(shape).bernoulli_(keep)
    return x * rand.div_(keep)


class SharedConformerUnit(nn.Module):
    """Weight-shared projections (RoPE-MHA + PW1/PW2 + SwiGLU FFN) for ALBERT grouped sharing."""

    def __init__(self, d_model: int, nhead: int = 4, ffn_hidden: int = 216, dropout: float = 0.15):
        super().__init__()
        self.mha = RoPEMHA(d_model, nhead=nhead, dropout=dropout)
        mid = d_model // 2
        self.pw1 = nn.Conv1d(d_model, d_model, kernel_size=1, bias=True)
        self.pw2 = nn.Conv1d(mid, d_model, kernel_size=1, bias=True)
        self.conv_drop = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(d_model, hidden_dim=ffn_hidden, dropout=dropout)


class ALBERTConformerStack(nn.Module):
    """4 unique Conformer blocks x 2 unrolls = 8 effective layers at full d=224.
    Unshared per-layer: LayerNorms, LayerScales, multi-scale DWConv1d (7,15,15,31,31,31,15,7), PerFrameGroupNorm(8, mid).
    STRICTLY zero-masks padded frames BEFORE every DWConv1d and after every residual update!
    """

    def __init__(
        self,
        d_model: int = 224,
        nhead: int = 4,
        ffn_hidden: int = 216,
        num_groups: int = 4,
        loops_per_group: int = 2,
        conv_kernels: tuple[int, ...] = (7, 15, 15, 31, 31, 31, 15, 7),
        dropout: float = 0.15,
        drop_path_rate: float = 0.15,
    ):
        super().__init__()
        self.num_layers = num_groups * loops_per_group
        self.num_groups = num_groups
        self.loops_per_group = loops_per_group
        assert len(conv_kernels) == self.num_layers
        mid = d_model // 2
        assert mid % 8 == 0

        self.rope = RotaryCache(d_model // nhead)
        self.shared_units = nn.ModuleList(
            [SharedConformerUnit(d_model, nhead=nhead, ffn_hidden=ffn_hidden, dropout=dropout) for _ in range(num_groups)]
        )
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.num_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.num_layers)])
        self.norms3 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.num_layers)])
        self.dw_convs = nn.ModuleList(
            [nn.Conv1d(mid, mid, kernel_size=k, padding=k // 2, groups=mid, bias=False) for k in conv_kernels]
        )
        self.dw_norms = nn.ModuleList([PerFrameGroupNorm1d(8, mid) for _ in range(self.num_layers)])
        self.gamma_mha = nn.ParameterList([nn.Parameter(torch.full((d_model,), 0.5)) for _ in range(self.num_layers)])
        self.gamma_conv = nn.ParameterList([nn.Parameter(torch.full((d_model,), 0.5)) for _ in range(self.num_layers)])
        self.gamma_ffn = nn.ParameterList([nn.Parameter(torch.full((d_model,), 0.5)) for _ in range(self.num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.dp_rates = [drop_path_rate * i / max(1, self.num_layers - 1) for i in range(self.num_layers)]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, return_layers: tuple[int, ...] = ()):
        cos, sin = self.rope.get(x.size(1), x.dtype)
        pad_mask_3d = (~mask.unsqueeze(-1)) if mask is not None else None
        pad_mask_conv = (~mask.unsqueeze(1)) if mask is not None else None
        if pad_mask_3d is not None:
            x = x.masked_fill(pad_mask_3d, 0.0)

        saved = {}
        for l_idx in range(self.num_layers):
            u = self.shared_units[l_idx // self.loops_per_group]
            dp = self.dp_rates[l_idx]

            # 1) Global RoPE-MHA
            mha_out = self.gamma_mha[l_idx] * u.mha(self.norms1[l_idx](x), cos, sin, mask)
            x = x + drop_path(mha_out, dp, self.training)
            if pad_mask_3d is not None:
                x = x.masked_fill(pad_mask_3d, 0.0)

            # 2) Gated Multi-Scale Depthwise Conv (STRICT zero-mask BEFORE DWConv!)
            xt = F.glu(u.pw1(self.norms2[l_idx](x).transpose(1, 2)), dim=1)  # [B, mid, T]
            if pad_mask_conv is not None:
                xt = xt.masked_fill(pad_mask_conv, 0.0)
            xt = self.dw_convs[l_idx](xt)
            xt = F.silu(self.dw_norms[l_idx](xt))
            xt = u.conv_drop(u.pw2(xt)).transpose(1, 2)
            x = x + drop_path(self.gamma_conv[l_idx] * xt, dp, self.training)
            if pad_mask_3d is not None:
                x = x.masked_fill(pad_mask_3d, 0.0)

            # 3) SwiGLU FFN
            ffn_out = self.gamma_ffn[l_idx] * u.ffn(self.norms3[l_idx](x))
            x = x + drop_path(ffn_out, dp, self.training)
            if pad_mask_3d is not None:
                x = x.masked_fill(pad_mask_3d, 0.0)

            if (l_idx + 1) in return_layers:
                saved[l_idx + 1] = x

        out = self.final_norm(x)
        if pad_mask_3d is not None:
            out = out.masked_fill(pad_mask_3d, 0.0)
        if return_layers:
            return out, saved
        return out


# ---------------------------------------------------------------------------
# 3. Complete Student-D Model (Exact Interface Compatible w/ StudentC & Eval Suite)
# ---------------------------------------------------------------------------
class StudentDEncoder(nn.Module):
    """Inference Encoder (Visual 0.994M + ALBERT-Conf8L 1.728M + CTC 0.009M = 2.731M)."""

    def __init__(
        self,
        d_model: int = 224,
        nhead: int = 4,
        ffn_hidden: int = 216,
        use_ibn: bool = False,
        use_se: bool = True,
        dropout: float = 0.15,
        drop_path_rate: float = 0.15,
        num_classes: int = 41,
    ):
        super().__init__()
        self.d_model = d_model
        self.visual = VisualFrontend88(d_model=d_model, c3=128, use_ibn=use_ibn, use_se=use_se, sub_ch=24)
        self.albert = ALBERTConformerStack(
            d_model=d_model,
            nhead=nhead,
            ffn_hidden=ffn_hidden,
            num_groups=4,
            loops_per_group=2,
            conv_kernels=(7, 15, 15, 31, 31, 31, 15, 7),
            dropout=dropout,
            drop_path_rate=drop_path_rate,
        )
        self.ctc_head = nn.Linear(d_model, num_classes)

    def encode(self, roi: torch.Tensor, mask: torch.Tensor | None = None, return_intermediates: bool = False):
        vis_out = self.visual(roi, mask)
        if return_intermediates:
            # L2 -> Teacher L4, L4 -> Soft-InterCTC, L5 -> Teacher L8, L8(final) -> Teacher L12
            enc_out, saved = self.albert(vis_out, mask, return_layers=(2, 4, 5))
            return enc_out, vis_out, saved
        return self.albert(vis_out, mask)

    def forward(self, roi: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.ctc_head(self.encode(roi, mask))


class StudentDALBERTConformer(nn.Module):
    """<=3.20M Student-D (3,167,982 inference params) + 0-inference-param Multi-Layer/Visual KD heads."""

    def __init__(
        self,
        d_model: int = 224,
        use_ibn: bool = False,
        use_se: bool = True,
        dropout: float = 0.15,
        drop_path_rate: float = 0.15,
        teacher_vis_dim: int = 512,
        teacher_enc_dim: int = 256,
        include_train_heads: bool = True,
    ):
        super().__init__()
        self.config = {
            "d_model": d_model,
            "use_ibn": use_ibn,
            "use_se": use_se,
            "dropout": dropout,
            "drop_path_rate": drop_path_rate,
            "teacher_vis_dim": teacher_vis_dim,
            "teacher_enc_dim": teacher_enc_dim,
            "input_size": 88,
        }
        self.encoder = StudentDEncoder(
            d_model=d_model,
            nhead=4,
            ffn_hidden=216,
            use_ibn=use_ibn,
            use_se=use_se,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
            num_classes=VOCAB.vocab_size,
        )
        self.decoder = LightTransformerDecoder(
            enc_dim=d_model,
            d_dec=128,
            num_layers=2,
            nhead=4,
            ffn_dim=256,
            vocab_size=VOCAB.vocab_size,
            dropout=dropout,
        )
        # Training-only distillation projectors (STRICTLY excluded from inference_total & dropped at export!)
        self.train_only_heads = (
            nn.ModuleDict(
                {
                    "vis_kd_proj": nn.Linear(d_model, teacher_vis_dim),
                    "mid1_kd_proj": nn.Linear(d_model, teacher_enc_dim),
                    "mid2_kd_proj": nn.Linear(d_model, teacher_enc_dim),
                    "final_kd_proj": nn.Linear(d_model, teacher_enc_dim),
                }
            )
            if include_train_heads
            else None
        )

    def forward(self, video, mask, tgt_in, tgt_pad_mask=None):
        enc_out, vis_out, saved = self.encoder.encode(video, mask, return_intermediates=True)
        ctc_logits = self.encoder.ctc_head(enc_out)
        # Mid-layer Soft-InterCTC via shared ctc_head (0 extra params!)
        inter_h = self.encoder.albert.final_norm(saved[4])
        if mask is not None:
            inter_h = inter_h.masked_fill(~mask.unsqueeze(-1), 0.0)
        inter_ctc_logits = self.encoder.ctc_head(inter_h)

        att_logits = self.decoder(tgt_in, enc_out, memory_pad_mask=~mask, tgt_pad_mask=tgt_pad_mask)
        if self.train_only_heads is None:
            return ctc_logits, att_logits, inter_ctc_logits, None, enc_out
        kd_preds = {
            "V_T": self.train_only_heads["vis_kd_proj"](vis_out),
            "L4": self.train_only_heads["mid1_kd_proj"](saved[2]),
            "L8": self.train_only_heads["mid2_kd_proj"](saved[5]),
            "L12": self.train_only_heads["final_kd_proj"](enc_out),
        }
        return ctc_logits, att_logits, inter_ctc_logits, kd_preds, enc_out

    def inference_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("train_only_heads.")}

    def param_breakdown(self):
        vis = sum(p.numel() for p in self.encoder.visual.parameters())
        temp = sum(p.numel() for p in self.encoder.albert.parameters())
        ctc = sum(p.numel() for p in self.encoder.ctc_head.parameters())
        dec = sum(p.numel() for p in self.decoder.parameters())
        tr_only = sum(p.numel() for p in self.train_only_heads.parameters()) if self.train_only_heads is not None else 0
        infer_total = vis + temp + ctc + dec
        return {
            "visual_88_multireg": vis,
            "albert_conf8l": temp,
            "ctc_head": ctc,
            "decoder_2L128": dec,
            "inference_total": infer_total,
            "train_only_kd_projs": tr_only,
            "train_total": infer_total + tr_only,
        }


def build_model_from_ckpt(ckpt: dict) -> StudentDALBERTConformer:
    """Factory used by eval_student_d_protocols.py to load any Student-D inference checkpoint."""
    cfg = ckpt.get("config") or ckpt.get("cfg") or {}
    model = StudentDALBERTConformer(
        d_model=int(cfg.get("d_model", 224)),
        use_ibn=bool(cfg.get("use_ibn", False)),
        use_se=bool(cfg.get("use_se", True)),
        dropout=float(cfg.get("dropout", 0.15)),
        drop_path_rate=float(cfg.get("drop_path_rate", 0.15)),
        teacher_vis_dim=int(cfg.get("teacher_vis_dim", 512)),
        teacher_enc_dim=int(cfg.get("teacher_enc_dim", 256)),
        include_train_heads=False,
    )
    sd = ckpt["model"] if "model" in ckpt else ckpt
    infer_sd = {k: v for k, v in sd.items() if not k.startswith("train_only_heads.")}
    model.load_state_dict(infer_sd, strict=True)
    return model
