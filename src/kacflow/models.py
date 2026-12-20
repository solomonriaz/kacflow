"""Models for inverse spectral geometry: SpectralTransformerEncoder, SpectralRetrieval,
DeterministicDrumNet, and ConditionalFlowUNet (Optimal Transport Conditional Flow Matching).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# SDF scaling constants mapping physical SDF (units: unit-area drum) <-> network space.
SDF_CLIP: float = 0.8
SDF_SCALE: float = 0.4  # network value = clip(sdf, -0.8, 0.8) / 0.4 in [-2, 2]


def encode_sdf(sdf: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    if isinstance(sdf, torch.Tensor):
        return torch.clamp(sdf, -SDF_CLIP, SDF_CLIP) / SDF_SCALE
    return np.clip(sdf, -SDF_CLIP, SDF_CLIP) / SDF_SCALE


def decode_sdf(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return x * SDF_SCALE


# ---------------------------------------------------------------------------
# Non-neural baseline: metric-scaled k-NN spectral retrieval
# ---------------------------------------------------------------------------


class SpectralRetrieval:
    """Nearest-neighbor retrieval baseline in standardized Weyl-normalized spectral space."""

    def __init__(self, k_max: int = 32) -> None:
        self.k_max = k_max
        self._keys: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._sdfs: np.ndarray | None = None
        self._families: np.ndarray | None = None

    @staticmethod
    def _vectorize(eigenvalues: np.ndarray, k: int) -> np.ndarray:
        """Compute scale-invariant log-ratio + Weyl-residual descriptor for first k modes."""
        lam = np.maximum(eigenvalues[:, :k].astype(np.float64), 1e-8)
        l1 = lam[:, :1]
        log_ratio = np.log(lam / l1)
        idx = np.arange(1, k + 1, dtype=np.float64)[None, :]
        weyl_res = lam / (4.0 * np.pi * idx) - 1.0
        return np.concatenate([log_ratio, weyl_res], axis=1)

    def fit(self, eigenvalues: np.ndarray, sdfs: np.ndarray, families: np.ndarray | None = None) -> None:
        desc = self._vectorize(eigenvalues, self.k_max)
        self._mean = desc.mean(axis=0)
        self._std = np.maximum(desc.std(axis=0), 1e-5)
        self._keys = (desc - self._mean) / self._std
        self._sdfs = sdfs.astype(np.float32)
        self._families = families

    def query(self, eigenvalues: np.ndarray, k: int | None = None, top_m: int = 1) -> np.ndarray:
        """Return indices (N, top_m) of closest training drums using only first k modes."""
        assert self._keys is not None and self._mean is not None and self._std is not None
        k_use = self.k_max if k is None else min(k, self.k_max)
        q = self._vectorize(eigenvalues, k_use)
        # Slices match [log_ratio[:k], weyl_res[:k]] columns in full k_max descriptor.
        col_idx = np.concatenate([np.arange(k_use), self.k_max + np.arange(k_use)])
        q_norm = (q - self._mean[col_idx]) / self._std[col_idx]
        ref = self._keys[:, col_idx]
        # Squared Euclidean distance via expansion (fast BLAS gemm).
        q2 = np.sum(q_norm * q_norm, axis=1, keepdims=True)
        r2 = np.sum(ref * ref, axis=1, keepdims=True).T
        d2 = np.maximum(q2 + r2 - 2.0 * (q_norm @ ref.T), 0.0)
        if top_m == 1:
            return np.argmin(d2, axis=1)[:, None]
        part = np.argpartition(d2, top_m - 1, axis=1)[:, :top_m]
        rows = np.arange(d2.shape[0])[:, None]
        order = np.argsort(d2[rows, part], axis=1)
        return part[rows, order]

    def predict_sdfs(self, eigenvalues: np.ndarray, k: int | None = None) -> np.ndarray:
        assert self._sdfs is not None
        idx = self.query(eigenvalues, k=k, top_m=1)[:, 0]
        return self._sdfs[idx]


# ---------------------------------------------------------------------------
# Shared conditioning encoder: Variable-K Spectral Transformer
# ---------------------------------------------------------------------------


class SinusoidalEmbedding(nn.Module):
    """Standard sinusoidal positional / timestep embedding."""

    def __init__(self, dim: int, max_period: float = 1000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class SpectralTransformerEncoder(nn.Module):
    """Variable-K Transformer encoder over per-mode spectral features (B, K_max, 5).

    Supports arbitrary overtone truncation via a boolean validity mask (True = observed).
    Also supports classifier-free guidance (CFG) null conditioning via a learned null vector.
    """

    def __init__(
        self,
        in_features: int = 5,
        k_max: int = 32,
        d_model: int = 160,
        nhead: int = 4,
        num_layers: int = 4,
        d_cond: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.k_max = k_max
        self.d_model = d_model
        self.d_cond = d_cond

        self.in_proj = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mode_pos = nn.Parameter(torch.randn(1, k_max, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.k_frac_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.cond_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        # Learned unconditional embedding for classifier-free guidance.
        self.null_cond = nn.Parameter(torch.zeros(1, d_cond))
        self.null_tokens = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(
        self,
        feats: torch.Tensor,
        mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode spectrum into global conditioning vector and per-mode context tokens.

        Args:
            feats: (B, K_max, 5)
            mask:  (B, K_max) bool, True where overtone is observed
            drop_mask: optional (B,) bool, True where conditioning is dropped (for CFG)

        Returns:
            cond: (B, d_cond)
            tokens: (B, K_max, d_model)
            tok_mask: (B, K_max) bool (True = valid)
        """
        bsz, k_len, _ = feats.shape
        x = self.in_proj(feats) + self.mode_pos[:, :k_len, :]
        # Inject explicit observed fraction K / K_max into CLS token.
        k_frac = mask.float().sum(dim=1, keepdim=True) / float(self.k_max)
        cls = self.cls_token.expand(bsz, -1, -1) + self.k_frac_proj(k_frac).unsqueeze(1)
        seq = torch.cat([cls, x], dim=1)

        cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=mask.device)
        key_padding_mask = ~torch.cat([cls_valid, mask], dim=1)  # True = ignore
        h = self.transformer(seq, src_key_padding_mask=key_padding_mask)
        h = self.out_norm(h)

        cls_out = h[:, 0, :]
        tok_out = h[:, 1:, :]
        # Masked mean pool over valid mode tokens.
        w = mask.float().unsqueeze(-1)
        mean_out = (tok_out * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        cond = self.cond_proj(torch.cat([cls_out, mean_out], dim=-1))

        if drop_mask is not None and drop_mask.any():
            dm = drop_mask[:, None]
            cond = torch.where(dm, self.null_cond.expand_as(cond), cond)
            tok_out = torch.where(dm[:, :, None], self.null_tokens.expand_as(tok_out), tok_out)
            # Keep masked tokens valid for dropped rows? Safer: leave tok_mask True on index 0
            # when dropped so cross-attention softmax never receives all -inf.
            safe_mask = mask.clone()
            safe_mask[drop_mask, 0] = True
            return cond, tok_out, safe_mask

        return cond, tok_out, mask


# ---------------------------------------------------------------------------
# Baseline 2: Deterministic Spectral-to-SDF Inverse Network
# ---------------------------------------------------------------------------


class _FilmResBlock(nn.Module):
    def __init__(self, channels: int, d_cond: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film = nn.Linear(d_cond, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return x + h


class DeterministicDrumNet(nn.Module):
    """Point-estimate inverse network mapping spectrum -> single canonical SDF."""

    def __init__(
        self,
        grid_size: int = 64,
        k_max: int = 32,
        d_model: int = 160,
        d_cond: int = 256,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.encoder = SpectralTransformerEncoder(k_max=k_max, d_model=d_model, d_cond=d_cond)
        self.seed_channels = base_channels * 4
        self.seed_proj = nn.Linear(d_cond, self.seed_channels * 4 * 4)

        self.up8 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(self.seed_channels, base_channels * 4, 3, padding=1))
        self.b8 = _FilmResBlock(base_channels * 4, d_cond)
        self.up16 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base_channels * 4, base_channels * 3, 3, padding=1))
        self.b16 = _FilmResBlock(base_channels * 3, d_cond)
        self.up32 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base_channels * 3, base_channels * 2, 3, padding=1))
        self.b32 = _FilmResBlock(base_channels * 2, d_cond)
        # Upsample 32 -> 64 cleanly via PixelShuffle(2) + 3x3 seam smoother (fast on MPS, sharp boundaries).
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(),
            nn.Conv2d(base_channels * 2, 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.Conv2d(1, 1, 3, padding=1),
        )

    def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        cond, _, _ = self.encoder(feats, mask)
        h = self.seed_proj(cond).view(feats.shape[0], self.seed_channels, 4, 4)
        h = self.b8(self.up8(h), cond)
        h = self.b16(self.up16(h), cond)
        h = self.b32(self.up32(h), cond)
        out = self.out(h)
        if out.shape[-1] != self.grid_size:
            out = F.interpolate(out, size=(self.grid_size, self.grid_size), mode="bilinear", align_corners=False)
        return out


# ---------------------------------------------------------------------------
# Main Model: Conditional Flow Matching U-Net with AdaGN + Spectral Cross-Attention
# ---------------------------------------------------------------------------


class _AdaGNResBlock(nn.Module):
    """Residual block modulated by time+spectrum conditioning via Adaptive GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, d_cond: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.cond_proj = nn.Linear(d_cond, out_ch * 2)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class _SpatialSelfCrossAttn(nn.Module):
    """Lightweight self-attention + cross-attention to spectral mode tokens at low resolution."""

    def __init__(self, channels: int, d_ctx: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm_self = nn.GroupNorm(8, channels)
        self.self_attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(channels)
        self.ctx_proj = nn.Linear(d_ctx, channels)
        self.cross_attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, ctx_mask: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = self.norm_self(x).flatten(2).transpose(1, 2)  # (B, HW, C)
        sa, _ = self.self_attn(seq, seq, seq, need_weights=False)
        seq = seq + sa
        kv = self.ctx_proj(ctx)
        ca, _ = self.cross_attn(
            self.norm_cross(seq),
            kv,
            kv,
            key_padding_mask=~ctx_mask,
            need_weights=False,
        )
        seq = seq + ca
        seq = seq + self.ff(self.norm_ff(seq))
        return x + seq.transpose(1, 2).view(b, c, h, w)


class ConditionalFlowUNet(nn.Module):
    """Velocity network v_theta(x_t, t, spectrum) for OT Conditional Flow Matching over 2D SDFs.

    Uses lossless space-to-depth (PixelUnshuffle(2)) -> multi-scale AdaGN U-Net with global
    spectral cross-attention at 8x8 and 4x4 -> depth-to-space (PixelShuffle(2)) + 3x3 smoother,
    preserving exact 64x64 SDF resolution with ~4x lower activation bandwidth.
    """

    def __init__(
        self,
        grid_size: int = 64,
        k_max: int = 32,
        base_channels: int = 32,
        ch_mults: tuple[int, ...] = (1, 2, 3, 4),
        d_model: int = 160,
        d_cond: int = 256,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        half_sz = grid_size // 2
        self.encoder = SpectralTransformerEncoder(
            k_max=k_max, d_model=d_model, d_cond=d_cond, dropout=dropout
        )
        self.time_emb = nn.Sequential(
            SinusoidalEmbedding(d_cond, max_period=1000.0),
            nn.Linear(d_cond, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self.cond_fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

        # Register normalized (x, y) CoordConv grid at space-to-depth resolution (H/2 x W/2).
        coords = torch.linspace(-1.0, 1.0, half_sz)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.unshuffle = nn.PixelUnshuffle(2)
        c0, c1, c2, c3 = (base_channels * m for m in ch_mults)
        self.stem = nn.Conv2d(4 + 2, c0, 3, padding=1)  # 4 sub-pixel SDF channels + (gx, gy)

        # Encoder: 32 -> 16 -> 8 -> 4
        self.enc0 = _AdaGNResBlock(c0, c0, d_cond, dropout=dropout)
        self.down1 = nn.Conv2d(c0, c1, 4, stride=2, padding=1)

        self.enc1 = _AdaGNResBlock(c1, c1, d_cond, dropout=dropout)
        self.down2 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)

        self.enc2 = _AdaGNResBlock(c2, c2, d_cond, dropout=dropout)
        self.attn2 = _SpatialSelfCrossAttn(c2, d_model, num_heads=4)
        self.down3 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)

        # Bottleneck at 4x4 (16 tokens: fast global self + spectral cross-attention).
        self.mid1 = _AdaGNResBlock(c3, c3, d_cond, dropout=dropout)
        self.mid_attn = _SpatialSelfCrossAttn(c3, d_model, num_heads=4)
        self.mid2 = _AdaGNResBlock(c3, c3, d_cond, dropout=dropout)

        # Decoder: 4 -> 8 -> 16 -> 32 -> PixelShuffle(2) -> 64
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = _AdaGNResBlock(c3 + c2, c2, d_cond, dropout=dropout)
        self.dec_attn2 = _SpatialSelfCrossAttn(c2, d_model, num_heads=4)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = _AdaGNResBlock(c2 + c1, c1, d_cond, dropout=dropout)

        self.up0 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec0 = _AdaGNResBlock(c1 + c0, c0, d_cond, dropout=dropout)

        self.head_pre = nn.Sequential(
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv2d(c0, 4, 3, padding=1),
        )
        self.shuffle = nn.PixelShuffle(2)
        self.head_smooth = nn.Conv2d(1, 1, 3, padding=1)
        nn.init.zeros_(self.head_pre[-1].weight)
        nn.init.zeros_(self.head_pre[-1].bias)
        nn.init.zeros_(self.head_smooth.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        feats: torch.Tensor,
        mask: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if encoded is None:
            spec_cond, spec_toks, tok_mask = self.encoder(feats, mask, drop_mask=drop_mask)
        else:
            spec_cond, spec_toks, tok_mask = encoded

        c = self.cond_fuse(self.time_emb(t) + spec_cond)
        x_s2d = self.unshuffle(x_t)  # (B, 4, H/2, W/2)
        coords = self.coord_grid.expand(x_t.shape[0], -1, -1, -1)
        if coords.shape[-2:] != x_s2d.shape[-2:]:
            coords = F.interpolate(coords, size=x_s2d.shape[-2:], mode="bilinear", align_corners=False)
        h = self.stem(torch.cat([x_s2d, coords], dim=1))

        s0 = self.enc0(h, c)
        s1 = self.enc1(self.down1(s0), c)
        s2 = self.attn2(self.enc2(self.down2(s1), c), spec_toks, tok_mask)

        h = self.mid2(self.mid_attn(self.mid1(self.down3(s2), c), spec_toks, tok_mask), c)

        h = self.dec_attn2(self.dec2(torch.cat([self.up2(h), s2], dim=1), c), spec_toks, tok_mask)
        h = self.dec1(torch.cat([self.up1(h), s1], dim=1), c)
        h = self.dec0(torch.cat([self.up0(h), s0], dim=1), c)
        out = self.shuffle(self.head_pre(h))
        return out + self.head_smooth(out)

    def encode_condition(
        self, feats: torch.Tensor, mask: torch.Tensor, drop_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(feats, mask, drop_mask=drop_mask)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
