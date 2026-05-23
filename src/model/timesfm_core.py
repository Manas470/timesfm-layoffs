"""
TimesFM-Layoffs: Core Decoder-Only Transformer
Implements the causal (decoder-only) transformer backbone from TimesFM.
Architecture: Patch → Embed → N × CausalSelfAttention → QuantileHead
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from ..config import ModelConfig
from .patching import PatchEmbedding, XRegProjection
from .quantile_head import ContinuousQuantileHead


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.
    Exactly as in TimesFM: each patch can only attend to earlier patches.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (B, N, H, head_dim)
        q = q.transpose(1, 2)  # (B, H, N, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / self.scale  # (B, H, N, N)

        # Causal mask
        causal = torch.triu(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = self.dropout(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.out_proj(out)


class DecoderBlock(nn.Module):
    """Single transformer decoder layer (no cross-attention — self only)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class TimesFMCore(nn.Module):
    """
    Full decoder-only TimesFM-inspired model.

    Forward pass:
        context: (B, T) normalized time series
        xreg   : (B, T, d_xreg) external covariates [optional]
    Returns:
        point_forecast   : (B, horizon)
        quantile_forecast: (B, horizon, n_quantiles)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.patcher = PatchEmbedding(
            patch_size=cfg.patch_size,
            patch_stride=cfg.patch_stride,
            d_model=cfg.d_model,
            dropout=cfg.dropout,
        )

        self.xreg_proj = XRegProjection(
            xreg_dim=cfg.xreg_dim,
            xreg_hidden=cfg.xreg_hidden,
            d_model=cfg.d_model,
        )

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)

        self.quantile_head = ContinuousQuantileHead(
            d_model=cfg.d_model,
            n_quantiles=cfg.n_quantiles,
            hidden=cfg.quantile_head_hidden,
        )

        # Point forecast head
        self.point_head = nn.Linear(cfg.d_model, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def encode(
        self,
        context: torch.Tensor,
        xreg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode context to patch embeddings. Returns (B, N_patches, d_model)."""
        embedded, n = self.patcher(context)
        if xreg is not None:
            embedded = self.xreg_proj(embedded, xreg)
        for block in self.blocks:
            embedded = block(embedded)
        return self.norm(embedded)

    def decode_horizon(
        self,
        encoded: torch.Tensor,
        horizon: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Auto-regressive decoding for `horizon` steps.
        Uses the last encoded patch as seed and rolls forward.
        Returns point (B, horizon) and quantiles (B, horizon, Q).
        """
        B = encoded.shape[0]
        points = []
        quants = []

        # Use last N encoded states as rolling context
        h = encoded  # (B, N, d_model)
        for _ in range(horizon):
            # Attend over all available encoded patches
            for block in self.blocks:
                h = block(h)
            h_norm = self.norm(h)
            last = h_norm[:, -1, :]  # (B, d_model) — most recent patch
            pt = self.point_head(last).squeeze(-1)  # (B,)
            qt = self.quantile_head(last)            # (B, Q)
            points.append(pt)
            quants.append(qt)
            # Append last prediction as new "patch" embedding
            new_patch = self.patcher.projection(
                pt.unsqueeze(-1).expand(B, self.cfg.patch_size)
            ).unsqueeze(1)  # (B, 1, d_model)
            h = torch.cat([h, new_patch], dim=1)

        return (
            torch.stack(points, dim=1),    # (B, horizon)
            torch.stack(quants, dim=1),    # (B, horizon, Q)
        )

    def forward(
        self,
        context: torch.Tensor,
        horizon: int,
        xreg: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encode(context, xreg)
        return self.decode_horizon(encoded, horizon)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
