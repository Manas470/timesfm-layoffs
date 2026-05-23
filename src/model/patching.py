"""
TimesFM-Layoffs: Patching Layer
Converts raw time series into non-overlapping patch embeddings.
Mirrors TimesFM's patching design: patch → linear projection → positional encoding.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from typing import Tuple


class PatchEmbedding(nn.Module):
    """
    1D patching for time series.
    Input : (B, T) — batch of time series
    Output: (B, N_patches, d_model)
    """

    def __init__(
        self,
        patch_size: int,
        patch_stride: int,
        d_model: int,
        max_patches: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.d_model = d_model

        # Linear projection of each patch
        self.projection = nn.Linear(patch_size, d_model)

        # Positional encoding (learned)
        self.pos_embed = nn.Embedding(max_patches, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        x: (B, T)
        Returns patches: (B, N, d_model), n_patches: int
        """
        B, T = x.shape
        # Pad if needed
        n_patches = math.ceil(max(T - self.patch_size, 0) / self.patch_stride) + 1
        pad_len = max(0, (n_patches - 1) * self.patch_stride + self.patch_size - T)
        if pad_len > 0:
            x = torch.nn.functional.pad(x, (0, pad_len))  # right pad with zeros

        patches = x.unfold(-1, self.patch_size, self.patch_stride)  # (B, N, patch_size)
        n = patches.shape[1]
        embedded = self.projection(patches)  # (B, N, d_model)

        pos_ids = torch.arange(n, device=x.device).unsqueeze(0)  # (1, N)
        embedded = embedded + self.pos_embed(pos_ids)
        embedded = self.dropout(self.norm(embedded))
        return embedded, n


class XRegProjection(nn.Module):
    """
    Projects external regressors (covariates) to d_model space,
    then fuses with patch embeddings via additive cross-attention summary.
    Mirrors TimesFM 2.5's XReg module.
    """

    def __init__(self, xreg_dim: int, xreg_hidden: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(xreg_dim, xreg_hidden),
            nn.GELU(),
            nn.Linear(xreg_hidden, d_model),
        )
        self.gate = nn.Linear(d_model * 2, d_model)

    def forward(
        self,
        patch_embed: torch.Tensor,   # (B, N, d_model)
        xreg: torch.Tensor,          # (B, T_xreg, xreg_dim)
    ) -> torch.Tensor:
        # Pool xreg to match patch count
        T = xreg.shape[1]
        N = patch_embed.shape[1]
        if T != N:
            xreg = torch.nn.functional.interpolate(
                xreg.transpose(1, 2),
                size=N,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        xreg_proj = self.net(xreg)  # (B, N, d_model)
        concat = torch.cat([patch_embed, xreg_proj], dim=-1)  # (B, N, 2*d_model)
        gate = torch.sigmoid(self.gate(concat))
        return patch_embed + gate * xreg_proj
