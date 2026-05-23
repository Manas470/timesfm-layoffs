"""
TimesFM-Layoffs: Continuous Quantile Head
Implements the optional continuous quantile prediction head from TimesFM 2.5.
Uses isotonic regression post-processing to fix quantile crossing.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import List


class ContinuousQuantileHead(nn.Module):
    """
    Maps d_model representation → Q quantile values.
    Architecture: Linear → GELU → Linear → softplus-sorted output
    The sorting guarantees non-crossing quantiles directly in-network.
    """

    def __init__(self, d_model: int, n_quantiles: int = 9, hidden: int = 128):
        super().__init__()
        self.n_quantiles = n_quantiles
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, d_model)
        Returns: (B, n_quantiles) — monotonically increasing per sample
        """
        raw = self.net(x)  # (B, Q)
        # Soft-sort via cumulative softplus → ensures q_1 ≤ q_2 ≤ ... ≤ q_Q
        deltas = torch.nn.functional.softplus(raw)
        sorted_q = torch.cumsum(deltas, dim=-1)
        # Shift to be centered on the median
        median_idx = self.n_quantiles // 2
        offset = sorted_q[:, median_idx:median_idx+1]
        sorted_q = sorted_q - offset
        return sorted_q


def isotonic_fix(quantiles: np.ndarray) -> np.ndarray:
    """
    Post-hoc isotonic regression fix for quantile crossing.
    Input : (H, Q) — horizon × quantiles
    Output: (H, Q) — non-crossing
    """
    from scipy.optimize import isotonic_regression
    H, Q = quantiles.shape
    fixed = quantiles.copy()
    for h in range(H):
        # Use scipy isotonic regression (ascending)
        try:
            result = isotonic_regression(quantiles[h], increasing=True)
            fixed[h] = result.x if hasattr(result, "x") else result
        except Exception:
            # Fallback: simple sort
            fixed[h] = np.sort(quantiles[h])
    return fixed


def pinball_loss(
    y_true: torch.Tensor,    # (B,)
    y_pred: torch.Tensor,    # (B, Q)
    quantile_levels: List[float],
    weights: List[float] | None = None,
) -> torch.Tensor:
    """
    Pinball (quantile regression) loss averaged over all quantiles.
    """
    device = y_pred.device
    levels = torch.tensor(quantile_levels, dtype=torch.float32, device=device)  # (Q,)
    y_true_exp = y_true.unsqueeze(-1).expand_as(y_pred)       # (B, Q)
    error = y_true_exp - y_pred                                # (B, Q)
    loss_q = torch.where(
        error >= 0,
        levels * error,
        (levels - 1.0) * error,
    )  # (B, Q)
    if weights is not None:
        w = torch.tensor(weights, dtype=torch.float32, device=device)
        loss_q = loss_q * w.unsqueeze(0)
    return loss_q.mean()
