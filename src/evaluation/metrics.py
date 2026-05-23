"""
TimesFM-Layoffs: Evaluation Metrics
MAE, RMSE, MASE, Pinball coverage, Winkler interval score.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations
import numpy as np
from typing import Dict, List


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> float:
    """Mean Absolute Scaled Error (scale-free)."""
    naive_mae = mae(y_train[1:], y_train[:-1])
    return mae(y_true, y_pred) / (naive_mae + 1e-8)


def coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> float:
    """Empirical coverage of a prediction interval."""
    inside = (y_true >= y_lower) & (y_true <= y_upper)
    return float(inside.mean())


def winkler_score(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    alpha: float,
) -> float:
    """
    Winkler interval score — penalizes width and misses.
    alpha: significance level (e.g., 0.2 for 80% PI)
    """
    width = y_upper - y_lower
    penalty_lower = 2.0 / alpha * np.maximum(y_lower - y_true, 0)
    penalty_upper = 2.0 / alpha * np.maximum(y_true - y_upper, 0)
    return float(np.mean(width + penalty_lower + penalty_upper))


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred_point: np.ndarray,
    y_pred_quantiles: np.ndarray,
    y_train: np.ndarray,
    quantile_levels: List[float],
) -> Dict[str, float]:
    """Full evaluation suite."""
    results = {
        "MAE": mae(y_true, y_pred_point),
        "RMSE": rmse(y_true, y_pred_point),
        "MASE": mase(y_true, y_pred_point, y_train),
    }
    # 80% PI: q10 to q90
    if len(quantile_levels) >= 9:
        q10_idx = 0
        q90_idx = 8
        lower = y_pred_quantiles[:, q10_idx]
        upper = y_pred_quantiles[:, q90_idx]
        results["Coverage_80"] = coverage(y_true, lower, upper)
        results["Winkler_80"] = winkler_score(y_true, lower, upper, alpha=0.2)
    return results
