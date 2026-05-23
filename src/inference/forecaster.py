"""
TimesFM-Layoffs: Inference / Forecast Engine
Generates multi-horizon forecasts with confidence intervals for all companies.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional

from ..config import ForecastConfig, ModelConfig, DataConfig
from ..data.pipeline import DataPipeline, LayoffDataset
from ..model.timesfm_core import TimesFMCore
from ..model.quantile_head import isotonic_fix

logger = logging.getLogger(__name__)

QUANTILE_LABELS = ["q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90"]


class ForecastResult:
    """Container for a single company's multi-horizon forecast."""

    def __init__(
        self,
        company: str,
        forecast_dates: pd.DatetimeIndex,
        point: np.ndarray,                 # (horizon,)
        quantiles: np.ndarray,             # (horizon, Q)
        quantile_labels: List[str],
        historical_dates: pd.DatetimeIndex,
        historical_values: np.ndarray,
        risk_score: float,
    ):
        self.company = company
        self.forecast_dates = forecast_dates
        self.point = point
        self.quantiles = quantiles
        self.quantile_labels = quantile_labels
        self.historical_dates = historical_dates
        self.historical_values = historical_values
        self.risk_score = risk_score

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for i, dt in enumerate(self.forecast_dates):
            row = {
                "date": dt,
                "company": self.company,
                "point_forecast": round(float(self.point[i]), 1),
            }
            for j, lbl in enumerate(self.quantile_labels):
                row[lbl] = round(float(self.quantiles[i, j]), 1)
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self) -> str:
        total = self.point.sum()
        p90_total = self.quantiles[:, -1].sum()
        return (
            f"{self.company}: predicted {int(total):,} layoffs over "
            f"{len(self.forecast_dates)} months "
            f"(90th pct: {int(p90_total):,}) | risk={self.risk_score:.2f}"
        )


class Forecaster:
    """
    Runs inference using a trained TimesFMCore model.
    Supports:
    - Multiple horizons (3, 6, 12 months)
    - Quantile forecast with isotonic correction
    - Denormalization back to head-count scale
    - Risk score computation
    """

    def __init__(
        self,
        model: TimesFMCore,
        pipeline: DataPipeline,
        forecast_cfg: ForecastConfig,
        data_cfg: DataConfig,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.pipeline = pipeline
        self.forecast_cfg = forecast_cfg
        self.data_cfg = data_cfg
        self.device = device

    def forecast_company(
        self,
        company: str,
        horizon: int,
    ) -> ForecastResult:
        """Generate forecast for a single company at given horizon."""
        ds = self.pipeline.get_dataset(company)

        # Use the full available history as context
        context_len = min(self.forecast_cfg.max_context, len(ds))
        ctx = torch.tensor(
            ds.normalized[-context_len:], dtype=torch.float32
        ).unsqueeze(0).to(self.device)  # (1, T)

        xreg = None
        if ds.covariates is not None and self.forecast_cfg.use_xreg:
            cov = ds.covariates[-context_len:]
            xreg = torch.tensor(cov, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            point_norm, quant_norm = self.model(ctx, horizon, xreg)

        # Denormalize
        point_raw = point_norm.squeeze(0).cpu().numpy() * ds.target_std + ds.target_mean
        quant_raw = quant_norm.squeeze(0).cpu().numpy() * ds.target_std + ds.target_mean

        # Fix quantile crossing via isotonic regression
        if self.forecast_cfg.fix_quantile_crossing:
            quant_raw = isotonic_fix(quant_raw)

        # Infer non-negative (layoffs can't be negative)
        if self.forecast_cfg.infer_is_positive:
            point_raw = np.maximum(point_raw, 0)
            quant_raw = np.maximum(quant_raw, 0)

        # Forecast dates (months following last known date)
        last_date = ds.dates[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
        )

        risk_score = self._compute_risk_score(point_raw, quant_raw, ds)

        return ForecastResult(
            company=company,
            forecast_dates=forecast_dates,
            point=point_raw,
            quantiles=quant_raw,
            quantile_labels=QUANTILE_LABELS,
            historical_dates=ds.dates,
            historical_values=ds.target,
            risk_score=risk_score,
        )

    def forecast_all(
        self,
        horizons: Optional[List[int]] = None,
    ) -> Dict[str, Dict[int, ForecastResult]]:
        """
        Run forecasts for all companies at multiple horizons.
        Returns: {company: {horizon: ForecastResult}}
        """
        if horizons is None:
            horizons = self.data_cfg.horizons

        results: Dict[str, Dict[int, ForecastResult]] = {}
        for company in self.pipeline.get_all_companies():
            results[company] = {}
            for h in horizons:
                logger.info(f"Forecasting {company} @ {h}m horizon...")
                results[company][h] = self.forecast_company(company, h)
                logger.info(results[company][h].summary())
        return results

    def to_combined_dataframe(
        self,
        results: Dict[str, Dict[int, ForecastResult]],
    ) -> pd.DataFrame:
        """Flatten all results into a single DataFrame."""
        dfs = []
        for company, horizon_map in results.items():
            for horizon, fr in horizon_map.items():
                df = fr.to_dataframe()
                df["horizon"] = horizon
                df["risk_score"] = fr.risk_score
                dfs.append(df)
        return pd.concat(dfs, ignore_index=True)

    # ------------------------------------------------------------------
    # Risk Scoring
    # ------------------------------------------------------------------

    def _compute_risk_score(
        self,
        point: np.ndarray,
        quantiles: np.ndarray,
        ds: LayoffDataset,
    ) -> float:
        """
        Composite risk score [0-10] based on:
        - Forecast magnitude relative to historical
        - Uncertainty (spread between q10 and q90)
        - Trend momentum (recent slope)
        - Macro stress (last VIX reading if available)
        """
        # 1. Magnitude score: predicted total vs historical mean non-zero months
        nonzero_hist = ds.target[ds.target > 0]
        hist_avg = float(nonzero_hist.mean()) if len(nonzero_hist) > 0 else 1.0
        magnitude = min(point.mean() / (hist_avg + 1e-6), 3.0)  # cap at 3×

        # 2. Uncertainty score: normalized IQR
        q10 = quantiles[:, 0]
        q90 = quantiles[:, -1]
        iqr = (q90 - q10).mean()
        uncertainty = min(iqr / (hist_avg + 1e-6), 2.0)

        # 3. Trend score: is the recent series accelerating?
        recent = ds.target[-12:].astype(float)
        if len(recent) >= 6:
            slope = np.polyfit(np.arange(len(recent)), recent, 1)[0]
            trend = min(max(slope / (hist_avg / 12 + 1e-6), -1.0), 1.0)
        else:
            trend = 0.0

        raw = 3.0 * magnitude + 2.0 * uncertainty + 1.5 * max(trend, 0)
        # Normalize to [0, 10]
        score = min(raw / 1.5, 10.0)
        return round(float(score), 2)
