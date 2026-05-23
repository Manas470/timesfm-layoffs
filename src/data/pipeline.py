"""
TimesFM-Layoffs: Data Pipeline
Handles ingestion, validation, normalization, train/val split.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from ..config import DataConfig, ForecastConfig

logger = logging.getLogger(__name__)


class LayoffDataset:
    """
    Encapsulates a single company's layoff time series + covariates.
    Mirrors TimesFM's internal series representation.
    """

    def __init__(
        self,
        company: str,
        dates: pd.DatetimeIndex,
        target: np.ndarray,
        covariates: Optional[np.ndarray] = None,
        target_mean: float = 0.0,
        target_std: float = 1.0,
    ):
        self.company = company
        self.dates = dates
        self.target = target                    # raw values
        self.covariates = covariates            # shape (T, d_cov) or None
        self.target_mean = target_mean
        self.target_std = target_std
        self.normalized = (target - target_mean) / (target_std + 1e-8)

    def __len__(self):
        return len(self.target)

    def get_context_window(self, end_idx: int, window: int) -> np.ndarray:
        start = max(0, end_idx - window)
        return self.normalized[start:end_idx]

    def get_covariate_window(self, end_idx: int, window: int) -> Optional[np.ndarray]:
        if self.covariates is None:
            return None
        start = max(0, end_idx - window)
        return self.covariates[start:end_idx]


class DataPipeline:
    """
    End-to-end data pipeline:
    1. Load CSV
    2. Validate schema
    3. Fill gaps (monthly cadence enforcement)
    4. Feature engineering
    5. Normalize per-series
    6. Train/val/test split
    """

    def __init__(self, data_cfg: DataConfig, forecast_cfg: ForecastConfig):
        self.data_cfg = data_cfg
        self.forecast_cfg = forecast_cfg
        self._raw: Optional[pd.DataFrame] = None
        self._datasets: Dict[str, LayoffDataset] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, csv_path: str) -> "DataPipeline":
        """Load raw CSV and validate required columns."""
        df = pd.read_csv(csv_path, parse_dates=[self.data_cfg.date_col])
        required = {self.data_cfg.date_col, self.data_cfg.target_col, "company"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")
        df = df.sort_values([self.data_cfg.date_col, "company"]).reset_index(drop=True)
        self._raw = df
        logger.info(f"Loaded {len(df)} rows for {df['company'].nunique()} companies")
        return self

    def build(self) -> "DataPipeline":
        """Build per-company LayoffDataset objects with covariates."""
        if self._raw is None:
            raise RuntimeError("Call .load() before .build()")
        for company in self.data_cfg.companies:
            df_c = self._raw[self._raw["company"] == company].copy()
            if len(df_c) < self.data_cfg.min_series_length:
                logger.warning(f"{company}: only {len(df_c)} rows, skipping")
                continue
            df_c = df_c.set_index(self.data_cfg.date_col).sort_index()
            # Enforce monthly cadence
            df_c = df_c.resample("MS").sum(numeric_only=True).fillna(0)
            # Recalculate pct_workforce from first available (can be 0 for months w/ no events)
            target = df_c[self.data_cfg.target_col].values.astype(np.float32)
            # Build covariate matrix
            cov_cols = [c for c in self.data_cfg.covariates if c in df_c.columns]
            if cov_cols:
                covariates = df_c[cov_cols].values.astype(np.float32)
                covariates = self._normalize_covariates(covariates)
            else:
                covariates = None
            # Per-series normalization (non-negative series: shift by mean)
            tmean = float(np.mean(target))
            tstd = float(np.std(target)) + 1e-8
            dataset = LayoffDataset(
                company=company,
                dates=df_c.index,
                target=target,
                covariates=covariates,
                target_mean=tmean,
                target_std=tstd,
            )
            self._datasets[company] = dataset
            logger.info(
                f"{company}: {len(dataset)} months, "
                f"total_layoffs={int(target.sum())}, "
                f"mean={tmean:.1f}, std={tstd:.1f}"
            )
        return self

    def get_splits(
        self,
        company: str,
    ) -> Tuple[LayoffDataset, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (dataset, train_idx, val_idx, test_idx) index arrays.
        """
        ds = self._datasets[company]
        train_mask = ds.dates <= pd.Timestamp(self.data_cfg.train_end)
        val_mask = (ds.dates > pd.Timestamp(self.data_cfg.train_end)) & (
            ds.dates <= pd.Timestamp(self.data_cfg.val_end)
        )
        test_mask = ds.dates > pd.Timestamp(self.data_cfg.val_end)
        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]
        test_idx = np.where(test_mask)[0]
        return ds, train_idx, val_idx, test_idx

    def get_all_companies(self) -> List[str]:
        return list(self._datasets.keys())

    def get_dataset(self, company: str) -> LayoffDataset:
        return self._datasets[company]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_covariates(cov: np.ndarray) -> np.ndarray:
        """Z-score normalize each covariate column independently."""
        mean = cov.mean(axis=0, keepdims=True)
        std = cov.std(axis=0, keepdims=True) + 1e-8
        return (cov - mean) / std

    def summary(self) -> pd.DataFrame:
        rows = []
        for company, ds in self._datasets.items():
            rows.append(
                {
                    "company": company,
                    "n_months": len(ds),
                    "total_layoffs": int(ds.target.sum()),
                    "max_single_event": int(ds.target.max()),
                    "n_layoff_months": int((ds.target > 0).sum()),
                    "mean_layoffs": round(float(ds.target.mean()), 1),
                    "start_date": str(ds.dates[0].date()),
                    "end_date": str(ds.dates[-1].date()),
                }
            )
        return pd.DataFrame(rows)
