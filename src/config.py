"""
TimesFM-Layoffs: Configuration System
Mirrors Google TimesFM's ForecastConfig + ModelConfig design.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ForecastConfig:
    """
    Runtime forecast configuration — passed to model.compile().
    Mirrors TimesFM 2.5's ForecastConfig interface.
    """
    max_context: int = 512            # max input context tokens
    max_horizon: int = 12             # max forecast steps (months)
    normalize_inputs: bool = True     # z-score normalize each series
    use_continuous_quantile_head: bool = True
    force_flip_invariance: bool = True  # model should handle reversed series
    infer_is_positive: bool = True      # auto-detect non-negative series
    fix_quantile_crossing: bool = True  # isotonic regression fix
    quantile_levels: List[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    )
    freq: Optional[str] = "M"           # 'M'=monthly, 'Q'=quarterly, 'W'=weekly
    use_xreg: bool = True               # use external regressors (covariates)


@dataclass
class ModelConfig:
    """
    Architecture hyperparameters.
    Scaled-down version of TimesFM 2.5 (200M params, decoder-only transformer).
    """
    # Patching
    patch_size: int = 32              # number of time steps per patch
    patch_stride: int = 16            # stride between patches

    # Transformer
    d_model: int = 256                # embedding dimension
    n_heads: int = 8                  # attention heads
    n_layers: int = 6                 # decoder-only layers
    d_ff: int = 1024                  # feed-forward dimension
    dropout: float = 0.1
    max_seq_len: int = 1024           # max positional encoding length

    # Quantile head
    n_quantiles: int = 9              # 10th..90th in steps of 10
    quantile_head_hidden: int = 128

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 32
    max_epochs: int = 200
    early_stop_patience: int = 20
    gradient_clip: float = 1.0

    # XReg (external regressors)
    xreg_dim: int = 8                 # number of covariate features
    xreg_hidden: int = 64


@dataclass
class DataConfig:
    """
    Data pipeline configuration.
    """
    companies: List[str] = field(
        default_factory=lambda: ["Meta", "Amazon", "Apple", "Netflix", "Google"]
    )
    date_col: str = "date"
    target_col: str = "layoffs"       # number of employees laid off
    pct_col: str = "pct_workforce"    # % of workforce
    covariates: List[str] = field(
        default_factory=lambda: [
            "fed_funds_rate",
            "nasdaq_return_3m",
            "sp500_return_3m",
            "hiring_index",           # inverted — proxy from job postings
            "earnings_surprise",      # quarterly earnings beat/miss
            "macro_uncertainty_vix",
            "ai_investment_index",    # proxy: LLM funding rounds
            "revenue_growth_yoy",
        ]
    )
    train_end: str = "2024-12-31"
    val_end: str = "2025-06-30"
    # Everything after val_end is forecast territory
    horizons: List[int] = field(default_factory=lambda: [3, 6, 12])
    min_series_length: int = 24       # minimum months of history required
