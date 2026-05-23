"""
TimesFM-Layoffs: Training Loop
Handles training, validation, early stopping, checkpointing.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ..config import ModelConfig, ForecastConfig, DataConfig
from ..data.pipeline import DataPipeline, LayoffDataset
from ..model.timesfm_core import TimesFMCore
from ..model.quantile_head import pinball_loss

logger = logging.getLogger(__name__)


class LayoffBatch:
    """Minimal batch container."""

    def __init__(self, context, targets, xreg=None):
        self.context = context    # (B, T)
        self.targets = targets    # (B, horizon)
        self.xreg = xreg         # (B, T, d_cov) or None


def build_sliding_windows(
    ds: LayoffDataset,
    indices: np.ndarray,
    context_len: int,
    horizon: int,
) -> List[Dict]:
    """
    Build (context, target) pairs from a single company's series
    using a sliding window approach.
    """
    samples = []
    all_idx = np.arange(len(ds))
    for end in indices:
        if end + horizon > len(ds):
            continue
        start = max(0, end - context_len)
        ctx = ds.normalized[start:end]
        tgt = ds.normalized[end : end + horizon]
        cov = (
            ds.covariates[start:end]
            if ds.covariates is not None
            else None
        )
        if len(ctx) < 4:  # skip very short contexts
            continue
        samples.append({"context": ctx, "target": tgt, "xreg": cov})
    return samples


def collate_fn(samples: List[Dict], context_len: int, d_xreg: int) -> LayoffBatch:
    """Pad & batch a list of samples."""
    B = len(samples)
    horizon = samples[0]["target"].shape[0]
    ctx_padded = np.zeros((B, context_len), dtype=np.float32)
    tgt = np.zeros((B, horizon), dtype=np.float32)
    has_xreg = samples[0]["xreg"] is not None
    xreg_padded = np.zeros((B, context_len, d_xreg), dtype=np.float32) if has_xreg else None

    for i, s in enumerate(samples):
        L = len(s["context"])
        ctx_padded[i, context_len - L :] = s["context"]
        tgt[i] = s["target"]
        if has_xreg and s["xreg"] is not None:
            Lx = min(L, s["xreg"].shape[0])
            xreg_padded[i, context_len - Lx :] = s["xreg"][-Lx:]

    return LayoffBatch(
        context=torch.tensor(ctx_padded),
        targets=torch.tensor(tgt),
        xreg=torch.tensor(xreg_padded) if has_xreg else None,
    )


class Trainer:
    """
    Full training orchestrator for TimesFMCore on layoff data.
    Supports:
    - Multi-company joint training (one model per all companies)
    - Mixed loss: MSE (point) + Pinball (quantile)
    - Cosine LR schedule with early stopping
    - Checkpoint save/restore
    """

    def __init__(
        self,
        model: TimesFMCore,
        pipeline: DataPipeline,
        model_cfg: ModelConfig,
        forecast_cfg: ForecastConfig,
        data_cfg: DataConfig,
        checkpoint_dir: str = "outputs/checkpoints",
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.pipeline = pipeline
        self.model_cfg = model_cfg
        self.forecast_cfg = forecast_cfg
        self.data_cfg = data_cfg
        self.checkpoint_dir = checkpoint_dir
        self.device = device

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.optimizer = AdamW(
            model.parameters(),
            lr=model_cfg.learning_rate,
            weight_decay=model_cfg.weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=model_cfg.max_epochs,
            eta_min=1e-6,
        )
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.history: Dict[str, List[float]] = {"train": [], "val": []}

    # ------------------------------------------------------------------

    def _build_dataset(self, split: str, horizon: int) -> List[Dict]:
        all_samples = []
        for company in self.pipeline.get_all_companies():
            ds, train_idx, val_idx, test_idx = self.pipeline.get_splits(company)
            idx = {"train": train_idx, "val": val_idx, "test": test_idx}[split]
            samples = build_sliding_windows(
                ds,
                idx,
                context_len=self.forecast_cfg.max_context,
                horizon=horizon,
            )
            all_samples.extend(samples)
        return all_samples

    def _run_epoch(
        self, samples: List[Dict], horizon: int, training: bool
    ) -> float:
        np.random.shuffle(samples) if training else None
        total_loss = 0.0
        n_batches = 0
        bs = self.model_cfg.batch_size

        for i in range(0, len(samples), bs):
            batch_samples = samples[i : i + bs]
            if not batch_samples:
                continue
            batch = collate_fn(
                batch_samples,
                self.forecast_cfg.max_context,
                self.model_cfg.xreg_dim,
            )
            ctx = batch.context.to(self.device)
            tgt = batch.targets.to(self.device)
            xreg = batch.xreg.to(self.device) if batch.xreg is not None else None

            with torch.set_grad_enabled(training):
                point_pred, quant_pred = self.model(ctx, horizon, xreg)
                mse = nn.functional.mse_loss(point_pred, tgt)
                # Quantile loss against median as proxy target
                pb = pinball_loss(
                    tgt[:, -1],
                    quant_pred[:, -1],
                    self.forecast_cfg.quantile_levels,
                )
                loss = 0.6 * mse + 0.4 * pb

            if training:
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.model_cfg.gradient_clip
                )
                self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train(self, horizon: int = 12) -> Dict[str, List[float]]:
        logger.info(
            f"Starting training | horizon={horizon} | "
            f"params={self.model.parameter_count():,} | device={self.device}"
        )
        train_samples = self._build_dataset("train", horizon)
        val_samples = self._build_dataset("val", horizon)
        logger.info(
            f"Train samples: {len(train_samples)} | Val samples: {len(val_samples)}"
        )

        for epoch in range(self.model_cfg.max_epochs):
            t0 = time.time()
            self.model.train()
            tr_loss = self._run_epoch(train_samples, horizon, training=True)

            self.model.eval()
            val_loss = self._run_epoch(val_samples, horizon, training=False)
            self.scheduler.step()

            self.history["train"].append(tr_loss)
            self.history["val"].append(val_loss)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch+1:3d}/{self.model_cfg.max_epochs} | "
                f"train={tr_loss:.4f} | val={val_loss:.4f} | "
                f"lr={self.optimizer.param_groups[0]['lr']:.2e} | {elapsed:.1f}s"
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save_checkpoint("best.pt")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.model_cfg.early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        self._load_checkpoint("best.pt")
        return self.history

    def _save_checkpoint(self, name: str):
        path = os.path.join(self.checkpoint_dir, name)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "best_val_loss": self.best_val_loss,
                "history": self.history,
            },
            path,
        )

    def _load_checkpoint(self, name: str):
        path = os.path.join(self.checkpoint_dir, name)
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            logger.info(f"Loaded best checkpoint from {path}")
