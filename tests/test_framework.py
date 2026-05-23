"""
tests/test_framework.py
========================
Unit tests for core TimesFM-Layoffs framework components.
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>

Run: python -m pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

# ── Import core modules ────────────────────────────────────────────────────────
from run_predictions import (
    PatchEmbedder, CausalAttentionHead, DecoderBlock,
    QuantileHead, TimesFMNumpy, softmax, layer_norm, gelu,
    positional_encoding, compute_risk_score, LayoffDataset,
    COMPANIES,
)


# ── Helper fixtures ─────────────────────────────────────────────────────────
@pytest.fixture
def rng():
    return np.random.default_rng(0)

@pytest.fixture
def tiny_series(rng):
    return rng.standard_normal(32)

@pytest.fixture
def tiny_model():
    return TimesFMNumpy(d_model=16, d_ff=32, n_layers=2,
                       patch_size=4, stride=2, xreg_dim=4)


# ── Math utilities ────────────────────────────────────────────────────────────
class TestMathUtils:
    def test_softmax_sums_to_one(self):
        x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
        s = softmax(x)
        np.testing.assert_allclose(s.sum(axis=-1), 1.0, atol=1e-6)

    def test_softmax_monotone(self):
        x = np.array([1.0, 2.0, 3.0])
        s = softmax(x)
        assert s[0] < s[1] < s[2]

    def test_layer_norm_zero_mean(self):
        x = np.random.randn(4, 16)
        out = layer_norm(x)
        np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-5)

    def test_gelu_positive_at_large_x(self):
        assert gelu(np.array(10.0)) > 9.0
        assert gelu(np.array(-10.0)) < 0.0

    def test_positional_encoding_shape(self):
        pe = positional_encoding(20, 32)
        assert pe.shape == (20, 32)

    def test_positional_encoding_bounded(self):
        pe = positional_encoding(50, 64)
        assert pe.min() >= -1.0 - 1e-9
        assert pe.max() <= 1.0 + 1e-9


# ── PatchEmbedder ─────────────────────────────────────────────────────────────
class TestPatchEmbedder:
    def test_output_shape(self, tiny_series):
        emb = PatchEmbedder(patch_size=4, stride=2, d_model=16)
        out = emb(tiny_series)
        assert out.ndim == 2
        assert out.shape[1] == 16

    def test_at_least_one_patch(self):
        emb = PatchEmbedder(patch_size=4, stride=2, d_model=8)
        out = emb(np.array([1.0, 2.0, 3.0]))
        assert out.shape[0] >= 1

    def test_longer_series_more_patches(self, tiny_series):
        emb = PatchEmbedder(patch_size=4, stride=2, d_model=8)
        s_short = tiny_series[:8]
        s_long  = tiny_series
        assert emb(s_long).shape[0] >= emb(s_short).shape[0]


# ── CausalAttentionHead ───────────────────────────────────────────────────────
class TestCausalAttention:
    def test_output_shape(self):
        attn = CausalAttentionHead(d_model=16)
        x = np.random.randn(5, 16)
        out = attn(x)
        assert out.shape == (5, 16)

    def test_causal_property(self):
        """Earlier tokens should not be influenced by later tokens."""
        attn = CausalAttentionHead(d_model=16, rng=np.random.default_rng(7))
        x = np.random.randn(4, 16)
        out_original = attn(x).copy()
        # Modify last token
        x2 = x.copy()
        x2[-1] += 100
        out_modified = attn(x2)
        # First token output should be identical
        np.testing.assert_allclose(out_original[0], out_modified[0], atol=1e-10)


# ── QuantileHead ──────────────────────────────────────────────────────────────
class TestQuantileHead:
    def test_output_shape(self):
        qh = QuantileHead(d_model=16, n_quantiles=9)
        x  = np.random.randn(16)
        q  = qh(x)
        assert q.shape == (9,)

    def test_monotone_quantiles(self):
        qh = QuantileHead(d_model=16, n_quantiles=9)
        x  = np.random.randn(16)
        q  = qh(x)
        # Each quantile >= previous
        assert np.all(np.diff(q) >= -1e-9), f"Quantiles not monotone: {q}"


# ── TimesFMNumpy end-to-end ───────────────────────────────────────────────────
class TestTimesFMNumpy:
    def test_forecast_shape_no_xreg(self, tiny_model, tiny_series):
        pts, qts = tiny_model.forecast(tiny_series, horizon=3)
        assert pts.shape == (3,)
        assert qts.shape == (3, tiny_model.n_quantiles)

    def test_forecast_shape_with_xreg(self, tiny_series):
        model = TimesFMNumpy(d_model=16, d_ff=32, n_layers=2,
                             patch_size=4, stride=2, xreg_dim=4)
        xreg  = np.random.randn(len(tiny_series), 4)
        pts, qts = model.forecast(tiny_series, horizon=6, xreg=xreg)
        assert pts.shape == (6,)

    def test_forecast_horizons(self, tiny_model, tiny_series):
        for h in [1, 3, 6, 12]:
            pts, qts = tiny_model.forecast(tiny_series, horizon=h)
            assert pts.shape == (h,)
            assert qts.shape == (h, tiny_model.n_quantiles)

    def test_quantiles_ordered_after_denorm(self, tiny_model, tiny_series):
        _, qts = tiny_model.forecast(tiny_series, horizon=4)
        # Each row should be non-decreasing
        for row in qts:
            assert np.all(np.diff(row) >= -1e-8)

    def test_forecast_with_short_series(self, tiny_model):
        short = np.array([100.0, 200.0, 50.0, 0.0])
        pts, _ = tiny_model.forecast(short, horizon=3)
        assert pts.shape == (3,)


# ── Risk scoring ──────────────────────────────────────────────────────────────
class TestRiskScore:
    def _make_ds(self, values):
        return type("DS", (), {
            "target": np.array(values, dtype=float),
            "tmean":  np.mean(values),
            "tstd":   np.std(values),
        })()

    def test_risk_in_range(self):
        ds = self._make_ds([0]*10 + [10000, 0, 5000, 0])
        pts = np.array([1000.0] * 12)
        qts = np.column_stack([pts * 0.5, pts, pts * 1.5])
        # fill to 9 quantiles
        qts = np.column_stack([qts] + [pts * (1 + 0.1*i) for i in range(6)])[:, :9]
        score = compute_risk_score(pts, qts, ds)
        assert 0.0 <= score <= 10.0

    def test_zero_forecast_low_risk(self):
        ds = self._make_ds([0]*20)
        pts = np.zeros(12)
        qts = np.zeros((12, 9))
        score = compute_risk_score(pts, qts, ds)
        assert score < 2.0

    def test_high_forecast_high_risk(self):
        ds = self._make_ds([100]*20)
        pts = np.full(12, 5000.0)
        qts = np.column_stack([pts * (0.5 + 0.1*i) for i in range(9)])
        score = compute_risk_score(pts, qts, ds)
        assert score > 3.0


# ── Verify outputs exist (integration smoke test) ─────────────────────────────
class TestOutputFiles:
    OUT = Path(__file__).parent.parent / "outputs"

    def test_forecasts_csv_exists(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        assert f.exists(), f"Missing {f}"

    def test_risk_scores_csv_exists(self):
        f = self.OUT / "predictions" / "risk_scores.csv"
        assert f.exists(), f"Missing {f}"

    def test_forecasts_csv_has_all_companies(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists():
            pytest.skip("Forecasts CSV not generated yet")
        df = pd.read_csv(f)
        for c in COMPANIES:
            assert c in df["company"].values, f"Missing {c} in forecasts"

    def test_dashboard_exists(self):
        f = self.OUT / "dashboard" / "index.html"
        assert f.exists(), f"Missing {f}"

    def test_charts_exist(self):
        chart_dir = self.OUT / "charts"
        expected = [
            "layoff_history.png", "risk_heatmap.png",
            "training_loss.png", "comparison_12m.png",
        ]
        for fn in expected:
            assert (chart_dir / fn).exists(), f"Missing chart: {fn}"

    def test_forecasts_schema(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists():
            pytest.skip("Forecasts CSV not generated yet")
        df = pd.read_csv(f)
        required_cols = {"date","company","horizon","point_forecast","q10","q90"}
        assert required_cols.issubset(set(df.columns)), \
            f"Missing columns: {required_cols - set(df.columns)}"

    def test_horizons_in_forecasts(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists():
            pytest.skip("Forecasts CSV not generated yet")
        df = pd.read_csv(f)
        assert set(df["horizon"].unique()) >= {3, 6, 12}

    def test_no_negative_predictions(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists():
            pytest.skip("Forecasts CSV not generated yet")
        df = pd.read_csv(f)
        assert (df["point_forecast"] >= 0).all(), "Negative predictions found!"
        assert (df["q10"] >= 0).all(), "Negative q10 predictions found!"
