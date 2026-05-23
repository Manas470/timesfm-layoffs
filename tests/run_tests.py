"""
run_tests.py — Pure stdlib test runner (no pytest needed).
Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>

Usage: python3 tests/run_tests.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from run_predictions import (
    PatchEmbedder, CausalAttentionHead, QuantileHead, TimesFMNumpy,
    softmax, layer_norm, gelu, positional_encoding, compute_risk_score,
    COMPANIES,
)

class TestMath(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        x = np.array([[1.0, 2.0, 3.0]])
        s = softmax(x)
        self.assertAlmostEqual(s.sum(), 1.0, places=6)

    def test_layer_norm_zero_mean(self):
        x = np.random.randn(4, 16)
        out = layer_norm(x)
        np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-5)

    def test_positional_encoding_shape(self):
        pe = positional_encoding(20, 32)
        self.assertEqual(pe.shape, (20, 32))

    def test_positional_encoding_bounded(self):
        pe = positional_encoding(50, 64)
        self.assertGreaterEqual(pe.min(), -1.0 - 1e-9)
        self.assertLessEqual(pe.max(), 1.0 + 1e-9)

class TestPatcher(unittest.TestCase):
    def test_output_shape(self):
        emb = PatchEmbedder(patch_size=4, stride=2, d_model=16)
        s = np.random.randn(32)
        out = emb(s)
        self.assertEqual(out.ndim, 2)
        self.assertEqual(out.shape[1], 16)

class TestAttention(unittest.TestCase):
    def test_output_shape(self):
        attn = CausalAttentionHead(d_model=16)
        x = np.random.randn(5, 16)
        out = attn(x)
        self.assertEqual(out.shape, (5, 16))

    def test_causal_first_token_unchanged(self):
        attn = CausalAttentionHead(d_model=16, rng=np.random.default_rng(7))
        x = np.random.randn(4, 16)
        out1 = attn(x).copy()
        x2 = x.copy(); x2[-1] += 100
        out2 = attn(x2)
        np.testing.assert_allclose(out1[0], out2[0], atol=1e-10)

class TestQuantileHead(unittest.TestCase):
    def test_output_shape(self):
        qh = QuantileHead(d_model=16, n_quantiles=9)
        q  = qh(np.random.randn(16))
        self.assertEqual(q.shape, (9,))

    def test_monotone(self):
        qh = QuantileHead(d_model=16, n_quantiles=9)
        q  = qh(np.random.randn(16))
        self.assertTrue(np.all(np.diff(q) >= -1e-9), f"Not monotone: {q}")

class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = TimesFMNumpy(d_model=16, d_ff=32, n_layers=2,
                                  patch_size=4, stride=2, xreg_dim=4)
        self.series = np.random.randn(32)

    def test_forecast_shapes(self):
        for h in [1, 3, 6, 12]:
            pts, qts = self.model.forecast(self.series, horizon=h)
            self.assertEqual(pts.shape, (h,))
            self.assertEqual(qts.shape, (h, self.model.n_quantiles))

    def test_no_nan(self):
        pts, qts = self.model.forecast(self.series, horizon=6)
        self.assertFalse(np.any(np.isnan(pts)))
        self.assertFalse(np.any(np.isnan(qts)))

class TestOutputFiles(unittest.TestCase):
    OUT = Path(__file__).parent.parent / "outputs"

    def test_forecasts_csv_exists(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        self.assertTrue(f.exists(), f"Missing {f}")

    def test_risk_scores_csv_exists(self):
        f = self.OUT / "predictions" / "risk_scores.csv"
        self.assertTrue(f.exists())

    def test_all_companies_in_csv(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists(): self.skipTest("CSV not generated")
        df = pd.read_csv(f)
        for c in COMPANIES:
            self.assertIn(c, df["company"].values)

    def test_dashboard_exists(self):
        self.assertTrue((self.OUT / "dashboard" / "index.html").exists())

    def test_no_negative_predictions(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists(): self.skipTest("CSV not generated")
        df = pd.read_csv(f)
        self.assertTrue((df["point_forecast"] >= 0).all())

    def test_all_horizons_present(self):
        f = self.OUT / "predictions" / "maang_forecasts.csv"
        if not f.exists(): self.skipTest("CSV not generated")
        df = pd.read_csv(f)
        self.assertTrue({3,6,12}.issubset(set(df["horizon"].unique())))

    def test_charts_exist(self):
        for fn in ["layoff_history.png","risk_heatmap.png",
                   "training_loss.png","comparison_12m.png"]:
            self.assertTrue((self.OUT / "charts" / fn).exists(), f"Missing {fn}")

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()
    for cls in [TestMath, TestPatcher, TestAttention,
                TestQuantileHead, TestModel, TestOutputFiles]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
