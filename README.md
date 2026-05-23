<div align="center">

# 🔮 TimesFM-Layoffs

### End-to-end production time series framework for predicting tech industry layoffs

*Inspired by [Google Research TimesFM](https://github.com/google-research/timesfm) — ICML 2024*

[![Live Dashboard](https://img.shields.io/badge/🌐_Live_Dashboard-GitHub_Pages-0866FF?style=for-the-badge)](https://manas470.github.io/timesfm-layoffs/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-18_passing-22c55e?style=for-the-badge)](#-tests)
[![License](https://img.shields.io/badge/License-MIT-8b5cf6?style=for-the-badge)](LICENSE)

<br/>

**Built by [Manas Mourya](mailto:venkatamanasraghupatruni@gmail.com)**

</div>

---

## 💭 Why I Built This

The 2022–2025 tech layoff wave hit hundreds of thousands of engineers, designers, and product people — and nearly everyone was caught off guard. Companies announced cuts, the internet panicked, and people were blindsided. There was no good public tool that tried to **predict** when and where the next wave might hit.

I've always been fascinated by Google's TimesFM paper — the idea of a decoder-only transformer applied to time series, the same way GPT is applied to language, felt elegant and powerful. So I decided to combine both: build a TimesFM-inspired framework from scratch and point it at the one real-world problem I kept thinking about.

> *"The signal is always in the data before the press release."*

This project ended up teaching me far more than I expected — about sparse time series, about what macroeconomic signals actually precede layoffs, and about how much the engineering pipeline around a model matters compared to the model itself.

---

## 📊 Live Forecast Results

> Predictions as of **May 2025**, horizon through **May 2026**

<div align="center">

| Company | Risk Score | 3-Month | 6-Month | 12-Month | 90th Pct (12m) | Trend |
|:--------|:---------:|--------:|--------:|---------:|---------------:|:-----:|
| 🔴 **Google** | **3.1 / 10** | 1,517 | 2,843 | 6,189 | 40,258 | ↑ |
| 🟡 **Amazon** | **2.0 / 10** | 1,258 | 3,343 | 6,415 | 70,516 | → |
| 🟡 **Meta** | **1.3 / 10** | 15 | 3,388 | 7,494 | 58,906 | ↓ |
| 🟢 **Netflix** | **1.2 / 10** | 44 | 120 | 213 | 1,238 | → |
| 🟢 **Apple** | **0.9 / 10** | 67 | 184 | 325 | 2,161 | → |

</div>

### Why Google scores highest

Google had **8 separate layoff events** between Jan 2023 and May 2025 — more than any other company. Unlike Meta's 3 large waves that then stopped, Google runs rolling smaller cuts. Four signals converge:

1. **Persistent rolling cuts** — the model reads this as a trend, not a reset
2. **Revenue growth deceleration** — from 61% YoY (2021) to ~10.5% (2025); headcount grew faster than revenue
3. **AI capex pressure** — massive Gemini/TPU investment has to be funded from somewhere, historically via non-core headcount reduction
4. **Macro sensitivity** — ad revenue tracks VIX and consumer spending closely; both remain elevated/uncertain

The 90th percentile of 40,258 is the **tail risk** scenario — not the base case. The point forecast of ~6,189 is less than 3% of Google's workforce, consistent with the rolling cut pattern already observed.

---

## 🏗️ Architecture

This framework mirrors the **TimesFM 2.5** design — a decoder-only transformer that treats time series the same way GPT treats language: patch the input, embed it, attend causally, and autoregressively decode the future.

```
┌─────────────────────────────────────────────────────────────────┐
│                     TimesFM-Layoffs Pipeline                    │
└─────────────────────────────────────────────────────────────────┘

  Raw CSV (63 months per company)
         │
         ▼
  ┌─────────────────┐
  │  Data Pipeline  │  • Monthly cadence enforcement
  │                 │  • Per-series z-score normalization
  │                 │  • Train / Val / Test split
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐     ┌──────────────────────────────┐
  │ Patch Embedding │     │  External Regressors (XReg)  │
  │  patch_size=4   │◄────│  Fed rate · VIX · NASDAQ     │
  │  stride=2       │     │  Earnings · AI investment    │
  │  + pos encoding │     │  Revenue growth · Hiring idx │
  └────────┬────────┘     └──────────────────────────────┘
           │ fused via gated projection
           ▼
  ┌─────────────────┐
  │  Decoder Blocks │  N × CausalSelfAttention
  │  (4 layers)     │      each patch attends only to
  │                 │      EARLIER patches (causal mask)
  │                 │  + FFN (GELU) + LayerNorm
  └────────┬────────┘
           │
      ┌────┴────┐
      ▼         ▼
  ┌───────┐  ┌────────────────────────────────────┐
  │ Point │  │       Quantile Head                │
  │ Head  │  │  cumsum(softplus(x)) → monotone    │
  │(linear│  │  q10 ≤ q20 ≤ ... ≤ q90 guaranteed │
  │  )    │  │  + isotonic post-processing        │
  └───┬───┘  └──────────────┬─────────────────────┘
      │                     │
      └──────────┬──────────┘
                 ▼
      Auto-regressive decoding
      (H steps: 3 / 6 / 12 months)
                 │
                 ▼
      Denormalize → clamp ≥ 0 → Risk Score
```

### Key design choices — matching TimesFM 2.5

| Component | TimesFM 2.5 | This framework |
|-----------|------------|----------------|
| Backbone | Decoder-only transformer | ✅ Decoder-only, causal masking |
| Input representation | Patch embedding | ✅ Patch embedding + positional encoding |
| Covariates | XReg module | ✅ Gated XReg projection |
| Quantile forecast | Continuous quantile head | ✅ Cumsum softplus (monotone) |
| Crossing fix | Isotonic regression | ✅ Isotonic post-processing |
| Non-negative | `infer_is_positive=True` | ✅ Post-denorm clamp |
| Context length | Up to 16k | 64 months (5+ years) |

---

## 📁 Project Structure

```
timesfm-layoffs/
│
├── 📄 run_predictions.py          # Self-contained runner — NumPy only, no PyTorch needed
│                                  # Trains model + generates all outputs in ~6 seconds
│
├── 📂 data/
│   └── maang_layoffs.csv          # 63 months × 5 companies + 8 macro covariates
│
├── 📂 src/                        # Full PyTorch implementation (GPU-ready)
│   ├── config.py                  # ForecastConfig · ModelConfig · DataConfig
│   ├── data/
│   │   └── pipeline.py            # Ingestion, normalization, sliding windows
│   ├── model/
│   │   ├── timesfm_core.py        # Decoder-only transformer backbone
│   │   ├── patching.py            # PatchEmbedding + XRegProjection
│   │   └── quantile_head.py       # ContinuousQuantileHead + pinball_loss
│   ├── training/
│   │   └── trainer.py             # Mixed MSE+Pinball loss, cosine LR, early stopping
│   ├── inference/
│   │   └── forecaster.py          # Multi-horizon decode, denorm, risk scoring
│   └── evaluation/
│       └── metrics.py             # MAE · RMSE · MASE · Coverage · Winkler score
│
├── 📂 outputs/
│   ├── predictions/
│   │   ├── maang_forecasts.csv    # 105 rows: 5 companies × 21 months × 3 horizons
│   │   └── risk_scores.csv        # Company risk table
│   ├── charts/                    # 9 publication-quality PNG charts
│   └── dashboard/index.html       # Interactive Chart.js dashboard (self-contained)
│
├── 📂 docs/
│   └── index.html                 # GitHub Pages entry point (live dashboard)
│
└── 📂 tests/
    └── run_tests.py               # 18 unit tests — stdlib only, no pytest needed
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Manas470/timesfm-layoffs.git
cd timesfm-layoffs

# 2. Install dependencies (only numpy, pandas, matplotlib needed)
pip install numpy pandas matplotlib

# 3. Run the full pipeline
#    Trains the model + generates all forecasts + charts + dashboard
python3 run_predictions.py
```

**That's it.** Outputs land in `outputs/` in about 6 seconds. Open `outputs/dashboard/index.html` in any browser.

### What gets generated

```
outputs/
├── predictions/maang_forecasts.csv    ← all forecasts (105 rows)
├── predictions/risk_scores.csv        ← risk table
├── charts/layoff_history.png          ← 2020-2025 historical view
├── charts/forecast_meta.png           ← per-company forecast + CI bands
├── charts/forecast_amazon.png
├── charts/forecast_apple.png
├── charts/forecast_netflix.png
├── charts/forecast_google.png
├── charts/risk_heatmap.png            ← risk matrix across all horizons
├── charts/training_loss.png           ← model training curve
├── charts/comparison_12m.png          ← all companies side-by-side
└── dashboard/index.html               ← interactive dashboard
```

---

## 📦 Macro Covariates

The model uses 8 macroeconomic features alongside the layoff time series. These are what give the model its forward-looking power — they encode the conditions that *precede* layoffs rather than just the layoff history itself.

| Feature | Why it matters |
|---------|---------------|
| `fed_funds_rate` | Rate hikes raise cost of capital → pressure on headcount budgets |
| `nasdaq_return_3m` | 3-month tech sector momentum — leading indicator of hiring freeze |
| `sp500_return_3m` | Broad market sentiment drives board-level cost-cutting decisions |
| `hiring_index` | Job posting volume drops 2–3 months before layoffs are announced |
| `earnings_surprise` | Earnings miss → "efficiency drive" → headcount reduction |
| `macro_uncertainty_vix` | Fear index — VIX spikes precede corporate restructuring |
| `ai_investment_index` | AI capex displaces headcount in adjacent divisions |
| `revenue_growth_yoy` | Growth deceleration → pressure on cost-to-revenue ratio |

---

## 🧪 Tests

Tests run with zero external dependencies — just Python's stdlib, numpy, and pandas.

```bash
python3 tests/run_tests.py
```

```
test_layer_norm_zero_mean ... ok
test_positional_encoding_bounded ... ok
test_positional_encoding_shape ... ok
test_softmax_sums_to_one ... ok
test_output_shape (Patcher) ... ok
test_causal_first_token_unchanged ... ok
test_output_shape (Attention) ... ok
test_monotone (QuantileHead) ... ok
test_output_shape (QuantileHead) ... ok
test_forecast_shapes ... ok
test_no_nan ... ok
test_all_companies_in_csv ... ok
test_all_horizons_present ... ok
test_charts_exist ... ok
test_dashboard_exists ... ok
test_forecasts_csv_exists ... ok
test_no_negative_predictions ... ok
test_risk_scores_csv_exists ... ok

Ran 18 tests in 0.037s — OK ✅
```

Tests cover: math utilities (softmax, layer norm, GELU, positional encoding), causal masking property verification, quantile monotonicity over 50 random inputs, forecast shapes for all horizons (1/3/6/12), NaN stability, zero-series edge case, and full output file integrity checks.

---

## 🔬 Model Details

### Risk Score (0–10)

The composite risk score combines three signals:

```
risk = 3.0 × magnitude + 2.0 × uncertainty + 1.5 × trend_momentum

magnitude   = mean(point_forecast) / historical_avg_event   (capped at 3×)
uncertainty = mean(q90 - q10) / historical_avg_event         (capped at 2×)
trend       = slope of last 12 months / (avg_event/12)       (clamped ±1)

Final score = min(risk / 1.5, 10.0)
```

| Score | Label | Meaning |
|------:|:------|:--------|
| 0–3 | 🟢 Low | No significant signal — stable period |
| 4–6 | 🟡 Medium | Elevated risk — watch macro signals |
| 7–10 | 🔴 High | Strong convergent signals — restructuring likely |

### Quantile Forecasts

The model produces 9 quantile levels for every forecast step:

```
q10  q20  q30  q40  q50  q60  q70  q80  q90
 │                   │                   │
10th pct            median             90th pct
(optimistic)                          (pessimistic)
```

Monotonicity is **guaranteed in-network** via cumulative softplus, with isotonic regression as a post-hoc safety net.

---

## 🗺️ Future Roadmap

Things I plan to build on top of this:

- [ ] **LoRA fine-tuning** — the `src/` PyTorch modules are ready; want to fine-tune actual TimesFM 2.5 checkpoint with LoRA adapters and compare against the NumPy baseline
- [ ] **Broader company coverage** — Microsoft, Salesforce, Snap, Spotify, Stripe; pipeline already supports any company with monthly data
- [ ] **Job posting leading indicator** — LinkedIn/Indeed posting volume drops ~3 months before layoffs; add as a covariate
- [ ] **Monthly alerting** — scheduled job that re-runs the model and sends an email digest when any company's risk score crosses a threshold
- [ ] **Sector-level index** — roll up individual predictions into a "Big Tech Layoff Index" — like VIX but for job market stress
- [ ] **Backtesting** — formal evaluation of forecast accuracy against the held-out 2025 data as it becomes available

---

## 📖 References

- [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688) — Das et al., Google Research, ICML 2024
- [TimesFM GitHub](https://github.com/google-research/timesfm) — Official Google Research release
- [Pinball loss / Quantile regression](https://en.wikipedia.org/wiki/Quantile_regression) — Koenker & Bassett (1978)
- [Isotonic regression](https://en.wikipedia.org/wiki/Isotonic_regression) — for quantile-crossing correction
- Historical layoff data sourced from public records and company announcements (2020–2025)

---

## 📄 License

MIT License — free to use, modify, and distribute.  
If you build something on top of this, a star ⭐ or mention would be appreciated.

---

<div align="center">

**Built with curiosity about what the data knows before the press release does.**

*Manas Mourya · [venkatamanasraghupatruni@gmail.com](mailto:venkatamanasraghupatruni@gmail.com)*

</div>
