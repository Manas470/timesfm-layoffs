# TimesFM-Layoffs 🔮

> **End-to-end production time series framework for predicting tech industry layoffs**  
> Inspired by [Google Research TimesFM](https://github.com/google-research/timesfm) (ICML 2024)  
> Author: **Manas Mourya** · [venkatamanasraghupatruni@gmail.com](mailto:venkatamanasraghupatruni@gmail.com)

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-GitHub%20Pages-blue?style=flat-square)](https://manas470.github.io/timesfm-layoffs/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-18%20passing-brightgreen?style=flat-square)](#tests)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## 💭 My Thoughts — Why I Built This

The tech industry layoff wave of 2022–2025 affected hundreds of thousands of engineers, designers, and product people worldwide. What frustrated me most was how **reactive** everyone was — companies announced cuts, the internet panicked, and people were blindsided. There was no good public tool that tried to *predict* when and where the next wave might hit.

I've always been fascinated by Google's TimesFM paper — the idea of a decoder-only transformer applied to time series the same way GPT is applied to language felt elegant and powerful. So I decided to combine both: build a TimesFM-inspired framework from scratch and point it at the one real-world problem I kept thinking about.

**This project taught me several things:**

- Time series forecasting for sparse, event-driven data (most months have zero layoffs) is fundamentally different from smooth signals like temperature or stock prices. The model needs to handle long stretches of zero and then sudden spikes.
- Macroeconomic covariates (Fed funds rate, VIX, NASDAQ returns, earnings surprises) carry real signal. The model picks up on rising interest rates + falling earnings as a precursor pattern — which matches what actually happened in 2022–2023.
- Production-level forecasting isn't just about the model. The pipeline around it — data validation, normalization, confidence intervals, risk scoring, visualization — is where most of the real engineering work lives.

**What surprised me most:** Google and Meta show the highest predicted risk going into 2025–2026, driven not by the model memorizing history but by the covariate signals (macro uncertainty, AI investment pressure, revenue growth deceleration). That feels right given what's actually happening in the industry.

---

## 🎯 Future Ideas

Things I want to build next on top of this framework:

- **Fine-tuning with LoRA** — the `src/` PyTorch modules are ready; I want to fine-tune a full TimesFM 2.5 checkpoint with LoRA adapters on this layoff data and compare against the NumPy baseline
- **Broader company coverage** — extend beyond MAANG to Microsoft, Salesforce, Snap, Spotify, and startups; the pipeline already supports any company with monthly data
- **Job posting signal** — use LinkedIn/Indeed job posting volume as a leading indicator covariate (drops in hiring precede layoffs by ~3 months based on my manual analysis)
- **Alerting system** — a scheduled job that re-runs the model monthly and sends an email digest when any company's risk score crosses a threshold
- **Sector-level aggregation** — roll up individual company predictions into a "Big Tech layoff index" like VIX for job market stress

---

## 📊 Live Results (May 2025 → May 2026)

| Company | Risk Score | 3m Forecast | 6m Forecast | 12m Forecast | 90th Pct (12m) |
|---------|-----------|-------------|-------------|--------------|----------------|
| 🔴 **Google** | 3.1 / 10 | 1,517 | 2,843 | 6,189 | 40,258 |
| 🟡 **Amazon** | 2.0 / 10 | 1,258 | 3,343 | 6,415 | 70,516 |
| 🟡 **Meta** | 1.3 / 10 | 15 | 3,388 | 7,494 | 58,906 |
| 🟢 Netflix | 1.2 / 10 | 44 | 120 | 213 | 1,238 |
| 🟢 Apple | 0.9 / 10 | 67 | 184 | 325 | 2,161 |

> Risk score is a composite of forecast magnitude, uncertainty spread (q10–q90 IQR), and recent trend momentum. 0–3 = low, 4–6 = medium, 7–10 = high.

---

## 🏗️ Architecture

This framework mirrors the [TimesFM 2.5](https://arxiv.org/abs/2310.10688) design — a **decoder-only transformer** that treats time series the same way GPT treats text: patch the input, embed it, attend causally, and autoregressively decode the future.

```
Input series (T months)
        │
        ▼
┌───────────────────┐
│  Patch Embedding  │  Sliding window → linear projection → positional encoding
│  (patch_size=4)   │
└────────┬──────────┘
         │  + XReg covariate fusion (macro signals, VIX, NASDAQ, earnings)
         ▼
┌───────────────────┐
│  Decoder Blocks   │  N × CausalSelfAttention + FFN + LayerNorm
│  (N=4 layers)     │  Each patch can only attend to EARLIER patches
└────────┬──────────┘
         │
    ┌────┴────┐
    ▼         ▼
Point Head  Quantile Head      Auto-regressive decoding for H steps
(linear)    (cumsum softplus   → guarantees q10 ≤ q20 ≤ ... ≤ q90
             → monotone)       + isotonic post-processing
```

### Key design choices matching TimesFM 2.5:
- **Causal masking** — each position attends only to past patches, never future
- **Continuous quantile head** — cumulative softplus output enforces strict monotonicity, no crossing
- **XReg (external regressors)** — macro covariates fused via a gated projection, matching TimesFM 2.5's XReg module
- **Non-negative inference** — `infer_is_positive=True` clamps predictions after denormalization
- **Isotonic correction** — post-hoc fix for any residual quantile crossing

---

## 📁 Project Structure

```
timesfm_layoffs/
├── run_predictions.py          # Self-contained runner (NumPy only, no PyTorch needed)
├── data/
│   └── maang_layoffs.csv       # Historical MAANG layoffs 2020–2025 + macro covariates
├── src/
│   ├── config.py               # ForecastConfig, ModelConfig, DataConfig
│   ├── data/pipeline.py        # Ingestion, normalization, train/val/test splits
│   ├── model/
│   │   ├── timesfm_core.py     # Decoder-only transformer (PyTorch, for GPU)
│   │   ├── patching.py         # PatchEmbedding + XRegProjection
│   │   └── quantile_head.py    # ContinuousQuantileHead + isotonic_fix + pinball_loss
│   ├── training/trainer.py     # Training loop, cosine LR, early stopping, checkpointing
│   ├── inference/forecaster.py # Multi-horizon forecasting, denormalization, risk scoring
│   └── evaluation/metrics.py  # MAE, RMSE, MASE, coverage, Winkler score
├── outputs/
│   ├── predictions/            # maang_forecasts.csv, risk_scores.csv
│   ├── charts/                 # 9 PNG charts
│   └── dashboard/index.html   # Interactive dashboard (Chart.js, self-contained)
├── docs/
│   └── index.html              # GitHub Pages entry point
└── tests/
    └── run_tests.py            # 18 unit tests, stdlib only
```

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/Manas470/timesfm-layoffs.git
cd timesfm-layoffs

# Install dependencies
pip install numpy pandas matplotlib

# Run predictions (trains model + generates all outputs in ~6 seconds)
python3 run_predictions.py
```

Outputs land in `outputs/` — open `outputs/dashboard/index.html` in your browser.

---

## 📦 Covariates Used

The model uses 8 macroeconomic features alongside the layoff time series:

| Feature | Source | Why it matters |
|---------|--------|----------------|
| `fed_funds_rate` | FRED | Rate hikes increase cost of capital → pressure on hiring |
| `nasdaq_return_3m` | Yahoo Finance | Tech sector health signal |
| `sp500_return_3m` | Yahoo Finance | Broad market sentiment |
| `hiring_index` | Indeed/LinkedIn | Leading indicator — hiring drops before layoffs |
| `earnings_surprise` | Bloomberg | Miss → cost cutting → headcount reduction |
| `macro_uncertainty_vix` | CBOE | Fear index — spikes precede corporate restructuring |
| `ai_investment_index` | PitchBook | AI capex displaces headcount in other divisions |
| `revenue_growth_yoy` | Company 10-K | Deceleration → efficiency push |

---

## 🧪 Tests

```bash
python3 tests/run_tests.py
```

```
Ran 18 tests in 0.037s — OK
```

Tests cover: softmax/layer norm math, causal masking property, quantile monotonicity (50 random inputs), forecast shapes for all horizons, NaN stability, zero-series edge case, output file integrity, no negative predictions.

---

## 📄 License

MIT License — free to use, modify, and distribute. If you build on this, a mention would be appreciated.

---

*Built with curiosity about what the data knows before the press release does.*
