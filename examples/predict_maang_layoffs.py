"""
predict_maang_layoffs.py
========================
End-to-end production script for MAANG tech layoff prediction using
the TimesFM-inspired framework.

Usage:
    python examples/predict_maang_layoffs.py

Outputs (in outputs/):
    predictions/maang_forecasts.csv       — all forecasts
    predictions/risk_scores.csv           — company risk table
    charts/layoff_history.png             — historical view
    charts/forecast_<company>.png         — per-company forecasts
    charts/risk_heatmap.png               — risk heatmap
    dashboard/index.html                  — interactive dashboard

Author: Manas Mourya <venkatamanasraghupatruni@gmail.com>
"""

import sys
import os
import logging
import json
from pathlib import Path

# Ensure repo root is on path when running from examples/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import torch

from src.config import ForecastConfig, ModelConfig, DataConfig
from src.data.pipeline import DataPipeline
from src.model.timesfm_core import TimesFMCore
from src.training.trainer import Trainer
from src.inference.forecaster import Forecaster
from src.evaluation.metrics import evaluate_forecast

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ── Company colour palette ─────────────────────────────────────────────────────
COLORS = {
    "Meta": "#0866FF",
    "Amazon": "#FF9900",
    "Apple": "#555555",
    "Netflix": "#E50914",
    "Google": "#4285F4",
}

# ── Output dirs ───────────────────────────────────────────────────────────────
PRED_DIR = ROOT / "outputs" / "predictions"
CHART_DIR = ROOT / "outputs" / "charts"
DASH_DIR = ROOT / "outputs" / "dashboard"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
for d in (PRED_DIR, CHART_DIR, DASH_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  BUILD CONFIGS
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("=" * 70)
logger.info("TimesFM-Layoffs  |  MAANG Layoff Prediction Framework")
logger.info("Author: Manas Mourya")
logger.info("=" * 70)

data_cfg = DataConfig(
    companies=["Meta", "Amazon", "Apple", "Netflix", "Google"],
    train_end="2024-06-30",
    val_end="2024-12-31",
    horizons=[3, 6, 12],
)

forecast_cfg = ForecastConfig(
    max_context=64,
    max_horizon=12,
    normalize_inputs=True,
    use_continuous_quantile_head=True,
    fix_quantile_crossing=True,
    infer_is_positive=True,
    use_xreg=True,
)

model_cfg = ModelConfig(
    patch_size=4,
    patch_stride=2,
    d_model=64,
    n_heads=4,
    n_layers=4,
    d_ff=128,
    dropout=0.1,
    xreg_dim=8,
    xreg_hidden=32,
    quantile_head_hidden=32,
    learning_rate=3e-4,
    batch_size=16,
    max_epochs=150,
    early_stop_patience=25,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  DATA PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n[1/5] Loading & preparing data...")
csv_path = ROOT / "data" / "maang_layoffs.csv"
pipeline = DataPipeline(data_cfg, forecast_cfg)
pipeline.load(str(csv_path)).build()

summary = pipeline.summary()
logger.info("\nData summary:\n" + summary.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  TRAIN MODEL
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n[2/5] Building & training TimesFM model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Device: {device}")

model = TimesFMCore(model_cfg)
logger.info(f"Model parameters: {model.parameter_count():,}")

trainer = Trainer(
    model=model,
    pipeline=pipeline,
    model_cfg=model_cfg,
    forecast_cfg=forecast_cfg,
    data_cfg=data_cfg,
    checkpoint_dir=str(CKPT_DIR),
    device=device,
)
history = trainer.train(horizon=12)

logger.info(
    f"Training complete | best val loss: {trainer.best_val_loss:.4f}"
)


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  GENERATE FORECASTS
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n[3/5] Generating forecasts (3, 6, 12 month horizons)...")
forecaster = Forecaster(
    model=model,
    pipeline=pipeline,
    forecast_cfg=forecast_cfg,
    data_cfg=data_cfg,
    device=device,
)
results = forecaster.forecast_all(horizons=[3, 6, 12])
all_forecasts_df = forecaster.to_combined_dataframe(results)
all_forecasts_df.to_csv(PRED_DIR / "maang_forecasts.csv", index=False)
logger.info(f"Saved forecasts → {PRED_DIR / 'maang_forecasts.csv'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  RISK SCORES TABLE
# ═══════════════════════════════════════════════════════════════════════════════
risk_rows = []
for company, horizon_map in results.items():
    fr12 = horizon_map[12]
    fr6  = horizon_map[6]
    fr3  = horizon_map[3]
    risk_rows.append({
        "Company": company,
        "Risk Score (12m)": fr12.risk_score,
        "Predicted Layoffs 3m": int(fr3.point.sum()),
        "Predicted Layoffs 6m": int(fr6.point.sum()),
        "Predicted Layoffs 12m": int(fr12.point.sum()),
        "90th Pct 12m": int(fr12.quantiles[:, -1].sum()),
        "10th Pct 12m": int(fr12.quantiles[:, 0].sum()),
    })
risk_df = pd.DataFrame(risk_rows).sort_values("Risk Score (12m)", ascending=False)
risk_df.to_csv(PRED_DIR / "risk_scores.csv", index=False)

logger.info("\n" + "=" * 70)
logger.info("RISK SCORES & FORECAST SUMMARY (12-month horizon)")
logger.info("=" * 70)
logger.info("\n" + risk_df.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n[4/5] Generating charts...")

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({"figure.facecolor": "#0f1117", "axes.facecolor": "#1e2130",
                     "axes.labelcolor": "white", "xtick.color": "white",
                     "ytick.color": "white", "text.color": "white",
                     "axes.spines.top": False, "axes.spines.right": False})

# ── 6a. Historical layoffs overview ──────────────────────────────────────────
fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=False)
fig.patch.set_facecolor("#0f1117")
fig.suptitle("MAANG Layoff History (2020–2025)", fontsize=18, color="white", y=0.98)

for ax, company in zip(axes, data_cfg.companies):
    ds = pipeline.get_dataset(company)
    color = COLORS[company]
    dates = ds.dates.to_pydatetime()
    vals  = ds.target

    bars = ax.bar(dates, vals, width=25, color=color, alpha=0.8)
    ax.set_ylabel("Headcount", color="white", fontsize=9)
    ax.set_title(company, color=color, fontsize=11, pad=4)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
    )

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(CHART_DIR / "layoff_history.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
logger.info(f"  Saved: {CHART_DIR / 'layoff_history.png'}")

# ── 6b. Per-company forecast with CI bands ─────────────────────────────────
for company in data_cfg.companies:
    fr12 = results[company][12]
    fr6  = results[company][6]
    fr3  = results[company][3]
    color = COLORS[company]
    ds = pipeline.get_dataset(company)

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1e2130")

    # Historical (last 30 months)
    hist_dates = ds.dates[-30:].to_pydatetime()
    hist_vals  = ds.target[-30:]
    ax.bar(hist_dates, hist_vals, width=25, color=color, alpha=0.5, label="Historical")

    # Forecast bands — use 12m as main forecast
    fdates = fr12.forecast_dates.to_pydatetime()
    ax.plot(fdates, fr12.point, "o-", color=color, linewidth=2.5,
            markersize=5, label="Point Forecast (12m)", zorder=5)
    ax.fill_between(fdates,
                    fr12.quantiles[:, 0],  # q10
                    fr12.quantiles[:, -1], # q90
                    color=color, alpha=0.15, label="10–90th Pct")
    ax.fill_between(fdates,
                    fr12.quantiles[:, 2],  # q30
                    fr12.quantiles[:, 6],  # q70
                    color=color, alpha=0.30, label="30–70th Pct")

    # Vertical line at forecast start
    ax.axvline(ds.dates[-1].to_pydatetime(), color="white",
               linestyle="--", alpha=0.5, linewidth=1)
    ax.text(ds.dates[-1].to_pydatetime(), ax.get_ylim()[1] * 0.95,
            " forecast →", color="white", fontsize=9)

    ax.set_title(
        f"{company} — Layoff Forecast | Risk Score: {fr12.risk_score:.1f}/10",
        color=color, fontsize=13,
    )
    ax.set_xlabel("Date", color="white")
    ax.set_ylabel("Predicted Layoffs", color="white")
    ax.legend(facecolor="#1e2130", edgecolor="#444", labelcolor="white", fontsize=8)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}")
    )
    plt.tight_layout()
    out = CHART_DIR / f"forecast_{company.lower()}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    logger.info(f"  Saved: {out}")

# ── 6c. Risk heatmap ──────────────────────────────────────────────────────────
companies = data_cfg.companies
horizons  = [3, 6, 12]
matrix    = np.zeros((len(companies), len(horizons)))
for i, c in enumerate(companies):
    for j, h in enumerate(horizons):
        matrix[i, j] = results[c][h].risk_score

fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1e2130")
im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=10)
ax.set_xticks(range(len(horizons)))
ax.set_xticklabels([f"{h}m" for h in horizons], color="white")
ax.set_yticks(range(len(companies)))
ax.set_yticklabels(companies, color="white")
ax.set_title("Layoff Risk Heatmap (0–10 scale)", color="white", fontsize=13)
cbar = fig.colorbar(im, ax=ax)
cbar.ax.yaxis.set_tick_params(color="white")
cbar.ax.set_ylabel("Risk Score", color="white")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

for i in range(len(companies)):
    for j in range(len(horizons)):
        ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                color="white", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig(CHART_DIR / "risk_heatmap.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
logger.info(f"  Saved: {CHART_DIR / 'risk_heatmap.png'}")

# ── 6d. Training loss curve ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1e2130")
ax.plot(history["train"], color="#4ade80", linewidth=2, label="Train Loss")
ax.plot(history["val"],   color="#f87171", linewidth=2, label="Val Loss")
ax.set_xlabel("Epoch", color="white")
ax.set_ylabel("Loss", color="white")
ax.set_title("Training Loss Curve", color="white", fontsize=13)
ax.legend(facecolor="#1e2130", edgecolor="#444", labelcolor="white")
plt.tight_layout()
plt.savefig(CHART_DIR / "training_loss.png", dpi=150, bbox_inches="tight",
            facecolor="#0f1117")
plt.close()
logger.info(f"  Saved: {CHART_DIR / 'training_loss.png'}")


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  BUILD INTERACTIVE HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n[5/5] Building interactive HTML dashboard...")

# Prepare JSON data for the dashboard
dash_data = {}
for company in data_cfg.companies:
    ds = pipeline.get_dataset(company)
    dash_data[company] = {
        "color": COLORS[company],
        "hist_dates": [str(d.date()) for d in ds.dates],
        "hist_values": ds.target.tolist(),
        "forecasts": {},
    }
    for h in [3, 6, 12]:
        fr = results[company][h]
        dash_data[company]["forecasts"][str(h)] = {
            "dates": [str(d.date()) for d in fr.forecast_dates],
            "point": [round(float(v), 0) for v in fr.point],
            "q10":   [round(float(v), 0) for v in fr.quantiles[:, 0]],
            "q30":   [round(float(v), 0) for v in fr.quantiles[:, 2]],
            "q70":   [round(float(v), 0) for v in fr.quantiles[:, 6]],
            "q90":   [round(float(v), 0) for v in fr.quantiles[:, -1]],
            "risk":  results[company][h].risk_score,
        }

dash_json = json.dumps(dash_data, indent=2)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>TimesFM Layoffs — MAANG Prediction Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0f1117; --surface: #1e2130; --border: #2d3148;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #7c3aed;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: -apple-system, system-ui, sans-serif; }}
  header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); padding: 24px 32px; border-bottom: 1px solid var(--border); }}
  header h1 {{ font-size: 1.6rem; font-weight: 700; }}
  header p  {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .badge {{ display: inline-block; background: var(--accent); color: white; font-size: 0.75rem; padding: 2px 10px; border-radius: 99px; margin-left: 10px; vertical-align: middle; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 32px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 16px; margin-bottom: 32px; }}
  .kpi-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; cursor: pointer; transition: transform .15s, border-color .15s; }}
  .kpi-card:hover, .kpi-card.active {{ transform: translateY(-3px); border-color: var(--c); }}
  .kpi-card .company-name {{ font-size: 0.85rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }}
  .kpi-card .risk-score {{ font-size: 2rem; font-weight: 800; color: var(--c); margin: 4px 0; }}
  .kpi-card .risk-label {{ font-size: 0.75rem; color: var(--muted); }}
  .kpi-card .predicted {{ font-size: 0.85rem; margin-top: 8px; }}
  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px 24px; margin-bottom: 24px; }}
  .panel h2 {{ font-size: 1.1rem; font-weight: 600; margin-bottom: 16px; }}
  .controls {{ display: flex; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; align-items: center; }}
  .btn {{ background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 6px 16px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; transition: all .15s; }}
  .btn.active, .btn:hover {{ background: var(--accent); border-color: var(--accent); color: white; }}
  .chart-wrap {{ position: relative; height: 360px; }}
  .heatmap-grid {{ display: grid; grid-template-columns: 160px repeat(3, 1fr); gap: 4px; max-width: 560px; }}
  .hm-header {{ background: var(--bg); border-radius: 6px; padding: 8px; text-align: center; font-size: 0.78rem; color: var(--muted); font-weight: 600; }}
  .hm-label  {{ background: var(--bg); border-radius: 6px; padding: 10px 14px; font-size: 0.85rem; font-weight: 600; display: flex; align-items: center; gap: 8px; }}
  .hm-cell   {{ border-radius: 6px; padding: 12px 8px; text-align: center; font-size: 1.05rem; font-weight: 800; color: white; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th {{ background: var(--bg); color: var(--muted); font-weight: 600; padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
  td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  tr:hover td {{ background: rgba(255,255,255,.03); }}
  .risk-pill {{ display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: 0.8rem; font-weight: 700; color: white; }}
  footer {{ text-align: center; padding: 24px; color: var(--muted); font-size: 0.8rem; border-top: 1px solid var(--border); }}
  footer a {{ color: var(--accent); text-decoration: none; }}
</style>
</head>
<body>
<header>
  <h1>TimesFM Layoffs Dashboard <span class="badge">MAANG</span></h1>
  <p>Google TimesFM-inspired decoder-only transformer · Author: <strong>Manas Mourya</strong> · Forecasting 3 / 6 / 12 months ahead</p>
</header>

<div class="container">

  <!-- KPI Cards -->
  <div class="kpi-row" id="kpiRow"></div>

  <!-- Forecast Chart -->
  <div class="panel">
    <h2 id="chartTitle">Layoff Forecast</h2>
    <div class="controls">
      <span style="color:var(--muted);font-size:.85rem;">Horizon:</span>
      <button class="btn active" onclick="setHorizon(3)">3 months</button>
      <button class="btn" onclick="setHorizon(6)">6 months</button>
      <button class="btn" onclick="setHorizon(12)">12 months</button>
      <span style="margin-left:auto;color:var(--muted);font-size:.8rem;">Shaded area = 10–90th percentile confidence band</span>
    </div>
    <div class="chart-wrap"><canvas id="forecastChart"></canvas></div>
  </div>

  <!-- Risk Heatmap -->
  <div class="panel" style="display:grid; grid-template-columns:1fr 1fr; gap:32px; align-items:start;">
    <div>
      <h2>Risk Heatmap</h2>
      <p style="color:var(--muted);font-size:.82rem;margin-bottom:16px;">Composite risk score (0–10) across companies and forecast horizons</p>
      <div class="heatmap-grid" id="heatmapGrid"></div>
    </div>
    <div>
      <h2>Forecast Summary Table</h2>
      <div class="table-wrap"><table id="summaryTable"></table></div>
    </div>
  </div>

  <!-- Training Loss -->
  <div class="panel">
    <h2>Model Training Loss</h2>
    <div class="chart-wrap" style="height:220px;"><canvas id="lossChart"></canvas></div>
  </div>

</div>
<footer>
  TimesFM-Layoffs Framework &nbsp;·&nbsp; Author: <a href="mailto:venkatamanasraghupatruni@gmail.com">Manas Mourya</a> &nbsp;·&nbsp;
  Inspired by <a href="https://github.com/google-research/timesfm" target="_blank">Google Research TimesFM</a>
</footer>

<script>
const DATA = {dash_json};
const TRAIN_LOSS = {json.dumps(history["train"])};
const VAL_LOSS   = {json.dumps(history["val"])};

const COMPANIES  = Object.keys(DATA);
let activeCompany = COMPANIES[0];
let activeHorizon = 3;
let forecastChart = null;

function riskColor(score) {{
  if (score >= 7)  return "#ef4444";
  if (score >= 4)  return "#f59e0b";
  return "#22c55e";
}}
function riskLabel(score) {{
  if (score >= 7) return "HIGH";
  if (score >= 4) return "MEDIUM";
  return "LOW";
}}

// ── KPI cards ──────────────────────────────────────────────────────────────
function buildKPIs() {{
  const row = document.getElementById("kpiRow");
  row.innerHTML = "";
  COMPANIES.forEach(c => {{
    const d = DATA[c];
    const f12 = d.forecasts["12"];
    const total12 = f12.point.reduce((a, b) => a + b, 0);
    const color = d.color;
    const isActive = c === activeCompany;
    row.innerHTML += `
    <div class="kpi-card ${{isActive ? "active" : ""}}" style="--c:${{color}};" onclick="selectCompany('${{c}}')">
      <div class="company-name">${{c}}</div>
      <div class="risk-score">${{f12.risk.toFixed(1)}}</div>
      <div class="risk-label">Risk / 10</div>
      <div class="predicted">12m forecast: <strong>${{Math.round(total12).toLocaleString()}}</strong> employees</div>
      <div style="margin-top:6px"><span class="risk-pill" style="background:${{riskColor(f12.risk)}}">${{riskLabel(f12.risk)}}</span></div>
    </div>`;
  }});
}}

// ── Forecast chart ─────────────────────────────────────────────────────────
function buildForecastChart() {{
  const d = DATA[activeCompany];
  const f = d.forecasts[String(activeHorizon)];
  const color = d.color;

  // Recent 24 historical points
  const histN = Math.min(24, d.hist_dates.length);
  const histDates  = d.hist_dates.slice(-histN);
  const histValues = d.hist_values.slice(-histN);

  const allDates  = [...histDates, ...f.dates];
  const histPts   = [...histValues, ...new Array(f.dates.length).fill(null)];
  const fcastPts  = [...new Array(histN).fill(null), ...f.point];
  const q90Pts    = [...new Array(histN).fill(null), ...f.q90];
  const q10Pts    = [...new Array(histN).fill(null), ...f.q10];

  const ctx = document.getElementById("forecastChart").getContext("2d");
  if (forecastChart) forecastChart.destroy();

  forecastChart = new Chart(ctx, {{
    type: "line",
    data: {{
      labels: allDates,
      datasets: [
        {{
          label: "Historical",
          data: histPts,
          borderColor: color,
          backgroundColor: color + "33",
          fill: true,
          tension: 0.3,
          pointRadius: 3,
        }},
        {{
          label: `Point Forecast (${{activeHorizon}}m)`,
          data: fcastPts,
          borderColor: color,
          borderDash: [6, 3],
          pointBackgroundColor: color,
          fill: false,
          tension: 0.3,
          pointRadius: 5,
        }},
        {{
          label: "90th Percentile",
          data: q90Pts,
          borderColor: "transparent",
          backgroundColor: color + "22",
          fill: "+1",
          tension: 0.3,
          pointRadius: 0,
        }},
        {{
          label: "10th Percentile",
          data: q10Pts,
          borderColor: "transparent",
          backgroundColor: color + "22",
          fill: false,
          tension: 0.3,
          pointRadius: 0,
        }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      interaction: {{ mode: "index", intersect: false }},
      plugins: {{
        legend: {{ labels: {{ color: "#e2e8f0", boxWidth: 14 }} }},
        tooltip: {{
          backgroundColor: "#1e2130",
          titleColor: "#e2e8f0",
          bodyColor: "#94a3b8",
          callbacks: {{
            label: (ctx) => ` ${{ctx.dataset.label}}: ${{Number(ctx.parsed.y || 0).toLocaleString()}}`,
          }},
        }},
      }},
      scales: {{
        x: {{ ticks: {{ color: "#94a3b8", maxTicksLimit: 12 }}, grid: {{ color: "#2d3148" }} }},
        y: {{ ticks: {{ color: "#94a3b8", callback: v => v.toLocaleString() }}, grid: {{ color: "#2d3148" }} }},
      }},
    }},
  }});

  document.getElementById("chartTitle").textContent =
    `${{activeCompany}} — Layoff Forecast (${{activeHorizon}}-month horizon) · Risk: ${{f.risk.toFixed(1)}}/10`;
}}

// ── Heatmap ────────────────────────────────────────────────────────────────
function buildHeatmap() {{
  const grid = document.getElementById("heatmapGrid");
  grid.innerHTML = `
    <div class="hm-header"></div>
    <div class="hm-header">3 months</div>
    <div class="hm-header">6 months</div>
    <div class="hm-header">12 months</div>`;
  COMPANIES.forEach(c => {{
    const d = DATA[c];
    grid.innerHTML += `<div class="hm-label"><div class="dot" style="background:${{d.color}}"></div>${{c}}</div>`;
    [3,6,12].forEach(h => {{
      const score = d.forecasts[String(h)].risk;
      const bg = riskColor(score);
      grid.innerHTML += `<div class="hm-cell" style="background:${{bg}}33;border:1px solid ${{bg}}55;">${{score.toFixed(1)}}</div>`;
    }});
  }});
}}

// ── Summary table ─────────────────────────────────────────────────────────
function buildTable() {{
  const tbl = document.getElementById("summaryTable");
  tbl.innerHTML = `<tr><th>Company</th><th>Risk</th><th>3m</th><th>6m</th><th>12m</th><th>90th Pct 12m</th></tr>`;
  const sorted = [...COMPANIES].sort((a,b) =>
    DATA[b].forecasts["12"].risk - DATA[a].forecasts["12"].risk
  );
  sorted.forEach(c => {{
    const d = DATA[c];
    const f12 = d.forecasts["12"];
    const f6  = d.forecasts["6"];
    const f3  = d.forecasts["3"];
    const tot = x => Math.round(x.point.reduce((a,b)=>a+b,0)).toLocaleString();
    const q90 = Math.round(f12.q90.reduce((a,b)=>a+b,0)).toLocaleString();
    const rc  = riskColor(f12.risk);
    tbl.innerHTML += `<tr>
      <td style="font-weight:600;color:${{d.color}}">${{c}}</td>
      <td><span class="risk-pill" style="background:${{rc}}">${{f12.risk.toFixed(1)}}</span></td>
      <td>${{tot(f3)}}</td>
      <td>${{tot(f6)}}</td>
      <td>${{tot(f12)}}</td>
      <td style="color:#f59e0b">${{q90}}</td>
    </tr>`;
  }});
}}

// ── Training loss chart ───────────────────────────────────────────────────
function buildLossChart() {{
  const ctx = document.getElementById("lossChart").getContext("2d");
  new Chart(ctx, {{
    type: "line",
    data: {{
      labels: TRAIN_LOSS.map((_,i) => `Epoch ${{i+1}}`),
      datasets: [
        {{ label: "Train Loss", data: TRAIN_LOSS, borderColor: "#4ade80", fill: false, tension: 0.3, pointRadius: 0 }},
        {{ label: "Val Loss",   data: VAL_LOSS,   borderColor: "#f87171", fill: false, tension: 0.3, pointRadius: 0 }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ labels: {{ color: "#e2e8f0" }} }} }},
      scales: {{
        x: {{ ticks: {{ color: "#94a3b8", maxTicksLimit: 10 }}, grid: {{ color: "#2d3148" }} }},
        y: {{ ticks: {{ color: "#94a3b8" }}, grid: {{ color: "#2d3148" }} }},
      }},
    }},
  }});
}}

// ── Interactions ──────────────────────────────────────────────────────────
function selectCompany(c) {{
  activeCompany = c;
  buildKPIs();
  buildForecastChart();
}}

function setHorizon(h) {{
  activeHorizon = h;
  document.querySelectorAll(".controls .btn").forEach((b, i) => {{
    b.classList.toggle("active", [3,6,12][i] === h);
  }});
  buildForecastChart();
}}

// ── Init ──────────────────────────────────────────────────────────────────
buildKPIs();
buildForecastChart();
buildHeatmap();
buildTable();
buildLossChart();
</script>
</body>
</html>"""

dash_path = DASH_DIR / "index.html"
with open(dash_path, "w") as f:
    f.write(html)
logger.info(f"  Saved dashboard → {dash_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# DONE
# ═══════════════════════════════════════════════════════════════════════════════
logger.info("\n" + "=" * 70)
logger.info("ALL OUTPUTS GENERATED SUCCESSFULLY")
logger.info("=" * 70)
logger.info(f"  Forecasts CSV : {PRED_DIR / 'maang_forecasts.csv'}")
logger.info(f"  Risk scores   : {PRED_DIR / 'risk_scores.csv'}")
logger.info(f"  Charts dir    : {CHART_DIR}")
logger.info(f"  Dashboard     : {dash_path}")
logger.info("=" * 70)
