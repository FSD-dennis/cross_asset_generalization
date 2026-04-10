# Cross-Asset Generalization Study (SPY → QQQ → IWM)

Train an XGBoost classifier on SPY daily data (2005–2018) using technical
features (RSI, MACD, volatility, etc.). Test the trained model on QQQ and IWM
(2019–2025) to measure performance drop and analyze whether models generalize
across equity ETFs.

---

## Project Structure

```
cross_asset_generalization/
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── settings.py            # All paths, tickers, dates, hyper-params
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py          # Download & cache OHLCV via yfinance
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py     # RSI, MACD, Bollinger, ATR, volatility, label
│   ├── model/
│   │   ├── __init__.py
│   │   ├── trainer.py         # XGBoost training with chronological split
│   │   └── evaluator.py       # Metrics, classification reports, comparison
│   └── visualization/
│       ├── __init__.py
│       └── plots.py           # ROC curves, confusion matrices, bar charts
├── scripts/
│   └── run_study.py           # Single entry-point that orchestrates everything
└── outputs/                   # Created at runtime (git-ignored)
    ├── models/                # Saved .json XGBoost models
    ├── plots/                 # PNG figures
    └── reports/               # CSV classification reports
```

---

## Prerequisites

| Tool   | Version |
|--------|---------|
| Python | 3.12+   |
| pip    | latest  |

---

## Setup

```bash
# 1. Clone / enter project directory
cd cross_asset_generalization

# 2. Create a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Upgrade pip
pip install --upgrade pip

# 4. Install dependencies
pip install -r requirements.txt
```

---

## Run

```bash
# Execute the full study (download → features → train → evaluate → plots)
python -m scripts.run_study
```

All outputs land in `outputs/` (models, plots, CSV reports).

---

## Key Design Decisions

| Concern | How it is handled |
|---------|-------------------|
| **No time-series leakage** | Features use only look-back windows; train/test split is strictly chronological (SPY 2005-2018 train, QQQ/IWM 2019-2025 test). |
| **Missing values** | Forward-fill then back-fill on raw OHLCV; rows still NaN after feature engineering are dropped *before* train/test. |
| **Reproducibility** | Global `RANDOM_SEED` in `config/settings.py` passed to XGBoost, NumPy, and scikit-learn utilities. |
| **Path safety** | Every path is built with `pathlib.Path` relative to `PROJECT_ROOT`; no hard-coded absolute paths leak into code. |

---

## Module Explanations

- **config/settings.py** — Single source of truth for tickers, date ranges,
  feature hyper-parameters (RSI period, MACD windows, etc.), XGBoost params,
  random seed, and all output paths built via `pathlib.Path`.

- **src/data/loader.py** — Downloads daily OHLCV data from Yahoo Finance via
  `yfinance`, caches to Parquet so repeated runs are fast. Applies
  forward-fill / back-fill for missing trading days.

- **src/features/engineering.py** — Computes RSI, MACD (line + signal +
  histogram), Bollinger Bands, ATR, rolling volatility, and a binary target
  label (1 = next-day close > today close). All indicators use only past data
  (no look-ahead).

- **src/model/trainer.py** — Trains the XGBoost classifier on SPY with the
  chronological train period. Saves the model to JSON.

- **src/model/evaluator.py** — Evaluates a trained model on any ticker's
  feature matrix. Computes accuracy, precision, recall, F1, ROC-AUC. Saves
  a CSV classification report.

- **src/visualization/plots.py** — Generates ROC curves (overlay all tickers),
  per-ticker confusion matrices, and a grouped bar chart comparing metrics
  across SPY-validation / QQQ / IWM.

- **scripts/run_study.py** — Orchestrates the entire pipeline: load →
  engineer → train → evaluate → visualize.
