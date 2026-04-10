"""
``scripts/run_study.py``  — single entry-point that orchestrates:

    download → feature engineering → train → evaluate → visualize
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path so ``config`` and ``src`` are importable
# regardless of where the script is invoked from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import settings
from src.data.loader import load_ohlcv
from src.features.engineering import build_features
from src.model.trainer import train_model
from src.model.tuner import tune_hyperparameters
from src.model.evaluator import evaluate, compare_metrics
from src.visualization.plots import (
    plot_roc_curves,
    plot_confusion_matrices,
    plot_metric_comparison,
    plot_feature_importance,
)

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("=" * 60)
    logger.info("Cross-Asset Generalization Study  (SPY → QQQ → IWM)")
    logger.info("=" * 60)

    # ── 1. Download data ─────────────────────────────────────────────────
    logger.info("Step 1 / 5  —  Downloading OHLCV data …")
    raw: dict[str, object] = {}

    raw[settings.TRAIN_TICKER] = load_ohlcv(
        settings.TRAIN_TICKER, settings.TRAIN_START, settings.TRAIN_END,
    )
    for ticker in settings.TEST_TICKERS:
        raw[ticker] = load_ohlcv(ticker, settings.TEST_START, settings.TEST_END)

    # ── 2. Feature engineering ───────────────────────────────────────────
    logger.info("Step 2 / 5  —  Building features …")
    features: dict[str, object] = {}
    for ticker, ohlcv in raw.items():
        features[ticker] = build_features(ohlcv)
        logger.info("  %s  →  %d rows, %d features", ticker, len(features[ticker]), len(features[ticker].columns) - 1)

    # ── 3. Hyperparameter tuning (optional) ────────────────────────────────
    best_params = None
    if settings.ENABLE_TUNING:
        logger.info("Step 3 / 6  —  Tuning hyperparameters on %s …", settings.TRAIN_TICKER)
        best_params = tune_hyperparameters(features[settings.TRAIN_TICKER])
    else:
        logger.info("Step 3 / 6  —  Tuning SKIPPED (ENABLE_TUNING=False)")

    # ── 4. Train on SPY ─────────────────────────────────────────────────
    logger.info("Step 4 / 6  —  Training XGBoost on %s …", settings.TRAIN_TICKER)
    model_path = settings.MODEL_DIR / f"{settings.TRAIN_TICKER}_xgb.json"
    model, train_info = train_model(
        features[settings.TRAIN_TICKER],
        xgb_params=best_params,
        save_path=model_path,
    )
    logger.info("Training info: %s", train_info)

    # ── 5. Evaluate on all tickers ──────────────────────────────────────
    logger.info("Step 5 / 6  —  Evaluating …")

    # Split SPY into train/val the same way trainer.py does, evaluate on
    # the *validation* slice only (to avoid in-sample bias for the SPY
    # column in the comparison table).
    spy_df = features[settings.TRAIN_TICKER]
    val_start = int(len(spy_df) * (1 - settings.VALIDATION_FRAC))
    spy_val = spy_df.iloc[val_start:]

    eval_datasets: dict[str, object] = {
        f"{settings.TRAIN_TICKER} (val)": spy_val,
    }
    for ticker in settings.TEST_TICKERS:
        eval_datasets[ticker] = features[ticker]

    all_metrics: list[dict] = []
    for label, df in eval_datasets.items():
        m = evaluate(model, df, label, report_dir=settings.REPORT_DIR)
        all_metrics.append(m)

    comparison = compare_metrics(all_metrics)
    logger.info("\n%s", comparison.to_string())

    # Save comparison table
    settings.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(settings.REPORT_DIR / "comparison.csv")

    # ── 6. Plots ─────────────────────────────────────────────────────────
    logger.info("Step 6 / 6  —  Generating plots …")

    plot_roc_curves(
        model,
        eval_datasets,
        settings.PLOT_DIR / "roc_curves.png",
    )
    plot_confusion_matrices(model, eval_datasets, settings.PLOT_DIR)
    plot_metric_comparison(comparison, settings.PLOT_DIR / "metric_comparison.png")
    plot_feature_importance(model, settings.PLOT_DIR / "feature_importance.png")

    logger.info("=" * 60)
    logger.info("Done.  All outputs are in:  %s", settings.PROJECT_ROOT / "outputs")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
