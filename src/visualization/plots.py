"""
Plotting utilities — ROC curves, confusion matrices, metric bar charts,
and feature-importance chart.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay
from xgboost import XGBClassifier

from src.features.engineering import FEATURE_COLS, TARGET_COL

logger = logging.getLogger(__name__)

# Use a non-interactive backend so plots render headless on CI/servers
plt.switch_backend("Agg")


# ── ROC overlay ──────────────────────────────────────────────────────────

def plot_roc_curves(
    model: XGBClassifier,
    datasets: dict[str, pd.DataFrame],
    save_path: Path,
) -> None:
    """Overlay ROC curves for each ticker on a single figure."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for ticker, df in datasets.items():
        X = df[FEATURE_COLS]
        y = df[TARGET_COL]
        RocCurveDisplay.from_estimator(model, X, y, ax=ax, name=ticker)

    ax.set_title("ROC Curves — Cross-Asset Generalization")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.legend(loc="lower right")
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved → %s", save_path)


# ── Confusion matrices (one per ticker) ─────────────────────────────────

def plot_confusion_matrices(
    model: XGBClassifier,
    datasets: dict[str, pd.DataFrame],
    save_dir: Path,
) -> None:
    """Save a confusion-matrix PNG for each ticker."""
    save_dir.mkdir(parents=True, exist_ok=True)

    for ticker, df in datasets.items():
        X = df[FEATURE_COLS]
        y = df[TARGET_COL]
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_estimator(
            model, X, y, ax=ax, cmap="Blues", display_labels=["Down", "Up"],
        )
        ax.set_title(f"Confusion Matrix — {ticker}")
        fig.tight_layout()
        path = save_dir / f"{ticker}_confusion_matrix.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        logger.info("Confusion matrix saved → %s", path)


# ── Grouped bar chart of key metrics ────────────────────────────────────

def plot_metric_comparison(
    comparison_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Grouped bar chart comparing Accuracy / F1 / ROC-AUC across tickers."""
    metrics_to_plot = ["Accuracy", "F1", "ROC-AUC"]
    cols = [c for c in metrics_to_plot if c in comparison_df.columns]

    x = np.arange(len(comparison_df))
    width = 0.22
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, col in enumerate(cols):
        ax.bar(x + i * width, comparison_df[col], width, label=col)

    ax.set_xticks(x + width)
    ax.set_xticklabels(comparison_df.index)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Asset Generalization — Metric Comparison")
    ax.legend()
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Metric comparison chart saved → %s", save_path)


# ── Feature importance ───────────────────────────────────────────────────

def plot_feature_importance(
    model: XGBClassifier,
    save_path: Path,
    top_n: int = 15,
) -> None:
    """Horizontal bar chart of XGBoost feature importances (gain)."""
    importances = model.get_booster().get_score(importance_type="gain")
    if not importances:
        logger.warning("No feature importances available — skipping plot")
        return

    imp_series = pd.Series(importances).sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(8, 5))
    imp_series.plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("Gain")
    ax.set_title("Top Feature Importances (Gain)")
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance chart saved → %s", save_path)
