"""
Model evaluation — metrics, classification reports, cross-asset comparison.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.features.engineering import FEATURE_COLS, TARGET_COL

logger = logging.getLogger(__name__)


def evaluate(
    model: XGBClassifier,
    df: pd.DataFrame,
    ticker: str,
    *,
    report_dir: Path | None = None,
) -> dict:
    """
    Evaluate *model* on *df* and return a metrics dict.

    Optionally saves a CSV classification report to *report_dir*.
    """
    X = df[FEATURE_COLS]
    y_true = df[TARGET_COL]
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "ticker": ticker,
        "n_samples": len(df),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    logger.info(
        "%s  acc=%.4f  f1=%.4f  auc=%.4f  (n=%d)",
        ticker, metrics["accuracy"], metrics["f1"], metrics["roc_auc"], len(df),
    )

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        report_text = classification_report(y_true, y_pred, output_dict=True)
        report_df = pd.DataFrame(report_text).T
        csv_path = report_dir / f"{ticker}_classification_report.csv"
        report_df.to_csv(csv_path)
        logger.info("Report saved → %s", csv_path)
        metrics["report_path"] = str(csv_path)

    return metrics


def compare_metrics(all_metrics: list[dict]) -> pd.DataFrame:
    """Return a tidy DataFrame comparing key metrics across tickers."""
    rows = []
    for m in all_metrics:
        rows.append({
            "Ticker": m["ticker"],
            "N": m["n_samples"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "ROC-AUC": m["roc_auc"],
        })
    return pd.DataFrame(rows).set_index("Ticker")
