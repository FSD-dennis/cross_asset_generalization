"""
XGBoost training with strict chronological validation split.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from config import settings
from src.features.engineering import FEATURE_COLS, TARGET_COL

logger = logging.getLogger(__name__)


def _chrono_split(
    df: pd.DataFrame,
    val_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split *df* into train / validation preserving chronological order."""
    n = len(df)
    split_idx = int(n * (1 - val_frac))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def train_model(
    train_df: pd.DataFrame,
    *,
    val_frac: float = settings.VALIDATION_FRAC,
    xgb_params: dict | None = None,
    save_path: Path | None = None,
) -> tuple[XGBClassifier, dict]:
    """
    Train an XGBoost classifier on *train_df* (must contain ``FEATURE_COLS``
    and ``TARGET_COL``).

    Parameters
    ----------
    train_df : pd.DataFrame
        Feature matrix with target (chronologically ordered).
    val_frac : float
        Fraction of training data reserved for chronological validation.
    xgb_params : dict, optional
        Override XGBoost hyperparameters (e.g. from tuner). Falls back to
        ``settings.XGB_PARAMS`` if not provided.
    save_path : Path, optional
        If provided, save the model as JSON here.

    Returns
    -------
    model : XGBClassifier
    info : dict
        Training metadata (train/val sizes, best iteration, val logloss).
    """
    np.random.seed(settings.RANDOM_SEED)

    params = xgb_params if xgb_params is not None else settings.XGB_PARAMS

    train_part, val_part = _chrono_split(train_df, val_frac)
    logger.info(
        "Chrono split → train=%d  val=%d  (val_frac=%.2f)",
        len(train_part), len(val_part), val_frac,
    )

    X_train = train_part[FEATURE_COLS]
    y_train = train_part[TARGET_COL]
    X_val = val_part[FEATURE_COLS]
    y_val = val_part[TARGET_COL]

    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # Collect metadata
    info: dict = {
        "train_rows": len(train_part),
        "val_rows": len(val_part),
        "best_iteration": getattr(model, "best_iteration", None),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # Use the underlying Booster to avoid sklearn mixin compat issues
        model.get_booster().save_model(str(save_path))
        logger.info("Model saved → %s", save_path)
        info["model_path"] = str(save_path)

    return model, info
