"""
Optuna-based hyperparameter tuning with chronological time-series CV.

Uses expanding-window cross-validation (no shuffle) to prevent leakage.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

from config import settings
from src.features.engineering import FEATURE_COLS, TARGET_COL

logger = logging.getLogger(__name__)

# Silence Optuna's per-trial logs (we log summary ourselves)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _objective(
    trial: optuna.Trial,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int,
) -> float:
    """Single Optuna trial — returns mean ROC-AUC across chronological folds."""

    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 2.0),
        "max_delta_step": trial.suggest_int("max_delta_step", 0, 5),
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": settings.RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
    }

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores: list[float] = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = XGBClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        y_proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_proba)
        fold_scores.append(auc)

    return float(np.mean(fold_scores))


def tune_hyperparameters(
    train_df: pd.DataFrame,
    *,
    n_trials: int = settings.TUNING_N_TRIALS,
    n_splits: int = settings.TUNING_CV_SPLITS,
) -> dict[str, Any]:
    """
    Run Optuna Bayesian optimisation over XGBoost hyperparameters using
    chronological TimeSeriesSplit.

    Returns the best parameter dict (ready to pass to ``XGBClassifier``).
    """
    np.random.seed(settings.RANDOM_SEED)

    X = train_df[FEATURE_COLS]
    y = train_df[TARGET_COL]

    sampler = optuna.samplers.TPESampler(seed=settings.RANDOM_SEED)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name="xgb_cross_asset",
    )

    logger.info(
        "Starting Optuna tuning  (%d trials, %d-fold chrono CV) …",
        n_trials, n_splits,
    )

    study.optimize(
        lambda trial: _objective(trial, X, y, n_splits),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best = study.best_params
    best.update({
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": settings.RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
    })

    logger.info("Best ROC-AUC (CV mean): %.4f", study.best_value)
    logger.info("Best params: %s", best)

    return best
