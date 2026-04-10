"""
Centralized configuration — paths, tickers, date ranges, hyper-parameters.

Every filesystem path is built with ``pathlib.Path`` relative to PROJECT_ROOT
so no hard-coded user directory ever leaks into the codebase.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "outputs" / "data"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

# ── Reproducibility ─────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── Tickers & date ranges ───────────────────────────────────────────────
TRAIN_TICKER: str = "SPY"
TRAIN_START: str = "2005-01-01"
TRAIN_END: str = "2018-12-31"

TEST_TICKERS: list[str] = ["QQQ", "IWM"]
TEST_START: str = "2019-01-01"
TEST_END: str = "2025-12-31"

ALL_TICKERS: list[str] = [TRAIN_TICKER] + TEST_TICKERS

# ── Feature hyper-parameters ────────────────────────────────────────────
RSI_PERIOD: int = 14
MACD_FAST: int = 12
MACD_SLOW: int = 26
MACD_SIGNAL: int = 9
BBANDS_PERIOD: int = 20
BBANDS_STD: float = 2.0
ATR_PERIOD: int = 14
VOLATILITY_WINDOW: int = 20

# ── XGBoost hyper-parameters ────────────────────────────────────────────
XGB_PARAMS: dict = {
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.0,
    "use_label_encoder": False,
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbosity": 0,
}

# ── Validation split (chronological) inside training window ─────────────
# Last N fraction of the training period is used as hold-out validation.
VALIDATION_FRAC: float = 0.15

# ── Optuna tuning ───────────────────────────────────────────────────────
TUNING_N_TRIALS: int = 80          # number of Optuna trials
TUNING_CV_SPLITS: int = 5          # TimeSeriesSplit folds
ENABLE_TUNING: bool = True         # set False to skip tuning & use XGB_PARAMS
