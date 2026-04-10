"""
Technical-feature engineering.

Every indicator uses only a **look-back** window (no future data) to prevent
time-series leakage.  The binary target label is shifted so the model predicts
**next-day** direction.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from config import settings

logger = logging.getLogger(__name__)

# ── Feature column names (for downstream consistency) ────────────────────
FEATURE_COLS: list[str] = [
    "rsi",
    "rsi_delta",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "macd_hist_delta",
    "bb_upper",
    "bb_mid",
    "bb_lower",
    "bb_pct",
    "atr",
    "atr_pct",
    "volatility",
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volume_ratio",
    "momentum_10",
    "momentum_20",
    "roc_10",
    "stoch_k",
    "stoch_d",
    "williams_r",
    "ema_ratio_5_20",
    "ema_ratio_10_50",
    "close_to_high_20",
    "close_to_low_20",
    "up_day_ratio_10",
    "up_day_ratio_20",
    "mean_reversion_20",
    "gap",
]

TARGET_COL: str = "target"


# ── Indicator helpers ────────────────────────────────────────────────────

def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(
    close: pd.Series,
    fast: int,
    slow: int,
    signal: int,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, min_periods=signal).mean()
    macd_hist = macd_line - macd_signal
    return macd_line, macd_signal, macd_hist


def _bollinger_bands(
    close: pd.Series,
    period: int,
    num_std: float,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct = (close - lower) / (upper - lower).replace(0, np.nan)
    return upper, mid, lower, pct


def _atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int,
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


# ── Public API ───────────────────────────────────────────────────────────

def build_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Given a raw OHLCV DataFrame, compute all technical features and the
    binary next-day-direction target.  Rows with any remaining NaN are
    dropped.

    Returns a new DataFrame with columns ``FEATURE_COLS + [TARGET_COL]``.
    """
    df = ohlcv.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_ = df["Open"]
    volume = df["Volume"]

    # RSI + rate of change of RSI
    df["rsi"] = _rsi(close, settings.RSI_PERIOD)
    df["rsi_delta"] = df["rsi"].diff(1)

    # MACD + histogram momentum
    df["macd_line"], df["macd_signal"], df["macd_hist"] = _macd(
        close, settings.MACD_FAST, settings.MACD_SLOW, settings.MACD_SIGNAL,
    )
    df["macd_hist_delta"] = df["macd_hist"].diff(1)

    # Bollinger Bands
    df["bb_upper"], df["bb_mid"], df["bb_lower"], df["bb_pct"] = _bollinger_bands(
        close, settings.BBANDS_PERIOD, settings.BBANDS_STD,
    )

    # ATR (absolute and as % of close)
    df["atr"] = _atr(high, low, close, settings.ATR_PERIOD)
    df["atr_pct"] = df["atr"] / close

    # Rolling volatility (annualised std of daily log returns)
    log_ret = np.log(close / close.shift(1))
    df["volatility"] = log_ret.rolling(settings.VOLATILITY_WINDOW).std() * np.sqrt(252)

    # Simple returns over multiple horizons
    df["return_1d"] = close.pct_change(1)
    df["return_5d"] = close.pct_change(5)
    df["return_10d"] = close.pct_change(10)
    df["return_20d"] = close.pct_change(20)

    # Volume ratio (today / 20-day MA)
    vol_ma = volume.rolling(20).mean()
    df["volume_ratio"] = volume / vol_ma.replace(0, np.nan)

    # Momentum (price difference over N days)
    df["momentum_10"] = close - close.shift(10)
    df["momentum_20"] = close - close.shift(20)

    # Rate of change
    df["roc_10"] = close.pct_change(10)

    # Stochastic oscillator %K, %D
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    df["stoch_k"] = 100 * (close - low_14) / (high_14 - low_14).replace(0, np.nan)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # Williams %R
    df["williams_r"] = -100 * (high_14 - close) / (high_14 - low_14).replace(0, np.nan)

    # EMA crossover ratios (short / long)
    ema5 = close.ewm(span=5, min_periods=5).mean()
    ema10 = close.ewm(span=10, min_periods=10).mean()
    ema20 = close.ewm(span=20, min_periods=20).mean()
    ema50 = close.ewm(span=50, min_periods=50).mean()
    df["ema_ratio_5_20"] = ema5 / ema20
    df["ema_ratio_10_50"] = ema10 / ema50

    # Distance from 20-day high / low (normalised)
    df["close_to_high_20"] = close / high.rolling(20).max() - 1
    df["close_to_low_20"] = close / low.rolling(20).min() - 1

    # Up-day ratio over 10 / 20 days
    up = (close.diff() > 0).astype(float)
    df["up_day_ratio_10"] = up.rolling(10).mean()
    df["up_day_ratio_20"] = up.rolling(20).mean()

    # Mean-reversion signal: z-score of close vs 20-day MA
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["mean_reversion_20"] = (close - ma20) / std20.replace(0, np.nan)

    # Overnight gap (open / previous close - 1)
    df["gap"] = open_ / close.shift(1) - 1

    # ── Target: 1 if next-day close > today close, else 0 ───────────────
    df[TARGET_COL] = (close.shift(-1) > close).astype(int)

    # Drop the last row (target is NaN / undefined)
    df = df.iloc[:-1]

    # Keep only feature + target columns and drop remaining NaN rows
    df = df[FEATURE_COLS + [TARGET_COL]].copy()
    n_before = len(df)
    df = df.dropna()
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.info("Dropped %d rows with NaN after feature engineering", n_dropped)

    return df
