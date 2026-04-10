"""
Download and cache daily OHLCV data via yfinance.

* Data is cached as Parquet files under ``DATA_DIR`` so repeated runs
  skip the download.
* Forward-fill then back-fill is applied to handle missing trading days.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.settings import DATA_DIR

logger = logging.getLogger(__name__)


def _cache_path(ticker: str, start: str, end: str) -> Path:
    """Return deterministic Parquet cache path for a ticker + date range."""
    return DATA_DIR / f"{ticker}_{start}_{end}.parquet"


def load_ohlcv(
    ticker: str,
    start: str,
    end: str,
    *,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Return daily OHLCV DataFrame for *ticker* between *start* and *end*.

    Caches to Parquet on first call.  Pass ``force_download=True`` to
    re-download.
    """
    cache = _cache_path(ticker, start, end)

    if cache.exists() and not force_download:
        logger.info("Loading cached data for %s from %s", ticker, cache)
        return pd.read_parquet(cache)

    logger.info("Downloading %s  %s → %s …", ticker, start, end)
    df: pd.DataFrame = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker} ({start}–{end})")

    # Flatten MultiIndex columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Handle missing values: forward-fill then back-fill
    df = df.ffill().bfill()

    # Ensure the index is a proper DatetimeIndex named "Date"
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    # Persist cache
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    logger.info("Cached %d rows for %s → %s", len(df), ticker, cache)

    return df
