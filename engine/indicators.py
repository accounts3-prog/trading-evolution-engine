"""Technical indicators on panels (rows = dates ascending, columns = symbols).

Every indicator is CAUSAL: the value at row t uses only rows <= t. Anything that refers
to "the previous N bars excluding today" is shifted explicitly. tests/test_indicators.py
verifies causality by perturbing future rows and checking past values do not change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import DAYS_PER_YEAR


def sma(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.rolling(n, min_periods=n).mean()


def ema(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def roc(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x / x.shift(n) - 1.0


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def true_range(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    pc = close.shift(1)
    hl = high - low
    hc = (high - pc).abs()
    lc = (low - pc).abs()
    tr = hl.where(hl >= hc, hc)
    tr = tr.where(tr >= lc, lc)
    return tr.where(pc.notna(), hl)


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    return true_range(high, low, close).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def bollinger(close: pd.DataFrame, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    return mid, mid + k * sd, mid - k * sd


def donchian_prior(high: pd.DataFrame, low: pd.DataFrame, n: int):
    """Highest high / lowest low of the n bars BEFORE today (shifted to exclude today)."""
    return (high.rolling(n, min_periods=n).max().shift(1),
            low.rolling(n, min_periods=n).min().shift(1))


def volume_ratio(volume: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return volume / volume.rolling(n, min_periods=n).mean().shift(1)


def zscore(x: pd.DataFrame, n: int) -> pd.DataFrame:
    m = x.rolling(n, min_periods=n).mean()
    s = x.rolling(n, min_periods=n).std()
    return (x - m) / s.replace(0, np.nan)


def realized_vol(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return np.log(close).diff().rolling(n, min_periods=n).std() * np.sqrt(DAYS_PER_YEAR)


def rolling_percentile(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """Percentile rank of today's value within the trailing n-bar window (inclusive)."""
    return x.rolling(n, min_periods=max(20, n // 4)).rank(pct=True)
