"""Market data: providers (Alpaca / synthetic), persistent bar store, data-quality checks."""
from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from database.database import Database
from database.models import Bar
from engine.broker import with_retry

log = logging.getLogger(__name__)
COLS = ["open", "high", "low", "close", "volume"]


class MarketDataProvider(ABC):
    @abstractmethod
    def get_daily_bars(self, symbols: List[str], start: date, end: date) -> Dict[str, pd.DataFrame]:
        """Return {symbol: DataFrame[open,high,low,close,volume]} indexed by date (ascending)."""


class AlpacaMarketData(MarketDataProvider):
    def __init__(self, api_key: str, secret_key: str, feed: str = "iex"):
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        self._client = StockHistoricalDataClient(api_key, secret_key)
        self._feed = DataFeed(feed)

    @staticmethod
    def _day(ts: pd.Series) -> pd.Series:
        return pd.to_datetime(ts).dt.tz_convert("America/New_York").dt.date

    @with_retry()
    def _fetch(self, symbols: List[str], start: date, end: date):
        from alpaca.data.enums import Adjustment
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
        req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                               start=datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
                               end=datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc) + timedelta(days=1),
                               adjustment=Adjustment.ALL, feed=self._feed)
        return self._client.get_stock_bars(req).df

    def get_daily_bars(self, symbols: List[str], start: date, end: date) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), 20):     # chunk to limit payload size
            chunk = symbols[i:i + 20]
            df = self._fetch(chunk, start, end)
            if df is None or df.empty:
                continue
            df = df.reset_index()
            df["day"] = self._day(df["timestamp"])
            # the API's end is inclusive: without this, the next day's unfinished crypto bar slips in
            df = df[df["day"] <= end]
            for sym, g in df.groupby("symbol"):
                out[sym] = g.set_index("day")[COLS].astype(float).sort_index()
        return out


class AlpacaCryptoData(AlpacaMarketData):
    """Daily crypto bars. A crypto day runs midnight to midnight UTC, every day of the week."""

    def __init__(self, api_key: Optional[str] = None, secret_key: Optional[str] = None):
        from alpaca.data.historical import CryptoHistoricalDataClient
        self._client = CryptoHistoricalDataClient(api_key, secret_key)

    @staticmethod
    def _day(ts: pd.Series) -> pd.Series:
        return pd.to_datetime(ts).dt.tz_convert("UTC").dt.date

    @with_retry()
    def _fetch(self, symbols: List[str], start: date, end: date):
        from alpaca.data.requests import CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame
        return self._client.get_crypto_bars(CryptoBarsRequest(
            symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
            start=datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc),
            end=datetime.combine(end, datetime.min.time(), tzinfo=timezone.utc))).df


class SyntheticMarketData(MarketDataProvider):
    """Deterministic regime-switching price generator for offline simulation and tests.
    Prices contain trends, mean-reverting stretches and volatility clusters so that every
    strategy family has something to find - and plenty of noise to overfit to."""

    def __init__(self, seed: int = 7, start: date = date(2020, 1, 1), n_days: int = 1500,
                 crypto: bool = False):
        self.seed = seed
        self.calendar = (pd.date_range if crypto else pd.bdate_range)(start, periods=n_days).date
        self.vol_scale = 2.5 if crypto else 1.0
        self._cache: Dict[str, pd.DataFrame] = {}

    def _series(self, symbol: str) -> pd.DataFrame:
        if symbol in self._cache:
            return self._cache[symbol]
        h = int(hashlib.sha256(f"{self.seed}:{symbol}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        n = len(self.calendar)
        market = np.random.default_rng(self.seed).normal(0, 1, n)        # shared market factor
        regimes = np.zeros(n, dtype=int)
        r = 0
        for i in range(n):
            if rng.random() < 1 / 120:
                r = rng.integers(0, 3)   # 0 bull, 1 bear, 2 sideways
            regimes[i] = r
        drift = np.select([regimes == 0, regimes == 1], [0.0007, -0.0006], 0.0)
        vol = np.where(regimes == 1, 0.022, 0.012) * (0.7 + 0.6 * rng.random()) * self.vol_scale
        beta = 0.5 + rng.random()
        idio = rng.normal(0, 1, n)
        ret = drift + vol * (0.6 * beta * market + 0.8 * idio)
        # mild short-term mean reversion in sideways regimes
        for i in range(1, n):
            if regimes[i] == 2:
                ret[i] -= 0.25 * ret[i - 1]
        close = (50 + 250 * rng.random()) * np.exp(np.cumsum(ret))
        open_ = close * np.exp(rng.normal(0, 0.003, n))
        open_[1:] = close[:-1] * np.exp(rng.normal(0, 0.004, n - 1))
        spread = np.abs(rng.normal(0, vol, n)) * close
        high = np.maximum(open_, close) + spread
        low = np.minimum(open_, close) - spread
        volume = (2e6 + 1e7 * rng.random()) * np.exp(rng.normal(0, 0.35, n)) * (1 + 3 * np.abs(ret) / vol.mean())
        df = pd.DataFrame({"open": open_, "high": high, "low": np.maximum(low, 0.01), "close": close,
                           "volume": volume}, index=pd.Index(self.calendar, name="day"))
        self._cache[symbol] = df
        return df

    def get_daily_bars(self, symbols: List[str], start: date, end: date) -> Dict[str, pd.DataFrame]:
        out = {}
        for s in symbols:
            df = self._series(s)
            out[s] = df[(df.index >= start) & (df.index <= end)].copy()
        return out


# --------------------------------------------------------------------------- quality
@dataclass
class DataQualityReport:
    ok: bool
    latest_day: Optional[date]
    issues: List[str] = field(default_factory=list)
    per_symbol: Dict[str, dict] = field(default_factory=dict)


def check_quality(bars: Dict[str, pd.DataFrame], as_of: date, max_age_days: int,
                  benchmark: Optional[str] = None) -> DataQualityReport:
    issues: List[str] = []
    per: Dict[str, dict] = {}
    if not bars:
        return DataQualityReport(False, None, ["no market data"])
    ref_index = bars[benchmark].index if benchmark in bars else None
    latest_all = []
    for sym, df in bars.items():
        info = {"rows": len(df)}
        if df.empty:
            issues.append(f"{sym}: no bars")
            per[sym] = info
            continue
        latest = df.index.max()
        latest_all.append(latest)
        info["latest"] = str(latest)
        bad = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1) | (df["high"] < df["low"])).sum())
        if bad:
            issues.append(f"{sym}: {bad} invalid OHLC rows")
        info["invalid_rows"] = bad
        zero_vol = int((df["volume"].tail(20) <= 0).sum())
        if zero_vol > 2:
            issues.append(f"{sym}: {zero_vol} zero-volume bars in last 20")
        if ref_index is not None:
            missing = len(set(ref_index[-60:]) - set(df.index))
            info["missing_last_60"] = missing
            if missing > 3:
                issues.append(f"{sym}: {missing} missing days in last 60 vs benchmark")
        per[sym] = info
    latest_day = max(latest_all) if latest_all else None
    stale = latest_day is None or (as_of - latest_day).days > max_age_days
    if stale:
        issues.append(f"data stale: latest bar {latest_day}, as of {as_of}")
    critical = stale or any("invalid OHLC" in i for i in issues)
    return DataQualityReport(not critical, latest_day, issues, per)


# --------------------------------------------------------------------------- store
class MarketDataStore:
    """Persists daily bars and serves aligned panels. Refreshes incrementally."""

    def __init__(self, db: Database, provider: MarketDataProvider):
        self.db = db
        self.provider = provider

    def upsert(self, bars: Dict[str, pd.DataFrame]) -> int:
        if self.db.is_sqlite:
            from sqlalchemy.dialects.sqlite import insert
        else:
            from sqlalchemy.dialects.postgresql import insert
        rows = [{"symbol": s, "day": d, **{c: float(r[c]) for c in COLS}}
                for s, df in bars.items() for d, r in df.iterrows()]
        if not rows:
            return 0
        with self.db.session() as s:
            for i in range(0, len(rows), 500):
                stmt = insert(Bar).values(rows[i:i + 500])
                stmt = stmt.on_conflict_do_update(index_elements=["symbol", "day"],
                                                  set_={c: getattr(stmt.excluded, c) for c in COLS})
                s.execute(stmt)
        return len(rows)

    def last_day(self, symbol: str) -> Optional[date]:
        with self.db.session() as s:
            return s.execute(select(func.max(Bar.day)).where(Bar.symbol == symbol)).scalar()

    def refresh(self, symbols: Iterable[str], as_of: date, history_days: int) -> int:
        symbols = list(symbols)
        starts: Dict[date, List[str]] = {}
        for sym in symbols:
            last = self.last_day(sym)
            # re-fetch a few days so late corrections / adjustments overwrite old values
            start = (last - timedelta(days=5)) if last else as_of - timedelta(days=history_days)
            starts.setdefault(start, []).append(sym)
        n = 0
        for start, syms in starts.items():
            if start > as_of:
                continue
            n += self.upsert(self.provider.get_daily_bars(syms, start, as_of))
        log.info("market data refresh: %d bar rows upserted for %d symbols", n, len(symbols))
        return n

    def load(self, symbols: Iterable[str], start: Optional[date] = None,
             end: Optional[date] = None) -> Dict[str, pd.DataFrame]:
        symbols = list(symbols)
        q = select(Bar).where(Bar.symbol.in_(symbols))
        if start:
            q = q.where(Bar.day >= start)
        if end:
            q = q.where(Bar.day <= end)
        with self.db.session() as s:
            rows = s.execute(q.order_by(Bar.symbol, Bar.day)).scalars().all()
        frame = pd.DataFrame([{"symbol": r.symbol, "day": r.day, **{c: getattr(r, c) for c in COLS}} for r in rows])
        if frame.empty:
            return {}
        return {sym: g.set_index("day")[COLS].sort_index() for sym, g in frame.groupby("symbol")}


def to_panel(bars: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Align per-symbol frames into field panels (rows=dates, cols=symbols). Missing = NaN."""
    fields = {c: pd.DataFrame({s: df[c] for s, df in bars.items()}).sort_index() for c in COLS}
    return fields


def data_hash(bars: Dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for s in sorted(bars):
        df = bars[s]
        h.update(s.encode())
        if not df.empty:
            h.update(f"{df.index.min()}{df.index.max()}{len(df)}{df['close'].iloc[-1]:.6f}".encode())
    return h.hexdigest()[:16]
