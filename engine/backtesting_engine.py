"""Vectorised daily backtester.

Timing convention (no look-ahead):
  * weights w[t] are decided from data up to and including the CLOSE of day t
  * they are executed at the OPEN of day t+1 (with slippage + commission on turnover)
  * they earn the open(t+1) -> open(t+2) return, booked on day t+2

The live execution engine follows the same convention (decide on completed daily bars,
trade shortly after the next open), so backtest and paper results are comparable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from engine import metrics as M
from engine.strategy_engine import Panel, compute_weights


@dataclass
class CostModel:
    commission_bps: float = 0.0
    slippage_bps: float = 5.0

    @property
    def per_side(self) -> float:
        return (self.commission_bps + self.slippage_bps) / 1e4


@dataclass
class BacktestResult:
    returns: pd.Series          # net daily returns, indexed by booking date
    gross_returns: pd.Series
    costs: pd.Series
    exposure: pd.Series
    weights: pd.DataFrame       # held weights (already lagged), indexed by booking date
    trades: List[dict] = field(default_factory=list)
    regimes: Optional[pd.Series] = None
    benchmark_returns: Optional[pd.Series] = None

    def window(self, start: date, end: date) -> "BacktestResult":
        m = (self.returns.index >= start) & (self.returns.index <= end)
        trades = [t for t in self.trades if start <= t["exit_date"] <= end]
        return BacktestResult(self.returns[m], self.gross_returns[m], self.costs[m], self.exposure[m],
                              self.weights[m], trades,
                              None if self.regimes is None else self.regimes[m],
                              None if self.benchmark_returns is None else self.benchmark_returns[m])

    def metrics(self) -> Dict[str, float]:
        out = M.compute_metrics(self.returns, self.trades, self.costs, self.exposure, self.benchmark_returns)
        if self.regimes is not None and len(self.regimes):
            by = {}
            for label, r in self.returns.groupby(self.regimes):
                if len(r) >= 20:
                    by[str(label)] = {"days": int(len(r)), "sharpe": round(M.sharpe(r), 4),
                                      "ann_return": round(float(r.mean() * M.TRADING_DAYS), 4)}
            out["by_regime"] = by
        return out

    def equity_curve(self, initial: float = 1.0, max_points: int = 300) -> List[list]:
        eq = initial * (1 + self.returns).cumprod()
        step = max(1, len(eq) // max_points)
        return [[str(d), round(float(v), 4)] for d, v in eq.iloc[::step].items()]


def regime_labels(benchmark_close: pd.Series) -> pd.Series:
    """Causal market regime per day: trend (bull/bear/sideways) x volatility (low/normal/high)."""
    b = benchmark_close
    s50, s200 = b.rolling(50, min_periods=50).mean(), b.rolling(200, min_periods=200).mean()
    trend = np.where((b > s200) & (s50 > s200), "bull", np.where((b < s200) & (s50 < s200), "bear", "sideways"))
    vol = np.log(b).diff().rolling(20, min_periods=20).std() * np.sqrt(M.TRADING_DAYS)
    pct = vol.rolling(M.TRADING_DAYS, min_periods=60).rank(pct=True)
    vlab = np.where(pct > 0.8, "highvol", np.where(pct < 0.3, "lowvol", "normalvol"))
    lab = pd.Series([f"{t}_{v}" for t, v in zip(trend, vlab)], index=b.index)
    return lab.where(s200.notna(), "warmup")


def run_backtest(genome: dict, panel: Panel, costs: CostModel,
                 weights: Optional[pd.DataFrame] = None) -> BacktestResult:
    w = compute_weights(genome, panel) if weights is None else weights
    opn = panel["open"].reindex_like(w)
    oo = (opn / opn.shift(1) - 1).replace([np.inf, -np.inf], np.nan)   # open(t-1) -> open(t)
    held = w.shift(2).fillna(0.0)
    oo = oo.where(held.abs() > 0, 0.0).fillna(0.0)
    gross = (held * oo).sum(axis=1)
    turnover = (held - held.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turnover * costs.per_side
    net = gross - cost
    exposure = held.sum(axis=1)

    trades: List[dict] = []
    idx = held.index
    H = held.to_numpy()
    R = oo.to_numpy()
    for j, sym in enumerate(held.columns):
        t = 0
        T = len(idx)
        while t < T:
            if H[t, j] > 0:
                s = t
                while t < T and H[t, j] > 0:
                    t += 1
                seg = R[s:t, j]
                ret = float(np.prod(1 + seg) - 1 - 2 * costs.per_side)
                trades.append({"symbol": sym, "entry_date": idx[s - 1] if s > 0 else idx[s],
                               "exit_date": idx[t - 1], "bars": int(t - s), "return": ret})
            else:
                t += 1
    regimes = bench = None
    if "benchmark_close" in panel:
        bc = panel["benchmark_close"].reindex(idx)
        regimes = regime_labels(bc)
        bo = panel.get("benchmark_open", bc).reindex(idx)
        bench = (bo / bo.shift(1) - 1).fillna(0.0)
    return BacktestResult(net, gross, cost, exposure, held, trades, regimes, bench)


def build_panel(bars: Dict[str, pd.DataFrame], benchmark: Optional[str]) -> Panel:
    from engine.market_data import to_panel
    panel = to_panel(bars)
    if benchmark and benchmark in bars:
        panel["benchmark_close"] = bars[benchmark]["close"].reindex(panel["close"].index)
        panel["benchmark_open"] = bars[benchmark]["open"].reindex(panel["close"].index)
    return panel
