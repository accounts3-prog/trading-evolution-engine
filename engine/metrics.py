"""Performance metrics. Pure functions over daily return series and trade lists."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd

from config.settings import DAYS_PER_YEAR

TRADING_DAYS = DAYS_PER_YEAR     # 252 for stocks, 365 for crypto


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float(((peak - equity) / peak).max())


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 5:
        return 0.0
    sd = r.std()
    return 0.0 if not sd or not math.isfinite(sd) else float(r.mean() / sd * math.sqrt(TRADING_DAYS))


def sortino(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 5:
        return 0.0
    downside = r[r < 0]
    dd = math.sqrt((downside ** 2).sum() / len(r)) if len(downside) else 0.0
    if dd == 0:
        return 0.0 if r.mean() <= 0 else 10.0
    return float(r.mean() / dd * math.sqrt(TRADING_DAYS))


def compute_metrics(returns: pd.Series, trades: List[dict], costs: pd.Series | None = None,
                    exposure: pd.Series | None = None, benchmark: pd.Series | None = None) -> Dict[str, float]:
    returns = returns.fillna(0.0)
    n = len(returns)
    equity = (1 + returns).cumprod()
    total = float(equity.iloc[-1] - 1) if n else 0.0
    years = n / TRADING_DAYS
    ann = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else 0.0
    tr = np.array([t["return"] for t in trades]) if trades else np.array([])
    wins, losses = tr[tr > 0], tr[tr <= 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    pf = float(gross_win / gross_loss) if gross_loss > 0 else (10.0 if gross_win > 0 else 0.0)
    if n >= 21:
        blocks = returns.groupby(np.arange(n) // 21).apply(lambda x: (1 + x).prod() - 1)
        consistency = float((blocks > 0).mean())
    else:
        consistency = 0.0
    out = {
        "days": n,
        "total_return": total,
        "annualized_return": ann,
        "volatility": float(returns.std() * math.sqrt(TRADING_DAYS)) if n > 1 else 0.0,
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": max_drawdown(equity),
        "win_rate": float(len(wins) / len(tr)) if len(tr) else 0.0,
        "profit_factor": min(pf, 10.0),
        "avg_trade_return": float(tr.mean()) if len(tr) else 0.0,
        "num_trades": int(len(tr)),
        "transaction_costs": float(costs.sum()) if costs is not None else 0.0,
        "exposure": float(exposure.mean()) if exposure is not None and len(exposure) else 0.0,
        "consistency": consistency,
    }
    if benchmark is not None and len(benchmark):
        b = benchmark.reindex(returns.index).fillna(0.0)
        out["benchmark_return"] = float((1 + b).prod() - 1)
        out["excess_return"] = total - out["benchmark_return"]
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def score(m: Dict[str, float]) -> float:
    """Composite risk-adjusted score used for ranking (higher is better)."""
    if not m or m.get("num_trades", 0) == 0:
        return -10.0
    return float(0.6 * m["sharpe"] + 0.2 * m["sortino"] / 2 + 0.2 * (m["consistency"] - 0.5) * 4
                 - 3.0 * max(0.0, m["max_drawdown"] - 0.15))
