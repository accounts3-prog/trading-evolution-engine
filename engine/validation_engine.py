"""Chronological train / validation / test separation, walk-forward stability, qualification gates.

Data roles
  * TRAIN       - in-sample period. Evolution may use its score for selection.
  * VALIDATION  - out-of-sample period. Evolution may use its score for selection.
  * TEST        - final holdout, the most recent period. ONLY the independent Evaluation
                  Agent reads it, as a pass/fail gate. Its numbers are never fed back into
                  generation or selection, so the search cannot overfit to it.
  * FORWARD     - data that arrives after a strategy enters paper trading (true out-of-sample).

An embargo gap separates the periods so indicators / ML labels that straddle a boundary
cannot leak information across it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config.settings import ValidationCfg
from engine.backtesting_engine import BacktestResult
from engine import metrics as M

WARMUP_BARS = 260   # longest indicator lookback (SMA 250 + slack); excluded from evaluation


@dataclass(frozen=True)
class Splits:
    train: Tuple[date, date]
    validation: Tuple[date, date]
    test: Tuple[date, date]

    def as_dict(self) -> dict:
        return {k: [str(v[0]), str(v[1])] for k, v in
                (("train", self.train), ("validation", self.validation), ("test", self.test))}


def make_splits(index: pd.Index, cfg: ValidationCfg, warmup: int = WARMUP_BARS) -> Splits:
    days = list(index)[warmup:]
    n = len(days)
    if n < 300:
        raise ValueError(f"not enough history for validation ({n} usable bars after warm-up)")
    e = cfg.embargo_days
    n_train = int(n * cfg.train_frac)
    n_val = int(n * cfg.validation_frac)
    tr = (days[0], days[n_train - 1])
    va = (days[n_train + e], days[n_train + n_val - 1])
    te = (days[n_train + n_val + e], days[-1])
    return Splits(tr, va, te)


def walk_forward(result: BacktestResult, start: date, end: date, folds: int) -> Dict[str, object]:
    """Stability across consecutive sub-periods of the research window (train + validation)."""
    w = result.window(start, end)
    idx = w.returns.index
    edges = np.linspace(0, len(idx), folds + 1).astype(int)
    fold_metrics: List[dict] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 20:
            continue
        sub = w.window(idx[a], idx[b - 1])
        m = M.compute_metrics(sub.returns, sub.trades)
        fold_metrics.append({"start": str(idx[a]), "end": str(idx[b - 1]), "sharpe": m["sharpe"],
                             "total_return": m["total_return"], "trades": m["num_trades"]})
    passed = sum(1 for f in fold_metrics if f["total_return"] > 0 and f["sharpe"] > 0)
    return {"folds": fold_metrics, "pass_rate": passed / len(fold_metrics) if fold_metrics else 0.0}


@dataclass
class GateResult:
    passed: bool
    reasons: List[str]


def research_gate(train: dict, val: dict, wf: dict, cfg: ValidationCfg) -> GateResult:
    """Gate on in-sample + out-of-sample + stability. Does NOT look at the test holdout."""
    r: List[str] = []
    if train["num_trades"] < cfg.min_train_trades:
        r.append(f"train trades {train['num_trades']} < {cfg.min_train_trades}")
    if val["num_trades"] < cfg.min_validation_trades:
        r.append(f"validation trades {val['num_trades']} < {cfg.min_validation_trades}")
    if train["sharpe"] < cfg.min_train_sharpe:
        r.append(f"train sharpe {train['sharpe']:.2f} < {cfg.min_train_sharpe}")
    if val["sharpe"] < cfg.min_validation_sharpe:
        r.append(f"validation sharpe {val['sharpe']:.2f} < {cfg.min_validation_sharpe}")
    if val["profit_factor"] < cfg.min_profit_factor:
        r.append(f"validation profit factor {val['profit_factor']:.2f} < {cfg.min_profit_factor}")
    if val["max_drawdown"] > cfg.max_validation_drawdown:
        r.append(f"validation drawdown {val['max_drawdown']:.1%} > {cfg.max_validation_drawdown:.0%}")
    if train["sharpe"] > 0 and val["sharpe"] < cfg.min_sharpe_retention * train["sharpe"]:
        r.append(f"overfit: validation sharpe retains {val['sharpe'] / train['sharpe']:.0%} of train "
                 f"(< {cfg.min_sharpe_retention:.0%})")
    if wf["pass_rate"] < cfg.min_walk_forward_pass_rate:
        r.append(f"walk-forward pass rate {wf['pass_rate']:.0%} < {cfg.min_walk_forward_pass_rate:.0%}")
    return GateResult(not r, r)


def holdout_gate(test: dict, cfg: ValidationCfg) -> GateResult:
    r: List[str] = []
    if test["num_trades"] < 1:
        r.append("no trades in test holdout")
    if test["sharpe"] < cfg.min_test_sharpe:
        r.append(f"test sharpe {test['sharpe']:.2f} < {cfg.min_test_sharpe}")
    if test["total_return"] <= 0:
        r.append(f"test return {test['total_return']:.2%} <= 0")
    if test["max_drawdown"] > cfg.max_test_drawdown:
        r.append(f"test drawdown {test['max_drawdown']:.1%} > {cfg.max_test_drawdown:.0%}")
    return GateResult(not r, r)


def research_fitness(train: dict, val: dict, wf: dict) -> float:
    """Selection fitness for evolution: weights out-of-sample more, rewards stability."""
    return round(0.35 * M.score(train) + 0.50 * M.score(val) + 0.15 * (wf["pass_rate"] - 0.5) * 4, 4)
