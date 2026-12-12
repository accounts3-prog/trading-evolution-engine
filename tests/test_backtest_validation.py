"""Backtester timing/costs, metrics, chronological splits and gates."""
import random
from datetime import date

import numpy as np
import pandas as pd
import pytest

from config.settings import ValidationCfg
from engine import metrics as M
from engine.backtesting_engine import CostModel, run_backtest
from engine.validation_engine import holdout_gate, make_splits, research_gate


def _panel(n=40):
    idx = pd.bdate_range("2024-01-01", periods=n).date
    opn = pd.DataFrame({"A": 100 * 1.01 ** np.arange(n)}, index=idx)   # +1% per open
    close = opn * 1.001
    return {"open": opn, "high": close * 1.01, "low": opn * 0.99, "close": close,
            "volume": pd.DataFrame({"A": np.full(n, 1e6)}, index=idx)}


def test_next_open_execution_and_costs():
    p = _panel()
    idx = p["open"].index
    w = pd.DataFrame({"A": 0.0}, index=idx)
    w.iloc[10:20] = 1.0                       # decided at close of days 10..19
    res = run_backtest({}, p, CostModel(0, 10), weights=w)
    # first return booked on day 12 (fill at open 11, mark at open 12); none earlier
    assert (res.gross_returns.iloc[:12] == 0).all()
    assert res.gross_returns.iloc[12] == pytest.approx(0.01)
    assert res.gross_returns.iloc[21] == pytest.approx(0.01)
    assert res.gross_returns.iloc[22] == 0
    # cost charged on entry and on exit: 10 bps each
    assert res.costs.sum() == pytest.approx(2 * 0.001)
    assert len(res.trades) == 1 and res.trades[0]["bars"] == 10
    assert res.trades[0]["return"] == pytest.approx(1.01 ** 10 - 1 - 0.002)


def test_metrics_basic():
    r = pd.Series([0.01, -0.005] * 60)
    m = M.compute_metrics(r, [{"return": 0.02}, {"return": -0.01}, {"return": 0.03}])
    assert m["num_trades"] == 3 and m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(5.0)
    assert m["sharpe"] > 0 and 0 < m["max_drawdown"] < 0.01
    eq = pd.Series([100, 120, 90, 130])
    assert M.max_drawdown(eq) == pytest.approx(0.25)


def test_splits_are_chronological_with_embargo():
    idx = pd.bdate_range("2019-01-01", periods=1400).date
    cfg = ValidationCfg()
    s = make_splits(pd.Index(idx), cfg)
    assert s.train[0] < s.train[1] < s.validation[0] < s.validation[1] < s.test[0] < s.test[1]
    gap1 = list(idx).index(s.validation[0]) - list(idx).index(s.train[1])
    gap2 = list(idx).index(s.test[0]) - list(idx).index(s.validation[1])
    assert gap1 == cfg.embargo_days + 1 and gap2 == cfg.embargo_days + 1
    assert s.train[0] == idx[260]             # warm-up excluded


def _m(**kw):
    base = {"num_trades": 30, "sharpe": 1.0, "profit_factor": 1.5, "max_drawdown": 0.1, "total_return": 0.1}
    return {**base, **kw}


def test_research_gate_catches_overfitting():
    cfg = ValidationCfg()
    assert research_gate(_m(), _m(), {"pass_rate": 0.75}, cfg).passed
    g = research_gate(_m(sharpe=3.0), _m(sharpe=0.5), {"pass_rate": 0.75}, cfg)
    assert not g.passed and any("overfit" in r for r in g.reasons)
    g = research_gate(_m(), _m(num_trades=2), {"pass_rate": 0.75}, cfg)
    assert not g.passed
    g = research_gate(_m(), _m(), {"pass_rate": 0.25}, cfg)
    assert not g.passed and any("walk-forward" in r for r in g.reasons)


def test_holdout_gate():
    cfg = ValidationCfg()
    assert holdout_gate(_m(), cfg).passed
    assert not holdout_gate(_m(total_return=-0.01, sharpe=-0.2), cfg).passed
