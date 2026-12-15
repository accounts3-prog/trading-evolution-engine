"""Behavioural duplicate detection, and start-up at any time of day."""
import copy
from datetime import datetime, timezone

import pytest

from config.settings import Secrets, get_config
from database.models import StrategyStatus as SS
from engine.backtesting_engine import build_panel
from engine.broker import ClockInfo, SimulatedBroker
from engine.evolution_engine import BacktestCache, EvolutionEngine, StrategyEvaluator
from engine.market_data import SyntheticMarketData
from engine.orchestrator import ET, TradingEvolutionEngine
from engine.strategy_engine import random_genome
from engine.strategy_repository import StrategyRepository
from engine.validation_engine import GateResult, make_splits
from notifications.notifier import NullNotifier

SYMS = ["SPY", "AAPL", "MSFT", "XLE", "XLF"]


def _genome(sma=20):
    import random
    g = random_genome(random.Random(3), "moving_average")
    g["params"] = {"sma": sma, "band": 0.0}
    g["regime_filter"] = "none"
    g["sizing"] = {"method": "equal", "max_weight": 0.2, "max_positions": 5}
    return g


@pytest.fixture
def research(db, monkeypatch):
    import engine.evolution_engine as ee
    ok = GateResult(True, [])
    monkeypatch.setattr(ee, "research_gate", lambda *a: ok)
    monkeypatch.setattr(ee, "holdout_gate", lambda *a: ok)
    cfg = get_config()
    prov = SyntheticMarketData(seed=5, n_days=900)
    panel = build_panel(prov.get_daily_bars(SYMS, prov.calendar[0], prov.calendar[-1]), "SPY")
    repo = StrategyRepository(db)
    return repo, StrategyEvaluator(repo, cfg), panel, make_splits(panel["close"].index, cfg.validation), cfg


def test_same_trades_with_different_settings_is_a_duplicate(research):
    repo, ev, panel, splits, cfg = research
    cache = BacktestCache("x")
    g1 = _genome()
    g2 = copy.deepcopy(g1)
    g2["sizing"]["max_weight"] = 0.15            # other fingerprint, same trades
    g3 = _genome(sma=150)                        # genuinely different behaviour
    a, b, c = (repo.add(g, 1, [], "random", "r") for g in (g1, g2, g3))
    assert a.fingerprint != b.fingerprint
    assert ev.evaluate_research(a, panel, splits, cache)["passed"]
    assert ev.evaluate_research(b, panel, splits, cache)["stage"] == "duplicate"
    assert ev.evaluate_research(c, panel, splits, cache)["passed"]

    b = repo.get(b.id)
    assert b.status == SS.ELIMINATED and a.id in b.elimination_reason      # older one is kept
    assert repo.get(a.id).status == SS.VALIDATION
    assert b.id not in [s.id for s in EvolutionEngine(repo, cfg).elites()]  # copies do not breed
    assert repo.learning_summary()["by_family"]["moving_average"]["total"] == 2


def test_copy_of_an_eliminated_strategy_is_not_compared(research):
    repo, ev, panel, splits, _ = research
    cache = BacktestCache("x")
    g2 = _genome()
    g2["sizing"]["max_weight"] = 0.15
    a, b = repo.add(_genome(), 1, [], "random", "r"), repo.add(g2, 1, [], "random", "r")
    ev.evaluate_research(a, panel, splits, cache)
    repo.transition(a.id, SS.ELIMINATED, "test", reason="x")
    assert ev.evaluate_research(b, panel, splits, cache)["passed"]


def _engine(db, tmp_path, clock):
    cfg = get_config().model_copy(deep=True)
    cfg.universe.candidates, cfg.universe.min_avg_dollar_volume = SYMS, 0
    cfg.evolution.population_size = 1
    prov = SyntheticMarketData(seed=5, n_days=900)
    broker = SimulatedBroker(100_000, lambda s: (100.0, clock[0]), lambda: ClockInfo(True, clock[0]))
    e = TradingEvolutionEngine(cfg, Secrets(_env_file=None), db, broker, prov, notifier=NullNotifier(),
                               clock_fn=lambda: clock[0], kill_switch=tmp_path / "KS")
    return e, prov


def _at(day, hh, mm):
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET).astimezone(timezone.utc)


def test_starting_during_market_hours_does_not_use_todays_unfinished_bar(db, tmp_path):
    cal = SyntheticMarketData(seed=5, n_days=900).calendar
    today, prev = cal[-1], cal[-2]
    clock = [_at(today, 10, 50)]
    e, _ = _engine(db, tmp_path, clock)
    e.job_data_refresh()
    assert e.store.last_day("SPY") == prev
    assert "skipped" not in e.job_research_cycle()
    clock[0] = _at(today, 16, 30)                # the evening cycle must still run, on the full bar
    e.job_data_refresh()
    assert e.store.last_day("SPY") == today
    assert "skipped" not in e.job_research_cycle()
    assert "skipped" in e.job_research_cycle()


def test_forward_test_catches_up_after_days_offline(db, tmp_path):
    cal = SyntheticMarketData(seed=5, n_days=900).calendar
    clock = [_at(cal[-8], 17, 0)]
    e, _ = _engine(db, tmp_path, clock)
    e.job_data_refresh()
    st = e.repo.add(_genome(), 1, [], "random", "r")
    for s in (SS.BACKTESTING, SS.VALIDATION, SS.PAPER_TRADING):
        e.repo.transition(st.id, s, "test")
    e.repo.update(st.id, paper_start=cal[-8])
    clock[0] = _at(cal[-1], 17, 0)               # engine was off in between
    e.job_data_refresh()
    e.job_research_cycle()
    assert e.repo.get(st.id).paper_metrics["days"] == 8
