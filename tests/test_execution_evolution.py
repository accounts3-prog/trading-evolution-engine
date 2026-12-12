"""Execution engine (risk gate, idempotency) and evolution lifecycle rules."""
import random
from datetime import date, datetime, timedelta, timezone

import pytest

from config.settings import get_config
from database.models import OrderRecord, StrategyStatus as SS
from engine.broker import ClockInfo, SimulatedBroker
from engine.evolution_engine import EvolutionEngine
from engine.execution_engine import ExecutionEngine, client_order_id
from engine.market_data import MarketDataStore, SyntheticMarketData
from engine.strategy_engine import random_genome
from engine.strategy_repository import StrategyRepository
from notifications.notifier import NullNotifier
from risk.risk_manager import RiskManager

CFG = get_config()
SYMS = ["SPY", "AAPL", "MSFT", "XLE", "XLF"]


class SpyBroker(SimulatedBroker):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.submitted = []

    def submit_market_order(self, symbol, qty, side, cid):
        self.submitted.append((symbol, side, qty, cid))
        return super().submit_market_order(symbol, qty, side, cid)


@pytest.fixture
def setup(db, tmp_path):
    prov = SyntheticMarketData(seed=5, n_days=900)
    day = prov.calendar[-1]
    now = datetime(day.year, day.month, day.day, 15, 0, tzinfo=timezone.utc)
    store = MarketDataStore(db, prov)
    store.refresh(SYMS, prov.calendar[-2], 2000)

    def price(sym):
        return float(prov._series(sym).loc[day, "open"]), now
    broker = SpyBroker(100_000, price, lambda: ClockInfo(True, now))
    risk = RiskManager(db, kill_switch=tmp_path / "ks", now_fn=lambda: now.replace(tzinfo=None))
    ex = ExecutionEngine(db, broker, risk, store, CFG, NullNotifier(), lambda: SYMS,
                         now_fn=lambda: now.replace(tzinfo=None))
    repo = StrategyRepository(db)
    return ex, broker, risk, repo, now


def _champion(repo, family="moving_average"):
    g = random_genome(random.Random(3), family)
    g["params"] = {"sma": 20, "band": 0.0}
    g["regime_filter"] = "none"
    g["sizing"] = {"method": "equal", "max_weight": 0.25, "max_positions": 5}
    st = repo.add(g, 1, [], "random", "test")
    for s in (SS.BACKTESTING, SS.VALIDATION, SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION, SS.CHAMPION):
        repo.transition(st.id, s, "test")
    return repo.get(st.id)


def test_rebalance_orders_pass_risk_and_respect_limits(setup):
    ex, broker, risk, repo, now = setup
    champ = _champion(repo)
    s = ex.rebalance(champ, now)
    assert s.submitted, s
    assert all(w <= risk.limits.max_position_pct for w in s.targets.values())
    for sym, side, qty, cid in broker.submitted:
        assert side == "buy"
    acct = broker.get_account()
    assert acct.long_market_value / acct.equity <= risk.limits.max_portfolio_exposure_pct + 0.01
    # every order on record has a risk decision and a responsible strategy
    with ex.db.session() as sess:
        for o in sess.query(OrderRecord):
            assert o.strategy_id == champ.id and o.risk_decision.get("approved") in (True, False)


def test_rerun_same_day_does_not_duplicate(setup):
    ex, broker, risk, repo, now = setup
    champ = _champion(repo)
    ex.rebalance(champ, now)
    n = len(broker.submitted)
    ex.rebalance(champ, now)              # e.g. a restart re-runs the job
    assert len(broker.submitted) == n


def test_rejected_orders_never_reach_broker(setup):
    ex, broker, risk, repo, now = setup
    champ = _champion(repo)
    risk.engage_halt("emergency", "test", "test")
    s = ex.rebalance(champ, now)
    assert broker.submitted == [] and s.rejected
    with ex.db.session() as sess:
        assert {o.status for o in sess.query(OrderRecord)} == {"rejected_risk"}


def test_no_champion_means_cash_and_only_owned_positions_sold(setup):
    ex, broker, risk, repo, now = setup
    champ = _champion(repo)
    ex.rebalance(champ, now)
    owned = ex.owned_quantities()
    assert owned
    # a manual position the engine did not create must never be touched
    from engine.broker import _SimPos
    broker.positions["IBM"] = _SimPos(qty=7, avg=50)
    ex.rebalance(None, now + timedelta(minutes=10))      # no champion -> go to cash
    sold = {sym for sym, side, *_ in broker.submitted if side == "sell"}
    assert sold == set(owned)
    assert broker.positions["IBM"].qty == 7
    assert ex.owned_quantities() == {}


def test_client_order_id_deterministic():
    d = date(2026, 1, 5)
    assert client_order_id("S1", "AAPL", "buy", d) == client_order_id("S1", "AAPL", "buy", d)
    assert client_order_id("S1", "AAPL", "buy", d) != client_order_id("S1", "AAPL", "buy", d + timedelta(days=1))


# --------------------------------------------------------------------------- lifecycle
def test_illegal_transitions_are_refused(db):
    repo = StrategyRepository(db)
    st = repo.add(random_genome(random.Random(1)), 1, [], "random", "bull_lowvol")
    with pytest.raises(ValueError):
        repo.transition(st.id, SS.CHAMPION, "test")       # cannot skip validation


def test_failed_genome_not_regenerated_in_same_regime(db):
    repo = StrategyRepository(db)
    g = random_genome(random.Random(1))
    st = repo.add(g, 1, [], "random", "bull_lowvol")
    assert repo.add(g, 2, [], "random", "bull_lowvol") is None      # already tracked
    repo.transition(st.id, SS.ELIMINATED, "test", reason="x")
    assert repo.add(g, 3, [], "random", "bull_lowvol") is None      # failed in same regime
    assert repo.add(g, 4, [], "random", "bear_highvol") is not None  # new regime -> may be retested


def _paper(repo, rng, days_ago, as_of, **metrics):
    st = repo.add(random_genome(rng), 1, [], "random", "r")
    for s in (SS.BACKTESTING, SS.VALIDATION, SS.PAPER_TRADING):
        repo.transition(st.id, s, "test")
    repo.update(st.id, paper_start=as_of - timedelta(days=days_ago), paper_metrics=metrics)
    return st.id


def test_one_bad_evaluation_does_not_eliminate(db):
    repo = StrategyRepository(db)
    eng = EvolutionEngine(repo, CFG)
    as_of = date(2026, 6, 1)
    rng = random.Random(7)
    sid = _paper(repo, rng, 60, as_of, days=40, max_drawdown=0.05, sharpe=-1.0, total_return=-0.03)
    repo.update(sid, fail_streak=1)
    assert eng.eliminate_failing(as_of) == []
    repo.update(sid, fail_streak=CFG.paper_trading.elimination_fail_streak)
    assert [x[0] for x in eng.eliminate_failing(as_of)] == [sid]
    # consistent failure but too young -> kept
    young = _paper(repo, rng, 5, as_of, days=4, max_drawdown=0.05, sharpe=-1.0, total_return=-0.03)
    repo.update(young, fail_streak=10)
    assert eng.eliminate_failing(as_of) == []
    assert repo.get(sid).elimination_reason and repo.get(sid).status == SS.ELIMINATED
