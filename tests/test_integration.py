"""End-to-end: six agents, evolution, champion selection, risk-gated paper execution, restart
recovery and supervisor fail-safes - on the deterministic simulated broker."""
from datetime import datetime, timezone

import pytest
from sqlalchemy import select

from config.settings import Secrets, get_config
from database.models import (AgentStatus, BacktestRun, OrderRecord, ResearchReport, Strategy,
                             StrategyEvent, StrategyStatus as SS)
from engine.orchestrator import Simulation, TradingEvolutionEngine
from notifications.notifier import NullNotifier


def relaxed_cfg():
    """Loose gates so the promotion path is exercised. NOT the production defaults."""
    cfg = get_config().model_copy(deep=True)
    v, p, e = cfg.validation, cfg.paper_trading, cfg.evolution
    v.min_train_sharpe = v.min_validation_sharpe = v.min_test_sharpe = -5
    v.min_train_trades, v.min_validation_trades = 3, 1
    v.min_profit_factor, v.min_sharpe_retention, v.min_walk_forward_pass_rate = 0.0, -10, 0.0
    v.max_validation_drawdown = v.max_test_drawdown = 0.9
    p.min_forward_days, p.min_forward_trades, p.min_forward_sharpe = 3, 0, -50
    p.max_forward_drawdown, p.confirmations_required, p.champion_margin = 0.9, 2, 0.0
    p.champion_max_drawdown = 0.9
    e.population_size, e.max_challengers = 5, 4
    cfg.universe.candidates = ["SPY", "QQQ", "AAPL", "MSFT", "XLE", "XLF", "XLK", "JPM"]
    cfg.universe.min_avg_dollar_volume = 0
    return cfg


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from database.database import Database
    tmp = tmp_path_factory.mktemp("sim")
    db = Database(f"sqlite:///{(tmp / 'sim.db').as_posix()}")
    db.init()
    cfg = relaxed_cfg()
    # ML strategies are slow; keep them out of this test's random draws
    import engine.evolution_engine as ee
    ee.FAMILIES = [f for f in ee.FAMILIES if f != "ml_assisted"]
    s = Simulation(cfg, Secrets(_env_file=None), db, days=25, seed=3, total_days=900, research_every=1,
                   kill_switch=tmp / "KS", notifier=NullNotifier())
    rows = s.run(progress=False)
    return s, db, rows, tmp


def test_population_evolves_through_lifecycle(sim):
    s, db, rows, _ = sim
    with db.session() as sess:
        statuses = {st.status for st in sess.scalars(select(Strategy))}
        events = {e.event for e in sess.scalars(select(StrategyEvent))}
        kinds = {r.kind for r in sess.scalars(select(BacktestRun))}
        gens = {st.generation for st in sess.scalars(select(Strategy))}
    assert len(gens) >= 10                                  # a generation per research cycle
    assert {"generated", "backtesting", "validation", "paper_trading"} <= events
    assert {"train", "validation", "test", "walk_forward"} <= kinds
    assert SS.CHAMPION in statuses or SS.RETIRED in statuses
    with db.session() as sess:
        child = sess.scalars(select(Strategy).where(Strategy.origin.in_(["mutation", "crossover"]))).first()
    assert child is not None and child.parent_ids


def test_champion_trades_only_through_risk(sim):
    s, db, rows, _ = sim
    with db.session() as sess:
        orders = list(sess.scalars(select(OrderRecord)))
    filled = [o for o in orders if o.status == "filled"]
    assert filled, "champion should have traded"
    for o in orders:
        assert o.risk_decision.get("approved") in (True, False)
        if o.status != "rejected_risk":
            assert o.risk_decision["approved"] is True
        assert o.strategy_id
    acct = s.broker.get_account()
    assert acct.long_market_value / acct.equity <= s.engine.risk.limits.max_portfolio_exposure_pct + 0.02


def test_all_six_agents_ran_and_reports_written(sim):
    s, db, rows, _ = sim
    with db.session() as sess:
        agents = {a.name: a.run_count for a in sess.scalars(select(AgentStatus))}
        kinds = {r.kind for r in sess.scalars(select(ResearchReport))}
    assert set(agents) == {"market_research", "strategy_generation", "evaluation", "risk", "evolution", "supervisor"}
    assert all(n > 0 for n in agents.values()), agents
    assert {"market", "evaluation", "evolution", "daily"} <= kinds


def test_restart_recovers_state_and_does_not_duplicate_orders(sim):
    s, db, rows, tmp = sim
    champ_before = s.engine.repo.champion()
    # a brand-new engine on the same database and broker (simulated restart, same session)
    e2 = TradingEvolutionEngine(s.cfg, Secrets(_env_file=None), db, s.broker, s.provider,
                                notifier=NullNotifier(), clock_fn=s._now, kill_switch=tmp / "KS")
    assert (e2.repo.champion().id if e2.repo.champion() else None) == (champ_before.id if champ_before else None)
    s.phase = "open"
    before = len(s.broker.orders)
    e2.job_execution(s._now())          # same session as the simulation's last execution
    mid = len(s.broker.orders)
    e2.job_execution(s._now())          # and once more, as if restarted again
    assert len(s.broker.orders) == mid, "re-running a session must not create new orders"
    assert mid == before, "orders already placed this session must not be re-sent after restart"
    with db.session() as sess:
        cids = [o.client_order_id for o in sess.query(OrderRecord) if o.status != "rejected_risk"]
    assert len(cids) == len(set(cids))


def test_supervisor_suspends_on_outage_and_recovers(sim):
    s, db, rows, tmp = sim
    e = s.engine
    s.phase = "open"
    s.broker.fail_next = 3
    for _ in range(3):
        e.job_supervisor()
    assert (db.get_state("execution_suspended") or {}).get("active")
    assert "skipped" in e.job_execution(s._now())
    e.job_supervisor()                                   # broker healthy again
    assert not (db.get_state("execution_suspended") or {}).get("active")


def test_supervisor_halts_on_risk_config_tamper(sim, tmp_path):
    s, db, rows, tmp = sim
    from risk.risk_manager import RISK_FILE, RiskManager
    p = tmp_path / "risk.yaml"
    p.write_bytes(RISK_FILE.read_bytes())
    rm = RiskManager(db, limits_path=p, kill_switch=tmp_path / "ks2", now_fn=s.engine.now_naive)
    s.engine.supervisor.risk = rm
    p.write_text(p.read_text() + "\n# tampered\n")
    s.engine.supervisor.check()
    assert rm.is_halted() and rm.halt_status()["kind"] == "supervisor"
