"""The dashboard must open on every page, for both bots, in every state the bots can be in."""
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

import common  # noqa: E402
import plain  # noqa: E402
from config.settings import CRYPTO, US  # noqa: E402
from database.database import Database  # noqa: E402
from database.models import (AgentStatus, BacktestRun, EquitySnapshot, OrderRecord, ResearchReport,  # noqa: E402
                             RiskEvent, RiskState, Strategy, utcnow)

PAGES = ["1_Home", "2_Agent_Control_Center", "3_Strategy_Arena", "4_Evolution_Lab", "5_Trading_Terminal",
         "6_Risk_Center", "7_Research_Journal"]


def seed(path: Path, halted: bool = False) -> None:
    """A bot that is trading: one live strategy, one on trial, one rejected, a fill and a blocked order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = Database(f"sqlite:///{path.as_posix()}")
    d.init()
    d.set_state("initial_equity", {"value": 100000.0})
    d.set_state("health", {"ts": datetime.now(timezone.utc).isoformat(), "healthy": True})
    d.set_state("market_regime", {"regime": "bull_normalvol", "as_of": "2026-12-14"})
    d.set_state("risk_metrics", {"daily_pnl_pct": -0.004, "drawdown_pct": 0.012, "exposure_pct": 0.22})
    m = {"total_return": 0.04, "benchmark_return": 0.02, "max_drawdown": 0.03, "num_trades": 9, "days": 25, "sharpe": 1.1}
    pos = [{"symbol": "AAPL", "qty": 10, "avg_entry_price": 200.0, "current_price": 210.0, "market_value": 2100.0,
            "unrealized_pl": 100.0}]
    with d.session() as s:
        for i, (st, fam, why) in enumerate((("CHAMPION", "momentum", None), ("PAPER_TRADING", "mean_reversion", None),
                                            ("ELIMINATED", "breakout", "holdout: test sharpe -1.17 < 0.0"))):
            sid = f"G00{i + 1}-TEST-abcd{i}000"
            s.add(Strategy(id=sid, generation=i + 1, family=fam, status=st, elimination_reason=why, config={},
                           fingerprint=str(i), fitness=1.0, paper_metrics=m if i == 0 else {}))
            s.flush()
            s.add(BacktestRun(strategy_id=sid, kind="test", start=date(2026, 1, 1), end=date(2026, 6, 1), metrics=m,
                              equity_curve=[["2026-01-01", 1.0], ["2026-06-01", 1.04]]))
        for i in range(30):
            s.add(EquitySnapshot(ts=utcnow() - timedelta(days=30 - i), mode="paper", equity=100000 + 70 * i, cash=80000,
                                 long_market_value=20000, positions=pos))
        s.add(OrderRecord(client_order_id="a", symbol="AAPL", side="buy", qty=10, filled_qty=10, filled_avg_price=200.0,
                          status="filled", mode="paper"))
        s.add(OrderRecord(client_order_id="b", symbol="MSFT", side="buy", qty=5, ref_price=400.0, mode="paper",
                          status="rejected_risk", risk_decision={"violations": ["too many positions"]}))
        s.add(RiskEvent(severity="warning", rule="order", message="too many positions"))
        s.add(AgentStatus(name="evaluation", last_heartbeat=utcnow(), consecutive_errors=1, last_error="boom"))
        s.add(AgentStatus(name="risk", last_heartbeat=utcnow()))
        for kind, payload in (("daily", {"equity": 100100.0, "daily_pnl_pct": 0.001, "orders": [1]}),
                              ("evaluation", {"passed": [1], "failed": [{"stage": "holdout", "reasons": ["x"]}]}),
                              ("evolution", {"by_family": {"momentum": {"total": 3, "passed_validation": 1,
                                                                        "pass_rate": 0.33}}}),
                              ("market", {}), ("system", {})):
            s.add(ResearchReport(kind=kind, title=kind, summary=f"{kind} summary", regime="bull_normalvol", payload=payload))
        if halted:
            s.add(RiskState(key="halt", value={"active": True, "kind": "daily_loss", "reason": "daily P&L -2.10%"}))


@pytest.fixture
def dash(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "data_dir", lambda m: tmp_path / ("crypto" if m == CRYPTO else ""))
    monkeypatch.setattr(common, "_custom_url", lambda m, md: None)
    monkeypatch.setattr(sys, "argv", ["app.py"])
    common._db.clear()
    yield tmp_path
    common._db.clear()


def open_page(page: str, market: str = US):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
    at.session_state["market"] = market
    at.run()
    at.switch_page(f"views/{page}.py").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def words(at) -> str:
    return " ".join(e.value for kind in (at.markdown, at.info, at.error, at.success, at.warning, at.caption) for e in kind)


@pytest.mark.parametrize("market", [US, CRYPTO])
@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens(dash, page, market):
    seed(common.db_file(US, "paper"))
    seed(common.db_file(CRYPTO, "paper"), halted=True)
    text = words(open_page(page, market))
    assert ("Trading is stopped" in text) == (market == CRYPTO)      # a halt is shown on every page of that bot only
    assert "nan" not in text.lower().split()


@pytest.mark.parametrize("page", PAGES)
def test_pages_open_for_new_and_never_started_bots(dash, page):
    Database(f"sqlite:///{common.db_file(US, 'paper').as_posix()}").init()
    open_page(page)
    assert "has not been started yet" in words(open_page(page, CRYPTO))
    assert not common.db_file(CRYPTO, "paper").exists()              # looking must not create a database


def test_home_shows_the_truth_about_the_bot():
    now = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
    fresh, old = {"ts": "2026-12-15T11:59:00+00:00"}, {"ts": "2026-12-15T11:00:00+00:00"}

    def state(health, halt=None, stop=False, susp=None, champ=False):
        return plain.bot_state(health, halt or {}, stop, susp or {}, champ, now=now)[:2]
    assert state(fresh) == ("good", "Working, not trading yet")
    assert state(fresh, champ=True) == ("good", "Working and trading")
    assert state(old) == ("critical", "The bot is not running")
    assert state({}) == ("critical", "The bot is not running")
    assert state(fresh, stop=True, champ=True) == ("critical", "Emergency stop is on")
    assert state(old, halt={"active": True, "kind": "drawdown"})[1] == "Trading is paused by the safety rules"
    assert state(fresh, susp={"active": True, "reasons": ["stale data"]})[0] == "warning"


def test_next_run_skips_weekends_only_for_stocks():
    friday_evening = datetime(2026, 12, 18, 23, tzinfo=timezone.utc)
    assert plain.next_run("09:45", "America/New_York", False, friday_evening).astimezone(timezone.utc) == \
        datetime(2026, 12, 21, 14, 45, tzinfo=timezone.utc)
    assert plain.next_run("00:30", "UTC", True, friday_evening).astimezone(timezone.utc) == \
        datetime(2026, 12, 19, 0, 30, tzinfo=timezone.utc)


def test_reasons_are_plain_words():
    assert plain.why_rejected("holdout: test sharpe -2 < 0") == "Failed the final test on prices it had never seen"
    assert plain.why_rejected("train trades 0 < 10; validation sharpe 0 < 0.2") == "Traded too rarely to judge"
    assert plain.why_rejected("validation sharpe 0 < 0.2; walk-forward pass rate 0% < 50%") == \
        "Worked on old prices but not on newer ones"
    assert plain.why_rejected("forward sharpe -2 < 0.5") == "Did badly during its live trial"
    assert plain.why_rejected(float("nan")) == plain.why_rejected(None) == "Not recorded"


def test_emergency_stop_button_stops_only_the_selected_bot(dash):
    seed(common.db_file(US, "paper"))
    seed(common.db_file(CRYPTO, "paper"))
    at = open_page("6_Risk_Center", CRYPTO)
    stop = next(b for b in at.button if b.label == "Stop trading now")
    assert stop.disabled
    at.text_input[0].input("test")
    at.checkbox[0].check()
    at.run()
    next(b for b in at.button if b.label == "Stop trading now").click().run()
    assert not at.exception
    assert (dash / "crypto" / "EMERGENCY_STOP").exists() and not (dash / "EMERGENCY_STOP").exists()
