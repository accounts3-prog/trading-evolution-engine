"""The computer slept through the schedule: catch up once, never trade twice, never trade at the wrong time."""
from datetime import datetime, timedelta, timezone

import pytest

import engine.orchestrator as orch
from config.settings import CRYPTO, SETTINGS_FILES, Secrets, get_config, load_config
from database.models import OrderRecord, StrategyStatus as SS
from engine.broker import ClockInfo, SimulatedBroker
from engine.market_data import SyntheticMarketData
from engine.orchestrator import TradingEvolutionEngine
from notifications.notifier import NullNotifier
from tests.test_duplicates_and_startup import SYMS, _at, _genome


class Bot:
    def __init__(self, db, tmp_path, crypto=False):
        self.db, self.open, self.now = db, True, None
        cfg = (load_config(SETTINGS_FILES[CRYPTO]) if crypto else get_config()).model_copy(deep=True)
        if not crypto:
            cfg.universe.candidates = SYMS
        cfg.universe.min_avg_dollar_volume = 0
        cfg.evolution.population_size = 1
        self.prov = SyntheticMarketData(seed=5, n_days=900, crypto=crypto)
        self.cal = list(self.prov.calendar)
        self.now = datetime.combine(self.cal[-10], datetime.min.time(), timezone.utc)
        broker = SimulatedBroker(100_000, self.price, lambda: ClockInfo(self.open, self.now))
        self.e = TradingEvolutionEngine(cfg, Secrets(_env_file=None), db, broker, self.prov, notifier=NullNotifier(),
                                        clock_fn=lambda: self.now, kill_switch=tmp_path / "KS")

    def price(self, sym):
        bars = self.e.store.load([sym])
        return float(bars[sym]["close"].iloc[-1]), self.now

    def up_to_date(self, when):
        self.now = when
        self.e.job_data_refresh()
        self.e.job_research_cycle()

    def champion(self):
        st = self.e.repo.add(_genome(), 1, [], "random", "r")
        for s in (SS.BACKTESTING, SS.VALIDATION, SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION, SS.CHAMPION):
            self.e.repo.transition(st.id, s, "test")

    def catch_up(self, when):
        self.now = when
        return self.e.job_catch_up()

    def orders(self):
        with self.db.session() as s:
            return s.query(OrderRecord).filter(OrderRecord.status != "rejected_risk").count()


@pytest.fixture
def bot(db, tmp_path):
    return Bot(db, tmp_path)


def test_missed_night_is_done_after_waking_and_only_once(bot):
    a, b, c = bot.cal[-3:]
    bot.up_to_date(_at(a, 17, 0))
    done = bot.catch_up(_at(c, 1, 0))                      # slept through the evening of b
    assert done[:2] == ["data", "research"] and "execution" not in done
    assert bot.e.store.last_day("SPY") == b
    assert bot.db.get_state("last_research")["bar"] == str(b)
    assert bot.catch_up(_at(c, 1, 2)) == []


def test_missed_rebalance_runs_late_once_with_real_orders(bot, monkeypatch):
    prev, today = bot.cal[-2:]
    bot.up_to_date(_at(prev, 17, 0))
    bot.champion()
    monkeypatch.setattr("engine.execution_engine.compute_weights",
                        lambda g, p: p["close"] * 0 + 0.04)
    assert "execution" not in bot.catch_up(_at(today, 9, 47))      # the schedule still has its chance
    assert "execution" in bot.catch_up(_at(today, 11, 0))
    n = bot.orders()
    assert n > 0
    assert "execution" not in bot.catch_up(_at(today, 11, 10))
    assert "skipped" in bot.e.job_execution()
    bot.db.set_state("last_execution", {})                         # crashed before it was recorded
    assert "execution" not in bot.catch_up(_at(today, 11, 20))
    assert bot.orders() == n


def test_no_late_trade_when_closed_too_late_or_stopped(bot):
    prev, today = bot.cal[-2:]
    bot.up_to_date(_at(prev, 17, 0))
    assert "execution" not in bot.catch_up(_at(today, 15, 50))
    bot.open = False                                               # holiday
    assert "execution" not in bot.catch_up(_at(today, 11, 0))
    bot.open = True
    bot.e.risk.engage_halt("emergency", "test", "test")
    assert "execution" not in bot.catch_up(_at(today, 11, 10))
    assert bot.db.get_state("last_execution") is None


def test_offline_after_waking_retries_and_does_not_trade_on_old_data(bot, monkeypatch):
    a, today = bot.cal[-9], bot.cal[-1]
    bot.up_to_date(_at(a, 17, 0))
    bot.now = _at(today, 10, 0)
    bot.e.job_supervisor()
    assert "stale" in bot.e.execution_blocked()
    real = bot.prov.get_daily_bars
    calls = []

    def offline(*args):
        calls.append(1)
        raise ConnectionError("offline")
    monkeypatch.setattr(bot.prov, "get_daily_bars", offline)
    with pytest.raises(ConnectionError):
        bot.catch_up(_at(today, 10, 0))
    n = len(calls)
    assert "execution" not in bot.catch_up(_at(today, 10, 2)) and len(calls) == n       # waits 5 minutes
    monkeypatch.setattr(bot.prov, "get_daily_bars", real)
    assert bot.catch_up(_at(today, 10, 6))[:3] == ["data", "research", "execution"]     # suspension lifted
    assert bot.e.execution_blocked() is None


def test_schedule_window_is_left_alone_and_holidays_are_not_hammered(bot, monkeypatch):
    prev, today = bot.cal[-2:]
    bot.up_to_date(_at(prev, 17, 0))
    for hh, mm in ((16, 16), (16, 45), (17, 5)):                   # closed, but the bar may not be final
        assert bot.catch_up(_at(today, hh, mm)) == []
    calls = []
    monkeypatch.setattr(bot.e, "job_data_refresh", lambda: calls.append(1))              # no new bar arrives
    for m in range(10, 40, 2):
        bot.catch_up(_at(today, 17, m))
    assert len(calls) == 1


def test_crypto_catches_up_in_the_morning(db, tmp_path):
    bot = Bot(db, tmp_path, crypto=True)
    today = bot.cal[-1]

    def at(h, m, back=0):
        return datetime(today.year, today.month, today.day, h, m, tzinfo=timezone.utc) - timedelta(days=back)
    bot.up_to_date(at(0, 8, back=4))
    for h, m in ((23, 50), (0, 6), (0, 12)):
        assert bot.catch_up(at(h, m, back=1)) == []
    assert bot.catch_up(at(5, 55))[:3] == ["data", "research", "execution"]              # 9:55 AM in Dubai
    assert bot.e.store.last_day(bot.e.cfg.universe.benchmark) == today - timedelta(days=1)
    assert bot.db.get_state("last_execution")["session"] == str(today)
    assert bot.catch_up(at(6, 5)) == []


def test_backup_is_made_when_overdue(bot, monkeypatch, tmp_path):
    monkeypatch.setattr(orch, "DATA_DIR", tmp_path)
    monkeypatch.setattr(bot.e, "mode", "paper")
    prev, today = bot.cal[-2:]
    bot.up_to_date(_at(prev, 17, 0))
    assert "backup" in bot.catch_up(_at(today, 1, 0))
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1
    assert "backup" not in bot.catch_up(_at(today, 8, 0))


def test_catch_up_is_scheduled(bot):
    assert "catch_up" in [j for j, _, _ in bot.e._job_specs()]
