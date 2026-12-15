"""The crypto bot: separate files, fractional risk-checked orders, 24/7 UTC days, same paper-only guard."""
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import select

from config.settings import (CRYPTO, RISK_FILES, SETTINGS_FILES, US, Secrets, _selected_market, get_config,
                             load_config)
from database.models import OrderRecord, StrategyStatus as SS
from engine.broker import (AlpacaPaperCryptoBroker, BrokerError, ClockInfo, PaperVerificationError,
                           SimulatedBroker)
from engine.market_data import AlpacaCryptoData
from engine.orchestrator import Simulation, TradingEvolutionEngine
from engine.validation_engine import GateResult
from notifications.notifier import NullNotifier
from risk.risk_manager import RiskManager, load_risk_limits
from tests.conftest import ROOT, account, ctx, intent, position
from tests.test_duplicates_and_startup import _genome


@pytest.fixture
def cfg():
    return load_config(SETTINGS_FILES[CRYPTO])


@pytest.fixture
def crisk(db, tmp_path):
    return RiskManager(db, limits_path=RISK_FILES[CRYPTO], kill_switch=tmp_path / "KS")


def cintent(side="buy", qty=0.05, price=45_000.0, symbol="BTC/USD", cid="cid-crypto-01"):
    return intent(symbol, side, qty, price, cid)


def cctx(**kw):
    return ctx(last_close={"BTC/USD": 45_000.0}, **kw)


# ------------------------------------------------------------------ separation
def test_market_selection_never_falls_back_silently():
    assert _selected_market([], None) == US
    assert _selected_market(["run", "--market", "crypto"], None) == CRYPTO
    assert _selected_market(["--market=us"], "crypto") == US
    for bad in (["--market"], ["--market", "crytpo"]):
        with pytest.raises(SystemExit):
            _selected_market(bad, None)


def _run(code, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("ALPACA", "TEE_"))}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**e, **env}, capture_output=True, text=True)


def test_crypto_process_uses_its_own_files_and_365_day_year():
    r = _run("from config.settings import *; import config.settings as s; from engine import metrics;"
             "from risk.risk_manager import RISK_FILE; from risk.emergency_shutdown import KILL_SWITCH;"
             "print(s.Secrets.model_config['env_file'], RISK_FILE, KILL_SWITCH, s.LOG_DIR,"
             "default_database_url('paper'), metrics.TRADING_DAYS, get_config().asset_class, sep='|')",
             TEE_MARKET="crypto")
    env, risk, ks, logs, url, days, asset = r.stdout.strip().replace("\\", "/").split("|")
    assert env.endswith("/.env.crypto") and risk.endswith("/risk_limits.crypto.yaml")
    assert ks.endswith("/data/crypto/EMERGENCY_STOP") and logs.endswith("/logs/crypto")
    assert url.endswith("/data/crypto/engine.db") and (days, asset) == ("365", "crypto")


def test_crypto_bot_refuses_the_stock_bots_key():
    code = ("from config.settings import *; from pydantic import SecretStr; import config.settings as s;"
            "s.check_separate_credentials(Secrets(_env_file=None))")
    same = _run(code, TEE_MARKET="crypto", ALPACA_API_KEY="PKSAMEKEY123456789")   # shared by both bots
    assert same.returncode != 0 and "REFUSED" in same.stderr and "PKSAME" not in same.stderr


def test_database_belongs_to_one_market(db, cfg, tmp_path):
    def engine(c):
        return TradingEvolutionEngine(c, Secrets(_env_file=None), db, SimulatedBroker(1e5, None, None), None,
                                      notifier=NullNotifier(), kill_switch=tmp_path / "KS")
    db.set_state("engine", {"mode": "paper"})        # a stock database from before the crypto bot existed
    with pytest.raises(RuntimeError, match="us_equity"):
        engine(cfg)
    engine(get_config())


def test_symbols_cannot_cross_markets(cfg):
    for c, sym in ((cfg, "SPY"), (get_config(), "BTC/USD")):
        raw = c.model_dump()
        raw["universe"]["candidates"].append(sym)
        with pytest.raises(ValueError):
            type(c).model_validate(raw)


# ------------------------------------------------------------------ risk
def test_crypto_limits_are_stricter_and_stock_limits_unchanged():
    c, u = load_risk_limits(RISK_FILES[CRYPTO])[0], load_risk_limits(RISK_FILES[US])[0]
    assert u.asset_class == US and c.asset_class == CRYPTO and not c.allow_short_selling
    for f in ("max_position_pct", "max_portfolio_exposure_pct", "max_drawdown_pct"):
        assert getattr(c, f) < getattr(u, f)


def test_fractional_crypto_order_is_checked_not_waved_through(crisk, risk):
    assert crisk.validate_order(cintent(), cctx()).approved
    for bad in (cintent(qty=0.12), cintent(symbol="SPY"), cintent(symbol="BTCUSD"), cintent(symbol="ETH/BTC"),
                cintent(qty=0.0001), cintent(side="sell", qty=0.01)):
        assert not crisk.validate_order(bad, cctx()).approved, bad
    held = {"BTC/USD": position("BTC/USD", 0.04, 45_000.0)}
    assert crisk.validate_order(cintent("sell", 0.04), cctx(positions=held)).approved
    assert not crisk.validate_order(cintent("sell", 0.0400001), cctx(positions=held)).approved
    assert not risk.validate_order(cintent(), cctx()).approved            # the stock bot still refuses crypto
    assert not risk.validate_order(intent(qty=1.5), ctx()).approved       # and still refuses fractions


def test_emergency_stop_blocks_crypto_sells_too(crisk):
    crisk.kill_switch.write_text("x")
    held = {"BTC/USD": position("BTC/USD", 0.04, 45_000.0)}
    assert not crisk.validate_order(cintent("sell", 0.04), cctx(positions=held)).approved


def test_daily_loss_counts_from_utc_midnight_even_after_restart(db, tmp_path):
    now = [datetime(2026, 12, 12, 0, 1)]                                   # a Saturday
    def rm():
        return RiskManager(db, limits_path=RISK_FILES[CRYPTO], kill_switch=tmp_path / "KS", now_fn=lambda: now[0])
    stale = {"last_equity": 90_000.0}                                      # broker's Friday figure is ignored
    assert rm().monitor(account(100_000, **stale))["daily_pnl_pct"] == 0
    now[0] += timedelta(hours=9)
    r = rm()                                                               # restart during the day
    assert r.monitor(account(98_500, **stale))["daily_pnl_pct"] == pytest.approx(-0.015)
    assert not r.is_halted()
    r.monitor(account(97_900, **stale))
    assert r.halt_status()["kind"] == "daily_loss"


# ------------------------------------------------------------------ broker and data
def _quote(bid, ask):
    q = SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=datetime.now(timezone.utc))
    b = object.__new__(AlpacaPaperCryptoBroker)
    b._limiter, b.max_spread_bps = SimpleNamespace(acquire=lambda: None), 100.0
    b._data = SimpleNamespace(get_crypto_latest_quote=lambda req: {"BTC/USD": q})
    return b


def test_crypto_broker_price_symbol_and_guard():
    assert _quote(99.9, 100.1).get_latest_price("BTC/USD")[0] == pytest.approx(100)
    for bid, ask in ((98, 100), (0, 100), (101, 100)):
        with pytest.raises(BrokerError):
            _quote(bid, ask).get_latest_price("BTC/USD")
    s = AlpacaPaperCryptoBroker._symbol
    assert [s(x) for x in ("BTCUSD", "BTC/USD", "AAPL")] == ["BTC/USD", "BTC/USD", "AAPL"]
    with pytest.raises(PaperVerificationError):
        AlpacaPaperCryptoBroker("AKLIVEKEY1234567890", "x")


def test_crypto_order_request_is_accepted_by_the_real_sdk():
    from alpaca.trading.enums import TimeInForce
    sent = []
    b = object.__new__(AlpacaPaperCryptoBroker)
    b._limiter, b._require_verified = SimpleNamespace(acquire=lambda: None), lambda: None
    reply = SimpleNamespace(client_order_id="c", id="1", symbol="BTC/USD", side="buy", qty="0.012345678",
                            status="accepted", filled_qty=None, filled_avg_price=None, submitted_at=None)
    b._trading = SimpleNamespace(submit_order=lambda r: sent.append(r) or reply)
    b.submit_market_order("BTC/USD", 0.012345678, "buy", "cid-crypto-01")
    assert sent[0].time_in_force == TimeInForce.IOC and sent[0].qty == 0.012345678


def test_unfinished_utc_bar_is_dropped():
    p = object.__new__(AlpacaCryptoData)
    ts = pd.to_datetime(["2026-12-13", "2026-12-14", "2026-12-15"], utc=True)     # API end is inclusive
    p._fetch = lambda *a: pd.DataFrame({"symbol": "BTC/USD", "timestamp": ts, "open": 1, "high": 1, "low": 1,
                                        "close": 1, "volume": 1}).set_index(["symbol", "timestamp"])
    bars = p.get_daily_bars(["BTC/USD"], date(2026, 12, 13), date(2026, 12, 14))
    assert list(bars["BTC/USD"].index) == [date(2026, 12, 13), date(2026, 12, 14)]


# ------------------------------------------------------------------ engine
def test_utc_days_and_weekend_schedule(db, cfg, tmp_path):
    now = [datetime(2026, 12, 13, 0, 4, tzinfo=timezone.utc)]               # a Sunday
    broker = SimulatedBroker(1e5, lambda s: (1.0, now[0]), lambda: ClockInfo(True, now[0]))
    e = TradingEvolutionEngine(cfg, Secrets(_env_file=None), db, broker, None, notifier=NullNotifier(),
                               clock_fn=lambda: now[0], kill_switch=tmp_path / "KS")
    assert e.risk.limits.asset_class == CRYPTO
    assert e.last_closed_day() == date(2026, 12, 11)
    now[0] += timedelta(minutes=1)
    assert e.last_closed_day() == date(2026, 12, 12)
    fire = dict((j, t) for j, _, t in e._job_specs())["execution"].get_next_fire_time(None, now[0])
    assert fire == datetime(2026, 12, 13, 0, 30, tzinfo=timezone.utc)


def test_fractional_sizing(cfg, db, crisk):
    from engine.execution_engine import ExecutionEngine
    x = ExecutionEngine(db, SimulatedBroker(1e5, None, None), crisk, None, cfg, None, None)
    f = lambda target, have, px=45_000.0: x._fractional_order(target, have, px, 100_000.0)
    assert f(4_900, 0)[1] == "buy" and f(4_900, 0)[0] * 45_000 == pytest.approx(4_900, abs=0.01)
    assert f(4_900, 4_600 / 45_000)[0] == 0                                  # $300 drift: not worth a fee
    qty, side = f(0, 0.0123456789123)                                        # full exit, cut to 9 decimals
    assert side == "sell" and qty == pytest.approx(0.012345678, abs=1e-12) and qty <= 0.0123456789123
    assert f(0, 5 / 45_000)[0] == 0                                          # dust below the minimum order
    assert f(20_000, 0)[0] * 45_000 <= 5_000                                 # per-order cap


def test_crypto_champion_trades_end_to_end_in_simulation(cfg, tmp_path):
    """A champion that trades often is installed by hand (random synthetic prices rarely produce one);
    every order still goes through the real sizing, risk and broker path, fees included."""
    from database.database import Database
    cfg.evolution.population_size = 1
    cfg.paper_trading.champion_max_drawdown = 0.9
    d = Database(f"sqlite:///{(tmp_path / 'c.db').as_posix()}")
    d.init()
    s = Simulation(cfg, Secrets(_env_file=None), d, days=40, seed=3, total_days=900, research_every=1000,
                   kill_switch=tmp_path / "KS", notifier=NullNotifier())
    assert {x.weekday() for x in s.calendar[-7:]} == set(range(7))
    repo = s.engine.repo
    champ = repo.add(_genome(), 1, [], "random", "r")
    for st in (SS.BACKTESTING, SS.VALIDATION, SS.PAPER_TRADING, SS.PERFORMANCE_EVALUATION, SS.CHAMPION):
        repo.transition(champ.id, st, "test")
    repo.update(champ.id, paper_start=s.calendar[-41])
    s.run(progress=False)
    with d.session() as sess:
        orders = list(sess.scalars(select(OrderRecord)))
    filled = [o for o in orders if o.status == "filled"]
    assert filled and all(o.risk_decision["approved"] is True for o in filled)
    assert any(o.qty % 1 for o in filled) and all("/USD" in o.symbol for o in orders)
    assert any(o.side == "sell" for o in filled), "must be able to exit after fees reduced the holding"
    assert not [o for o in orders if o.status in ("rejected", "error")]
    assert any(o.created_at.weekday() >= 5 for o in filled), "weekends are trading days"
    assert all(o.qty * o.ref_price <= 5_000 for o in filled)
    a = s.broker.get_account()
    assert a.cash > 0 and a.long_market_value / a.equity < 0.25 * 1.2


# ------------------------------------------------------------------ capital limit
def _paper(db, cfg, tmp_path, acct):
    """Engine on the real paper broker class, with only the network call replaced."""
    b = object.__new__(AlpacaPaperCryptoBroker)
    b._require_verified, b._get_account_unverified = lambda: None, lambda: acct[0]
    e = TradingEvolutionEngine(cfg, Secrets(_env_file=None), db, b, None, notifier=NullNotifier(),
                               kill_switch=tmp_path / "KS")
    e._reserve_excess_capital()
    return e


def test_large_account_is_treated_as_the_capital_limit(db, cfg, tmp_path):
    acct = [account(1_000_000, 1_000_000)]
    e = _paper(db, cfg, tmp_path, acct)
    a = e.broker.get_account()
    assert (a.equity, a.cash, a.last_equity) == (100_000, 100_000, 100_000)
    e.risk.monitor(a)
    acct[0] = account(997_900, 995_000, 2_900)                  # lost $2,100: 2.1% of 100k, 0.2% of 1M
    e = _paper(db, cfg, tmp_path, acct)                         # the amount stays fixed across restarts
    assert e.broker.get_account().equity == 97_900
    e.risk.monitor(e.broker.get_account())
    assert e.risk.halt_status()["kind"] == "daily_loss"


def test_capital_limit_refuses_old_history_or_another_account(db, cfg, tmp_path):
    db.set_state("initial_equity", {"value": 1_000_000})
    with pytest.raises(RuntimeError, match="already has history"):
        _paper(db, cfg, tmp_path, [account(1_000_000, 1_000_000)])
    db.set_state("initial_equity", {})
    _paper(db, cfg, tmp_path, [account(1_000_000, 1_000_000)])
    other = account(100_000)
    other.account_number = "PA7654321"
    with pytest.raises(RuntimeError, match="changed"):
        _paper(db, cfg, tmp_path, [other])


def test_small_account_and_stock_bot_are_not_adjusted(db, cfg, tmp_path):
    assert _paper(db, cfg, tmp_path, [account(60_000, 60_000)]).broker.get_account().equity == 60_000
    assert get_config().execution.capital_limit_usd is None
