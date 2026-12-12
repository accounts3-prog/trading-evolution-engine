import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from database.database import Database  # noqa: E402
from engine.broker import AccountInfo, ClockInfo, PositionInfo  # noqa: E402
from risk.order_validator import OrderIntent  # noqa: E402
from risk.risk_manager import RiskContext, RiskManager  # noqa: E402

NOW = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)


@pytest.fixture
def db(tmp_path):
    d = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    d.init()
    return d


@pytest.fixture
def risk(db, tmp_path):
    return RiskManager(db, kill_switch=tmp_path / "EMERGENCY_STOP")


def account(equity=100_000.0, cash=100_000.0, lmv=0.0, last_equity=None, **kw):
    return AccountInfo("PA1234567", "ACTIVE", equity, last_equity if last_equity is not None else equity,
                       cash, cash, lmv, **kw)


def ctx(acct=None, positions=None, is_open=True, last_close=None, bar_day=date(2026, 12, 9), data_ok=True,
        now=NOW):
    return RiskContext(acct or account(), positions or {}, ClockInfo(is_open, now), last_close or {"AAPL": 200.0},
                       bar_day, data_ok, now)


def intent(symbol="AAPL", side="buy", qty=10, price=200.0, cid="cid-test-0001", sid="G001-MOME-abcdef12",
           ts=NOW - timedelta(seconds=30)):
    return OrderIntent(sid, symbol, side, qty, price, ts, cid)


def position(symbol="AAPL", qty=10, price=200.0):
    return PositionInfo(symbol, qty, price, qty * price, price, 0.0)
