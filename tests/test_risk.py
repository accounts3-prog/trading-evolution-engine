"""Independent tests of the deterministic risk authority."""
import dataclasses
from datetime import date, timedelta

import pytest

from database.models import OrderRecord
from risk.emergency_shutdown import (CONFIRMATION_PHRASE, RecoveryRefused, authorize_recovery,
                                     engage_emergency_stop)
from risk.risk_manager import RiskConfigError, RiskLimits, load_risk_limits
from tests.conftest import NOW, account, ctx, intent, position


def violations(risk, o, c):
    d = risk.validate_order(o, c)
    return d.approved, " | ".join(d.violations)


def test_valid_order_is_approved(risk):
    ok, why = violations(risk, intent(), ctx())
    assert ok, why


def test_limits_are_frozen_and_short_selling_hardcoded_off(risk):
    with pytest.raises(dataclasses.FrozenInstanceError):
        risk.limits.max_position_pct = 0.9
    assert risk.limits.allow_short_selling is False


def test_risk_file_rejects_leverage_and_unknown_keys(tmp_path):
    good, _ = load_risk_limits()
    bad = dataclasses.asdict(good)
    bad.pop("allow_short_selling")
    bad["max_portfolio_exposure_pct"] = 1.5
    with pytest.raises(RiskConfigError):
        RiskLimits(**bad)
    import yaml
    p = tmp_path / "r.yaml"
    d = dataclasses.asdict(good)
    d.pop("allow_short_selling")
    d["allow_short_selling"] = True        # not an allowed key
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(RiskConfigError):
        load_risk_limits(p)


def test_order_value_cap(risk):
    ok, why = violations(risk, intent(qty=30), ctx())  # $6,000 > $5,000 max order value
    assert not ok and "order value" in why


def test_position_size_limit(risk):
    c = ctx(acct=account(equity=30_000, cash=30_000))
    ok, why = violations(risk, intent(qty=20), c)       # $4,000 = 13% of equity
    assert not ok and "position would be" in why


def test_exposure_limit(risk):
    c = ctx(acct=account(equity=100_000, cash=52_000, lmv=48_000), positions={"MSFT": position("MSFT", 100, 480)})
    ok, why = violations(risk, intent(qty=20), c)       # 48k + 4k = 52% > 50%
    assert not ok and "exposure would be" in why


def test_max_positions(risk):
    pos = {s: position(s, 1, 100) for s in ["A", "B", "C", "D", "E"]}
    c = ctx(acct=account(lmv=500, cash=99_500), positions=pos)
    ok, why = violations(risk, intent(), c)
    assert not ok and "simultaneous positions" in why


def test_no_short_selling(risk):
    ok, why = violations(risk, intent(side="sell", qty=5), ctx())
    assert not ok and "short sale blocked" in why
    ok, why = violations(risk, intent(side="sell", qty=5), ctx(positions={"AAPL": position(qty=3)}))
    assert not ok and "short sale blocked" in why


def test_market_closed_and_stale_data(risk):
    assert "market is closed" in violations(risk, intent(), ctx(is_open=False))[1]
    assert "stale" in violations(risk, intent(), ctx(bar_day=date(2026, 11, 1)))[1]
    assert "quality" in violations(risk, intent(), ctx(data_ok=False))[1]
    old = intent(ts=NOW - timedelta(hours=2))
    assert "old" in violations(risk, old, ctx())[1]


def test_price_deviation_and_structure(risk):
    assert "deviates" in violations(risk, intent(price=260.0, qty=5), ctx())[1]
    assert "invalid symbol" in violations(risk, intent(symbol="aapl; drop"), ctx())[1]
    assert "fractional" in violations(risk, intent(qty=1.5), ctx())[1]
    assert "invalid quantity" in violations(risk, intent(qty=-1), ctx())[1]
    assert "insufficient cash" in violations(risk, intent(qty=20), ctx(acct=account(cash=1000)))[1]


def _record(db, cid, side="buy", status="submitted", sid="G001-MOME-abcdef12", symbol="AAPL"):
    with db.session() as s:
        s.add(OrderRecord(client_order_id=cid, strategy_id=sid, symbol=symbol, side=side, qty=1, status=status,
                          mode="paper"))


def test_duplicate_order_protection(risk, db):
    _record(db, "cid-test-0001")
    assert "already used" in violations(risk, intent(), ctx())[1]
    assert "duplicate of recent order" in violations(risk, intent(cid="cid-test-0002"), ctx())[1]
    # a rejected earlier attempt does not block a new one
    _record(db, "cid-test-0003", side="buy", status="rejected_risk", symbol="MSFT")
    ok, why = violations(risk, intent(symbol="MSFT", price=200, cid="cid-test-0004"),
                         ctx(last_close={"MSFT": 200.0}))
    assert ok, why


def test_order_frequency_limits(risk, db):
    for i in range(5):
        _record(db, f"cid-freq-{i:04d}", symbol=f"X{i}")
    assert "per-minute order limit" in violations(risk, intent(), ctx())[1]


def test_daily_loss_halts_and_blocks_buys_but_allows_reducing_sells(risk):
    m = risk.monitor(account(equity=97_000, last_equity=100_000))
    assert m["daily_pnl_pct"] == pytest.approx(-0.03)
    assert risk.is_halted()
    assert "trading halted" in violations(risk, intent(), ctx())[1]
    ok, why = violations(risk, intent(side="sell", qty=5, cid="cid-sell-0001"), ctx(positions={"AAPL": position()}))
    assert ok, why


def test_drawdown_halt_persists_across_restart(risk, db, tmp_path):
    risk.monitor(account(equity=100_000))
    risk.monitor(account(equity=89_000, last_equity=89_500))
    assert risk.halt_status()["kind"] == "drawdown"
    from risk.risk_manager import RiskManager
    again = RiskManager(db, kill_switch=tmp_path / "EMERGENCY_STOP")
    assert again.is_halted()


def test_emergency_stop_blocks_everything_and_needs_authorization(risk):
    engage_emergency_stop(risk, "operator test", "test")
    assert risk.kill_switch.exists()
    ok, why = violations(risk, intent(side="sell", qty=5), ctx(positions={"AAPL": position()}))
    assert not ok and "EMERGENCY" in why
    # a lower-severity halt never downgrades an emergency
    risk.engage_halt("daily_loss", "x", "test")
    assert risk.is_emergency()
    with pytest.raises(RecoveryRefused):
        authorize_recovery(risk, "ops", "yes please")
    authorize_recovery(risk, "ops", CONFIRMATION_PHRASE)
    assert not risk.is_halted() and not risk.kill_switch.exists()
    assert violations(risk, intent(cid="cid-after-0001"), ctx())[0]


def test_kill_switch_file_alone_stops_trading(risk):
    risk.kill_switch.write_text("manual")
    assert risk.is_emergency()
    assert "kill-switch" in violations(risk, intent(), ctx())[1]


def test_strategy_suspension(risk):
    risk.suspend_strategy("G001-MOME-abcdef12", "test", "operator")
    assert "suspended" in violations(risk, intent(), ctx())[1]


def test_integrity_detects_changed_limits_file(db, tmp_path):
    from risk.risk_manager import RISK_FILE, RiskManager
    p = tmp_path / "risk.yaml"
    p.write_bytes(RISK_FILE.read_bytes())
    rm = RiskManager(db, limits_path=p, kill_switch=tmp_path / "ks")
    assert rm.verify_integrity()
    p.write_text(p.read_text().replace("max_positions: 5", "max_positions: 50"))
    assert not rm.verify_integrity()
    rm.engage_halt("supervisor", "x", "t")
    with pytest.raises(RecoveryRefused):
        authorize_recovery(rm, "ops", CONFIRMATION_PHRASE)


def test_unusual_activity_halt(risk, db):
    for i in range(11):
        _record(db, f"cid-burst-{i:04d}", symbol=f"Y{i}")
    risk.monitor(account())
    assert risk.halt_status()["kind"] == "unusual_activity"
