"""Deterministic, independent risk authority.

Design rules
  * Pure Python rules - no model / LLM is consulted.
  * Limits are loaded once from config/risk_limits.yaml into a frozen dataclass. There is no
    setter. The file's SHA-256 is pinned at load; ``verify_integrity`` fails if it changes.
  * Research agents never receive a RiskManager reference (enforced by tests that inspect
    their imports). Only the execution engine, the risk agent and the supervisor hold one.
  * Every order passes ``validate_order``; a rejection is final for that intent.
  * Halts are persisted (survive restarts) and are cleared only by
    risk.emergency_shutdown.authorize_recovery (operator CLI with a confirmation phrase).
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field, fields
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from sqlalchemy import func, select

from config.settings import MARKET, RISK_FILES
from database.database import Database
from database.models import OrderRecord, RiskEvent, RiskState, utcnow
from engine.broker import AccountInfo, ClockInfo, PositionInfo
from risk.emergency_shutdown import KILL_SWITCH
from risk.order_validator import OrderIntent, held, validate_structure

log = logging.getLogger(__name__)
RISK_FILE = RISK_FILES[MARKET]

COUNTED_STATUSES_EXCLUDED = ("rejected_risk",)
INACTIVE_FOR_DUPLICATE = ("rejected_risk", "rejected", "canceled", "expired", "error")


class RiskConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class RiskLimits:
    max_position_pct: float
    max_portfolio_exposure_pct: float
    max_daily_loss_pct: float
    max_drawdown_pct: float
    max_positions: int
    max_orders_per_day: int
    max_orders_per_minute: int
    max_order_value_usd: float
    min_order_value_usd: float
    min_share_price_usd: float
    max_price_deviation_pct: float
    max_bar_age_days: int
    max_quote_age_seconds: int
    duplicate_window_minutes: int
    require_market_open: bool
    allow_risk_reducing_sells_when_halted: bool
    unusual_activity_orders_5min: int
    asset_class: str = "us_equity"      # optional key; "crypto" allows fractional BTC/USD-style orders only
    allow_short_selling: bool = field(default=False, init=False)   # hard-coded: never configurable

    def __post_init__(self):
        frac = ("max_position_pct", "max_portfolio_exposure_pct", "max_daily_loss_pct", "max_drawdown_pct",
                "max_price_deviation_pct")
        for f in frac:
            v = getattr(self, f)
            if not (0 < v <= 1):
                raise RiskConfigError(f"{f} must be in (0, 1], got {v}")
        if self.asset_class not in ("us_equity", "crypto"):
            raise RiskConfigError(f"unknown asset_class {self.asset_class!r}")
        if self.max_portfolio_exposure_pct > 1.0:
            raise RiskConfigError("leverage is not permitted (exposure > 100%)")
        for f in ("max_positions", "max_orders_per_day", "max_orders_per_minute", "max_bar_age_days",
                  "max_quote_age_seconds", "unusual_activity_orders_5min"):
            if int(getattr(self, f)) < 1:
                raise RiskConfigError(f"{f} must be >= 1")
        if not (0 < self.min_order_value_usd < self.max_order_value_usd):
            raise RiskConfigError("need 0 < min_order_value_usd < max_order_value_usd")


def load_risk_limits(path: Path = RISK_FILE) -> tuple[RiskLimits, str]:
    raw_bytes = Path(path).read_bytes()
    raw = yaml.safe_load(raw_bytes) or {}
    names = {f.name for f in fields(RiskLimits) if f.init}
    optional = {"asset_class"}
    missing, unknown = names - optional - set(raw), set(raw) - names
    if missing:
        raise RiskConfigError(f"risk_limits.yaml missing keys: {sorted(missing)}")
    if unknown:
        raise RiskConfigError(f"risk_limits.yaml has unknown keys: {sorted(unknown)}")
    return RiskLimits(**raw), hashlib.sha256(raw_bytes).hexdigest()


@dataclass
class RiskContext:
    account: AccountInfo
    positions: Dict[str, PositionInfo]
    clock: ClockInfo
    last_close: Dict[str, float]
    latest_bar_day: Optional[date]
    data_ok: bool
    now: datetime


@dataclass
class RiskDecision:
    approved: bool
    violations: List[str]
    checks: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"approved": self.approved, "violations": self.violations, "checks": self.checks}


class RiskManager:
    def __init__(self, db: Database, limits_path: Path = RISK_FILE, kill_switch: Path = KILL_SWITCH,
                 now_fn=utcnow):
        self.db = db
        self.now_fn = now_fn          # naive UTC; injectable for deterministic simulation
        self._path = Path(limits_path)
        self.kill_switch = Path(kill_switch)
        self.limits, self._sha = load_risk_limits(self._path)

    # ------------------------------------------------------------------ integrity
    @property
    def limits_hash(self) -> str:
        return self._sha

    def verify_integrity(self) -> bool:
        try:
            return hashlib.sha256(self._path.read_bytes()).hexdigest() == self._sha
        except OSError:
            return False

    # ------------------------------------------------------------------ state
    def _get(self, key: str) -> Optional[dict]:
        with self.db.session() as s:
            row = s.get(RiskState, key)
            return dict(row.value) if row else None

    def _set(self, key: str, value: dict) -> None:
        with self.db.session() as s:
            row = s.get(RiskState, key)
            if row:
                row.value = value
            else:
                s.add(RiskState(key=key, value=value))

    def event(self, severity: str, rule: str, message: str, client_order_id: Optional[str] = None,
              detail: Optional[dict] = None) -> None:
        with self.db.session() as s:
            s.add(RiskEvent(ts=self.now_fn(), severity=severity, rule=rule, message=message, client_order_id=client_order_id,
                            detail=detail or {}))
        (log.critical if severity == "critical" else log.warning if severity == "warning" else log.info)(
            "RISK %s [%s] %s", severity.upper(), rule, message)

    def halt_status(self) -> dict:
        return self._get("halt") or {"active": False}

    def is_halted(self) -> bool:
        return self.kill_switch.exists() or bool(self.halt_status().get("active"))

    def is_emergency(self) -> bool:
        h = self.halt_status()
        return self.kill_switch.exists() or bool(h.get("active") and h.get("kind") == "emergency")

    def engage_halt(self, kind: str, reason: str, source: str) -> None:
        """Halts escalate (emergency overrides others) and are never downgraded automatically."""
        cur = self.halt_status()
        if cur.get("active") and (cur.get("kind") == "emergency" or kind != "emergency"):
            if reason not in cur.get("reasons", []):
                cur.setdefault("reasons", []).append(reason)
                self._set("halt", cur)
            return
        self._set("halt", {"active": True, "kind": kind, "reason": reason, "reasons": [reason],
                           "source": source, "since": utcnow().isoformat()})
        self.event("critical", f"halt_{kind}", f"trading halted by {source}: {reason}")

    def _clear_halt(self, operator: str) -> None:
        """Only called by risk.emergency_shutdown.authorize_recovery."""
        prev = self.halt_status()
        self._set("halt", {"active": False, "cleared_by": operator, "cleared_at": utcnow().isoformat(),
                           "previous": prev})
        self.event("warning", "recovery", f"halt cleared by operator {operator!r}")

    def suspended_strategies(self) -> List[str]:
        return list((self._get("suspended_strategies") or {}).get("ids", []))

    def suspend_strategy(self, strategy_id: str, reason: str, source: str) -> None:
        ids = set(self.suspended_strategies())
        ids.add(strategy_id)
        self._set("suspended_strategies", {"ids": sorted(ids)})
        self.event("warning", "strategy_suspended", f"{strategy_id} suspended by {source}: {reason}")

    def _unsuspend_strategy(self, strategy_id: str) -> None:
        ids = set(self.suspended_strategies())
        ids.discard(strategy_id)
        self._set("suspended_strategies", {"ids": sorted(ids)})

    # ------------------------------------------------------------------ monitoring
    def daily_base(self, account: AccountInfo) -> float:
        """Equity that today's P&L is measured from. Stocks: the broker's previous close. Crypto never
        closes and the broker's figure is stale all weekend, so it is the first equity seen each UTC day
        (persisted, so a restart cannot reset the daily loss)."""
        if self.limits.asset_class != "crypto":
            return account.last_equity if account.last_equity > 0 else account.equity
        today = str(self.now_fn().date())
        rec = self._get("day_start_equity") or {}
        if rec.get("day") != today:
            rec = {"day": today, "value": account.equity}
            self._set("day_start_equity", rec)
        return float(rec["value"])

    def monitor(self, account: AccountInfo, now: Optional[datetime] = None) -> Dict[str, float]:
        """Update peak equity, compute daily loss / drawdown, halt on breach. Called every minute."""
        L = self.limits
        peak = self._get("peak_equity") or {"value": account.equity}
        peak_val = max(float(peak["value"]), account.equity)
        self._set("peak_equity", {"value": peak_val})
        base = self.daily_base(account)
        daily = account.equity / base - 1 if base > 0 else 0.0
        dd = 1 - account.equity / peak_val if peak_val > 0 else 0.0
        exposure = account.long_market_value / account.equity if account.equity > 0 else 0.0
        if account.account_blocked or account.trading_blocked:
            self.engage_halt("account", "broker reports account/trading blocked", "risk_monitor")
        if daily <= -L.max_daily_loss_pct:
            self.engage_halt("daily_loss", f"daily P&L {daily:.2%} breached -{L.max_daily_loss_pct:.2%}", "risk_monitor")
        if dd >= L.max_drawdown_pct:
            self.engage_halt("drawdown", f"drawdown {dd:.2%} breached {L.max_drawdown_pct:.2%}", "risk_monitor")
        if exposure > L.max_portfolio_exposure_pct * 1.10:
            self.event("warning", "exposure", f"exposure {exposure:.1%} above limit {L.max_portfolio_exposure_pct:.0%}")
        recent = self._order_count(minutes=5)
        if recent > L.unusual_activity_orders_5min:
            self.engage_halt("unusual_activity", f"{recent} orders in 5 minutes", "risk_monitor")
        return {"daily_pnl_pct": daily, "drawdown_pct": dd, "exposure_pct": exposure, "peak_equity": peak_val}

    # ------------------------------------------------------------------ order checks
    def _order_count(self, minutes: Optional[int] = None, since: Optional[datetime] = None) -> int:
        cutoff = since or (self.now_fn() - timedelta(minutes=minutes or 0))
        with self.db.session() as s:
            return int(s.execute(select(func.count()).select_from(OrderRecord)
                                 .where(OrderRecord.created_at >= cutoff,
                                        OrderRecord.status.notin_(COUNTED_STATUSES_EXCLUDED))).scalar() or 0)

    def _duplicate(self, o: OrderIntent) -> Optional[str]:
        cutoff = self.now_fn() - timedelta(minutes=self.limits.duplicate_window_minutes)
        with self.db.session() as s:
            if s.execute(select(OrderRecord.id).where(OrderRecord.client_order_id == o.client_order_id,
                                                       OrderRecord.status != "rejected_risk")).first():
                return "client_order_id already used"
            row = s.execute(select(OrderRecord.client_order_id).where(
                OrderRecord.symbol == o.symbol, OrderRecord.side == o.side,
                OrderRecord.strategy_id == o.strategy_id, OrderRecord.created_at >= cutoff,
                OrderRecord.status.notin_(INACTIVE_FOR_DUPLICATE))).first()
        return f"duplicate of recent order {row[0]}" if row else None

    def validate_order(self, o: OrderIntent, ctx: RiskContext) -> RiskDecision:
        L = self.limits
        v: List[str] = []
        held_qty = held(ctx.positions, o.symbol)
        v += validate_structure(o, held_qty, L.asset_class)
        reducing = o.side == "sell" and o.qty <= held_qty + 1e-9

        # halts
        if self.kill_switch.exists():
            v.append("EMERGENCY STOP kill-switch file present")
        halt = self.halt_status()
        if halt.get("active"):
            if halt.get("kind") == "emergency":
                v.append(f"EMERGENCY STOP active: {halt.get('reason')}")
            elif not (reducing and L.allow_risk_reducing_sells_when_halted):
                v.append(f"trading halted ({halt.get('kind')}): {halt.get('reason')}")
        if o.strategy_id in self.suspended_strategies():
            v.append(f"strategy {o.strategy_id} is suspended")

        # account / session / data
        a = ctx.account
        if a.account_blocked or a.trading_blocked:
            v.append("account or trading blocked by broker")
        if L.require_market_open and not ctx.clock.is_open:
            v.append("market is closed")
        if not ctx.data_ok:
            v.append("market data quality check failed")
        if ctx.latest_bar_day is None or (ctx.now.date() - ctx.latest_bar_day).days > L.max_bar_age_days:
            v.append(f"daily bars stale (latest {ctx.latest_bar_day})")
        ts = o.ref_price_ts
        if ts is not None and ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        now = ctx.now if ctx.now.tzinfo else ctx.now.replace(tzinfo=timezone.utc)
        age = (now - ts).total_seconds() if ts else 1e9
        if age > L.max_quote_age_seconds:
            v.append(f"reference price is {age:.0f}s old (> {L.max_quote_age_seconds}s)")
        lc = ctx.last_close.get(o.symbol)
        if lc and lc > 0 and abs(o.ref_price / lc - 1) > L.max_price_deviation_pct:
            v.append(f"price {o.ref_price:.2f} deviates {abs(o.ref_price / lc - 1):.1%} from last close {lc:.2f}")

        # sizing / exposure (risk-increasing orders only)
        value = o.notional
        if value > L.max_order_value_usd:
            v.append(f"order value ${value:,.2f} > max ${L.max_order_value_usd:,.2f}")
        if value < L.min_order_value_usd:
            v.append(f"order value ${value:,.2f} < min ${L.min_order_value_usd:,.2f}")
        eq = a.equity
        if o.side == "buy":
            if o.ref_price < L.min_share_price_usd:
                v.append(f"share price {o.ref_price:.2f} < min {L.min_share_price_usd:.2f}")
            if eq <= 0:
                v.append("non-positive equity")
            else:
                pos_val = (ctx.positions[o.symbol].market_value if o.symbol in ctx.positions else 0.0) + value
                if pos_val / eq > L.max_position_pct + 1e-9:
                    v.append(f"position would be {pos_val / eq:.1%} of equity (> {L.max_position_pct:.0%})")
                if (a.long_market_value + value) / eq > L.max_portfolio_exposure_pct + 1e-9:
                    v.append(f"exposure would be {(a.long_market_value + value) / eq:.1%} (> {L.max_portfolio_exposure_pct:.0%})")
                open_syms = {s for s, p in ctx.positions.items() if p.qty > 0}
                if o.symbol not in open_syms and len(open_syms) + 1 > L.max_positions:
                    v.append(f"would exceed {L.max_positions} simultaneous positions")
            if value > a.cash + 1e-6:
                v.append(f"insufficient cash (${a.cash:,.2f}) - margin is not used")

        # frequency / duplicates
        start_of_day = datetime.combine(ctx.now.date(), datetime.min.time())
        if self._order_count(since=start_of_day) >= L.max_orders_per_day:
            v.append(f"daily order limit {L.max_orders_per_day} reached")
        if self._order_count(minutes=1) >= L.max_orders_per_minute:
            v.append(f"per-minute order limit {L.max_orders_per_minute} reached")
        dup = self._duplicate(o)
        if dup:
            v.append(dup)

        d = RiskDecision(not v, v, {"order_value": round(value, 2), "held_qty": held_qty,
                                     "risk_reducing": reducing, "equity": eq})
        if v:
            self.event("warning", "order_rejected", f"{o.side} {o.qty:g} {o.symbol}: " + "; ".join(v),
                       o.client_order_id, d.as_dict())
        return d
