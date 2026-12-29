"""Paper-trading execution: champion weights -> order intents -> RISK VALIDATION -> broker.

There is exactly one path to the broker's submit method (``_submit``), and it is only
reached after ``RiskManager.validate_order`` approves the intent. tests/test_execution.py
asserts that rejected intents never reach the broker.
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional

from sqlalchemy import select

from config.settings import AppConfig
from database.database import Database
from database.models import EquitySnapshot, OrderRecord, utcnow
from engine.backtesting_engine import build_panel
from engine.broker import FINAL_ORDER_STATES, Broker, BrokerError, PaperVerificationError
from engine.market_data import MarketDataStore, check_quality
from engine.strategy_engine import compute_weights
from risk.order_validator import OrderIntent
from risk.risk_manager import RiskContext, RiskManager

log = logging.getLogger(__name__)


def client_order_id(strategy_id: str, symbol: str, side: str, day: date) -> str:
    """Deterministic per (strategy, symbol, side, session): a restart on the same day cannot
    create a second order, and Alpaca rejects a reused client_order_id."""
    h = hashlib.sha1(f"{strategy_id}|{symbol}|{side}|{day.isoformat()}".encode()).hexdigest()[:20]
    return f"tee-{day:%Y%m%d}-{h}"


@dataclass
class RebalanceSummary:
    champion: Optional[str]
    submitted: List[str] = field(default_factory=list)
    rejected: List[dict] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    targets: Dict[str, float] = field(default_factory=dict)
    error: Optional[str] = None


class ExecutionEngine:
    def __init__(self, db: Database, broker: Broker, risk: RiskManager, store: MarketDataStore,
                 cfg: AppConfig, notifier, universe_fn, now_fn=utcnow):
        self.db = db
        self.now_fn = now_fn          # naive UTC; injectable for simulation
        self.broker = broker
        self.risk = risk
        self.store = store
        self.cfg = cfg
        self.notifier = notifier
        self.universe_fn = universe_fn     # () -> List[str]

    # ------------------------------------------------------------------ positions
    def owned_quantities(self) -> Dict[str, float]:
        """Shares this engine bought minus sold (so pre-existing manual positions are never sold)."""
        with self.db.session() as s:
            rows = s.execute(select(OrderRecord.symbol, OrderRecord.side, OrderRecord.filled_qty)
                             .where(OrderRecord.mode == self.broker.mode, OrderRecord.filled_qty > 0)).all()
        q: Dict[str, float] = {}
        for sym, side, f in rows:
            q[sym] = q.get(sym, 0.0) + (f if side == "buy" else -f)
        return {k: v for k, v in q.items() if v > 1e-9}

    def has_orders_for(self, day: date) -> bool:
        """Was any order already sent (or about to be sent) for this session? Risk rejections do not count."""
        with self.db.session() as s:
            return s.execute(select(OrderRecord.id).where(
                OrderRecord.mode == self.broker.mode, OrderRecord.status != "rejected_risk",
                OrderRecord.client_order_id.startswith(f"tee-{day:%Y%m%d}-")).limit(1)).first() is not None

    # ------------------------------------------------------------------ context
    def build_context(self, now: datetime, bars) -> RiskContext:
        account = self.broker.get_account()
        positions = {p.symbol: p for p in self.broker.get_positions()}
        clock = self.broker.get_clock()
        q = check_quality(bars, now.date(), self.risk.limits.max_bar_age_days, self.cfg.universe.benchmark)
        last_close = {s: float(df["close"].iloc[-1]) for s, df in bars.items() if not df.empty}
        return RiskContext(account, positions, clock, last_close, q.latest_day, q.ok, now)

    # ------------------------------------------------------------------ rebalance
    def rebalance(self, champion, now: Optional[datetime] = None) -> RebalanceSummary:
        now = now or datetime.now(timezone.utc)
        summary = RebalanceSummary(champion.id if champion else None)
        symbols = self.universe_fn()
        bars = self.store.load(symbols, start=now.date() - timedelta(days=self.cfg.universe.history_days))
        try:
            ctx = self.build_context(now, bars)
        except PaperVerificationError:
            raise
        except Exception as exc:  # noqa: BLE001
            summary.error = f"could not build risk context: {exc}"
            self.notifier.notify("error", "api_disconnect", summary.error)
            return summary

        # 1) target weights from the champion on completed bars only (hold cash if none)
        targets: Dict[str, float] = {}
        if champion is not None and not champion.suspended and bars:
            panel = build_panel(bars, self.cfg.universe.benchmark)
            w = compute_weights(champion.config["genome"], panel)
            last = w.iloc[-1]
            cap = self.risk.limits.max_position_pct * 0.98     # size inside limits, risk still checks
            targets = {s: min(float(x), cap) for s, x in last.items() if x > 0}
            gross = sum(targets.values())
            max_gross = self.risk.limits.max_portfolio_exposure_pct * 0.98
            if gross > max_gross:
                targets = {s: x * max_gross / gross for s, x in targets.items()}
        summary.targets = targets
        sid = champion.id if champion else "CASH"

        # 2) intents: sells first (frees cash), then buys
        owned = self.owned_quantities()
        equity = ctx.account.equity
        intents: List[OrderIntent] = []
        prices: Dict[str, tuple] = {}

        def price(sym):
            if sym not in prices:
                prices[sym] = self.broker.get_latest_price(sym)
            return prices[sym]

        for sym in sorted(set(owned) | set(targets)):
            have = min(owned.get(sym, 0.0), ctx.positions[sym].qty if sym in ctx.positions else 0.0)
            try:
                px, ts = price(sym)
            except Exception as exc:  # noqa: BLE001
                summary.skipped.append(f"{sym}: no price ({type(exc).__name__})")
                continue
            if self.cfg.is_crypto:
                qty, side = self._fractional_order(targets.get(sym, 0.0) * equity, have, float(px), equity)
                if qty > 0:
                    intents.append(OrderIntent(sid, sym, side, qty, float(px), ts,
                                               client_order_id(sid, sym, side, now.date()),
                                               reason=f"target {targets.get(sym, 0):.2%} of equity"))
                continue
            want = math.floor(targets.get(sym, 0.0) * equity / px) if px > 0 else 0
            delta = want - have
            if abs(delta) < 1:
                continue
            side = "buy" if delta > 0 else "sell"
            qty = float(abs(math.floor(delta)) if delta > 0 else math.floor(abs(delta)))
            # One order per symbol per session, never above the risk per-order cap: large
            # changes are spread over consecutive sessions instead of being rejected.
            per_order_cap = math.floor(self.risk.limits.max_order_value_usd * 0.98 / px)
            qty = float(min(qty, per_order_cap))
            if qty < 1:
                summary.skipped.append(f"{sym}: order below one share after caps")
                continue
            intents.append(OrderIntent(sid, sym, side, qty, float(px), ts,
                                       client_order_id(sid, sym, side, now.date()),
                                       reason=f"target {targets.get(sym, 0):.2%} of equity"))
        intents.sort(key=lambda o: 0 if o.side == "sell" else 1)

        # 3) every intent through the risk authority
        for o in intents:
            if o.side == "buy":
                ctx.account = self.broker.get_account()     # cash after sells
                ctx.positions = {p.symbol: p for p in self.broker.get_positions()}
            decision = self.risk.validate_order(o, ctx)
            if not decision.approved:
                self._record(o, "rejected_risk", decision.as_dict(),
                             cid=f"{o.client_order_id}-R{utcnow():%H%M%S%f}"[:48])  # unique; real time is fine here
                summary.rejected.append({"symbol": o.symbol, "side": o.side, "violations": decision.violations})
                continue
            self._submit(o, decision.as_dict(), summary)
        if summary.rejected:
            self.notifier.notify("warning", "risk_breach",
                                 f"{len(summary.rejected)} order(s) rejected by risk: "
                                 + "; ".join(f"{r['side']} {r['symbol']}: {r['violations'][0]}" for r in summary.rejected[:5]))
        return summary

    def _fractional_order(self, target_usd: float, have: float, px: float, equity: float) -> tuple:
        """(qty, side) moving a holding towards target_usd, or (0, side) if not worth a fee. Quantities
        are cut (never rounded up) to Alpaca's 9 decimals, so a sell cannot exceed the holding."""
        L = self.risk.limits
        delta = target_usd / px - have if px > 0 else 0.0
        side = "buy" if delta > 0 else "sell"
        smallest = L.min_order_value_usd
        if target_usd > 0:
            smallest = max(smallest, self.cfg.execution.rebalance_band_pct * equity)
        if abs(delta) * px < smallest:
            return 0.0, side
        qty = math.floor(min(abs(delta), L.max_order_value_usd * 0.98 / px) * 1e9) / 1e9
        return qty, side

    def _record(self, o: OrderIntent, status: str, decision: dict, cid: Optional[str] = None,
                error: Optional[str] = None) -> None:
        with self.db.session() as s:
            s.add(OrderRecord(created_at=self.now_fn(), client_order_id=cid or o.client_order_id, strategy_id=o.strategy_id, symbol=o.symbol,
                              side=o.side, qty=o.qty, ref_price=o.ref_price, status=status, mode=self.broker.mode,
                              risk_decision={**decision, "reason": o.reason}, error=error))

    def _submit(self, o: OrderIntent, decision: dict, summary: RebalanceSummary) -> None:
        """Only called with a risk-approved intent."""
        if decision.get("approved") is not True:
            raise RuntimeError("unapproved order reached submission - refusing")
        self._record(o, "pending_submit", decision)
        try:
            info = self.broker.submit_market_order(o.symbol, o.qty, o.side, o.client_order_id)
        except PaperVerificationError:
            self._update(o.client_order_id, status="error", error="paper verification failed")
            raise
        except (BrokerError, Exception) as exc:  # noqa: BLE001
            self._update(o.client_order_id, status="error", error=str(exc)[:500])
            self.notifier.notify("error", "api_disconnect", f"order submit failed {o.side} {o.symbol}: {exc}")
            return
        self._update(o.client_order_id, status=info.status, broker_order_id=info.broker_order_id,
                     filled_qty=info.filled_qty, filled_avg_price=info.filled_avg_price)
        summary.submitted.append(o.client_order_id)
        log.info("submitted %s %g %s (%s) status=%s", o.side, o.qty, o.symbol, o.strategy_id, info.status)

    def _update(self, cid: str, **fields) -> None:
        with self.db.session() as s:
            row = s.execute(select(OrderRecord).where(OrderRecord.client_order_id == cid)).scalar_one()
            for k, v in fields.items():
                setattr(row, k, v)
            row.updated_at = self.now_fn()

    # ------------------------------------------------------------------ monitoring
    def open_orders(self) -> List[OrderRecord]:
        with self.db.session() as s:
            return list(s.execute(select(OrderRecord).where(
                OrderRecord.mode == self.broker.mode,
                OrderRecord.status.notin_(list(FINAL_ORDER_STATES) + ["rejected_risk", "error"]))).scalars())

    def monitor_orders(self, stale_minutes: int = 30) -> Dict[str, int]:
        updated = cancelled = 0
        for row in self.open_orders():
            info = self.broker.get_order(row.client_order_id)
            if info is None:
                if row.status == "pending_submit" and row.created_at < self.now_fn() - timedelta(minutes=5):
                    self._update(row.client_order_id, status="error", error="not found at broker")
                continue
            self._update(row.client_order_id, status=info.status, broker_order_id=info.broker_order_id,
                         filled_qty=info.filled_qty, filled_avg_price=info.filled_avg_price)
            updated += 1
            if info.status not in FINAL_ORDER_STATES and row.created_at < self.now_fn() - timedelta(minutes=stale_minutes):
                self.broker.cancel_order(info.broker_order_id)
                cancelled += 1
        return {"updated": updated, "cancelled": cancelled}

    def cancel_all_open_orders(self, reason: str) -> int:
        n = 0
        for row in self.open_orders():
            if row.broker_order_id:
                try:
                    self.broker.cancel_order(row.broker_order_id)
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    log.error("cancel failed for %s: %s", row.client_order_id, exc)
        log.warning("cancelled %d open orders (%s)", n, reason)
        return n

    def snapshot(self) -> EquitySnapshot:
        a = self.broker.get_account()
        pos = [{"symbol": p.symbol, "qty": p.qty, "avg_entry_price": p.avg_entry_price,
                "market_value": p.market_value, "current_price": p.current_price, "unrealized_pl": p.unrealized_pl}
               for p in self.broker.get_positions()]
        snap = EquitySnapshot(ts=self.now_fn(), mode=self.broker.mode, equity=a.equity, cash=a.cash, long_market_value=a.long_market_value,
                              last_equity=a.last_equity, positions=pos)
        with self.db.session() as s:
            s.add(snap)
        return snap
