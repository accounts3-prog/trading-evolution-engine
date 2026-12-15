"""Stateless structural validation of a single order intent. Pure functions, no I/O."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

SYMBOL_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")
CRYPTO_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,8}/USD$")
CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{8,48}$")


@dataclass(frozen=True)
class OrderIntent:
    strategy_id: str
    symbol: str
    side: str            # "buy" | "sell"
    qty: float
    ref_price: float
    ref_price_ts: datetime
    client_order_id: str
    reason: str = ""

    @property
    def notional(self) -> float:
        return self.qty * self.ref_price


def validate_structure(o: OrderIntent, held_qty: float, asset_class: str = "us_equity") -> List[str]:
    crypto = asset_class == "crypto"
    errs: List[str] = []
    if not isinstance(o.symbol, str) or not (CRYPTO_SYMBOL_RE if crypto else SYMBOL_RE).match(o.symbol):
        errs.append(f"invalid symbol {o.symbol!r}")
    if o.side not in ("buy", "sell"):
        errs.append(f"invalid side {o.side!r}")
    if not isinstance(o.qty, (int, float)) or isinstance(o.qty, bool) or not math.isfinite(o.qty) or o.qty <= 0:
        errs.append(f"invalid quantity {o.qty!r}")
    elif not crypto and abs(o.qty - round(o.qty)) > 1e-9:
        errs.append("fractional quantities are not allowed")
    if not isinstance(o.ref_price, (int, float)) or not math.isfinite(o.ref_price) or o.ref_price <= 0:
        errs.append(f"invalid reference price {o.ref_price!r}")
    if not CLIENT_ID_RE.match(o.client_order_id or ""):
        errs.append("invalid client_order_id")
    if not o.strategy_id:
        errs.append("order has no responsible strategy")
    # Long-only: a sell may never exceed the long position (no short selling).
    if o.side == "sell" and isinstance(o.qty, (int, float)) and o.qty > held_qty + 1e-9:
        errs.append(f"short sale blocked: sell {o.qty} > held {held_qty}")
    return errs


def held(positions: dict, symbol: str) -> float:
    p = positions.get(symbol)
    return float(p.qty) if p is not None else 0.0


def opt(v: Optional[float]) -> float:
    return float(v) if v is not None else 0.0
