"""Symbol universe management: filters candidates by liquidity, price, tradability, data quality."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from config.settings import UniverseCfg

log = logging.getLogger(__name__)

# Excluded instrument types for this version (no leveraged/inverse products, options, futures).
EXCLUDED_SUFFIXES = ("USD",)  # crypto in the old BTCUSD spelling; the crypto bot uses BTC/USD
EXCLUDED_SYMBOLS = {"TQQQ", "SQQQ", "UPRO", "SPXU", "SOXL", "SOXS", "UVXY", "SVXY", "TNA", "TZA"}


@dataclass
class UniverseSelection:
    symbols: List[str]
    rejected: Dict[str, str] = field(default_factory=dict)
    stats: Dict[str, dict] = field(default_factory=dict)


def select_universe(cfg: UniverseCfg, bars: Dict[str, pd.DataFrame],
                    tradable: Optional[Dict[str, dict]] = None) -> UniverseSelection:
    accepted: List[tuple] = []
    rejected: Dict[str, str] = {}
    stats: Dict[str, dict] = {}
    for sym in cfg.candidates:
        if sym in EXCLUDED_SYMBOLS or ("/" not in sym and len(sym) > 5 and sym.endswith(EXCLUDED_SUFFIXES)):
            rejected[sym] = "excluded instrument type"
            continue
        if tradable is not None and not tradable.get(sym, {}).get("tradable", False):
            rejected[sym] = "not tradable on Alpaca"
            continue
        df = bars.get(sym)
        if df is None or len(df) < 260:
            rejected[sym] = "insufficient history (<260 bars)"
            continue
        tail = df.tail(20)
        adv = float((tail["close"] * tail["volume"]).mean())
        price = float(df["close"].iloc[-1])
        stats[sym] = {"avg_dollar_volume": adv, "price": price, "bars": len(df)}
        if price < cfg.min_price:
            rejected[sym] = f"price {price:.2f} < {cfg.min_price}"
        elif adv < cfg.min_avg_dollar_volume:
            rejected[sym] = f"avg dollar volume {adv:,.0f} below minimum"
        else:
            accepted.append((adv, sym))
    accepted.sort(reverse=True)
    symbols = [s for _, s in accepted[: cfg.max_symbols]]
    for _, s in accepted[cfg.max_symbols:]:
        if s != cfg.benchmark:
            rejected[s] = "beyond max_symbols"
    # the benchmark is always kept for regime detection when it has valid data
    if cfg.benchmark in stats and cfg.benchmark not in symbols and cfg.benchmark not in rejected:
        symbols.append(cfg.benchmark)
    log.info("universe: %d accepted, %d rejected", len(symbols), len(rejected))
    return UniverseSelection(symbols, rejected, stats)
