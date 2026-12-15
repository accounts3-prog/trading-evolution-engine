"""AGENT 1 - Market Research. Analyses data and writes reports. Cannot trade (no broker, no risk)."""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from agents.base import BaseAgent
from agents.llm import LLMAdvisor
from config.settings import DAYS_PER_YEAR, AppConfig
from database.database import Database
from database.models import ResearchReport
from engine import indicators as ind
from engine.backtesting_engine import regime_labels
from engine.market_data import to_panel


class MarketResearchAgent(BaseAgent):
    name = "market_research"

    def __init__(self, db: Database, cfg: AppConfig, llm: Optional[LLMAdvisor] = None):
        super().__init__(db)
        self.cfg = cfg
        self.llm = llm

    def analyse(self, bars: Dict[str, pd.DataFrame], as_of: date) -> dict:
        bench = self.cfg.universe.benchmark
        if bench not in bars or len(bars[bench]) < 220:
            return {"regime": "unknown", "notes": ["benchmark history insufficient"]}
        p = to_panel(bars)
        c, v = p["close"], p["volume"]
        regimes = regime_labels(bars[bench]["close"])
        regime = str(regimes.iloc[-1])
        history = regimes[regimes != "warmup"]
        changes = history[history != history.shift(1)]
        trend = (c.iloc[-1] / ind.sma(c, 50).iloc[-1] - 1).dropna()
        mom20 = ind.roc(c, 20).iloc[-1].dropna()
        vz = ind.zscore(np.log(v.clip(lower=1)), 20).iloc[-1].dropna()
        rv = ind.realized_vol(c, 20).iloc[-1].dropna()
        rv_pct = ind.rolling_percentile(ind.realized_vol(c, 20), DAYS_PER_YEAR).iloc[-1].dropna()
        breadth = float((c.iloc[-1] > ind.sma(c, 200).iloc[-1]).mean())
        symbols: List[dict] = []
        for s in c.columns:
            if s not in trend:
                continue
            state = "bullish" if trend[s] > 0.02 and mom20.get(s, 0) > 0 else \
                    "bearish" if trend[s] < -0.02 and mom20.get(s, 0) < 0 else "sideways"
            symbols.append({"symbol": s, "state": state, "vs_sma50": round(float(trend[s]), 4),
                            "mom20": round(float(mom20.get(s, np.nan)), 4),
                            "volume_z": round(float(vz.get(s, np.nan)), 2),
                            "vol20": round(float(rv.get(s, np.nan)), 4),
                            "vol_pct_1y": round(float(rv_pct.get(s, np.nan)), 2)})
        unusual_volume = [x["symbol"] for x in symbols if abs(x["volume_z"]) > 2]
        unusual_vol = [x["symbol"] for x in symbols if x["vol_pct_1y"] > 0.9]
        dist = pd.Series(history.values).value_counts(normalize=True).round(3).to_dict()
        return {
            "as_of": str(as_of), "regime": regime,
            "regime_changed_recently": bool(len(changes) and changes.index[-1] >= history.index[-min(10, len(history))]),
            "regime_history_share": dist,
            "recent_regime_changes": [[str(d), r] for d, r in changes.tail(5).items()],
            "breadth_above_sma200": round(breadth, 3),
            "unusual_volume": unusual_volume, "unusual_volatility": unusual_vol,
            "states": {k: sum(1 for x in symbols if x["state"] == k) for k in ("bullish", "bearish", "sideways")},
            "symbols": symbols,
        }

    def run_cycle(self, bars: Dict[str, pd.DataFrame], as_of: date) -> dict:
        def work():
            res = self.analyse(bars, as_of)
            summary = (f"Regime {res['regime']}. Breadth {res.get('breadth_above_sma200', 0):.0%} above SMA200. "
                       f"States {res.get('states')}. Unusual volume: {', '.join(res.get('unusual_volume', [])) or 'none'}. "
                       f"Unusual volatility: {', '.join(res.get('unusual_volatility', [])) or 'none'}.")
            if self.llm:
                note = self.llm.commentary("Daily market research summary",
                                           {k: v for k, v in res.items() if k != "symbols"})
                if note:
                    res["ai_commentary"] = note
            with self.db.session() as s:
                s.add(ResearchReport(kind="market", title=f"Market research {as_of}", summary=summary,
                                     regime=res["regime"], payload=res))
            self.db.set_state("market_regime", {"regime": res["regime"], "as_of": str(as_of)})
            self.decide(f"regime={res['regime']}", {"breadth": res.get("breadth_above_sma200")})
            return res
        return self.run("market analysis", work)
