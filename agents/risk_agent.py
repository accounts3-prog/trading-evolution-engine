"""AGENT 4 - Risk Management. A thin, non-pausable wrapper around the deterministic RiskManager.

Order-level enforcement happens inside RiskManager.validate_order, which the execution engine
must call; this agent handles continuous account monitoring and breach escalation.
"""
from __future__ import annotations

from typing import Callable, Optional

from agents.base import BaseAgent
from database.database import Database
from engine.broker import Broker
from risk.risk_manager import RiskManager


class RiskAgent(BaseAgent):
    name = "risk"
    pausable = False

    def __init__(self, db: Database, risk: RiskManager, broker: Broker, notifier,
                 on_emergency: Optional[Callable[[str], int]] = None):
        super().__init__(db)
        self.risk = risk
        self.broker = broker
        self.notifier = notifier
        self.on_emergency = on_emergency   # cancels open orders

    def monitor(self) -> Optional[dict]:
        def work():
            before = self.risk.halt_status()
            account = self.broker.get_account()
            m = self.risk.monitor(account)
            after = self.risk.halt_status()
            if after.get("active") and not before.get("active"):
                kind = after.get("kind")
                cat = "emergency" if kind == "emergency" else "risk_breach"
                self.notifier.notify("critical", cat, f"Trading halted ({kind}): {after.get('reason')}. "
                                     "Manual authorization required to resume (scripts/authorize_recovery.py).")
                self.decide(f"halt engaged: {kind}", after)
                if self.on_emergency:
                    n = self.on_emergency(f"risk halt {kind}")
                    self.decide(f"cancelled {n} open orders after halt")
            self.db.set_state("risk_metrics", {k: round(v, 6) for k, v in m.items()})
            return m
        return self.run("account risk monitoring", work)
