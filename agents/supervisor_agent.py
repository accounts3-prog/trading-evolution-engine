"""AGENT 6 - System Supervisor. Health monitoring, recovery, fail-safe suspension.

Two kinds of stop:
  * execution suspension (system_state['execution_suspended']) - temporary, set for
    infrastructure faults (broker unreachable, stale data, crashed agents) and cleared
    automatically by the supervisor once the fault is gone.
  * risk halt - for a tampered risk configuration; persisted by the RiskManager and only
    cleared through manual authorization.
The supervisor never relaxes a risk control.
"""
from __future__ import annotations

import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

from agents.base import BaseAgent
from database.database import Database
from database.models import AgentStatus, ResearchReport, utcnow
from engine.broker import Broker
from risk.emergency_shutdown import engage_emergency_stop
from risk.risk_manager import RiskManager

STALE_HEARTBEAT_MIN = 45


class SupervisorAgent(BaseAgent):
    name = "supervisor"
    pausable = False

    def __init__(self, db: Database, broker: Broker, risk: RiskManager, notifier,
                 latest_bar_fn: Callable[[], Optional[date]],
                 restart_hook: Optional[Callable[[], List[str]]] = None,
                 clock_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        super().__init__(db)
        self.broker = broker
        self.risk = risk
        self.notifier = notifier
        self.latest_bar_fn = latest_bar_fn
        self.restart_hook = restart_hook
        self.clock_fn = clock_fn
        self.failures: Dict[str, int] = {"broker": 0, "database": 0}
        self.started = time.time()

    # ------------------------------------------------------------------ suspension
    def _suspend(self, reasons: List[str]) -> None:
        cur = self.db.get_state("execution_suspended") or {}
        if not cur.get("active") or set(cur.get("reasons", [])) != set(reasons):
            self.db.set_state("execution_suspended", {"active": True, "reasons": reasons, "since": utcnow().isoformat()})
            self.notifier.notify("critical", "system_failure", "Execution suspended: " + "; ".join(reasons))
            self.decide("execution suspended", {"reasons": reasons})

    def _resume(self) -> None:
        cur = self.db.get_state("execution_suspended") or {}
        if cur.get("active"):
            self.db.set_state("execution_suspended", {"active": False, "resumed": utcnow().isoformat(),
                                                      "previous": cur.get("reasons")})
            self.notifier.notify("warning", "info", "Infrastructure healthy again - execution suspension lifted "
                                 "(risk halts, if any, remain in force)")
            self.decide("execution suspension lifted")

    # ------------------------------------------------------------------ checks
    def check(self) -> dict:
        def work():
            now = self.clock_fn()
            critical: List[str] = []
            warnings: List[str] = []
            report: dict = {"ts": now.isoformat()}

            # database
            db_ok = self.db.health_check()
            self.failures["database"] = 0 if db_ok else self.failures["database"] + 1
            report["database"] = db_ok
            if self.failures["database"] >= 3:
                engage_emergency_stop(self.risk, "database unavailable for 3 consecutive checks", "supervisor")
                critical.append("database unavailable")

            # broker connectivity
            ok = self.broker.ping()
            self.failures["broker"] = 0 if ok else self.failures["broker"] + 1
            report["broker"] = ok
            if self.failures["broker"] >= 3:
                critical.append(f"broker unreachable ({self.failures['broker']} consecutive checks)")
                if self.failures["broker"] == 3:
                    self.notifier.notify("critical", "api_disconnect", "Alpaca API unreachable")
            elif not ok:
                warnings.append("broker ping failed")

            # risk config integrity (tamper -> persistent halt)
            integrity = self.risk.verify_integrity()
            report["risk_config_integrity"] = integrity
            if not integrity:
                self.risk.engage_halt("supervisor", "risk_limits.yaml modified while running", "supervisor")
                critical.append("risk configuration modified while running")

            # market data freshness
            last = self.latest_bar_fn()
            report["latest_bar"] = str(last) if last else None
            if last is None or (now.date() - last).days > self.risk.limits.max_bar_age_days:
                critical.append(f"market data stale (latest bar {last})")

            # agent health
            agents = []
            with self.db.session() as s:
                rows = list(s.query(AgentStatus))
            for r in rows:
                stale = r.status == "running" and r.last_heartbeat and \
                        r.last_heartbeat < utcnow() - timedelta(minutes=STALE_HEARTBEAT_MIN)
                if stale:
                    warnings.append(f"{r.name} heartbeat stale")
                    self._reset_agent(r.name, "stale heartbeat")
                if r.consecutive_errors >= 3:
                    critical.append(f"{r.name} failed {r.consecutive_errors} times in a row")
                elif r.status == "error":
                    self._reset_agent(r.name, "recoverable error")   # next scheduled run retries
                agents.append({"name": r.name, "status": r.status, "errors": r.error_count})
            report["agents"] = agents

            if self.restart_hook:
                restarted = self.restart_hook()
                if restarted:
                    warnings.append(f"restarted jobs: {restarted}")
                    report["restarted_jobs"] = restarted

            report["uptime_s"] = int(time.time() - self.started)
            try:
                import psutil
                proc = psutil.Process(os.getpid())
                report["memory_mb"] = round(proc.memory_info().rss / 1e6, 1)
                report["cpu_pct"] = proc.cpu_percent(interval=None)
            except Exception:  # noqa: BLE001
                pass
            report["halt"] = self.risk.halt_status()
            report["critical"], report["warnings"] = critical, warnings
            report["healthy"] = not critical
            if critical:
                self._suspend(critical)
            else:
                self._resume()
            self.db.set_state("health", report)
            return report
        return self.run("system health check", work)

    def _reset_agent(self, name: str, why: str) -> None:
        with self.db.session() as s:
            row = s.get(AgentStatus, name)
            if row and row.status in ("error", "running"):
                row.status = "idle"
                row.current_task = f"reset by supervisor ({why})"
        self.decide(f"reset agent {name}: {why}")

    def health_report(self) -> None:
        rep = self.db.get_state("health") or {}
        summary = ("HEALTHY" if rep.get("healthy") else "DEGRADED") + \
                  f" - broker={rep.get('broker')} db={rep.get('database')} latest_bar={rep.get('latest_bar')} " \
                  f"critical={rep.get('critical')}"
        with self.db.session() as s:
            s.add(ResearchReport(kind="system", title="System health report", summary=summary, payload=rep))
