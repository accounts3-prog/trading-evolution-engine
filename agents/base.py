"""Common agent plumbing: status/heartbeat persistence, pause control, error capture, decisions log."""
from __future__ import annotations

import logging
import traceback
from typing import Any, Callable, Optional

from database.database import Database
from database.models import AgentDecision, AgentStatus, utcnow

log = logging.getLogger(__name__)


class BaseAgent:
    name: str = "agent"
    pausable: bool = True       # risk and supervisor agents set False: the operator cannot pause them

    def __init__(self, db: Database):
        self.db = db
        self.log = logging.getLogger(f"agents.{self.name}")
        with db.session() as s:
            if s.get(AgentStatus, self.name) is None:
                s.add(AgentStatus(name=self.name, status="idle"))

    # ------------------------------------------------------------------ status
    def _status(self, **fields) -> None:
        with self.db.session() as s:
            row = s.get(AgentStatus, self.name)
            for k, v in fields.items():
                setattr(row, k, v)

    def heartbeat(self) -> None:
        self._status(last_heartbeat=utcnow())

    def is_paused(self) -> bool:
        if not self.pausable:
            return False
        with self.db.session() as s:
            row = s.get(AgentStatus, self.name)
            return bool(row and row.paused)

    def decide(self, decision: str, detail: Optional[dict] = None) -> None:
        with self.db.session() as s:
            s.add(AgentDecision(agent=self.name, decision=decision[:2000], detail=detail or {}))

    # ------------------------------------------------------------------ execution
    def run(self, task: str, fn: Callable[..., Any], *args, **kwargs) -> Any:
        if self.is_paused():
            self._status(status="paused", last_heartbeat=utcnow())
            self.log.info("%s paused - skipping %s", self.name, task)
            return None
        self._status(status="running", current_task=task, last_heartbeat=utcnow())
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            with self.db.session() as s:
                row = s.get(AgentStatus, self.name)
                row.status = "error"
                row.last_error = f"{task}: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"[:4000]
                row.error_count += 1
                row.consecutive_errors += 1
                row.last_heartbeat = utcnow()
            self.log.exception("%s failed during %s", self.name, task)
            raise
        with self.db.session() as s:
            row = s.get(AgentStatus, self.name)
            row.status = "idle"
            row.current_task = ""
            row.run_count += 1
            row.consecutive_errors = 0
            row.last_activity = utcnow()
            row.last_heartbeat = utcnow()
        return result


def set_paused(db: Database, name: str, paused: bool) -> bool:
    """Operator control used by the dashboard. Refuses to pause risk / supervisor agents."""
    if name in ("risk", "supervisor"):
        return False
    with db.session() as s:
        row = s.get(AgentStatus, name)
        if row is None:
            return False
        row.paused = paused
        row.status = "paused" if paused else "idle"
    return True
