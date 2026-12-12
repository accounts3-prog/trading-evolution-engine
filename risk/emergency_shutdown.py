"""Global emergency stop, account-level shutdown and manual recovery.

Two independent signals stop trading; either one is sufficient:
  1. a persisted halt in the database (risk_state['halt'])
  2. the kill-switch file  data/EMERGENCY_STOP  (create it by hand to stop everything,
     even if the database is unavailable)

Recovery requires the operator CLI (scripts/authorize_recovery.py) and the exact
confirmation phrase. The dashboard can ENGAGE the stop but cannot clear it.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from config.settings import DATA_DIR

log = logging.getLogger(__name__)
KILL_SWITCH = DATA_DIR / "EMERGENCY_STOP"
CONFIRMATION_PHRASE = "I AUTHORIZE RECOVERY"


class RecoveryRefused(RuntimeError):
    pass


def kill_switch_engaged(path: Path = KILL_SWITCH) -> bool:
    return path.exists()


def engage_emergency_stop(risk_manager, reason: str, source: str, path: Optional[Path] = None) -> None:
    path = Path(path or getattr(risk_manager, "kill_switch", KILL_SWITCH))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{source}: {reason}\n", encoding="utf-8")
    try:
        risk_manager.engage_halt("emergency", reason, source)
    except Exception as exc:  # noqa: BLE001 - the file alone still stops trading
        log.critical("could not persist emergency halt (%s); kill-switch file is in place", exc)


def account_shutdown(risk_manager, execution_engine, reason: str, source: str) -> int:
    """Emergency stop + cancel every open order this engine placed. Returns cancelled count."""
    engage_emergency_stop(risk_manager, reason, source)
    return execution_engine.cancel_all_open_orders(reason="account shutdown")


def authorize_recovery(risk_manager, operator: str, phrase: str, path: Optional[Path] = None,
                       unsuspend: Optional[list] = None) -> None:
    path = Path(path or getattr(risk_manager, "kill_switch", KILL_SWITCH))
    if phrase != CONFIRMATION_PHRASE:
        raise RecoveryRefused("confirmation phrase does not match")
    if not operator or len(operator.strip()) < 2:
        raise RecoveryRefused("operator name required")
    if not risk_manager.verify_integrity():
        raise RecoveryRefused("risk_limits.yaml changed since the engine loaded it - restart the engine first")
    if path.exists():
        path.unlink()
    risk_manager._clear_halt(operator.strip())
    for sid in unsuspend or []:
        risk_manager._unsuspend_strategy(sid)
    log.warning("recovery authorized by %s", operator)
