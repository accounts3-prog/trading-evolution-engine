"""Manually clear a trading halt / emergency stop. Operator-only; not reachable from the dashboard.

    python scripts/authorize_recovery.py [--mode paper|simulation] [--unsuspend STRATEGY_ID ...] [--market crypto]

Shows the halt, then asks for your name and the exact phrase "I AUTHORIZE RECOVERY".
Refuses if config/risk_limits.yaml no longer matches the hash recorded by the engine.
"""
import argparse

import _bootstrap  # noqa: F401
from config.settings import DATA_DIR, MARKET, default_database_url, get_secrets
from database.database import Database
from risk.emergency_shutdown import CONFIRMATION_PHRASE, RecoveryRefused, authorize_recovery
from risk.risk_manager import RiskManager


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["paper", "simulation"], default="paper")
    p.add_argument("--unsuspend", nargs="*", default=[])
    a = p.parse_args()
    url = default_database_url(a.mode)
    if a.mode == "paper":
        url = get_secrets().database_url or url
    db = Database(url)
    db.init()
    ks = DATA_DIR / ("EMERGENCY_STOP_SIM" if a.mode == "simulation" else "EMERGENCY_STOP")
    rm = RiskManager(db, kill_switch=ks)
    engine = db.get_state("engine") or {}
    if engine.get("risk_limits_sha256") and engine["risk_limits_sha256"] != rm.limits_hash:
        print("REFUSED: risk_limits.yaml differs from the version the engine last ran with. "
              "Review the change, restart the engine, then retry.")
        return 2
    print(f"[{MARKET}] halt state: {rm.halt_status()}")
    print(f"kill-switch file {ks.name}: {'PRESENT' if ks.exists() else 'absent'}")
    if not rm.is_halted():
        print("nothing to recover")
        return 0
    operator = input("operator name: ").strip()
    phrase = input(f'type "{CONFIRMATION_PHRASE}" to resume trading: ')
    try:
        authorize_recovery(rm, operator, phrase, path=ks, unsuspend=a.unsuspend)
    except RecoveryRefused as exc:
        print(f"REFUSED: {exc}")
        return 1
    print("recovery authorized - trading may resume on the next execution window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
