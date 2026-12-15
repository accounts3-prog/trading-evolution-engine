"""Engage the emergency stop from the command line (works even if the engine is not running).

    python scripts/emergency_stop.py "reason" [--mode paper|simulation] [--cancel-orders] [--market crypto]

Each bot has its own stop: this one stops the US stock bot unless --market crypto is given.

--cancel-orders also connects to the Alpaca PAPER account and cancels open orders this engine placed.
If the database is unreachable the kill-switch file alone still blocks all orders.
"""
import argparse

import _bootstrap  # noqa: F401
from config.settings import DATA_DIR, MARKET, default_database_url, ensure_dirs, get_config, get_secrets


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("reason")
    p.add_argument("--mode", choices=["paper", "simulation"], default="paper")
    p.add_argument("--cancel-orders", action="store_true")
    a = p.parse_args()
    ensure_dirs()
    ks = DATA_DIR / ("EMERGENCY_STOP_SIM" if a.mode == "simulation" else "EMERGENCY_STOP")
    ks.write_text(f"cli: {a.reason}\n", encoding="utf-8")      # first: stops trading even if the rest fails
    print(f"[{MARKET}] kill-switch file written: {ks}")
    from database.database import Database
    from risk.emergency_shutdown import engage_emergency_stop
    from risk.risk_manager import RiskManager
    url = default_database_url(a.mode)
    if a.mode == "paper":
        url = get_secrets().database_url or url
    db = Database(url)
    db.init()
    rm = RiskManager(db, kill_switch=ks)
    engage_emergency_stop(rm, a.reason, "cli", path=ks)
    print(f"halt persisted: {rm.halt_status()}")
    if a.cancel_orders and a.mode == "paper":
        from sqlalchemy import select

        from database.models import OrderRecord
        from engine.broker import connect_paper_broker
        from engine.execution_engine import FINAL_ORDER_STATES
        b = connect_paper_broker(get_config(), get_secrets())
        with db.session() as sess:
            ids = [r.broker_order_id for r in sess.scalars(select(OrderRecord).where(
                OrderRecord.mode == "paper", OrderRecord.broker_order_id.is_not(None),
                OrderRecord.status.notin_(list(FINAL_ORDER_STATES) + ["rejected_risk", "error"])))]
        n = 0
        for oid in ids:
            try:
                b.cancel_order(oid)
                n += 1
            except Exception as exc:  # noqa: BLE001
                print(f"cancel failed for {oid}: {exc}")
        print(f"cancelled {n} open engine orders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
