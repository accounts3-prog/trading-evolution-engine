"""Autonomous Multi-Agent Trading Evolution Engine - entry point.

    python main.py check              verify config, database and the Alpaca PAPER account
    python main.py run                start the engine (Alpaca paper trading, scheduled)
    python main.py simulate --days 60 offline end-to-end simulation on synthetic data
    python main.py research-once      one data refresh + research/evolution cycle, no trading
    python main.py status             print engine state from the database

Add  --market crypto  to any command to use the separate crypto bot (own settings, limits, keys, data).

There is no live-trading mode.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.logging_setup import setup_logging  # noqa: E402
from config.settings import DATA_DIR, MARKET, check_separate_credentials, default_database_url, ensure_dirs, get_config, get_secrets  # noqa: E402
from database.database import Database  # noqa: E402

log = logging.getLogger("main")


def _db(secrets, mode: str) -> Database:
    url = default_database_url(mode) if mode == "simulation" else (secrets.database_url or default_database_url(mode))
    db = Database(url)
    db.init()
    return db


def cmd_check(args) -> int:
    from engine.broker import PaperVerificationError, connect_paper_broker
    cfg, secrets = get_config(), get_secrets()
    source = "crypto" if cfg.is_crypto else f"feed={cfg.data.feed}"
    print(f"config OK [{MARKET}]: {len(cfg.universe.candidates)} candidate symbols, {source}")
    from risk.risk_manager import RiskManager
    db = _db(secrets, "paper")
    rm = RiskManager(db)
    print(f"database OK: {db.url.split('///')[-1]}")
    print(f"risk limits OK (sha256 {rm.limits_hash[:12]}): max position {rm.limits.max_position_pct:.0%}, "
          f"exposure {rm.limits.max_portfolio_exposure_pct:.0%}, daily loss {rm.limits.max_daily_loss_pct:.0%}, "
          f"drawdown {rm.limits.max_drawdown_pct:.0%}")
    try:
        check_separate_credentials(secrets)
        b = connect_paper_broker(cfg, secrets)
        a = b.get_account()
        c = b.get_clock()
        print(f"Alpaca PAPER account verified: status {a.status}, equity ${a.equity:,.2f}, "
              f"cash ${a.cash:,.2f}; market {'OPEN' if c.is_open else 'closed'}")
        px, ts = b.get_latest_price(cfg.universe.benchmark)
        print(f"market data OK: {cfg.universe.benchmark} latest price ${px:,.2f} at {ts}")
    except PaperVerificationError as exc:
        print(f"PAPER VERIFICATION FAILED - trading is disabled: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"Alpaca connection failed: {type(exc).__name__}: {exc}")
        return 3
    return 0


def cmd_run(args) -> int:
    from engine.orchestrator import TradingEvolutionEngine
    from engine.single_instance import AlreadyRunning, hold_lock
    cfg, secrets = get_config(), get_secrets()
    if secrets.engine_mode != "paper":
        print("ENGINE_MODE must be 'paper' for `run` (use `simulate` for offline mode)")
        return 1
    try:
        lock = hold_lock(DATA_DIR / "engine.lock")  # noqa: F841 - held until the process ends
    except AlreadyRunning:
        print(f"This bot [{MARKET}] is already running in another window. Nothing was started.")
        return 4
    db = _db(secrets, "paper")
    engine = TradingEvolutionEngine.for_paper(cfg, secrets, db)   # raises if not a paper account
    engine.start(block=True)
    return 0


def cmd_research_once(args) -> int:
    from engine.orchestrator import TradingEvolutionEngine
    cfg, secrets = get_config(), get_secrets()
    db = _db(secrets, "paper")
    engine = TradingEvolutionEngine.for_paper(cfg, secrets, db)
    print(json.dumps(engine.job_data_refresh(), default=str))
    print(json.dumps(engine.job_research_cycle(force=True), default=str, indent=1))
    engine.job_supervisor()
    return 0


def cmd_simulate(args) -> int:
    from engine.orchestrator import Simulation
    cfg, secrets = get_config(), get_secrets()
    db_path = Path(default_database_url("simulation").replace("sqlite:///", ""))
    if args.fresh:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    db = _db(secrets, "simulation")
    sim = Simulation(cfg, secrets, db, days=args.days, seed=args.seed, research_every=args.research_every)
    rows = sim.run()
    last = rows[-1]
    print(f"\nsimulation finished: {len(rows)} sessions, final equity ${last['equity']:,.2f}, "
          f"champion {last['champion']}, strategies {last['counts']}")
    print(f"database: {db_path}  (view with: streamlit run dashboard/app.py -- --mode simulation"
          f"{' --market crypto' if cfg.is_crypto else ''})")
    return 0


def cmd_status(args) -> int:
    from engine.strategy_repository import StrategyRepository
    secrets = get_secrets()
    db = _db(secrets, args.mode)
    repo = StrategyRepository(db)
    champ = repo.champion()
    out = {"strategies": repo.counts(), "champion": champ.id if champ else None,
           "halt": (db.get_state("health") or {}).get("halt"), "health": db.get_state("health"),
           "suspension": db.get_state("execution_suspended"), "last_research": db.get_state("last_research"),
           "universe": (db.get_state("universe") or {}).get("symbols")}
    print(json.dumps(out, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Autonomous multi-agent trading evolution engine (paper only)",
                                epilog="--market crypto (anywhere on the line) selects the crypto bot; default is us")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("run")
    sub.add_parser("research-once")
    s = sub.add_parser("simulate")
    s.add_argument("--days", type=int, default=60)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--research-every", type=int, default=1)
    s.add_argument("--fresh", action="store_true", help="delete the previous simulation database first")
    st = sub.add_parser("status")
    st.add_argument("--mode", choices=["paper", "simulation"], default="paper")
    args = p.parse_args(argv)
    ensure_dirs()
    setup_logging(filename="simulation.log" if args.cmd == "simulate" else "engine.log")
    return {"check": cmd_check, "run": cmd_run, "simulate": cmd_simulate, "research-once": cmd_research_once,
            "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
