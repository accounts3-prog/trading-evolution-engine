"""Shared helpers for the dashboard. The dashboard is a READ-MOSTLY operator console:

* it reads the engine database (paper or simulation)
* it can pause / resume research agents (never the risk or supervisor agents)
* it can ENGAGE the emergency stop, but it cannot clear a halt - recovery is CLI-only
  (the recovery script in scripts/, see README section 4) and requires the confirmation phrase
* it never edits the risk configuration and never submits orders
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from sqlalchemy import select  # noqa: E402

from config.settings import CRYPTO, DATA_DIR, MARKET, default_database_url, get_secrets  # noqa: E402
from database.database import Database  # noqa: E402


def mode() -> str:
    args = sys.argv[1:]
    if "--mode" in args:
        i = args.index("--mode")
        if i + 1 < len(args) and args[i + 1] in ("paper", "simulation"):
            return args[i + 1]
    return st.session_state.get("mode", "paper")


@st.cache_resource
def _db(m: str) -> Database:
    url = default_database_url(m)
    if m == "paper":
        try:
            url = get_secrets().database_url or url
        except Exception:  # noqa: BLE001 - dashboard must load even without .env
            pass
    db = Database(url)
    db.init()
    return db


def db() -> Database:
    return _db(mode())


def kill_switch_path() -> Path:
    return DATA_DIR / ("EMERGENCY_STOP_SIM" if mode() == "simulation" else "EMERGENCY_STOP")


def frame(model, order_col=None, limit: int = 1000, where=None) -> pd.DataFrame:
    with db().session() as s:
        q = select(model)
        if where is not None:
            q = q.where(where)
        if order_col is not None:
            q = q.order_by(order_col.desc())
        rows = s.scalars(q.limit(limit)).all()
        cols = [c.name for c in model.__table__.columns]
        return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)


def header(title: str) -> None:
    bot = "Crypto bot" if MARKET == CRYPTO else "US stock bot"
    st.set_page_config(page_title=f"{bot} - {title}", layout="wide")
    m = mode()
    st.sidebar.markdown(f"**{bot}**  \n**Mode:** `{m}`  \nPaper trading only - no live trading exists.")
    st.sidebar.caption("Start with `streamlit run dashboard/app.py -- --mode simulation` to view the simulator DB.")
    halt = (db().get_state("health") or {}).get("halt") or {}
    with db().session() as s:
        from database.models import RiskState
        row = s.get(RiskState, "halt")
        if row:
            halt = dict(row.value)
    if kill_switch_path().exists() or halt.get("active"):
        st.error(f"TRADING HALTED ({halt.get('kind', 'kill-switch file')}): {halt.get('reason', 'EMERGENCY_STOP file present')}. "
                 "Recovery is operator-CLI only (README section 4).")
    st.title(title)
    if st.sidebar.button("Refresh"):
        st.rerun()


def pct(x) -> str:
    try:
        return f"{float(x):.2%}"
    except (TypeError, ValueError):
        return "-"
