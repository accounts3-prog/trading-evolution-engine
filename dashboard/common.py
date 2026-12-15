"""Shared helpers for the dashboard. The dashboard is a READ-MOSTLY operator console:

* it reads the databases of both bots (US stocks and crypto); the sidebar switches between them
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

from config.settings import (CRYPTO, ENV_FILES, MARKET, SETTINGS_FILES, US, AppConfig, Secrets,  # noqa: E402
                             data_dir, load_config)
from database.database import Database  # noqa: E402
from database.models import RiskState  # noqa: E402

BOTS = {US: "US stocks", CRYPTO: "Crypto"}
LINE, GOOD, WARN, BAD, MUTED = "#257de0", "#0aac23", "#fbb315", "#dc3c3d", "#8a929c"


def mode() -> str:
    args = sys.argv[1:]
    if "--mode" in args:
        i = args.index("--mode")
        if i + 1 < len(args) and args[i + 1] in ("paper", "simulation"):
            return args[i + 1]
    return st.session_state.get("mode", "paper")


def market() -> str:
    return st.session_state.get("market") or MARKET


def bot_name(m: str | None = None) -> str:
    return f"{BOTS[m or market()]} bot"


def db_file(m: str, md: str) -> Path:
    return data_dir(m) / ("engine_sim.db" if md == "simulation" else "engine.db")


def started(m: str) -> bool:
    """Has this bot ever run? (Opening a missing database would create an empty one.)"""
    return bool(_custom_url(m, mode())) or db_file(m, mode()).exists()


def _custom_url(m: str, md: str) -> str | None:
    if md != "paper":
        return None
    try:
        return Secrets(_env_file=str(ENV_FILES[m])).database_url or None
    except Exception:  # noqa: BLE001 - dashboard must load even without .env
        return None


@st.cache_resource
def _db(m: str, md: str) -> Database:
    d = Database(_custom_url(m, md) or f"sqlite:///{db_file(m, md).as_posix()}")
    d.init()
    return d


def db(m: str | None = None) -> Database:
    return _db(m or market(), mode())


@st.cache_data
def _config(m: str, mtime: float) -> AppConfig:
    return load_config(SETTINGS_FILES[m])


def config(m: str | None = None) -> AppConfig:
    m = m or market()
    return _config(m, SETTINGS_FILES[m].stat().st_mtime)


def kill_switch_path(m: str | None = None) -> Path:
    return data_dir(m or market()) / ("EMERGENCY_STOP_SIM" if mode() == "simulation" else "EMERGENCY_STOP")


def risk_state(m: str | None = None) -> dict:
    with db(m).session() as s:
        return {r.key: dict(r.value) for r in s.query(RiskState).all()}


def frame(model, order_col=None, limit: int = 1000, where=None, m: str | None = None) -> pd.DataFrame:
    with db(m).session() as s:
        q = select(model)
        if where is not None:
            q = q.where(where)
        if order_col is not None:
            q = q.order_by(order_col.desc())
        rows = s.scalars(q.limit(limit)).all()
        cols = [c.name for c in model.__table__.columns]
        df = pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)
    for c in model.__table__.columns:       # keep "no text" as None: NaN is truthy and would show up as "nan"
        if c.type.python_type is str:
            df[c.name] = df[c.name].astype(object).where(df[c.name].notna(), None)
    return df


def header(title: str, intro: str = "") -> None:
    """Page title for the selected bot. Stops the page if that bot has never been started."""
    st.title(title, anchor=False)
    st.caption(f"**{bot_name()}**" + (" (practice simulation)" if mode() == "simulation" else "")
               + (f" · {intro}" if intro else ""))
    if not started(market()):
        st.info(f"The {bot_name()} has not been started yet, so there is nothing to show.", icon=":material/info:")
        st.stop()
    halt = risk_state().get("halt") or {}
    if kill_switch_path().exists() or halt.get("active"):
        st.error(f"**Trading is stopped.** {str(halt.get('reason') or 'The emergency stop file is present').capitalize()}. "
                 "Only you can restart it: see the Safety page.", icon=":material/front_hand:")


def local(ts: pd.Series) -> pd.Series:
    """Database times are UTC without a label; show them in this computer's time zone."""
    from datetime import datetime
    return pd.to_datetime(ts).dt.tz_localize("UTC").dt.tz_convert(datetime.now().astimezone().tzinfo).dt.tz_localize(None)


def tidy(fig, height: int = 280, y: str = "", legend: bool = False):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), showlegend=legend, xaxis_title=None,
                      yaxis_title=y or None, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      bargap=0.35, hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,136,148,0.18)", zeroline=False)
    return fig


def chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def pct(x, sign: bool = True) -> str:
    try:
        return f"{float(x):+.2%}" if sign else f"{float(x):.2%}"
    except (TypeError, ValueError):
        return "-"


def money(x, cents: bool = False) -> str:
    try:
        v = float(x)
        return f"{'-' if v < 0 else ''}${abs(v):,.{2 if cents else 0}f}"
    except (TypeError, ValueError):
        return "-"
