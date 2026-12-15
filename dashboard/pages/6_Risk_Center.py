import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import streamlit as st
import yaml

from common import db, frame, header, kill_switch_path
from config.settings import MARKET, RISK_FILES
from database.models import RiskEvent, RiskState

header("Risk Center")
d = db()
with d.session() as s:
    state = {r.key: dict(r.value) for r in s.query(RiskState).all()}
halt = state.get("halt", {"active": False})
c = st.columns(3)
c[0].metric("Halt", "ACTIVE" if halt.get("active") or kill_switch_path().exists() else "none")
c[1].metric("Peak equity", f"${(state.get('peak_equity') or {}).get('value', 0):,.0f}")
c[2].metric("Suspended strategies", len((state.get("suspended_strategies") or {}).get("ids", [])))
st.json(halt, expanded=False)

st.subheader("Risk limits (read-only)")
st.caption(f"Loaded from config/{RISK_FILES[MARKET].name} (read only here). The engine pins its SHA-256 at start-up; "
           "changing the file stops order approval until restart.")
st.json(yaml.safe_load(RISK_FILES[MARKET].read_text(encoding="utf-8")))

st.subheader("Emergency stop")
st.warning("Engaging the stop blocks every new order immediately. Clearing it is NOT possible from the dashboard: "
           "use the operator recovery CLI (README section 4) and type the confirmation phrase.")
reason = st.text_input("Reason")
confirm = st.checkbox("I want to halt all trading now")
if st.button("ENGAGE EMERGENCY STOP", type="primary", disabled=not (confirm and reason.strip())):
    from risk.emergency_shutdown import engage_emergency_stop
    from risk.risk_manager import RiskManager
    engage_emergency_stop(RiskManager(d, kill_switch=kill_switch_path()), reason.strip(), "dashboard")
    st.success("Emergency stop engaged.")
    st.rerun()

st.subheader("Risk events")
ev = frame(RiskEvent, RiskEvent.ts, limit=1000)
sev = st.multiselect("Severity", ["critical", "warning", "info"], default=["critical", "warning"])
if sev:
    ev = ev[ev["severity"].isin(sev)]
st.dataframe(ev[["ts", "severity", "rule", "message", "client_order_id"]], width="stretch", hide_index=True)
