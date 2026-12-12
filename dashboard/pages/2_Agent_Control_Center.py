import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import streamlit as st

from common import db, frame, header
from agents.base import set_paused
from database.models import AgentDecision, AgentStatus

header("Agent Control Center")
st.caption("Research agents can be paused. The Risk and Supervisor agents cannot be paused, and nothing here "
           "can disable risk enforcement.")
d = db()
agents = frame(AgentStatus, None)
for _, a in agents.iterrows():
    cols = st.columns([2, 1, 3, 2, 1, 1])
    cols[0].markdown(f"**{a['name']}**")
    cols[1].write(a["status"])
    cols[2].write(a["current_task"] or "")
    cols[3].write(f"runs {a['run_count']}, errors {a['error_count']}")
    if a["name"] in ("risk", "supervisor"):
        cols[4].write("always on")
    elif a["paused"]:
        if cols[4].button("Resume", key=f"r_{a['name']}"):
            set_paused(d, a["name"], False)
            st.rerun()
    else:
        if cols[4].button("Pause", key=f"p_{a['name']}"):
            set_paused(d, a["name"], True)
            st.rerun()
    cols[5].write(str(a["last_heartbeat"])[:19])
    if a["last_error"]:
        with st.expander(f"last error - {a['name']}"):
            st.code(a["last_error"])

st.subheader("Recent decisions")
dec = frame(AgentDecision, AgentDecision.ts, limit=300)
agent = st.selectbox("Agent", ["all"] + sorted(agents["name"].tolist()))
if agent != "all":
    dec = dec[dec["agent"] == agent]
st.dataframe(dec[["ts", "agent", "decision"]], width="stretch", hide_index=True)
