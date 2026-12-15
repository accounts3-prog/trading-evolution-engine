import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import streamlit as st

import plain
from agents.base import set_paused
from common import db, frame, header
from database.models import AgentDecision, AgentStatus

header("Helpers", "the six parts of the bot and what each one does")
d = db()
agents = {a["name"]: a for _, a in frame(AgentStatus, None).iterrows()}
for i, (key, (title, job)) in enumerate(plain.AGENTS.items()):
    a = agents.get(key)
    if i % 2 == 0:
        cols = st.columns(2)
    with cols[i % 2].container(border=True, height="stretch"):
        failed = a is not None and a["consecutive_errors"] > 0
        badge = (":gray-badge[Not started]" if a is None else ":orange-badge[Paused]" if a["paused"] else
                 ":red-badge[Had a problem]" if failed else ":green-badge[OK]")
        st.markdown(f"**{title}** {badge}  \n{job}")
        if a is None:
            continue
        seen = a["last_heartbeat"]
        st.caption(f"Last active {plain.when(seen.to_pydatetime()) if seen == seen and seen is not None else 'never'}"
                   f" · {a['run_count']:,} runs, {a['error_count']:,} problems")
        if key in ("risk", "supervisor"):
            st.caption("Always on. It cannot be paused.")
        elif st.button("Resume" if a["paused"] else "Pause", key=f"toggle_{key}"):
            set_paused(d, key, not a["paused"])
            st.rerun()
        if failed and a["last_error"]:
            with st.expander("What went wrong (technical)"):
                st.code(a["last_error"])

with st.expander("Technical log of decisions"):
    dec = frame(AgentDecision, AgentDecision.ts, limit=300)
    st.dataframe(dec[["ts", "agent", "decision"]], width="stretch", hide_index=True)
