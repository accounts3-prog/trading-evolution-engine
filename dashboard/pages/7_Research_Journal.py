import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import streamlit as st

from common import frame, header
from database.models import Notification, ResearchReport

header("Research Journal")
r = frame(ResearchReport, ResearchReport.ts, limit=500)
kinds = st.multiselect("Report kind", sorted(r["kind"].unique()) if len(r) else [])
if kinds:
    r = r[r["kind"].isin(kinds)]
for _, x in r.head(100).iterrows():
    with st.expander(f"{str(x['ts'])[:19]} [{x['kind']}] {x['title']}" + (f" - regime {x['regime']}" if x["regime"] else "")):
        st.write(x["summary"])
        st.json(x["payload"], expanded=False)
st.subheader("Notifications")
st.dataframe(frame(Notification, Notification.ts, limit=300)[["ts", "level", "category", "message"]],
             width="stretch", hide_index=True)
