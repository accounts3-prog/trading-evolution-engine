import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

from collections import Counter

import streamlit as st

import plain
from common import config, frame, header
from database.models import Notification, ResearchReport

header("Diary", "what the bot did, newest first")
KINDS = {"daily": "End of day", "market": "Market check", "evaluation": "Strategy tests",
         "evolution": "Learning", "system": "Health"}
r = frame(ResearchReport, ResearchReport.ts, limit=500)
if r.empty:
    st.info("Nothing written yet.", icon=":material/info:")
else:
    have = [k for k in KINDS if k in set(r["kind"])]
    pick = st.pills("Show", have, selection_mode="multi", format_func=KINDS.get, label_visibility="collapsed")
    r = r[r["kind"].isin(pick)] if pick else r
lead = "Bitcoin is" if config().is_crypto else "US stocks are"


def sentence(x) -> str:
    p = x["payload"] or {}
    if x["kind"] == "market":
        return f"{lead} {plain.mood(x['regime']).lower()}."
    if x["kind"] == "daily":
        n = len(p.get("orders") or [])
        return (f"Account value ${p.get('equity', 0):,.0f}, {p.get('daily_pnl_pct', 0):+.2%} on the day. "
                f"{n or 'No'} order{'' if n == 1 else 's'}.")
    if x["kind"] == "evaluation" and "failed" in p:
        ok, bad = p.get("passed") or [], p["failed"]
        why = Counter(plain.why_rejected(("holdout: " if f.get("stage") == "holdout" else "")
                                         + "; ".join(f.get("reasons") or [])) for f in bad)
        return (f"Tested {len(ok) + len(bad)} new strategies: {len(ok)} passed, {len(bad)} rejected."
                + (f" Most common reason: {why.most_common(1)[0][0].lower()}." if why else ""))
    if x["kind"] == "evolution" and p.get("by_family"):
        fam, best = max(p["by_family"].items(), key=lambda kv: kv[1].get("pass_rate", 0))
        return (f"The style that passes most often so far is \u201c{plain.style(fam)}\u201d "
                f"({best['passed_validation']} of {best['total']} passed)." if best.get("passed_validation")
                else "No style of strategy has passed the tests yet.")
    return x["summary"]


for i, x in r.head(60).iterrows():
    with st.container(border=True):
        st.markdown(f"**{KINDS.get(x['kind'], x['kind'])}** · {plain.when(x['ts'].to_pydatetime())}  \n"
                    + sentence(x).replace("$", "\\$"))
with st.expander("Technical log"):
    st.dataframe(frame(Notification, Notification.ts, limit=300)[["ts", "level", "category", "message"]],
                 width="stretch", hide_index=True)
