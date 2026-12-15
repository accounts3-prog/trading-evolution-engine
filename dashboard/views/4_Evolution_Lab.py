import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import plain
from common import GOOD, LINE, MUTED, chart, db, frame, header, tidy
from database.models import ResearchReport, Strategy
from engine.strategy_repository import StrategyRepository

header("Progress", "is the bot getting better at finding strategies?")
s = frame(Strategy, Strategy.created_at, limit=20000)
if s.empty:
    st.info("No strategies yet. The first ones appear after the next research run.", icon=":material/info:")
    st.stop()
ok = s["status"] != "ELIMINATED"
c = st.columns(3)
c[0].metric("Research rounds", int(s["generation"].nunique()), border=True)
c[1].metric("Strategies tested", f"{len(s):,}", border=True)
c[2].metric("Still in the running", int(ok.sum()), border=True)

st.markdown("#### Results of each round")
st.caption("Each round tests about a dozen strategies. A long run of grey is normal: the tests are strict on purpose.")
g = s.assign(ok=ok).groupby("generation")["ok"].agg(["sum", "size"])
fig = go.Figure()
for label, y, colour in (("Rejected", g["size"] - g["sum"], MUTED), ("Passed", g["sum"], GOOD)):
    fig.add_bar(x=g.index, y=y, name=label, marker=dict(color=colour, cornerradius=3),
                hovertemplate=f"Round %{{x}}<br>{label}: %{{y}}<extra></extra>")
fig = tidy(fig, 260, legend=True).update_layout(barmode="stack")
fig.update_xaxes(title="Round", tickformat="d", dtick=1 if len(g) < 15 else None)
if len(g) < 8:
    fig.update_traces(width=0.35).update_xaxes(range=[g.index.min() - 0.6, g.index.min() + 9.6])
chart(fig)

left, right = st.columns(2, gap="large")
with left:
    st.markdown("#### Why strategies were rejected")
    why = s["elimination_reason"].dropna().map(plain.why_rejected).value_counts().sort_values()
    if len(why):
        fig = go.Figure(go.Bar(x=why.values, y=why.index, orientation="h", text=why.values, textposition="outside",
                               cliponaxis=False, marker=dict(color=LINE, cornerradius=3),
                               hovertemplate="%{y}: %{x}<extra></extra>"))
        fig = tidy(fig, 60 + 42 * len(why)).update_layout(margin=dict(r=36))
        fig.update_xaxes(visible=False)
        chart(fig.update_yaxes(showgrid=False, automargin=True, ticklabelstandoff=6))
with right:
    st.markdown("#### Which styles do best")
    fam = s.assign(ok=ok).groupby("family")["ok"].agg(["size", "sum"]).sort_values(["sum", "size"], ascending=False)
    st.dataframe(pd.DataFrame({"Style": [plain.style(f) for f in fam.index], "Tested": fam["size"].values,
                               "Still in the running": fam["sum"].values}), width="stretch", hide_index=True)

with st.expander("Technical details"):
    f = s.dropna(subset=["fitness"]).groupby("generation")["fitness"].agg(["max", "median"])
    st.markdown("**Research fitness per generation**")
    st.dataframe(f, width="stretch")
    st.markdown("**Learning summary**")
    st.json(StrategyRepository(db()).learning_summary(), expanded=False)
    for _, r in frame(ResearchReport, ResearchReport.ts, limit=20, where=ResearchReport.kind == "evolution").iterrows():
        st.markdown(f"**{str(r['ts'])[:16]} {r['title']}**  \n{r['summary']}")
