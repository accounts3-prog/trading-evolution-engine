import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import plotly.express as px
import streamlit as st

from common import db, frame, header
from database.models import ResearchReport, Strategy
from engine.strategy_repository import StrategyRepository

header("Evolution Lab")
s = frame(Strategy, Strategy.created_at, limit=20000)
if s.empty:
    st.info("No strategies yet.")
    st.stop()
c = st.columns(3)
c[0].metric("Strategies generated", len(s))
c[1].metric("Generations", int(s["generation"].max()) + 1)
c[2].metric("Eliminated", int((s["status"] == "ELIMINATED").sum()))

st.subheader("Best fitness per generation")
g = s.dropna(subset=["fitness"]).groupby("generation")["fitness"].agg(["max", "median"]).reset_index()
if len(g):
    st.plotly_chart(px.line(g, x="generation", y=["max", "median"]), width="stretch")

st.subheader("Origin and family mix")
c = st.columns(2)
c[0].plotly_chart(px.histogram(s, x="generation", color="origin"), width="stretch")
c[1].plotly_chart(px.histogram(s, x="family", color="status"), width="stretch")

st.subheader("What the system has learned (per family)")
learn = StrategyRepository(db()).learning_summary()
st.dataframe(pd.DataFrame(learn).T, width="stretch")

st.subheader("Top elimination reasons")
er = s["elimination_reason"].dropna().str.split(";").explode().str.strip().str.replace(r"[-\d.]+", "#", regex=True)
st.dataframe(er.value_counts().head(20).rename("count"), width="stretch")

st.subheader("Evolution reports")
rep = frame(ResearchReport, ResearchReport.ts, limit=50, where=ResearchReport.kind == "evolution")
for _, r in rep.iterrows():
    with st.expander(f"{str(r['ts'])[:19]} - {r['title']}"):
        st.write(r["summary"])
        st.json(r["payload"], expanded=False)
