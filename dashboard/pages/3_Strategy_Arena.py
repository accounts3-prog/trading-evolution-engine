import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import plotly.express as px
import streamlit as st

from common import db, frame, header
from database.models import BacktestRun, Strategy, StrategyEvent, StrategyStatus

header("Strategy Arena")
s = frame(Strategy, Strategy.updated_at, limit=5000)
if s.empty:
    st.info("No strategies yet - run a research cycle or the simulator.")
    st.stop()
status = st.multiselect("Status", list(StrategyStatus.ALL),
                        default=[x for x in StrategyStatus.ALL if x not in ("ELIMINATED", "GENERATED", "BACKTESTING")])
fam = st.multiselect("Family", sorted(s["family"].unique()))
v = s[s["status"].isin(status)] if status else s
if fam:
    v = v[v["family"].isin(fam)]


def m(row, src, k):
    return (row[src] or {}).get(k)


tbl = pd.DataFrame({
    "id": v["id"], "status": v["status"], "family": v["family"], "gen": v["generation"],
    "fitness": v["fitness"].round(3),
    "bt sharpe": [m(r, "backtest_metrics", "sharpe") for _, r in v.iterrows()],
    "bt max dd": [m(r, "backtest_metrics", "max_drawdown") for _, r in v.iterrows()],
    "bt trades": [m(r, "backtest_metrics", "num_trades") for _, r in v.iterrows()],
    "paper return": [m(r, "paper_metrics", "total_return") for _, r in v.iterrows()],
    "paper days": [m(r, "paper_metrics", "days") for _, r in v.iterrows()],
    "suspended": v["suspended"],
})
st.dataframe(tbl, width="stretch", hide_index=True)

sid = st.selectbox("Inspect strategy", v["id"].tolist())
if sid:
    row = s[s["id"] == sid].iloc[0]
    st.markdown(f"**{sid}** - {row['description']}")
    c = st.columns(2)
    cfg = row["config"] or {}
    c[0].markdown(f"**Entry:** {cfg.get('entry_conditions', '')}  \n**Exit:** {cfg.get('exit_conditions', '')}  \n"
                  f"**Indicators:** {', '.join(cfg.get('indicators', []))}  \n**Parents:** {row['parent_ids'] or 'none'}  \n"
                  f"**Created in regime:** {row['regime_at_creation']}  \n**Elimination reason:** {row['elimination_reason'] or '-'}")
    c[1].json(cfg.get("genome", {}), expanded=False)
    runs = frame(BacktestRun, BacktestRun.created_at, where=BacktestRun.strategy_id == sid)
    curves = []
    for _, r in runs.iterrows():
        for dte, eq in r["equity_curve"] or []:
            curves.append({"date": dte, "equity": eq, "window": r["kind"]})
    if curves:
        st.plotly_chart(px.line(pd.DataFrame(curves), x="date", y="equity", color="window"), width="stretch")
    st.markdown("**Metrics by window**")
    st.dataframe(pd.DataFrame([{"window": r["kind"], "start": r["start"], "end": r["end"],
                                **{k: v2 for k, v2 in (r["metrics"] or {}).items() if not isinstance(v2, dict)}}
                               for _, r in runs.iterrows()]), width="stretch", hide_index=True)
    st.markdown("**Lifecycle history**")
    ev = frame(StrategyEvent, StrategyEvent.ts, where=StrategyEvent.strategy_id == sid)
    st.dataframe(ev[["ts", "event", "from_status", "to_status", "agent", "detail"]], width="stretch", hide_index=True)
