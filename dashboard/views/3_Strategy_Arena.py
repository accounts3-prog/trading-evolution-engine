import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import plain
from common import LINE, chart, config, frame, header, market, pct, tidy
from database.models import BacktestRun, Strategy, StrategyEvent

header("Strategies", "every idea the bot has tried, and how it did")
s = frame(Strategy, Strategy.updated_at, limit=5000)
if s.empty:
    st.info("No strategies yet. The first ones appear after the next research run.", icon=":material/info:")
    st.stop()
cfg = config()
s["name"] = [plain.name(i, f) for i, f in zip(s["id"], s["family"])]
live = s[s["status"].isin(("CHAMPION", "PERFORMANCE_EVALUATION", "PAPER_TRADING"))]

st.markdown("#### On trial and trading")
st.caption("A trial follows live prices but places no orders. Results cover the trial so far, after costs.")
if live.empty:
    st.info("None right now. Most strategies fail the tests, which protects the account from bad ideas.",
            icon=":material/hourglass_empty:")
bench = "Bitcoin" if cfg.is_crypto else "The US market"
order = {"CHAMPION": 0, "PERFORMANCE_EVALUATION": 1, "PAPER_TRADING": 2}
for i, (_, r) in enumerate(live.sort_values("status", key=lambda x: x.map(order)).iterrows()):
    t = plain.trial(r["paper_metrics"], cfg.paper_trading)
    if i % 2 == 0:
        cols = st.columns(2)
    with cols[i % 2].container(border=True, height="stretch"):
        colour = "green" if r["status"] == "CHAMPION" else "blue"
        st.markdown(f"**{r['name']}** :{colour}-badge[{plain.STATUSES[r['status']]}]  \n{plain.style_help(r['family'])}")
        st.progress(t["progress"], text=f"{t['label']}, {t['trades']} trades"
                    + (f" · needs {', '.join(t['todo'])}" if t["todo"] else ""))
        if t["result"] is None:
            st.caption("Its trial has just begun.")
        else:
            a, b = st.columns(2)
            a.metric("This strategy", pct(t["result"]))
            b.metric(bench, pct(t["market"]))

st.markdown("#### Look inside a strategy")
labels = {r["id"]: f"{r['name']} · {plain.STATUSES[r['status']].lower()}" for _, r in
          pd.concat([live, s[~s["id"].isin(live["id"])]]).iterrows()}
sid = st.selectbox("Strategy", list(labels), format_func=labels.get, key=f"inspect_{market()}",
                   label_visibility="collapsed")
row = s[s["id"] == sid].iloc[0]
conf = row["config"] or {}
if row["elimination_reason"]:
    st.markdown(f"**Why it was rejected:** {plain.why_rejected(row['elimination_reason'])}.")
runs = frame(BacktestRun, BacktestRun.created_at, where=BacktestRun.strategy_id == sid)
names = {"train": "Learning years", "validation": "Check on newer prices", "test": "Final unseen test"}
runs = runs[runs["kind"].isin(names)].drop_duplicates("kind")
kinds = [k for k in names if k in set(runs["kind"])]
if kinds:
    k = st.segmented_control("Test period", kinds, default=kinds[-1], format_func=names.get, required=True,
                             key=f"period_{sid}")
    run = runs[runs["kind"] == k].iloc[0]
    mt = run["metrics"] or {}
    c = st.columns(4)
    c[0].metric("Result", pct(mt.get("total_return")))
    c[1].metric(bench, pct(mt.get("benchmark_return")), help="Simply buying and holding over the same days.")
    c[2].metric("Worst drop", pct(-mt.get("max_drawdown", 0)), help="Largest fall from a high point.")
    c[3].metric("Trades", mt.get("num_trades", 0))
    if run["equity_curve"]:
        x, y = zip(*run["equity_curve"])
        st.caption(f"What $100 would have become, {run['start']:%d %b %Y} to {run['end']:%d %b %Y}")
        fig = go.Figure(go.Scatter(x=x, y=[v * 100 for v in y], mode="lines", line=dict(color=LINE, width=2),
                                   hovertemplate="%{x|%d %b %Y}<br>$%{y:.2f}<extra></extra>"))
        chart(tidy(fig, 260).update_yaxes(tickprefix="$"))
with st.expander("Technical details"):
    st.markdown(f"`{sid}`  \n{row['description']}  \n**Entry:** {conf.get('entry_conditions', '')}  \n"
                f"**Exit:** {conf.get('exit_conditions', '')}  \n**Parents:** {', '.join(row['parent_ids'] or []) or 'none'}"
                f"  \n**Recorded reason:** {row['elimination_reason'] or '-'}")
    allruns = frame(BacktestRun, BacktestRun.created_at, where=BacktestRun.strategy_id == sid)
    st.dataframe(pd.DataFrame([{"window": r["kind"], "start": r["start"], "end": r["end"],
                                **{a: b for a, b in (r["metrics"] or {}).items() if not isinstance(b, dict)}}
                               for _, r in allruns.iterrows()]), width="stretch", hide_index=True)
    ev = frame(StrategyEvent, StrategyEvent.ts, where=StrategyEvent.strategy_id == sid)
    st.dataframe(ev[["ts", "event", "from_status", "to_status", "agent"]], width="stretch", hide_index=True)

st.markdown("#### All strategies")
pick = st.pills("Show", ["Passed", "Rejected"], selection_mode="multi", label_visibility="collapsed")
v = s
if pick and len(pick) == 1:
    v = s[(s["status"] == "ELIMINATED") == (pick[0] == "Rejected")]
st.dataframe(pd.DataFrame({
    "Strategy": v["name"], "Status": v["status"].map(plain.STATUSES), "Round": v["generation"],
    "Why rejected": [plain.why_rejected(x) if x else "" for x in v["elimination_reason"]]}),
    width="stretch", hide_index=True, column_config={"Why rejected": st.column_config.TextColumn(width="large")})
