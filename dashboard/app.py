"""Overview page. Run:  streamlit run dashboard/app.py  [-- --mode simulation]"""
import plotly.express as px
import streamlit as st

from common import db, frame, header, pct
from database.models import EquitySnapshot, Strategy, StrategyStatus
from engine.strategy_repository import StrategyRepository

header("Overview")
d = db()
repo = StrategyRepository(d)
counts = repo.counts()
champ = repo.champion()
snaps = frame(EquitySnapshot, EquitySnapshot.ts, limit=5000).sort_values("ts")
health = d.get_state("health") or {}
regime = (d.get_state("market_regime") or {}).get("regime", "unknown")

c = st.columns(5)
if len(snaps):
    last = snaps.iloc[-1]
    init = (d.get_state("initial_equity") or {}).get("value") or snaps.iloc[0]["equity"]
    c[0].metric("Equity", f"${last['equity']:,.0f}", pct(last["equity"] / init - 1))
    c[1].metric("Cash", f"${last['cash']:,.0f}")
    c[2].metric("Invested", f"${last['long_market_value']:,.0f}")
else:
    c[0].metric("Equity", "-")
c[3].metric("Champion", champ.id if champ else "cash (none qualified)")
c[4].metric("Regime", regime)

st.subheader("System health")
h = st.columns(4)
h[0].metric("Healthy", "yes" if health.get("healthy") else "no")
h[1].metric("Risk config integrity", "ok" if health.get("risk_config_integrity") else "CHECK")
h[2].metric("Latest bar", health.get("latest_bar") or "-")
h[3].metric("Last check", str(health.get("ts", "-"))[:19])
for msg in health.get("critical", []):
    st.error(msg)
for msg in health.get("warnings", []):
    st.warning(msg)

if len(snaps):
    st.subheader("Equity curve")
    st.plotly_chart(px.line(snaps, x="ts", y="equity"), width="stretch")

st.subheader("Strategy pipeline")
st.bar_chart({k: counts.get(k, 0) for k in StrategyStatus.ALL})
