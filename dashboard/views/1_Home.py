import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import plotly.graph_objects as go
import streamlit as st

import plain
from common import (BOTS, LINE, chart, config, db, frame, header, kill_switch_path, local, market, mode, money, pct,
                    risk_state, started, tidy)
from database.models import EquitySnapshot, OrderRecord, Strategy
from engine.strategy_repository import StrategyRepository

BOX = {"good": (st.success, ":material/check_circle:"), "warning": (st.warning, ":material/warning:"),
       "critical": (st.error, ":material/error:")}


def state_of(m: str) -> tuple:
    d = db(m)
    return plain.bot_state(d.get_state("health") or {}, risk_state(m).get("halt") or {}, kill_switch_path(m).exists(),
                           d.get_state("execution_suspended") or {}, StrategyRepository(d).champion() is not None,
                           simulation=mode() == "simulation")


@st.fragment(run_every=60)
def home() -> None:
    d, cfg = db(), config()
    repo = StrategyRepository(d)
    champ, counts = repo.champion(), repo.counts()

    level, headline, text = state_of(market())
    show, icon = BOX[level]
    show(f"**{headline}.** {text}", icon=icon)

    # ---- money
    snap = frame(EquitySnapshot, EquitySnapshot.ts, limit=5000).sort_values("ts")
    start = (d.get_state("initial_equity") or {}).get("value")
    now = snap.iloc[-1] if len(snap) else None
    value = now["equity"] if now is not None else start
    gain = value - start if value and start else 0.0
    n_orders = len(frame(OrderRecord, where=OrderRecord.filled_qty > 0))
    c = st.columns(4)
    c[0].metric("Account value", money(value), border=True, height="stretch", help="Practice money in your Alpaca paper account.")
    c[1].metric("Profit or loss so far", money(gain), pct(gain / start) if gain else None, border=True, height="stretch")
    c[2].metric("Invested now", money(now["long_market_value"] if now is not None else 0), border=True, height="stretch",
                help="The rest is held as cash.")
    c[3].metric("Trades made", n_orders, border=True, height="stretch")
    if n_orders:
        fig = go.Figure(go.Scatter(x=local(snap["ts"]), y=snap["equity"], mode="lines", line=dict(color=LINE, width=2),
                                   hovertemplate="%{x|%d %b %H:%M}<br>$%{y:,.0f}<extra></extra>"))
        st.markdown("##### Account value over time")
        chart(tidy(fig).update_yaxes(tickprefix="$", tickformat=",.0f"))

    # ---- the road to the first trade
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### The road to trading")
        total = sum(counts.values())
        trial = counts.get("PAPER_TRADING", 0) + counts.get("PERFORMANCE_EVALUATION", 0)
        st.caption("The bot invents strategies, tests them on years of past prices and rejects the weak ones. "
                   "Survivors go on trial with live prices, without placing orders. Only a proven winner may trade.")
        s = st.columns(4)
        for col, label, n in zip(s, ("Tested", "Rejected", "On trial", "Trading"),
                                 (total, counts.get("ELIMINATED", 0), trial, 1 if champ else 0)):
            col.metric(label, f"{n:,}")
        active = frame(Strategy, where=Strategy.status.in_(("PAPER_TRADING", "PERFORMANCE_EVALUATION")))
        if champ:
            st.markdown(f"**{plain.name(champ.id, champ.family)}** is trading. {plain.style_help(champ.family)}")
        elif active.empty:
            st.info("Nothing is on trial yet. That is normal: most strategies fail, and new ones are tested every "
                    + ("day." if cfg.is_crypto else "trading day."), icon=":material/hourglass_empty:")
        rows = [(r, plain.trial(r["paper_metrics"], cfg.paper_trading)) for _, r in active.iterrows()]
        rows.sort(key=lambda x: -x[1]["days"])
        for r, t in rows[:3]:
            with st.container(border=True):
                st.markdown(f"**{plain.name(r['id'], r['family'])}**  \n{plain.style_help(r['family'])}")
                st.progress(t["progress"], text=t["label"]
                            + (f" · still needs {', '.join(t['todo'])}" if t["todo"] else " · finished"))
        if len(rows) > 3:
            st.caption(f"and {len(rows) - 3} more on the Strategies page")

    with right:
        st.markdown("#### What happens next")
        sc, every = cfg.schedule, cfg.is_crypto
        with st.container(border=True):
            if mode() == "simulation":
                st.write("This is a finished simulation, so nothing is scheduled.")
            else:
                plan = sorted([(plain.next_run(sc.evolution, sc.timezone, every), "Tests new strategies"),
                               (plain.next_run(sc.execution, sc.timezone, every),
                                "Buys or sells if needed" if champ else "Trading time: holds cash, no approved strategy")])
                for t, what in plan:
                    st.markdown(f"**{plain.when(t)[0].upper() + plain.when(t)[1:]}**  \n{what}")
                st.caption("Your local time." + ("" if every else " Not on US market holidays."))
        st.markdown("#### The market right now")
        with st.container(border=True):
            mood = d.get_state("market_regime") or {}
            lead = "Bitcoin" if cfg.is_crypto else "US stocks"
            st.markdown(f"**{lead}: {plain.mood(mood.get('regime')).lower()}**  \nBased on prices up to {mood.get('as_of', '-')}")
        others = [m for m in BOTS if m != market() and started(m)]
        if others and mode() == "paper":
            st.markdown("#### Your other bot")
            for m in others:
                lv, head, _ = state_of(m)
                with st.container(border=True):
                    st.markdown(f"{BOX[lv][1]} **{BOTS[m]}:** {head[0].lower() + head[1:]}")


header("Home", "updates itself every minute")
home()
