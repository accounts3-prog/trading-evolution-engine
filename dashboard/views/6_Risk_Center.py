import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import streamlit as st
import yaml

import plain
from common import bot_name, db, frame, header, kill_switch_path, local, market, mode, risk_state
from config.settings import CRYPTO, RISK_FILES
from database.models import RiskEvent

header("Safety", "the limits that protect the account, and the emergency stop")
d = db()
L = yaml.safe_load(RISK_FILES[market()].read_text(encoding="utf-8"))       # read only, never written here
m = d.get_state("risk_metrics") or {}
halt = risk_state().get("halt") or {}
stopped = kill_switch_path().exists() or halt.get("active")

st.markdown("#### How close to the limits")
st.caption("If a loss limit is reached, the bot stops buying until you restart it yourself.")
c = st.columns(3)
for col, title, used, limit in (
        (c[0], "Loss today", max(0.0, -m.get("daily_pnl_pct", 0.0)), L["max_daily_loss_pct"]),
        (c[1], "Drop from the highest value", max(0.0, m.get("drawdown_pct", 0.0)), L["max_drawdown_pct"]),
        (c[2], "Money invested", max(0.0, m.get("exposure_pct", 0.0)), L["max_portfolio_exposure_pct"])):
    with col.container(border=True):
        st.metric(title, f"{used:.1%}")
        st.progress(min(1.0, used / limit), text=f"Limit: {limit:.0%}")

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("#### The rules")
    one = "coin" if market() == CRYPTO else "stock"
    st.markdown(f"""
- At most **{L['max_position_pct']:.0%}** of the account in one {one}
- At most **{L['max_positions']}** different {one}s at a time
- No single order above **${L['max_order_value_usd']:,.0f}**
- At most **{L['max_orders_per_day']}** orders a day
- No borrowing, and no betting on falling prices
- Every order is checked against these rules before it is sent""")
    st.caption("The rules cannot be changed from this page.")
with right:
    st.markdown("#### Emergency stop")
    if stopped:
        st.error("Trading is stopped for this bot.", icon=":material/front_hand:")
        st.markdown("To restart, type the recovery command from section 4 of the README into a terminal. It cannot be "
                    "done from this page, on purpose.")
    else:
        with st.container(border=True):
            st.markdown(f"Stops **all new orders of the {bot_name()}** at once. The other bot is not affected. "
                        "Restarting needs a command in the terminal.")
            reason = st.text_input("Reason", placeholder="For example: I want to check something", key=f"why_{market()}")
            sure = st.checkbox(f"Yes, stop the {bot_name()}", key=f"sure_{market()}")
            if st.button("Stop trading now", type="primary", icon=":material/front_hand:",
                         disabled=not (sure and reason.strip())):
                from risk.emergency_shutdown import engage_emergency_stop
                from risk.risk_manager import RiskManager
                rm = RiskManager(d, limits_path=RISK_FILES[market()], kill_switch=kill_switch_path())
                engage_emergency_stop(rm, reason.strip(), "dashboard")
                st.rerun()

st.markdown("#### Safety log")
ev = frame(RiskEvent, RiskEvent.ts, limit=1000)
if ev.empty:
    st.success("Nothing has been blocked or stopped.", icon=":material/check_circle:")
else:
    import pandas as pd
    words = {"critical": "Trading stopped", "warning": "Blocked or warned", "info": "Note"}
    st.dataframe(pd.DataFrame({"When": local(ev["ts"]), "What": ev["severity"].map(words), "Details": ev["message"]}),
                 width="stretch", hide_index=True,
                 column_config={"When": st.column_config.DatetimeColumn(format="D MMM YYYY, h:mm a"),
                                "Details": st.column_config.TextColumn(width="large")})
with st.expander("Technical details"):
    st.caption(f"Loaded from config/{RISK_FILES[market()].name} (read only here). The engine pins the file at start-up; "
               "changing it while the bot runs stops all orders.")
    st.json(L)
