import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import streamlit as st

import plain
from common import config, frame, header, local, money, pct
from database.models import EquitySnapshot, OrderRecord

header("Trades", "what the bot owns, and everything it bought or sold")
cfg = config()
thing = "coins" if cfg.is_crypto else "shares"
st.markdown("#### What it owns now")
snap = frame(EquitySnapshot, EquitySnapshot.ts, limit=1)
held = (snap.iloc[0]["positions"] or []) if len(snap) else []
if held:
    st.dataframe(pd.DataFrame([{
        "Name": p["symbol"], f"Number of {thing}": p["qty"], "Paid (each)": money(p["avg_entry_price"], True),
        "Price now": money(p["current_price"], True), "Worth": money(p["market_value"]),
        "Profit or loss": money(p["unrealized_pl"])} for p in held]), width="stretch", hide_index=True)
else:
    st.info("Nothing. All the money is in cash.", icon=":material/savings:")

st.markdown("#### Buy and sell history")
o = frame(OrderRecord, OrderRecord.created_at, limit=2000)
if o.empty:
    d = cfg.paper_trading.min_forward_days
    st.info(f"No trades yet. A strategy must first pass a trial of at least {d} days, so this can stay empty "
            "for weeks. When trades happen, they appear here by themselves.", icon=":material/hourglass_empty:")
    st.stop()


def outcome(r) -> str:
    text = plain.ORDER_STATUS.get(r["status"], str(r["status"]).replace("_", " ").capitalize())
    why = (r["risk_decision"] or {}).get("violations") or ([r["error"]] if r["error"] else [])
    return f"{text}: {why[0]}" if why else text


price = o["filled_avg_price"].fillna(o["ref_price"])
qty = o["filled_qty"].where(o["filled_qty"] > 0, o["qty"])
st.dataframe(pd.DataFrame({
    "When": local(o["created_at"]), "Action": o["side"].map({"buy": "Buy", "sell": "Sell"}), "Name": o["symbol"],
    f"Number of {thing}": qty, "Price": [money(x, True) for x in price], "Total": [money(x) for x in price * qty],
    "Outcome": [outcome(r) for _, r in o.iterrows()]}), width="stretch", hide_index=True,
    column_config={"When": st.column_config.DatetimeColumn(format="D MMM YYYY, h:mm a")})
with st.expander("Technical details of one order"):
    oid = st.selectbox("Order", o["client_order_id"].tolist())
    r = o[o["client_order_id"] == oid].iloc[0]
    st.json({"strategy": r["strategy_id"], "status": r["status"], "risk_check": r["risk_decision"]})
