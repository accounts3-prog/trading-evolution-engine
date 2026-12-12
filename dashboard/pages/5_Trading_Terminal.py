import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dashboard/ for `common`

import pandas as pd
import streamlit as st

from common import db, frame, header
from database.models import EquitySnapshot, OrderRecord

header("Trading Terminal")
st.caption("Read-only. Orders are generated only by the engine from the champion strategy, and every order "
           "passes the deterministic risk module first. Paper account only.")
snap = frame(EquitySnapshot, EquitySnapshot.ts, limit=1)
if len(snap):
    p = snap.iloc[0]
    st.subheader(f"Positions (as of {str(p['ts'])[:19]})")
    st.dataframe(pd.DataFrame(p["positions"] or []), width="stretch", hide_index=True)
st.subheader("Orders")
o = frame(OrderRecord, OrderRecord.created_at, limit=2000)
status = st.multiselect("Status", sorted(o["status"].unique()) if len(o) else [])
if status:
    o = o[o["status"].isin(status)]
st.dataframe(o[["created_at", "client_order_id", "strategy_id", "symbol", "side", "qty", "ref_price", "status",
                "filled_qty", "filled_avg_price", "error"]], width="stretch", hide_index=True)
if len(o):
    oid = st.selectbox("Risk decision for order", o["client_order_id"].tolist())
    st.json(o[o["client_order_id"] == oid].iloc[0]["risk_decision"])
