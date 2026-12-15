"""Dashboard for both bots. Run:  streamlit run dashboard/app.py  [-- --mode simulation] [-- --market crypto]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from common import BOTS, MARKET, mode

st.set_page_config(page_title="Trading bots", page_icon=":material/monitoring:", layout="wide")
# Streamlit cuts numbers off ("$10...") in a narrow window. Let the cards wrap onto a new line instead.
st.html("""<style>
[data-testid="stHorizontalBlock"] {flex-wrap: wrap}
[data-testid="stColumn"] {min-width: min(100%, 10rem)}
[data-testid="stColumn"] [data-testid="stColumn"] {min-width: 4.5rem}
[data-testid="stColumn"]:has(h4) {min-width: min(100%, 17rem)}
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem; max-width: 75rem}
</style>""")
P = "views/"
page = st.navigation({
    "": [st.Page(P + "1_Home.py", title="Home", icon=":material/home:", default=True),
         st.Page(P + "3_Strategy_Arena.py", title="Strategies", icon=":material/lightbulb:"),
         st.Page(P + "5_Trading_Terminal.py", title="Trades", icon=":material/swap_horiz:"),
         st.Page(P + "6_Risk_Center.py", title="Safety", icon=":material/shield:")],
    "Behind the scenes": [
        st.Page(P + "4_Evolution_Lab.py", title="Progress", icon=":material/trending_up:"),
        st.Page(P + "2_Agent_Control_Center.py", title="Helpers", icon=":material/groups:"),
        st.Page(P + "7_Research_Journal.py", title="Diary", icon=":material/menu_book:")],
})
with st.sidebar:
    if "market" not in st.session_state:
        st.session_state["market"] = MARKET
    st.segmented_control("Which bot?", list(BOTS), format_func=BOTS.get, key="market", required=True,
                         width="stretch")
    st.caption("Practice money only. This system cannot trade real money."
               + ("  \n**Showing the simulation, not your real bots.**" if mode() == "simulation" else ""))
page.run()
