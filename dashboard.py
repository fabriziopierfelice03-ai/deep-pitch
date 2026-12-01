"""
deep-pitch — Live Tracking Dashboard (Streamlit)

Deploy: https://share.streamlit.io  →  New app  →  connect this repo  →  main file: dashboard.py

The CSV lives in the same repo, so the app reads it directly from disk.
Data refreshes automatically every 5 min via cache TTL; hit "Refresh" to force.
"""

import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACKING_CSV = os.path.join(BASE_DIR, "tracking_2026_2027.csv")
START_BANKROLL = 1000.0

st.set_page_config(page_title="DeepPitch — 2026/27 Tracking", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- data loading

def _to_float(s):
    """'52.5%', '1,94', '+18.77', ' 97.5', '' -> float | NaN"""
    if pd.isna(s):
        return float("nan")
    s = str(s).strip().replace(",", ".").replace("%", "").replace("+", "")
    try:
        return float(s) if s else float("nan")
    except ValueError:
        return float("nan")


@st.cache_data(ttl=300, show_spinner=False)
def load_bets(path, mtime):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]

    df["Date_raw"] = df["Date"].str.strip()
    df["League"] = df["League"].str.strip()
    df["Match"] = df["Match"].str.strip()
    df["Bet"] = df["Bet"].str.strip()
    df["Result"] = df["Result"].str.strip()

    df["odds"] = df["Bookmaker_odds"].map(_to_float)
    df["model_prob"] = df["Model_probability"].map(_to_float)
    df["fair_odds"] = df["Fair_odds"].map(_to_float)
    df["ev_perc"] = df["EV_Perc"].map(_to_float)
    df["stake"] = df["Stake_euro"].map(_to_float)
    df["profit"] = df["Profit"].map(_to_float)
    df["bankroll"] = df["Bankroll"].map(_to_float)

    # sortable ISO date from DD/MM/YY
    d = pd.to_datetime(df["Date_raw"], format="%d/%m/%y", errors="coerce")
    df["date_iso"] = d.dt.strftime("%Y-%m-%d")

    settled = df["profit"].notna() & (df["Result"] != "")
    df["status"] = "open"
    df.loc[settled & (df["profit"] > 0), "status"] = "win"
    df.loc[settled & (df["profit"] < 0), "status"] = "loss"
    df.loc[settled & (df["profit"] == 0), "status"] = "push"

    df["market"] = df["Bet"].str.contains("2.5").map({True: "O/U", False: "1X2"})
    return df


def load():
    if not os.path.exists(TRACKING_CSV):
        st.error(f"`{TRACKING_CSV}` not found — is the repo cloned correctly?")
        st.stop()
    mtime = os.path.getmtime(TRACKING_CSV)
    return load_bets(TRACKING_CSV, mtime), mtime


df, mtime = load()

# ---------------------------------------------------------------- header
st.title("DeepPitch — 2026/27 Live Tracking")
st.caption(
    f"Source: `tracking_2026_2027.csv` · file updated {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M} · "
    "auto-refreshes every 5 min"
)
if st.button("🔄 Refresh now"):
    st.cache_data.clear()
    st.rerun()

# ---------------------------------------------------------------- KPIs
settled = df[df["status"].isin(["win", "loss", "push"])]
wins = settled[settled["status"] == "win"]
losses = settled[settled["status"] == "loss"]
opens = df[df["status"] == "open"]

total_staked = settled["stake"].sum()
total_profit = settled["profit"].sum()
decided = len(wins) + len(losses)
win_rate = len(wins) / decided * 100 if decided else 0.0
roi = total_profit / total_staked * 100 if total_staked else 0.0
bankroll = df["bankroll"].dropna()
bankroll = bankroll.iloc[-1] if len(bankroll) else START_BANKROLL + total_profit

# max drawdown on bankroll series
br = df["bankroll"].dropna()
run_peak = br.cummax()
max_dd = (run_peak - br).max()
max_dd_pct = (max_dd / run_peak.max() * 100) if run_peak.max() else 0

best = settled.loc[settled["profit"].idxmax()] if len(settled) else None
worst = settled.loc[settled["profit"].idxmin()] if len(settled) else None

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Bankroll", f"€{bankroll:,.2f}", f"{(bankroll-START_BANKROLL)/START_BANKROLL*100:+.1f}% all-time")
k2.metric("Total Profit", f"€{total_profit:+,.2f}", f"on €{total_staked:,.0f} staked")
k3.metric("ROI", f"{roi:+.2f}%")
k4.metric("Win Rate", f"{win_rate:.1f}%", f"{len(wins)}W / {len(losses)}L")
k5.metric("Bets", f"{len(settled)}", f"{len(opens)} open")
k6.metric("Max Drawdown", f"-€{max_dd:,.2f}", f"{max_dd_pct:.1f}% of peak")

c1, c2 = st.columns(2)
with c1:
    if best is not None:
        st.success(f"**Best bet:** {best['Match']} — {best['Bet']} → +€{best['profit']:,.2f} ({best['Date_raw']})")
with c2:
    if worst is not None:
        st.error(f"**Worst bet:** {worst['Match']} — {worst['Bet']} → €{worst['profit']:,.2f} ({worst['Date_raw']})")

# ---------------------------------------------------------------- open positions
st.subheader("Open Positions")
open_bets = df[df["status"] == "open"].copy()
if len(open_bets) == 0:
    st.info("No open positions — every tracked bet is settled.")
else:
    open_bets["potential_profit"] = open_bets["stake"] * (open_bets["odds"] - 1)
    at_risk = open_bets["stake"].sum()
    upside = open_bets["potential_profit"].sum()
    oc1, oc2, oc3 = st.columns(3)
    oc1.metric("Open Bets", len(open_bets))
    oc2.metric("Stake at Risk", f"€{at_risk:,.2f}")
    oc3.metric("Potential Profit", f"€{upside:,.2f}")
    st.dataframe(
        open_bets[["Date_raw", "League", "Match", "Bet", "odds", "model_prob",
                   "ev_perc", "stake", "potential_profit"]].rename(columns={
            "Date_raw": "Date", "odds": "Odds", "model_prob": "Model %",
            "ev_perc": "EV %", "stake": "Stake €", "potential_profit": "If Win €",
        }),
        hide_index=True, use_container_width=True,
    )
    st.caption("Potential profit assumes the bet wins at the taken odds (profit = stake × (odds − 1)).")

# ---------------------------------------------------------------- charts
st.subheader("Bankroll curve")
eq = df[["bankroll"]].dropna().reset_index(drop=True)
eq.columns = ["Bankroll (€)"]
eq.index = eq.index + 1  # bet numbers start at 1
eq = pd.concat([pd.DataFrame({"Bankroll (€)": [START_BANKROLL]}, index=[0]), eq])

fig = go.Figure(go.Scatter(
    x=eq.index.tolist(), y=eq["Bankroll (€)"].tolist(),
    mode="lines", line=dict(color="#58a6ff", width=2),
    hovertemplate="Bet #%{x} → €%{y:,.2f}<extra></extra>",
))
fig.update_layout(
    height=320, margin=dict(l=10, r=10, t=10, b=30),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(title="Bet #", range=[0, len(eq) - 1], showgrid=False,
               zeroline=False, gridcolor="#2d333f"),
    yaxis=dict(title="Bankroll (€)", gridcolor="#2d333f", zeroline=False),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Profit by month")
    monthly = (
        settled.assign(month=settled["date_iso"].str[:7])
        .groupby("month")["profit"].sum()
        .reset_index()
    )
    monthly = monthly.set_index("month").rename_axis("Month").rename(columns={"profit": "Profit (€)"})
    st.bar_chart(monthly, height=260, color="#bc8cff", x_label="Month", y_label="Profit (€)")
with right:
    st.subheader("P&L by league")
    by_league = (
        settled.groupby("League")
        .agg(bets=("profit", "size"), profit=("profit", "sum"), staked=("stake", "sum"))
        .reset_index()
        .sort_values("profit", ascending=False)
    )
    by_league["roi"] = by_league["profit"] / by_league["staked"] * 100
    st.dataframe(
        by_league.style.format({"profit": "€{:,.2f}", "staked": "€{:,.2f}", "roi": "{:+.2f}%"}),
        hide_index=True, use_container_width=True,
        column_config={
            "roi": st.column_config.Column(
                "ROI %",
                help="ROI% = total profit ÷ total staked × 100",
            ),
        },
    )
    st.caption("ROI% = total profit ÷ total staked × 100")

# ---------------------------------------------------------------- breakdowns
st.subheader("P&L by bet type")
by_bet = (
    settled.groupby("Bet")
    .agg(bets=("profit", "size"), wins=("status", lambda s: (s == "win").sum()),
         losses=("status", lambda s: (s == "loss").sum()),
         profit=("profit", "sum"), staked=("stake", "sum"))
    .reset_index()
)
by_bet["win_rate"] = by_bet["wins"] / (by_bet["wins"] + by_bet["losses"]) * 100
by_bet["roi"] = by_bet["profit"] / by_bet["staked"] * 100
st.dataframe(
    by_bet.style.format({"profit": "€{:,.2f}", "staked": "€{:,.2f}", "win_rate": "{:.1f}%", "roi": "{:+.2f}%"}),
    hide_index=True, use_container_width=True,
    column_config={
        "roi": st.column_config.Column(
            "ROI %",
            help="ROI% = total profit ÷ total staked × 100",
        ),
    },
)
st.caption("ROI% = total profit ÷ total staked × 100")

# ---------------------------------------------------------------- bet table
st.subheader("All bets")
fc1, fc2, fc3, fc4 = st.columns([1, 1, 1, 2])
f_league = fc1.selectbox("League", ["All"] + sorted(df["League"].unique()))
f_result = fc2.selectbox("Result", ["All", "win", "loss", "push", "open"])
f_market = fc3.selectbox("Market", ["All", "1X2", "O/U"])
f_search = fc4.text_input("Search match")

view = df.copy()
if f_league != "All":
    view = view[view["League"] == f_league]
if f_result != "All":
    view = view[view["status"] == f_result]
if f_market != "All":
    view = view[view["market"] == f_market]
if f_search:
    view = view[view["Match"].str.lower().str.contains(f_search.lower())]
view = view.sort_values(["date_iso", "Match"], ascending=[False, True])

st.caption(f"{len(view)} rows")
st.dataframe(
    view[["Date_raw", "League", "Match", "Bet", "odds", "model_prob", "ev_perc",
          "stake", "Result", "status", "profit", "bankroll"]].rename(columns={
        "Date_raw": "Date", "odds": "Odds", "model_prob": "Model %",
        "ev_perc": "EV %", "stake": "Stake €", "Result": "Score/Result",
        "status": "Status", "profit": "Profit €", "bankroll": "Bankroll €",
    }),
    hide_index=True, use_container_width=True, height=560,
)
