"""
deep-pitch — Live Tracking Dashboard (Streamlit)

Deploy: https://share.streamlit.io  →  New app  →  connect this repo  →  main file: dashboard.py

The CSVs live in the same repo, so the app reads them directly from disk.
Data refreshes automatically every 5 min via cache TTL; hit "Refresh" to force.
"""

import os
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACKING_CSV = os.path.join(BASE_DIR, "tracking_2026_2027.csv")
BENCHMARK_CSV = os.path.join(BASE_DIR, "benchmark_v3_2026_2027.csv")
START_BANKROLL = 1000.0

st.set_page_config(page_title="DeepPitch — 2026/27 Tracking", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- helpers

def _to_float(s):
    """'52.5%', '1,94', '+18.77', ' 97.5', '' -> float | NaN"""
    if pd.isna(s):
        return float("nan")
    s = str(s).strip().replace(",", ".").replace("%", "").replace("+", "")
    try:
        return float(s) if s else float("nan")
    except ValueError:
        return float("nan")


def _eur(v, signed=False):
    if pd.isna(v):
        return "—"
    sign = "+" if signed and v >= 0 else ("-" if signed and v < 0 else "")
    return f"{sign}€{abs(v):,.2f}"


def _pct(v, signed=False):
    if pd.isna(v):
        return "—"
    sign = "+" if signed and v >= 0 else ""
    return f"{sign}{v:.2f}%"


# ---------------------------------------------------------------- data loading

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

    d = pd.to_datetime(df["Date_raw"], format="%d/%m/%y", errors="coerce")
    df["date_iso"] = d.dt.strftime("%Y-%m-%d")

    settled = df["profit"].notna() & (df["Result"] != "")
    df["status"] = "open"
    df.loc[settled & (df["profit"] > 0), "status"] = "win"
    df.loc[settled & (df["profit"] < 0), "status"] = "loss"
    df.loc[settled & (df["profit"] == 0), "status"] = "push"

    df["market"] = df["Bet"].apply(
        lambda b: "AH" if str(b).upper().startswith("AH ") else ("O/U" if "2.5" in str(b) else "1X2")
    )
    return df


def load():
    if not os.path.exists(TRACKING_CSV):
        st.error(f"`{TRACKING_CSV}` not found — is the repo cloned correctly?")
        st.stop()
    mtime = os.path.getmtime(TRACKING_CSV)
    return load_bets(TRACKING_CSV, mtime), mtime


@st.cache_data(ttl=300, show_spinner=False)
def load_benchmark(path, mtime):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]

    for col in ["League", "Match", "Market", "Bet", "Lineup_Type", "Result",
                "ADM_Book", "Date"]:
        if col in df.columns:
            df[col] = df[col].str.strip()
    df["Date_raw"] = df["Date"]

    num_cols = ["Model_Prob", "Fair_Odds", "ADM_Best_Odds", "BFE_IT_Net_Odds",
                "Sharp_Odds", "Exec_Odds", "Match_Vig_Perc", "EV_Perc",
                "Buttafuori_Score", "Stake_Euro", "Closing_Fair_Prob",
                "Realized_CLV_IT", "Realized_CLV_Sharp", "Profit_IT",
                "Bankroll_IT", "Profit_Sharp", "Bankroll_Sharp"]
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].map(_to_float)

    # Model_Prob may be stored as fraction (0-1) or percent — normalize to %
    if "Model_Prob" in df.columns:
        mp = df["Model_Prob"]
        frac = mp.dropna()
        if len(frac) and frac.abs().max() <= 1.5:
            df["Model_Prob"] = mp * 100

    d = pd.to_datetime(df["Date_raw"], format="%d/%m/%y", errors="coerce")
    df["date_iso"] = d.dt.strftime("%Y-%m-%d")

    df["status"] = "open"
    settled_it = df["Profit_IT"].notna() & (df["Result"] != "")
    df.loc[settled_it & (df["Profit_IT"] > 0), "status"] = "win"
    df.loc[settled_it & (df["Profit_IT"] < 0), "status"] = "loss"
    df.loc[settled_it & (df["Profit_IT"] == 0), "status"] = "push"
    return df


def load_benchmark_df():
    if not os.path.exists(BENCHMARK_CSV):
        return None, None
    mtime = os.path.getmtime(BENCHMARK_CSV)
    df = load_benchmark(BENCHMARK_CSV, mtime)
    return df, mtime


# ---------------------------------------------------------------- header

st.title("DeepPitch — 2026/27 Live Tracking")
if st.button("🔄 Refresh now"):
    st.cache_data.clear()
    st.rerun()

tab1, tab2 = st.tabs(["Dashboard", "Benchmarks"])

# ================================================================ TAB 1
df, mtime = load()
with tab1:
    st.caption(
        f"Source: `tracking_2026_2027.csv` · file updated {datetime.fromtimestamp(mtime):%Y-%m-%d %H:%M} · "
        "auto-refreshes every 5 min"
    )

    # ---------------------------------------------------------------- KPIs
    settled = df[df["status"].isin(["win", "loss", "push"])]
    wins = settled[settled["status"] == "win"]
    losses = settled[settled["status"] == "loss"]

    total_staked = settled["stake"].sum()
    total_profit = settled["profit"].sum()
    decided = len(wins) + len(losses)
    win_rate = len(wins) / decided * 100 if decided else 0.0
    roi = total_profit / total_staked * 100 if total_staked else 0.0
    bankroll = df["bankroll"].dropna()
    bankroll = bankroll.iloc[-1] if len(bankroll) else START_BANKROLL + total_profit

    # max drawdown on bankroll series (include starting bankroll so day-1 dips count)
    br = pd.concat([pd.Series([START_BANKROLL]), df["bankroll"].dropna()], ignore_index=True)
    run_peak = br.cummax()
    dd = run_peak - br
    max_dd = dd.max()

    best = settled.loc[settled["profit"].idxmax()] if len(settled) else None
    worst = settled.loc[settled["profit"].idxmin()] if len(settled) else None

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Bankroll", f"€{bankroll:,.2f}", f"{(bankroll-START_BANKROLL)/START_BANKROLL*100:+.1f}% all-time")
    k2.metric("PnL", f"{'+' if total_profit >= 0 else '-'}€{abs(total_profit):,.2f}")
    k3.metric("ROI", f"{roi:+.2f}%")
    k4.metric("Win Rate", f"{win_rate:.1f}%")
    k5.metric("Bets", f"{len(settled)}")
    k6.metric("Max Drawdown", f"-€{max_dd:,.2f}")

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
            hide_index=True, width="stretch",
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
    st.plotly_chart(fig, width="stretch")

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
            hide_index=True, width="stretch",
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
        hide_index=True, width="stretch",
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
    f_market = fc3.selectbox("Market", ["All", "1X2", "O/U", "AH"])
    f_search = fc4.text_input("Search match")

    view = df.copy()
    if f_league != "All":
        view = view[view["League"] == f_league]
    if f_result != "All":
        view = view[view["status"] == f_result]
    if f_market != "All":
        view = view[view["market"] == f_market]
    if f_search:
        view = view[view["Match"].str.lower().str.contains(f_search.lower(), regex=False)]
    view = view.sort_values(["date_iso", "Match"], ascending=[False, True])

    st.caption(f"{len(view)} rows")
    st.dataframe(
        view[["Date_raw", "League", "Match", "Bet", "odds", "model_prob", "ev_perc",
              "stake", "Result", "status", "profit", "bankroll"]].rename(columns={
            "Date_raw": "Date", "odds": "Odds", "model_prob": "Model %",
            "ev_perc": "EV %", "stake": "Stake €", "Result": "Score/Result",
            "status": "Status", "profit": "Profit €", "bankroll": "Bankroll €",
        }),
        hide_index=True, width="stretch", height=560,
    )

# ================================================================ TAB 2
bdf, bmtime = load_benchmark_df()
with tab2:
    if bdf is None:
        st.info(f"`benchmark_v3_2026_2027.csv` not found — nothing to show yet.")
    elif bdf.empty:
        st.info("`benchmark_v3_2026_2027.csv` exists but has no data rows yet.")
    else:
        st.caption(
            f"Source: `benchmark_v3_2026_2027.csv` · file updated "
            f"{datetime.fromtimestamp(bmtime):%Y-%m-%d %H:%M} · auto-refreshes every 5 min"
        )

        bset = bdf[bdf["status"].isin(["win", "loss", "push"])]
        bopen = bdf[bdf["status"] == "open"]

        # ---- KPIs
        it_bank = bdf["Bankroll_IT"].dropna()
        sh_bank = bdf["Bankroll_Sharp"].dropna()
        it_br = it_bank.iloc[-1] if len(it_bank) else float("nan")
        sh_br = sh_bank.iloc[-1] if len(sh_bank) else float("nan")
        it_pnl = bset["Profit_IT"].sum()
        sh_pnl = bset["Profit_Sharp"].sum()
        clv_it = bset["Realized_CLV_IT"].dropna()
        clv_sh = bset["Realized_CLV_Sharp"].dropna()

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("IT Bankroll", _eur(it_br))
        k2.metric("Sharp Bankroll", _eur(sh_br))
        k3.metric("IT PnL", _eur(it_pnl, signed=True))
        k4.metric("Sharp PnL", _eur(sh_pnl, signed=True))
        k5.metric("Avg CLV (IT)", _pct(clv_it.mean(), signed=True), f"n={len(clv_it)}", delta_color="off")
        k6.metric("Avg CLV (Sharp)", _pct(clv_sh.mean(), signed=True), f"n={len(clv_sh)}", delta_color="off")

        # ---- dual bankroll curve
        st.subheader("Dual-track bankroll (IT retail vs Sharp)")
        fig = go.Figure()
        for col, name, color in [("Bankroll_IT", "IT (ADM + BFE NET)", "#58a6ff"),
                                 ("Bankroll_Sharp", "Sharp / Exchange", "#bc8cff")]:
            s = bdf[[col]].dropna().reset_index(drop=True)
            if len(s) == 0:
                continue
            s.index = s.index + 1
            s = pd.concat([pd.DataFrame({col: [START_BANKROLL]}, index=[0]), s])
            fig.add_trace(go.Scatter(
                x=s.index.tolist(), y=s[col].tolist(), mode="lines",
                name=name, line=dict(color=color, width=2),
                hovertemplate=f"{name} · Bet #%{{x}} → €%{{y:,.2f}}<extra></extra>",
            ))
        max_x = max((len(bdf[c].dropna()) for c in ["Bankroll_IT", "Bankroll_Sharp"]), default=0)
        if max_x > 0:
            fig.update_layout(
                height=320, margin=dict(l=10, r=10, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Bet #", range=[0, max_x], showgrid=False,
                           zeroline=False, gridcolor="#2d333f"),
                yaxis=dict(title="Bankroll (€)", gridcolor="#2d333f", zeroline=False),
                hovermode="x unified", legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(f"{len(bopen)} open v3 bet(s) tracked — dual-track equity curves will appear after first settlement.")

        if len(bset) > 0:
            left, right = st.columns(2)
            with left:
                st.subheader("Profit by month (IT)")
                monthly = (
                    bset.assign(month=bset["date_iso"].str[:7])
                    .groupby("month")["Profit_IT"].sum()
                    .reset_index()
                )
                monthly = monthly.set_index("month").rename_axis("Month").rename(columns={"Profit_IT": "PnL (€)"})
                st.bar_chart(monthly, height=260, color="#bc8cff", x_label="Month", y_label="PnL (€)")
            with right:
                st.subheader("Avg CLV by month")
                clv_m = (
                    bset.assign(month=bset["date_iso"].str[:7])
                    .groupby("month")[["Realized_CLV_IT", "Realized_CLV_Sharp"]].mean()
                    .dropna(how="all")
                    .reset_index()
                )
                if len(clv_m):
                    clv_m = clv_m.set_index("month").rename_axis("Month")
                    st.line_chart(clv_m, height=260, x_label="Month", y_label="CLV %")
                else:
                    st.info("CLV columns not settled yet.")

            # ---- breakdown tables
            st.subheader("Breakdowns (IT track)")
            roi_note = "ROI% = total profit ÷ total staked × 100"
            for title, keys in [
                ("By market", ["Market"]),
                ("By league", ["League"]),
                ("By lineup type", ["Lineup_Type"]),
                ("By selection", ["Bet"]),
            ]:
                grp = (
                    bset.groupby(keys, dropna=False)
                    .agg(bets=("Profit_IT", "size"), profit=("Profit_IT", "sum"),
                         staked=("Stake_Euro", "sum"),
                         clv_it=("Realized_CLV_IT", "mean"),
                         clv_sh=("Realized_CLV_Sharp", "mean"))
                    .reset_index()
                    .sort_values("profit", ascending=False)
                )
                grp["roi"] = grp["profit"] / grp["staked"] * 100
                with st.expander(f"{title} ({len(grp)} groups)", expanded=(title == "By market")):
                    st.dataframe(
                        grp.style.format({
                            "profit": "€{:,.2f}", "staked": "€{:,.2f}",
                            "roi": "{:+.2f}%", "clv_it": "{:+.2f}", "clv_sh": "{:+.2f}",
                        }, na_rep="—"),
                        hide_index=True, width="stretch",
                        column_config={
                            "roi": st.column_config.Column("ROI %", help=roi_note),
                            "clv_it": st.column_config.Column("Avg CLV IT %"),
                            "clv_sh": st.column_config.Column("Avg CLV Sharp %"),
                        },
                    )
                    st.caption(roi_note)

        # ---- all bets table
        st.subheader("All benchmark bets")
        bc1, bc2, bc3, bc4, bc5 = st.columns([1, 1, 1, 1, 1.4])
        bmkts = ["All"] + sorted(bdf["Market"].dropna().unique().tolist())
        b_f_market = bc1.selectbox("Market", bmkts, key="bench_market")
        b_f_league = bc2.selectbox("League", ["All"] + sorted(bdf["League"].dropna().unique().tolist()), key="bench_league")
        b_f_lineup = bc3.selectbox("Lineup", ["All"] + sorted(bdf["Lineup_Type"].dropna().unique().tolist()), key="bench_lineup")
        b_f_result = bc4.selectbox("Result", ["All", "win", "loss", "push", "open"], key="bench_result")
        b_f_search = bc5.text_input("Search match", key="bench_search")

        bview = bdf.copy()
        if b_f_market != "All":
            bview = bview[bview["Market"] == b_f_market]
        if b_f_league != "All":
            bview = bview[bview["League"] == b_f_league]
        if b_f_lineup != "All":
            bview = bview[bview["Lineup_Type"] == b_f_lineup]
        if b_f_result != "All":
            bview = bview[bview["status"] == b_f_result]
        if b_f_search:
            bview = bview[bview["Match"].str.lower().str.contains(b_f_search.lower(), regex=False)]
        bview = bview.sort_values(["date_iso", "Match"], ascending=[False, True])

        st.caption(f"{len(bview)} rows")
        st.dataframe(
            bview[["Date_raw", "League", "Match", "Market", "Bet", "Lineup_Type",
                   "Model_Prob", "Fair_Odds", "ADM_Best_Odds", "ADM_Book",
                   "BFE_IT_Net_Odds", "Sharp_Odds", "Exec_Odds", "Match_Vig_Perc",
                   "EV_Perc", "Buttafuori_Score", "Stake_Euro", "Result", "status",
                   "Closing_Fair_Prob", "Realized_CLV_IT", "Realized_CLV_Sharp",
                   "Profit_IT", "Bankroll_IT", "Profit_Sharp", "Bankroll_Sharp"]].rename(columns={
                "Date_raw": "Date", "Lineup_Type": "Lineup", "Model_Prob": "Model %",
                "Fair_Odds": "Fair Odds", "ADM_Best_Odds": "ADM Best", "ADM_Book": "ADM Book",
                "BFE_IT_Net_Odds": "BFE IT Net", "Sharp_Odds": "Sharp Odds",
                "Exec_Odds": "Exec Odds", "Match_Vig_Perc": "Vig %", "EV_Perc": "EV %",
                "Buttafuori_Score": "Buttafuori", "Stake_Euro": "Stake €",
                "Closing_Fair_Prob": "Close Fair %", "Realized_CLV_IT": "CLV IT %",
                "Realized_CLV_Sharp": "CLV Sharp %", "Profit_IT": "PnL IT €",
                "Bankroll_IT": "Bank IT €", "Profit_Sharp": "PnL Sharp €",
                "Bankroll_Sharp": "Bank Sharp €", "status": "Status",
            }),
            hide_index=True, width="stretch", height=560,
        )
