"""
src/train_v3.py
End-to-End Causal Training & Production Bundle Exporter for DeepPitch v3.

Builds models/deep_pitch_v3_bundle.pkl from historical Top-5 European Leagues data:
  - Layer 1: Kalman Riccati Dual-Gain + Fix 2 Promoted Reset + K2 Dynamic League/Stadium HFA (2013 -> 2026/27)
  - Layer 2: Goalkeeper Opta npxGOT Empirical Bayes + 10-Outfield Delta XI Poisson GLM (2016 -> 2026/27)
  - Layer 3: Marco 9x9 Non-Stationary Markov Chain
  - Layer 4: Grouped-Ridge Logit Offset (8 Motivation + 2 Rest/Congestion, fitted on 2015-2026)
  - Layer 5: Causal Ridge Meta-Labeler ("Il Buttafuori", alpha=500) for 1X2 & O/U 2.5 (fitted on 2019-2026)

All weights are exported as plain NumPy arrays & Python dicts (zero sklearn pickle lock-in,
zero PyTorch/LightGBM dependencies) so inference works identically across Python 3.10-3.14.
"""

import csv
import math
import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
import scipy.optimize as opt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH_DIR = r"C:\Users\fabri\.gemini\antigravity\brain\bea11f98-a77d-4dd8-aae2-6e29a5c09a40\scratch"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if SCRATCH_DIR not in sys.path:
    sys.path.insert(0, SCRATCH_DIR)

import build_v2_dataset as bvd
import exp_v3_goalkeepers as eg
import exp_v3_blind_2526 as b26
import exp_v31_surgical_fixes as sfx
from src.train_v2 import (
    DEFAULT_ENRICHED_CSV,
    DEFAULT_EXACT_PKL,
    DEFAULT_MATCHES_CSV,
    MOT_COLS,
    brier_score,
    compute_exact_motivation_features,
    fit_logit_offset_linear_grouped,
    softmax_np,
)
from src.v2_state_engine import (
    canon_team,
    devig_shin_single,
    devig_two_way,
    infer_market_lambdas,
)
from src.v3_engine import (
    BUTTAFUORI_1X2_COLS,
    BUTTAFUORI_AH_COLS,
    BUTTAFUORI_OU_COLS,
    DEFAULT_V3_BUNDLE_PATH,
    KALMAN_CFG,
    MARCO_DEFAULT_PARAMS,
    PLAYER_CFG,
    PORTFOLIO_CFG,
    TOP5_DIVS,
    ah_probs_from_diff_dist,
    bfe_it_net_odds,
    calibrate_diff_dist_to_ah_close,
    marco_predict_batch,
    marco_predict_batch_with_matrix,
    matrix_to_diff_dist,
    norm_player_name,
)

FM_M_1625 = os.path.join(SCRATCH_DIR, "fotmob_top5_matches_2016_2025.parquet")
FM_P_1625 = os.path.join(SCRATCH_DIR, "fotmob_top5_players_2016_2025.parquet")
FM_M_2526 = os.path.join(SCRATCH_DIR, "fotmob_top5_matches_2025_2026.parquet")
FM_P_2526 = os.path.join(SCRATCH_DIR, "fotmob_top5_players_2025_2026.parquet")
FM_M_2627 = os.path.join(SCRATCH_DIR, "fotmob_top5_matches_2026_2027.parquet")
FM_P_2627 = os.path.join(SCRATCH_DIR, "fotmob_top5_players_2026_2027.parquet")


def load_2627_aligned() -> pd.DataFrame:
    """Aligns data/fd_cache/2627_*.csv with fotmob_top5_matches_2026_2027.parquet."""
    con = duckdb.connect()
    df_fm = con.execute(f"SELECT * FROM '{FM_M_2627}'").df()
    con.close()
    df_fm["ht_c"] = [canon_team(t) for t in df_fm["home_team"]]
    df_fm["at_c"] = [canon_team(t) for t in df_fm["away_team"]]
    df_fm["dt"] = pd.to_datetime(df_fm["match_date"])

    fm_by_key = {}
    for r in df_fm.itertuples(index=False):
        fm_by_key.setdefault((r.division, r.ht_c, r.at_c), []).append(r)

    rows = []
    matched = 0
    fd_dir = os.path.join(BASE_DIR, "data", "fd_cache")
    for div in TOP5_DIVS:
        fp = os.path.join(fd_dir, f"2627_{div}.csv")
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="latin1", errors="replace") as f:
            for row in csv.DictReader(f):
                d_str = str(row.get("Date", "")).strip()
                if not d_str:
                    continue
                try:
                    dt_ts = pd.to_datetime(d_str, dayfirst=True)
                    gf_h = float(row.get("FTHG", ""))
                    gf_a = float(row.get("FTAG", ""))
                except Exception:
                    continue
                ht_raw = str(row.get("HomeTeam", "")).strip()
                at_raw = str(row.get("AwayTeam", "")).strip()
                ht_c = canon_team(ht_raw)
                at_c = canon_team(at_raw)

                best_fm = None
                for cand in fm_by_key.get((div, ht_c, at_c), []):
                    if abs((cand.dt - dt_ts).days) <= 4:
                        best_fm = cand
                        break
                if best_fm is not None:
                    matched += 1

                def _gf(k: str) -> float:
                    try:
                        v = float(row.get(k, ""))
                        return v if v > 1.01 else np.nan
                    except Exception:
                        return np.nan

                p_mkt = devig_shin_single(_gf("PSCH"), _gf("PSCD"), _gf("PSCA"))
                if p_mkt is None:
                    p_mkt = devig_shin_single(_gf("BFECH"), _gf("BFECD"), _gf("BFECA"))
                if p_mkt is None:
                    p_mkt = devig_shin_single(_gf("PSH"), _gf("PSD"), _gf("PSA"))
                if p_mkt is None:
                    p_mkt = devig_shin_single(_gf("BFEH"), _gf("BFED"), _gf("BFEA"))
                if p_mkt is None:
                    p_mkt = devig_shin_single(_gf("AvgCH"), _gf("AvgCD"), _gf("AvgCA"))
                if p_mkt is None:
                    p_mkt = devig_shin_single(_gf("AvgH"), _gf("AvgD"), _gf("AvgA"))

                o25, u25 = _gf("PC>2.5"), _gf("PC<2.5")
                if np.isnan(o25) or np.isnan(u25):
                    o25, u25 = _gf("BFEC>2.5"), _gf("BFEC<2.5")
                if np.isnan(o25) or np.isnan(u25):
                    o25, u25 = _gf("P>2.5"), _gf("P<2.5")
                if np.isnan(o25) or np.isnan(u25):
                    o25, u25 = _gf("AvgC>2.5"), _gf("AvgC<2.5")
                if np.isnan(o25) or np.isnan(u25):
                    o25, u25 = _gf("Avg>2.5"), _gf("Avg<2.5")
                ahh = _gf("AHCh")
                if np.isnan(ahh):
                    ahh = _gf("AHh")

                lam_mh, lam_ma = np.nan, np.nan
                if p_mkt is not None:
                    lam_mh, lam_ma = infer_market_lambdas(
                        p_mkt[0], p_mkt[1], p_mkt[2], devig_two_way(o25, u25), ahh
                    )

                rows.append({
                    "Division": div,
                    "MatchDate": dt_ts.strftime("%Y-%m-%d"),
                    "MatchDate_dt": dt_ts,
                    "HomeTeam": ht_raw,
                    "AwayTeam": at_raw,
                    "ht_c": ht_c,
                    "at_c": at_c,
                    "FTHome": gf_h,
                    "FTAway": gf_a,
                    "opta_npxg_h": float(best_fm.home_npxg) if (best_fm is not None and pd.notna(best_fm.home_npxg)) else np.nan,
                    "opta_npxg_a": float(best_fm.away_npxg) if (best_fm is not None and pd.notna(best_fm.away_npxg)) else np.nan,
                    "lam_mh": lam_mh,
                    "lam_ma": lam_ma,
                })

    df27 = pd.DataFrame(rows).sort_values(["MatchDate_dt", "Division", "HomeTeam"]).reset_index(drop=True)
    print(f"[DATA] Loaded 2026/27: {len(df27)} matches (max date: {df27['MatchDate'].max()}) | FotMob aligned: {matched}/{len(df27)}")
    return df27


def run_kalman_full_state(rows_stream: list, df27: pd.DataFrame, n_hist: int, n26: int):
    """
    Runs Layer 1 Kalman K2 + Fix 2 across ALL matches from 2013-07-01 through 2026-11-30
    and returns historical lambdas + rest/cong + LIVE production Kalman state dict!
    """
    cfg = KALMAN_CFG
    league_avg_lam = {d: 1.32 for d in TOP5_DIVS}
    league_hfa_lam = {d: 0.28 for d in TOP5_DIVS}
    league_avg_npxg = {d: 1.25 for d in TOP5_DIVS}
    team_state = {}
    team_elo = {}
    last_season = {}
    last_day = {}
    match_days = {}
    ingested_2627_keys = set()

    lh_h = np.full(n_hist, np.nan)
    la_h = np.full(n_hist, np.nan)
    lh_26 = np.full(n26, np.nan)
    la_26 = np.full(n26, np.nan)
    rest_h = np.zeros(n_hist)
    cong_h = np.zeros(n_hist)
    rest_26 = np.zeros(n26)
    cong_26 = np.zeros(n26)

    def _init_st(elo, is_prom=False):
        if is_prom:
            en = (elo - 1650.0) / 200.0 if np.isfinite(elo) else None
            ba = 0.18 * en if en is not None else cfg["prom_prior_shift"]
            return {"att": ba, "def": ba, "P_att": cfg["P_prom"], "P_def": cfg["P_prom"], "hfa": 0.0}
        en = (elo - 1650.0) / 200.0 if np.isfinite(elo) else 0.0
        return {"att": 0.18 * en, "def": 0.18 * en, "P_att": cfg["P_new"], "P_def": cfg["P_new"], "hfa": 0.0}

    def _regress_st(st, elo):
        en = (elo - 1650.0) / 200.0 if np.isfinite(elo) else 0.0
        st["att"] = 0.75 * st["att"] + 0.25 * (0.18 * en)
        st["def"] = 0.75 * st["def"] + 0.25 * (0.18 * en)
        st["P_att"] = min(max(cfg["P_new"], cfg["P_prom"]), st["P_att"] + cfg["Q_summer"])
        st["P_def"] = min(max(cfg["P_new"], cfg["P_prom"]), st["P_def"] + cfg["Q_summer"])
        st["hfa"] = cfg["summer_hfa_regress"] * st["hfa"]

    # Append 2026/27 rows cleanly onto unified stream
    full_stream = list(rows_stream)
    for r in df27.itertuples(index=False):
        full_stream.append((
            2, -1, -1, r.Division, int(r.MatchDate_dt.toordinal()), "2026/2027",
            r.ht_c, r.at_c, r.FTHome, r.FTAway, np.nan, np.nan,
            r.opta_npxg_h, r.opta_npxg_a, r.lam_mh, r.lam_ma,
        ))
        ingested_2627_keys.add((r.Division, r.MatchDate, r.ht_c, r.at_c))

    for (tag, i26, e_idx, div, day_ord, season, ht, at, gf_h, gf_a, h_elo_raw, a_elo_raw, npxg_h_raw, npxg_a_raw, lam_mh, lam_ma) in full_stream:
        h_elo = h_elo_raw if np.isfinite(h_elo_raw) else team_elo.get(ht, np.nan)
        a_elo = a_elo_raw if np.isfinite(a_elo_raw) else team_elo.get(at, np.nan)
        if np.isfinite(h_elo_raw):
            team_elo[ht] = h_elo_raw
        if np.isfinite(a_elo_raw):
            team_elo[at] = a_elo_raw

        for team, elo in ((ht, h_elo), (at, a_elo)):
            if team not in team_state:
                team_state[team] = _init_st(elo, is_prom=True)
                last_season[team] = season
                last_day[team] = day_ord
                match_days[team] = []
            else:
                gap = day_ord - last_day[team]
                if gap > 180:
                    team_state[team] = _init_st(elo if gap <= 400 else np.nan, is_prom=True)
                    last_season[team] = season
                elif last_season[team] != season:
                    _regress_st(team_state[team], elo if np.isfinite(elo) else 1650.0)
                    last_season[team] = season
                else:
                    st = team_state[team]
                    extra_q = cfg["Q_break"] if gap >= 18 else 0.0
                    st["P_att"] = min(cfg["P_new"], st["P_att"] + cfg["Q_match"] + extra_q)
                    st["P_def"] = min(cfg["P_new"], st["P_def"] + cfg["Q_match"] + extra_q)
                last_day[team] = day_ord

        sh = team_state[ht]
        sa = team_state[at]
        mu = math.log(max(0.5, league_avg_lam[div]))
        hfa_eff = league_hfa_lam[div] + sh["hfa"]
        lh = math.exp(max(-1.5, min(1.8, mu + 0.5 * hfa_eff + sh["att"] - sa["def"])))
        la = math.exp(max(-1.5, min(1.8, mu - 0.5 * hfa_eff + sa["att"] - sh["def"])))

        hd = match_days[ht]
        ad = match_days[at]
        r_diff = (min(14.0, float(day_ord - hd[-1])) if hd else 7.0) - (min(14.0, float(day_ord - ad[-1])) if ad else 7.0)
        c_diff = float(sum(1 for d_ in hd if 0 < (day_ord - d_) <= 14)) - float(sum(1 for d_ in ad if 0 < (day_ord - d_) <= 14))

        if e_idx >= 0:
            lh_h[e_idx] = lh
            la_h[e_idx] = la
            rest_h[e_idx] = r_diff
            cong_h[e_idx] = c_diff
        elif tag == 1:
            lh_26[i26] = lh
            la_26[i26] = la
            rest_26[i26] = r_diff
            cong_26[i26] = c_diff

        if np.isnan(gf_h) or np.isnan(gf_a):
            continue

        match_days[ht].append(day_ord)
        match_days[at].append(day_ord)
        if len(match_days[ht]) > 25:
            match_days[ht] = match_days[ht][-20:]
        if len(match_days[at]) > 25:
            match_days[at] = match_days[at][-20:]

        npxg_h = npxg_h_raw if np.isfinite(npxg_h_raw) else min(3.5, 0.55 * gf_h + 0.45 * league_avg_npxg[div])
        npxg_a = npxg_a_raw if np.isfinite(npxg_a_raw) else min(3.5, 0.55 * gf_a + 0.45 * league_avg_npxg[div])
        league_avg_npxg[div] = 0.996 * league_avg_npxg[div] + 0.004 * (0.5 * (npxg_h + npxg_a))

        if np.isfinite(lam_mh) and np.isfinite(lam_ma):
            league_avg_lam[div] = 0.996 * league_avg_lam[div] + 0.004 * (0.5 * (lam_mh + lam_ma))
            err_mf_h = max(-1.5, min(1.5, math.log(lam_mh) - math.log(lh)))
            err_mf_a = max(-1.5, min(1.5, math.log(lam_ma) - math.log(la)))
            hfa_surp = max(-0.8, min(0.8, err_mf_h - err_mf_a))
            league_hfa_lam[div] = max(0.05, min(0.50, league_hfa_lam[div] + cfg["lg_hfa_alpha"] * hfa_surp))
            sh["hfa"] = (1.0 - cfg["team_hfa_decay"]) * sh["hfa"] + cfg["team_hfa_lr"] * hfa_surp

            S_h = sh["P_att"] + sa["P_def"] + cfg["R_pin"]
            S_a = sa["P_att"] + sh["P_def"] + cfg["R_pin"]
            K_att_h, K_def_a = sh["P_att"] / S_h, sa["P_def"] / S_h
            K_att_a, K_def_h = sa["P_att"] / S_a, sh["P_def"] / S_a
            err_xg_h = max(-2.5, min(2.5, 1.06 * npxg_h - lh))
            err_xg_a = max(-2.5, min(2.5, 1.06 * npxg_a - la))

            sh["att"] = (1.0 - cfg["decay"]) * sh["att"] + K_att_h * err_mf_h + (cfg["field_k_ratio"] * K_att_h) * err_xg_h
            sa["def"] = (1.0 - cfg["decay"]) * sa["def"] - K_def_a * err_mf_h - (cfg["field_k_ratio"] * K_def_a) * err_xg_h
            sa["att"] = (1.0 - cfg["decay"]) * sa["att"] + K_att_a * err_mf_a + (cfg["field_k_ratio"] * K_att_a) * err_xg_a
            sh["def"] = (1.0 - cfg["decay"]) * sh["def"] - K_def_h * err_mf_a - (cfg["field_k_ratio"] * K_def_h) * err_xg_a

            sh["P_att"] = max(0.02, (1.0 - K_att_h) * sh["P_att"])
            sa["P_def"] = max(0.02, (1.0 - K_def_a) * sa["P_def"])
            sa["P_att"] = max(0.02, (1.0 - K_att_a) * sa["P_att"])
            sh["P_def"] = max(0.02, (1.0 - K_def_h) * sh["P_def"])

    kal_bundle = {
        "team_state": team_state,
        "team_elo": team_elo,
        "last_season": last_season,
        "last_day": last_day,
        "match_days": {k: v[-20:] for k, v in match_days.items()},
        "league_avg_lam": league_avg_lam,
        "league_hfa_lam": league_hfa_lam,
        "league_avg_npxg": league_avg_npxg,
        "ingested_match_keys": ingested_2627_keys,
    }
    return lh_h, la_h, lh_26, la_26, rest_h, cong_h, rest_26, cong_26, kal_bundle


def run_players_full_state(df26: pd.DataFrame, enr_key_to_idx: dict, n_hist: int):
    """
    Runs continuous Layer 2 GK Empirical Bayes (M0=80, HL=inf) + 10-Outfield Delta XI (NO seasonal reset)
    across 2016/17 -> 2026-11-30 and returns historical features + LIVE production states!
    """
    cfg = PLAYER_CFG

    # --- PART A: Goalkeepers (2016-2025 from Opta-aligned table + 2025/26 + 2026/27 from FotMob shotmap) ---
    df_gk_hist = eg.build_aligned_gk_table()
    con = duckdb.connect()
    q_gk_fm = """
        SELECT fotmob_match_id, division AS Division, match_date AS MatchDate,
               home_team AS HomeTeam, away_team AS AwayTeam,
               home_gk_id, home_gk_name, home_gk_npxgot_faced AS home_gk_npxgot, home_gk_np_goals AS home_gk_npg,
               home_gk_sub_id, home_gk_sub_name, home_gk_sub_npxgot_faced AS home_gk_sub_npxgot, home_gk_sub_np_goals AS home_gk_sub_npg,
               away_gk_id, away_gk_name, away_gk_npxgot_faced AS away_gk_npxgot, away_gk_np_goals AS away_gk_npg,
               away_gk_sub_id, away_gk_sub_name, away_gk_sub_npxgot_faced AS away_gk_sub_npxgot, away_gk_sub_np_goals AS away_gk_sub_npg
        FROM '{path}'
    """
    df_gk_27 = con.execute(q_gk_fm.format(path=FM_M_2627)).df()
    df_gk_27["MatchDate_dt"] = pd.to_datetime(df_gk_27["MatchDate"])

    gk_cols = [
        "Division", "MatchDate", "MatchDate_dt", "HomeTeam", "AwayTeam",
        "home_gk_id", "home_gk_name", "home_gk_npxgot", "home_gk_npg",
        "home_gk_sub_id", "home_gk_sub_name", "home_gk_sub_npxgot", "home_gk_sub_npg",
        "away_gk_id", "away_gk_name", "away_gk_npxgot", "away_gk_npg",
        "away_gk_sub_id", "away_gk_sub_name", "away_gk_sub_npxgot", "away_gk_sub_npg",
    ]
    for col in ("home_gk_name", "home_gk_sub_name", "away_gk_name", "away_gk_sub_name"):
        if col not in df_gk_hist.columns:
            df_gk_hist[col] = None

    df_gh = df_gk_hist[gk_cols].copy()
    df_gh["tag"] = 0
    df_gh["idx26"] = -1

    df_g26 = df26[gk_cols].copy()
    df_g26["tag"] = 1
    df_g26["idx26"] = np.arange(len(df26))

    df_g27 = df_gk_27[gk_cols].copy()
    df_g27["tag"] = 2
    df_g27["idx26"] = -1

    df_gk_all = pd.concat([df_gh, df_g26, df_g27], ignore_index=True).sort_values(["MatchDate_dt", "Division"]).reset_index(drop=True)

    M0_gk = cfg["M0_gk"]
    gk_state = {}
    gk_name_to_id = {}
    lg_E = 500.0
    lg_G = 500.0 * cfg["r0_gk"]
    gk_h_hist = np.zeros(n_hist)
    gk_a_hist = np.zeros(n_hist)
    gk_h_26 = np.zeros(len(df26))
    gk_a_26 = np.zeros(len(df26))

    def _upd_gk(gk_id, gk_name, E_obs, G_obs, is_start=True):
        if gk_id is None or pd.isna(gk_id):
            return
        gid = int(gk_id)
        if gk_name and pd.notna(gk_name):
            gk_name_to_id[norm_player_name(str(gk_name))] = gid
        if pd.isna(E_obs) or pd.isna(G_obs):
            return
        if gid not in gk_state:
            gk_state[gid] = [float(E_obs), float(G_obs), 1 if is_start else 0]
        else:
            gk_state[gid][0] += float(E_obs)
            gk_state[gid][1] += float(G_obs)
            if is_start:
                gk_state[gid][2] += 1

    for r in df_gk_all.itertuples(index=False):
        r_lg = lg_G / max(1.0, lg_E)
        d_h, d_a = 0.0, 0.0
        if pd.notna(r.home_gk_id):
            st = gk_state.get(int(r.home_gk_id))
            Eh, Gh = (st[0], st[1]) if st is not None else (0.0, 0.0)
            r_hat = (Gh + M0_gk * r_lg) / (Eh + M0_gk)
            d_h = math.log(max(0.5, min(2.0, r_hat / r_lg)))
        if pd.notna(r.away_gk_id):
            st = gk_state.get(int(r.away_gk_id))
            Ea, Ga = (st[0], st[1]) if st is not None else (0.0, 0.0)
            r_hat = (Ga + M0_gk * r_lg) / (Ea + M0_gk)
            d_a = math.log(max(0.5, min(2.0, r_hat / r_lg)))

        if r.tag == 1:
            gk_h_26[r.idx26] = d_h
            gk_a_26[r.idx26] = d_a
        elif r.tag == 0:
            e_idx = enr_key_to_idx.get((r.Division, r.MatchDate, r.HomeTeam, r.AwayTeam), -1)
            if e_idx >= 0:
                gk_h_hist[e_idx] = d_h
                gk_a_hist[e_idx] = d_a

        _upd_gk(r.home_gk_id, r.home_gk_name, r.home_gk_npxgot, r.home_gk_npg, True)
        _upd_gk(r.home_gk_sub_id, r.home_gk_sub_name, r.home_gk_sub_npxgot, r.home_gk_sub_npg, False)
        _upd_gk(r.away_gk_id, r.away_gk_name, r.away_gk_npxgot, r.away_gk_npg, True)
        _upd_gk(r.away_gk_sub_id, r.away_gk_sub_name, r.away_gk_sub_npxgot, r.away_gk_sub_npg, False)
        for E_v, G_v in ((r.home_gk_npxgot, r.home_gk_npg), (r.away_gk_npxgot, r.away_gk_npg)):
            if pd.notna(E_v) and pd.notna(G_v):
                lg_E += float(E_v)
                lg_G += float(G_v)

    # Also populate GK name map from FM_M_1625 so older GKs have clean name lookup too
    df_gk_names_1625 = con.execute(
        f"SELECT home_gk_id, home_gk_name, away_gk_id, away_gk_name FROM '{FM_M_1625}'"
    ).df()
    for r in df_gk_names_1625.itertuples(index=False):
        if pd.notna(r.home_gk_id) and r.home_gk_name:
            gk_name_to_id.setdefault(norm_player_name(str(r.home_gk_name)), int(r.home_gk_id))
        if pd.notna(r.away_gk_id) and r.away_gk_name:
            gk_name_to_id.setdefault(norm_player_name(str(r.away_gk_name)), int(r.away_gk_id))

    # --- PART B: 10 Outfield Delta XI (2016 -> 2026-11-30, NO seasonal reset) ---
    q_m = "SELECT fotmob_match_id, division, season, match_date, home_team, away_team FROM '{path}'"
    df_fm = pd.concat([
        con.execute(q_m.format(path=FM_M_1625)).df(),
        con.execute(q_m.format(path=FM_M_2526)).df(),
        con.execute(q_m.format(path=FM_M_2627)).df(),
    ], ignore_index=True).sort_values(["match_date", "division", "fotmob_match_id"]).reset_index(drop=True)

    q_pl = """
        SELECT fotmob_match_id, side, player_id, player_name, is_starter,
               COALESCE(minutes, 0.0) AS minutes, rating,
               COALESCE(goals, 0.0) AS goals, COALESCE(assists, 0.0) AS assists,
               COALESCE(chances_created, 0.0) AS cc, COALESCE(passes_final_third, 0.0) AS pft,
               COALESCE(touches_opp_box, 0.0) AS box, COALESCE(defensive_actions, 0.0) AS def_act
        FROM '{path}' WHERE is_gk = 0
    """
    df_pl = pd.concat([
        con.execute(q_pl.format(path=FM_P_1625)).df(),
        con.execute(q_pl.format(path=FM_P_2526)).df(),
        con.execute(q_pl.format(path=FM_P_2627)).df(),
    ], ignore_index=True)
    con.close()

    df_fm["ht_c"] = [canon_team(t) for t in df_fm["home_team"]]
    df_fm["at_c"] = [canon_team(t) for t in df_fm["away_team"]]
    df_fm["dt"] = pd.to_datetime(df_fm["match_date"])

    enr_by_key = {}
    for (div, mdt, ht, at), e_idx in enr_key_to_idx.items():
        enr_by_key.setdefault((div, canon_team(ht), canon_team(at)), []).append((pd.Timestamp(mdt), e_idx))
    mid_to_idx26 = {int(r.fotmob_match_id): i for i, r in enumerate(df26.itertuples(index=False)) if r.fotmob_match_id > 0}

    mids_pl = df_pl["fotmob_match_id"].values
    order = np.argsort(mids_pl, kind="mergesort")
    mids_s = mids_pl[order]
    uniq_mids, start_idx, counts = np.unique(mids_s, return_index=True, return_counts=True)
    mid_to_slice = {int(m): (int(s), int(s + c)) for m, s, c in zip(uniq_mids, start_idx, counts)}

    sides_s = (df_pl["side"].values == "home")[order]
    pids_s = df_pl["player_id"].values[order]
    pnames_s = df_pl["player_name"].values[order]
    st_s = df_pl["is_starter"].values[order]
    mins_s = df_pl["minutes"].values.astype(np.float64)[order]
    rat_s = df_pl["rating"].values.astype(np.float64)[order]
    off_s = (
        0.30 * df_pl["cc"].values
        + 0.12 * df_pl["box"].values
        + 0.04 * df_pl["pft"].values
        + 0.45 * df_pl["goals"].values
        + 0.35 * df_pl["assists"].values
    )[order]
    def_s = df_pl["def_act"].values.astype(np.float64)[order]

    p_state = {}
    outfield_name_to_id = {}
    team_xi = {}
    gamma = cfg["gamma_outfield"]
    M0_OFF = cfg["M0_off"]
    M0_RAT = cfg["M0_rat"]
    PRIOR_OFF = cfg["prior_off_per90"]
    PRIOR_RAT = cfg["prior_rat"]
    PRIOR_DEF = cfg["prior_def_per90"]
    MIN_G = cfg["min_team_games"]

    keys = ["d_off_h", "d_off_a", "d_rat_h", "d_rat_a", "d_def_h", "d_def_a", "d_exp_h", "d_exp_a"]
    out_hist = {k: np.zeros(n_hist) for k in keys}
    out_26 = {k: np.zeros(len(df26)) for k in keys}
    ingested_2627_mids = set()

    def _get_pr(pid, day_ord):
        st = p_state.get(pid)
        if st is None:
            return PRIOR_OFF, PRIOR_RAT, PRIOR_DEF, 0.0
        w = math.exp(-gamma * max(0, day_ord - st[6]))
        em = st[0] * w
        eoff = st[1] * w
        erm = st[2] * w
        erat = st[3] * w
        edef = st[4] * w
        return (
            (eoff + (M0_OFF / 90.0) * PRIOR_OFF) / ((em + M0_OFF) / 90.0),
            (erat + M0_RAT * PRIOR_RAT) / (erm + M0_RAT),
            (edef + (M0_OFF / 90.0) * PRIOR_DEF) / ((em + M0_OFF) / 90.0),
            math.log1p(st[5] / 15.0),
        )

    for row in df_fm.itertuples(index=False):
        mid = int(row.fotmob_match_id)
        if row.season == "2026/2027":
            ingested_2627_mids.add(mid)
        sl = mid_to_slice.get(mid)
        if sl is None:
            continue
        i0, i1 = sl
        day_ord = int(row.dt.toordinal())

        h_off = h_rat = h_def = h_exp = 0.0
        h_cnt = 0
        a_off = a_rat = a_def = a_exp = 0.0
        a_cnt = 0
        for ip in range(i0, i1):
            if st_s[ip] != 1:
                continue
            o90, r_eb, d90, ex = _get_pr(int(pids_s[ip]), day_ord)
            if sides_s[ip]:
                h_off += o90
                h_rat += r_eb
                h_def += d90
                h_exp += ex
                h_cnt += 1
            else:
                a_off += o90
                a_rat += r_eb
                a_def += d90
                a_exp += ex
                a_cnt += 1

        if h_cnt >= 8 and a_cnt >= 8:
            h_off *= (10.0 / h_cnt)
            h_rat /= h_cnt
            h_def *= (10.0 / h_cnt)
            h_exp /= h_cnt
            a_off *= (10.0 / a_cnt)
            a_rat /= a_cnt
            a_def *= (10.0 / a_cnt)
            a_exp /= a_cnt

            th = team_xi.get(row.ht_c)
            ta = team_xi.get(row.at_c)
            if th is not None and th[4] >= MIN_G:
                dh = (h_off - th[0], h_rat - th[1], h_def - th[2], h_exp - th[3])
            else:
                dh = (0.0, 0.0, 0.0, 0.0)
            if ta is not None and ta[4] >= MIN_G:
                da = (a_off - ta[0], a_rat - ta[1], a_def - ta[2], a_exp - ta[3])
            else:
                da = (0.0, 0.0, 0.0, 0.0)

            i26 = mid_to_idx26.get(mid, -1)
            if i26 >= 0:
                out_26["d_off_h"][i26], out_26["d_rat_h"][i26], out_26["d_def_h"][i26], out_26["d_exp_h"][i26] = dh
                out_26["d_off_a"][i26], out_26["d_rat_a"][i26], out_26["d_def_a"][i26], out_26["d_exp_a"][i26] = da
            elif row.season != "2026/2027":
                e_idx = -1
                for cdt, ce in enr_by_key.get((row.division, row.ht_c, row.at_c), []):
                    if abs((cdt - row.dt).days) <= 7:
                        e_idx = ce
                        break
                if e_idx >= 0:
                    out_hist["d_off_h"][e_idx], out_hist["d_rat_h"][e_idx], out_hist["d_def_h"][e_idx], out_hist["d_exp_h"][e_idx] = dh
                    out_hist["d_off_a"][e_idx], out_hist["d_rat_a"][e_idx], out_hist["d_def_a"][e_idx], out_hist["d_exp_a"][e_idx] = da

            for tc, ox, rx, dx, ex in ((row.ht_c, h_off, h_rat, h_def, h_exp), (row.at_c, a_off, a_rat, a_def, a_exp)):
                prev = team_xi.get(tc)
                if prev is None or prev[4] == 0:
                    team_xi[tc] = [ox, rx, dx, ex, 1, row.season]
                else:
                    a_e = 0.18 if prev[4] >= 4 else (1.0 / (prev[4] + 1))
                    prev[0] = (1.0 - a_e) * prev[0] + a_e * ox
                    prev[1] = (1.0 - a_e) * prev[1] + a_e * rx
                    prev[2] = (1.0 - a_e) * prev[2] + a_e * dx
                    prev[3] = (1.0 - a_e) * prev[3] + a_e * ex
                    prev[4] += 1
                    prev[5] = row.season

        for ip in range(i0, i1):
            pid = int(pids_s[ip])
            pn = pnames_s[ip]
            if pn and pd.notna(pn):
                outfield_name_to_id[norm_player_name(str(pn))] = pid
            m = mins_s[ip]
            if m <= 0.0:
                continue
            st = p_state.get(pid)
            r_v = rat_s[ip]
            has_r = (not np.isnan(r_v)) and r_v > 0.0
            if st is None:
                p_state[pid] = [m, off_s[ip], m if has_r else 0.0, (m * r_v) if has_r else 0.0, def_s[ip], 1 if st_s[ip] == 1 else 0, day_ord]
            else:
                w = math.exp(-gamma * max(0, day_ord - st[6]))
                st[0] = st[0] * w + m
                st[1] = st[1] * w + off_s[ip]
                st[2] = st[2] * w + (m if has_r else 0.0)
                st[3] = st[3] * w + ((m * r_v) if has_r else 0.0)
                st[4] = st[4] * w + def_s[ip]
                if st_s[ip] == 1:
                    st[5] += 1
                st[6] = day_ord

    cutoff_ord = datetime(2021, 1, 1).toordinal()
    pruned_outfield = {pid: st for pid, st in p_state.items() if st[6] >= cutoff_ord}
    pruned_outfield_names = {k: v for k, v in outfield_name_to_id.items() if v in pruned_outfield}

    players_state = {
        "gk_state": gk_state,
        "gk_name_to_id": gk_name_to_id,
        "lg_E": lg_E,
        "lg_G": lg_G,
        "outfield_state": pruned_outfield,
        "outfield_name_to_id": pruned_outfield_names,
        "team_xi": team_xi,
        "ingested_fotmob_ids": ingested_2627_mids,
    }
    return gk_h_hist, gk_a_hist, gk_h_26, gk_a_26, out_hist, out_26, players_state


def build_causal_xt_and_rotation_full(df26: pd.DataFrame, enr_key_to_idx: dict, n_hist: int):
    """
    Strictly causal (t' < t) FREE Non-Shot xT Proxy & Lineup Continuity (Turnover) across 2016 -> 2026/27.
    Uses FotMob player logs ALREADY on disk (passes_final_third, touches_opp_box, chances_created, xa, is_starter).
    """
    from collections import defaultdict
    con = duckdb.connect()
    q_m = """
        SELECT fotmob_match_id, division, season, SUBSTR(CAST(match_date AS VARCHAR), 1, 10) AS match_date,
               home_team, away_team
        FROM '{path}'
    """
    df_m = pd.concat([
        con.execute(q_m.format(path=FM_M_1625)).df(),
        con.execute(q_m.format(path=FM_M_2526)).df(),
        con.execute(q_m.format(path=FM_M_2627)).df(),
    ], ignore_index=True)
    df_m = df_m.drop_duplicates(subset=["fotmob_match_id"]).sort_values(["match_date", "fotmob_match_id"]).reset_index(drop=True)

    q_p = """
        SELECT fotmob_match_id, side, player_id, is_starter,
               COALESCE(passes_final_third, 0.0) AS pf3,
               COALESCE(touches_opp_box, 0.0) AS tob,
               COALESCE(chances_created, 0.0) AS cc,
               COALESCE(xa, 0.0) AS xa
        FROM '{path}'
    """
    df_p = pd.concat([
        con.execute(q_p.format(path=FM_P_1625)).df(),
        con.execute(q_p.format(path=FM_P_2526)).df(),
        con.execute(q_p.format(path=FM_P_2627)).df(),
    ], ignore_index=True)
    con.close()

    df_p["xt_p"] = 0.012 * df_p["pf3"] + 0.025 * df_p["tob"] + 0.070 * df_p["cc"] + 0.450 * df_p["xa"]
    by_m = defaultdict(lambda: {"home": [], "away": []})
    for r in df_p.itertuples(index=False):
        side = "home" if str(r.side).lower().startswith("h") else "away"
        by_m[int(r.fotmob_match_id)][side].append((int(r.player_id), int(r.is_starter or 0), float(r.xt_p)))

    enr_by_key = {}
    for (div, mdt, ht, at), e_idx in enr_key_to_idx.items():
        enr_by_key.setdefault((div, canon_team(ht), canon_team(at)), []).append((pd.Timestamp(mdt), e_idx))
    mid_to_idx26 = {int(r.fotmob_match_id): i for i, r in enumerate(df26.itertuples(index=False)) if r.fotmob_match_id > 0}

    a_xt = float(PORTFOLIO_CFG["xt_alpha"])
    a_sr = float(PORTFOLIO_CFG["rot_alpha"])
    t_xt = {}  # team_c -> [xt_for, xt_ag, n_games]
    t_sr = {}  # team_c -> {player_id: ema_start_rate}

    xt_hist = {"xt_f_h": np.full(n_hist, 1.80), "xt_a_h": np.full(n_hist, 1.80),
               "xt_f_a": np.full(n_hist, 1.80), "xt_a_a": np.full(n_hist, 1.80),
               "rot_h": np.full(n_hist, 0.65), "rot_a": np.full(n_hist, 0.65)}
    xt_26 = {"xt_f_h": np.full(len(df26), 1.80), "xt_a_h": np.full(len(df26), 1.80),
             "xt_f_a": np.full(len(df26), 1.80), "xt_a_a": np.full(len(df26), 1.80),
             "rot_h": np.full(len(df26), 0.65), "rot_a": np.full(len(df26), 0.65)}

    for r in df_m.itertuples(index=False):
        mid = int(r.fotmob_match_id)
        ps = by_m.get(mid)
        if not ps or not ps["home"] or not ps["away"]:
            continue
        xi_h = [x[0] for x in ps["home"] if x[1] == 1]
        xi_a = [x[0] for x in ps["away"] if x[1] == 1]
        if len(xi_h) < 9 or len(xi_a) < 9:
            continue
        hc = canon_team(r.home_team)
        ac = canon_team(r.away_team)
        dt_ts = pd.Timestamp(r.match_date)

        # 1) Record strictly causal pre-match features
        if hc in t_xt and ac in t_xt and t_xt[hc][2] >= 4 and t_xt[ac][2] >= 4:
            sr_h = float(np.mean([t_sr.get(hc, {}).get(pid, 0.0) for pid in xi_h]))
            sr_a = float(np.mean([t_sr.get(ac, {}).get(pid, 0.0) for pid in xi_a]))
            vals = (t_xt[hc][0], t_xt[hc][1], t_xt[ac][0], t_xt[ac][1], sr_h, sr_a)
            i26 = mid_to_idx26.get(mid, -1)
            if i26 >= 0:
                xt_26["xt_f_h"][i26], xt_26["xt_a_h"][i26], xt_26["xt_f_a"][i26], xt_26["xt_a_a"][i26], xt_26["rot_h"][i26], xt_26["rot_a"][i26] = vals
            elif r.season != "2026/2027":
                e_idx = -1
                for cdt, ce in enr_by_key.get((r.division, hc, ac), []):
                    if abs((cdt - dt_ts).days) <= 7:
                        e_idx = ce
                        break
                if e_idx >= 0:
                    xt_hist["xt_f_h"][e_idx], xt_hist["xt_a_h"][e_idx], xt_hist["xt_f_a"][e_idx], xt_hist["xt_a_a"][e_idx], xt_hist["rot_h"][e_idx], xt_hist["rot_a"][e_idx] = vals

        # 2) Update causal EMA states
        xf_h = sum(x[2] for x in ps["home"])
        xf_a = sum(x[2] for x in ps["away"])
        for tc, xf, xa_, plist, xi_set in (
            (hc, xf_h, xf_a, ps["home"], set(xi_h)),
            (ac, xf_a, xf_h, ps["away"], set(xi_a)),
        ):
            if tc not in t_xt:
                t_xt[tc] = [float(xf), float(xa_), 1]
            else:
                n_g = int(t_xt[tc][2])
                a_e = max(a_xt, 1.0 / (n_g + 1))
                t_xt[tc][0] = (1.0 - a_e) * t_xt[tc][0] + a_e * float(xf)
                t_xt[tc][1] = (1.0 - a_e) * t_xt[tc][1] + a_e * float(xa_)
                t_xt[tc][2] = n_g + 1
            tsr = t_sr.setdefault(tc, {})
            all_k = set(tsr.keys()) | {x[0] for x in plist}
            for pid in all_k:
                tsr[pid] = (1.0 - a_sr) * float(tsr.get(pid, 0.0)) + a_sr * (1.0 if pid in xi_set else 0.0)

    # Prune tiny stale player start-rates (< 0.01) to keep bundle super compact
    pruned_sr = {tc: {pid: round(v, 4) for pid, v in d.items() if v >= 0.01} for tc, d in t_sr.items()}
    return xt_hist, xt_26, t_xt, pruned_sr


def load_training_odds_map() -> dict:
    """Loads IT ADM + Betfair IT NET odds for 2019-2026 to fit Layer 5 Buttafuori."""
    mp = {}

    def _ingest(fp: str, pre: str, lg: str):
        if not os.path.exists(fp):
            return
        with open(fp, "r", encoding="latin1", errors="replace") as f:
            for row in csv.DictReader(f):
                try:
                    dt_iso = pd.to_datetime(str(row.get("Date", "")).strip(), dayfirst=True).strftime("%Y-%m-%d")
                except Exception:
                    continue
                key = (lg, dt_iso, canon_team(row.get("HomeTeam", "")), canon_team(row.get("AwayTeam", "")))

                def gf(k):
                    try:
                        x = float(row.get(k, ""))
                        return x if x > 1.01 else np.nan
                    except Exception:
                        return np.nan

                po = devig_shin_single(gf("PSH"), gf("PSD"), gf("PSA"))
                if po is None:
                    po = devig_shin_single(gf("BFEH"), gf("BFED"), gf("BFEA"))
                pc = devig_shin_single(gf("PSCH"), gf("PSCD"), gf("PSCA"))
                if pc is None:
                    pc = devig_shin_single(gf("BFECH"), gf("BFECD"), gf("BFECA"))

                bfe_h = bfe_it_net_odds(gf("BFEH")) or np.nan
                bfe_d = bfe_it_net_odds(gf("BFED")) or np.nan
                bfe_a = bfe_it_net_odds(gf("BFEA")) or np.nan

                if pre == "2526":
                    q_it = (
                        np.nanmax([gf("B365H"), gf("BFH"), gf("BWH"), gf("IWH"), gf("WHH"), gf("VCH"), gf("MaxH"), bfe_h]),
                        np.nanmax([gf("B365D"), gf("BFD"), gf("BWD"), gf("IWD"), gf("WHD"), gf("VCD"), gf("MaxD"), bfe_d]),
                        np.nanmax([gf("B365A"), gf("BFA"), gf("BWA"), gf("IWA"), gf("WHA"), gf("VCA"), gf("MaxA"), bfe_a]),
                    )
                else:
                    q_it = (
                        np.nanmax([gf("B365H"), gf("BFH"), gf("BWH"), gf("IWH"), gf("WHH"), gf("VCH"), gf("AvgH"), bfe_h]),
                        np.nanmax([gf("B365D"), gf("BFD"), gf("BWD"), gf("IWD"), gf("WHD"), gf("VCD"), gf("AvgD"), bfe_d]),
                        np.nanmax([gf("B365A"), gf("BFA"), gf("BWA"), gf("IWA"), gf("WHA"), gf("VCA"), gf("AvgA"), bfe_a]),
                    )

                po_op = devig_two_way(gf("P>2.5"), gf("P<2.5"))
                if po_op is None or not np.isfinite(po_op):
                    po_op = devig_two_way(gf("BFE>2.5"), gf("BFE<2.5"))
                po_cl = devig_two_way(gf("PC>2.5"), gf("PC<2.5"))
                if po_cl is None or not np.isfinite(po_cl):
                    po_cl = devig_two_way(gf("BFEC>2.5"), gf("BFEC<2.5"))

                bfe_o = bfe_it_net_odds(gf("BFE>2.5")) or np.nan
                bfe_u = bfe_it_net_odds(gf("BFE<2.5")) or np.nan
                if pre == "2526":
                    qo_it = np.nanmax([gf("Max>2.5"), gf("B365>2.5"), bfe_o])
                    qu_it = np.nanmax([gf("Max<2.5"), gf("B365<2.5"), bfe_u])
                else:
                    qo_it = np.nanmax([gf("B365>2.5"), gf("Avg>2.5"), bfe_o])
                    qu_it = np.nanmax([gf("B365<2.5"), gf("Avg<2.5"), bfe_u])

                def gf_signed(k):
                    try:
                        x = float(row.get(k, ""))
                        return x if np.isfinite(x) else np.nan
                    except Exception:
                        return np.nan

                ahh = gf_signed("AHh")
                ah_b365_h, ah_b365_a = gf("B365AHH"), gf("B365AHA")
                ahch = gf_signed("AHCh")
                ah_cl_h, ah_cl_a = gf("PCAHH"), gf("PCAHA")
                if np.isnan(ah_cl_h) or np.isnan(ah_cl_a):
                    ah_cl_h, ah_cl_a = gf("BFECAHH"), gf("BFECAHA")
                if np.isnan(ah_cl_h) or np.isnan(ah_cl_a):
                    ah_cl_h, ah_cl_a = gf("AvgCAHH"), gf("AvgCAHA")
                ah_op_h, ah_op_a = gf("PAHH"), gf("PAHA")
                if np.isnan(ah_op_h) or np.isnan(ah_op_a):
                    ah_op_h, ah_op_a = gf("AvgAHH"), gf("AvgAHA")

                mp[key] = {
                    "po": po, "pc": pc, "q_it": q_it,
                    "po_op": po_op, "po_cl": po_cl, "qou_it": (qo_it, qu_it),
                    "ahh": ahh, "ah_b365": (ah_b365_h, ah_b365_a),
                    "ah_op": (ah_op_h, ah_op_a),
                    "ahch": ahch, "ah_cl": (ah_cl_h, ah_cl_a),
                }

    fd_top5 = os.path.join(SCRATCH_DIR, "fd_top5")
    if os.path.isdir(fd_top5):
        for fn in sorted(os.listdir(fd_top5)):
            if fn.endswith(".csv") and "_" in fn:
                pre, lg = fn[:-4].split("_", 1)
                if lg in TOP5_DIVS:
                    _ingest(os.path.join(fd_top5, fn), pre, lg)
    for pre in ("2425", "2526"):
        for lg in TOP5_DIVS:
            _ingest(os.path.join(BASE_DIR, "data", "fd_cache", f"{pre}_{lg}.csv"), pre, lg)
    return mp


def main():
    t0 = time.time()
    print("=" * 88)
    print("  DEEPPITCH v3 — PRODUCTION TRAINING & BUNDLE EXPORT (2013 -> 2026-11-30)")
    print("=" * 88)

    # 1. Load historical & 2025/26 & 2026/27 datasets
    df_hist = pd.read_pickle(DEFAULT_EXACT_PKL)
    df_enr_hist = pd.read_csv(
        DEFAULT_ENRICHED_CSV,
        usecols=["Division", "MatchDate", "HomeTeam", "AwayTeam", "gol_casa", "gol_trasferta", "giornata_stagione"],
    )
    df_mot_hist = compute_exact_motivation_features(df_enr_hist)
    n_hist = len(df_hist)
    s2 = int(0.90 * n_hist)  # 14641
    y_hist = df_hist["risultato_1X2"].map({"1": 0, "X": 1, "2": 2}).values
    y_oh_hist = np.eye(3)[y_hist]
    gh_hist = df_enr_hist["gol_casa"].values.astype(np.float64)
    ga_hist = df_enr_hist["gol_trasferta"].values.astype(np.float64)
    enr_key_to_idx = {
        (r.Division, r.MatchDate, r.HomeTeam, r.AwayTeam): idx
        for idx, r in enumerate(df_enr_hist.itertuples(index=False))
    }

    df26 = b26.load_2526_aligned()
    n26 = len(df26)
    y26 = np.where(df26["FTHome"] > df26["FTAway"], 0, np.where(df26["FTHome"] == df26["FTAway"], 1, 2))
    y26_oh = np.eye(3)[y26]
    gh_26 = df26["FTHome"].values.astype(np.float64)
    ga_26 = df26["FTAway"].values.astype(np.float64)
    df_mot26 = sfx.compute_mot_26(df26)

    gp26 = {}
    md26 = np.zeros(n26)
    for i, r in enumerate(df26.itertuples(index=False)):
        g1 = gp26.get((r.Division, r.HomeTeam), 0) + 1
        g2 = gp26.get((r.Division, r.AwayTeam), 0) + 1
        md26[i] = 0.5 * (g1 + g2)
        gp26[(r.Division, r.HomeTeam)] = g1
        gp26[(r.Division, r.AwayTeam)] = g2

    df27 = load_2627_aligned()

    # 2. Layer 1: Kalman K2 + Fix 2 across 2013 -> 2026-11-30
    print("\n[1/5] Running Layer 1 (Kalman K2 + Fix 2) across 2013 -> 2026-11-30...")
    rows_stream = sfx.build_unified_match_stream(df26, df_enr_hist)
    lh_h, la_h, lh_26, la_26, rest_h, cong_h, rest_26, cong_26, kal_bundle = run_kalman_full_state(
        rows_stream, df27, n_hist, n26
    )
    print(f"    Teams indexed: {len(kal_bundle['team_state'])} | Dynamic League HFA (26/27):")
    for d in TOP5_DIVS:
        print(f"      {d}: avg_lam={kal_bundle['league_avg_lam'][d]:.3f} | league_hfa={kal_bundle['league_hfa_lam'][d]:.3f}")

    # 3. Layer 2: Goalkeepers + Outfield Delta XI across 2016 -> 2026-11-30
    print("\n[2/5] Running Layer 2 (GK npxGOT + Outfield Delta XI) across 2016 -> 2026-11-30...")
    gk_h_hist, gk_a_hist, gk_h_26, gk_a_26, out_hist, out_26, players_state = run_players_full_state(
        df26, enr_key_to_idx, n_hist
    )
    b_gk = PLAYER_CFG["b_gk"]
    lh_gh = np.clip(lh_h * np.exp(b_gk * gk_a_hist), 0.15, 6.0)
    la_gh = np.clip(la_h * np.exp(b_gk * gk_h_hist), 0.15, 6.0)
    lh_g26 = np.clip(lh_26 * np.exp(b_gk * gk_a_26), 0.15, 6.0)
    la_g26 = np.clip(la_26 * np.exp(b_gk * gk_h_26), 0.15, 6.0)

    feat_pairs = [
        ("own_d_off", "d_off_h", "d_off_a"),
        ("own_d_rat", "d_rat_h", "d_rat_a"),
        ("own_d_exp", "d_exp_h", "d_exp_a"),
        ("opp_d_def", "d_def_a", "d_def_h"),
    ]
    # Fit production Delta XI Poisson GLM on ALL 7 completed seasons (2019-2026, n=11,520 matches = 23,040 team-games!)
    sl_1925 = slice(6500, n_hist)
    lam_pool = np.concatenate([lh_gh[sl_1925], la_gh[sl_1925], lh_g26, la_g26])
    g_pool = np.concatenate([gh_hist[sl_1925], ga_hist[sl_1925], gh_26, ga_26])
    X_xi_all = np.column_stack([
        np.concatenate([out_hist[kh][sl_1925], out_hist[ka][sl_1925], out_26[kh], out_26[ka]])
        for _, kh, ka in feat_pairs
    ])
    xi_stds = np.maximum(1e-6, X_xi_all.std(axis=0))
    X_xi_s = X_xi_all / xi_stds[None, :]
    log_lam_tr = np.log(lam_pool)
    xi_beta = opt.minimize(
        lambda b: float(
            np.mean(np.exp(np.clip(log_lam_tr + X_xi_s @ b, -2, 2)) - g_pool * (log_lam_tr + X_xi_s @ b))
            + 0.002 * np.sum(b ** 2)
        ),
        x0=np.zeros(4),
        method="BFGS",
    ).x
    players_state["xi_beta"] = xi_beta.astype(np.float64)
    players_state["xi_stds"] = xi_stds.astype(np.float64)
    print(f"    GKs indexed: {len(players_state['gk_state'])} | Active Outfield indexed: {len(players_state['outfield_state'])} | Teams XI: {len(players_state['team_xi'])}")
    print(f"    Delta XI GLM beta (own_off, own_rat, own_exp, opp_def): {[round(float(x), 4) for x in xi_beta]}")

    clip_xi = PLAYER_CFG["xi_clip"]
    Xh_h = np.column_stack([out_hist[kh] for _, kh, ka in feat_pairs]) / xi_stds[None, :]
    Xa_h = np.column_stack([out_hist[ka] for _, kh, ka in feat_pairs]) / xi_stds[None, :]
    lh_v3_h = np.clip(lh_gh * np.exp(np.clip(Xh_h @ xi_beta, -clip_xi, clip_xi)), 0.15, 6.0)
    la_v3_h = np.clip(la_gh * np.exp(np.clip(Xa_h @ xi_beta, -clip_xi, clip_xi)), 0.15, 6.0)

    Xh_26 = np.column_stack([out_26[kh] for _, kh, ka in feat_pairs]) / xi_stds[None, :]
    Xa_26 = np.column_stack([out_26[ka] for _, kh, ka in feat_pairs]) / xi_stds[None, :]
    lh_v3_26 = np.clip(lh_g26 * np.exp(np.clip(Xh_26 @ xi_beta, -clip_xi, clip_xi)), 0.15, 6.0)
    la_v3_26 = np.clip(la_g26 * np.exp(np.clip(Xa_26 @ xi_beta, -clip_xi, clip_xi)), 0.15, 6.0)

    # 3B. v3.1 FREE Non-Shot xT & Lineup Continuity (Turnover) across 2016 -> 2026/27
    print("\n[2B/5] Building v3.1 FREE Non-Shot xT & Turnover XI states across 2016 -> 2026/27...")
    xt_hist, xt_26, team_xt_live, team_sr_live = build_causal_xt_and_rotation_full(df26, enr_key_to_idx, n_hist)
    players_state["team_start_rate"] = team_sr_live

    xt_net_h_hist = xt_hist["xt_f_h"] - xt_hist["xt_a_h"]
    xt_net_a_hist = xt_hist["xt_f_a"] - xt_hist["xt_a_a"]
    xt_net_h_26 = xt_26["xt_f_h"] - xt_26["xt_a_h"]
    xt_net_a_26 = xt_26["xt_f_a"] - xt_26["xt_a_a"]

    # Fit production pre-Marco FREE xT Poisson weight on 2019-2026 (L2=50)
    xt_pool = np.concatenate([xt_net_h_hist[sl_1925], xt_net_a_hist[sl_1925], xt_net_h_26, xt_net_a_26])
    xt_net_mean = float(np.mean(xt_pool))
    xt_net_std = float(max(1e-6, np.std(xt_pool)))
    zx_pool = np.clip((xt_pool - xt_net_mean) / xt_net_std, -3.5, 3.5)[:, None]
    lam_v3_pool = np.concatenate([lh_v3_h[sl_1925], la_v3_h[sl_1925], lh_v3_26, la_v3_26])
    log_lv3_pool = np.log(np.clip(lam_v3_pool, 1e-4, None))
    w_xt_lambda = float(opt.minimize(
        lambda w: float(
            np.mean(np.exp(np.clip(log_lv3_pool + zx_pool @ w, -3.0, 2.5)) - g_pool * (log_lv3_pool + zx_pool @ w))
            + 0.5 * 50.0 * np.sum(w ** 2) / len(g_pool)
        ),
        x0=np.zeros(1),
        method="BFGS",
    ).x[0])
    prior_xt_for = float(np.mean(np.concatenate([xt_hist["xt_f_h"][sl_1925], xt_hist["xt_f_a"][sl_1925]])))
    xt_state_bundle = {
        "team_xt": team_xt_live,
        "w_xt_lambda": w_xt_lambda,
        "xt_net_mean": xt_net_mean,
        "xt_net_std": xt_net_std,
        "prior_xt_for": prior_xt_for,
    }
    print(f"    Teams xT indexed: {len(team_xt_live)} | Teams Turnover SR indexed: {len(team_sr_live)} | w_xt_lambda={w_xt_lambda:+.5f}")

    # Apply pre-Marco FREE xT adjustment to lambdas
    zxh_h = np.clip((xt_net_h_hist - xt_net_mean) / xt_net_std, -3.5, 3.5)
    zxa_h = np.clip((xt_net_a_hist - xt_net_mean) / xt_net_std, -3.5, 3.5)
    zxh_26 = np.clip((xt_net_h_26 - xt_net_mean) / xt_net_std, -3.5, 3.5)
    zxa_26 = np.clip((xt_net_a_26 - xt_net_mean) / xt_net_std, -3.5, 3.5)
    lh_v3_h = np.clip(lh_v3_h * np.exp(np.clip(w_xt_lambda * zxh_h, -0.20, 0.20)), 0.15, 6.0)
    la_v3_h = np.clip(la_v3_h * np.exp(np.clip(w_xt_lambda * zxa_h, -0.20, 0.20)), 0.15, 6.0)
    lh_v3_26 = np.clip(lh_v3_26 * np.exp(np.clip(w_xt_lambda * zxh_26, -0.20, 0.20)), 0.15, 6.0)
    la_v3_26 = np.clip(la_v3_26 * np.exp(np.clip(w_xt_lambda * zxa_26, -0.20, 0.20)), 0.15, 6.0)

    # 4. Layer 3 (Marco 9x9 full matrix) & Layer 4 (Grouped-Ridge Motivation + Rest)
    print("\n[3/5] Running Layer 3 (Marco 9x9) & fitting Layer 4 (Motivation + Rest)...")
    P_kal_h, p_kal_h, pok_h = marco_predict_batch_with_matrix(lh_h, la_h, MARCO_DEFAULT_PARAMS)
    P_kal_26, p_kal_26, pok_26 = marco_predict_batch_with_matrix(lh_26, la_26, MARCO_DEFAULT_PARAMS)
    P_m_h, p_m_h, po_h = marco_predict_batch_with_matrix(lh_v3_h, la_v3_h, MARCO_DEFAULT_PARAMS)
    P_m_26, p_m_26, po_26 = marco_predict_batch_with_matrix(lh_v3_26, la_v3_26, MARCO_DEFAULT_PARAMS)
    D_kal_h = matrix_to_diff_dist(P_kal_h)
    D_kal_26 = matrix_to_diff_dist(P_kal_26)
    D_v3_h = matrix_to_diff_dist(P_m_h)
    D_v3_26 = matrix_to_diff_dist(P_m_26)

    Xm_h = df_mot_hist[MOT_COLS].values.astype(np.float64)
    Xm_26 = df_mot26[MOT_COLS].values.astype(np.float64)
    Xr_h = np.column_stack([rest_h, cong_h])
    Xr_26 = np.column_stack([rest_26, cong_26])
    bl_h = np.log(np.clip(p_m_h, 1e-6, 1.0))
    bl_26 = np.log(np.clip(p_m_26, 1e-6, 1.0))

    # Build strictly causal OOF/Blind predictions for Layer 5 Buttafuori training
    p_v3_h_causal = np.copy(p_m_h)
    for tr_e, va_e in [(6500, 8127), (8127, 9754), (9754, 11381), (11381, 13014), (13014, 14641)]:
        sc = StandardScaler()
        Xtr = np.clip(sc.fit_transform(Xr_h[:tr_e]), -5.0, 5.0)
        Xva = np.clip(sc.transform(Xr_h[tr_e:va_e]), -5.0, 5.0)
        a_, b_, Wm_, Wr_ = fit_logit_offset_linear_grouped(bl_h[:tr_e], Xm_h[:tr_e], Xtr, y_hist[:tr_e], 100.0, 2000.0)
        p_v3_h_causal[tr_e:va_e] = softmax_np(a_ * bl_h[tr_e:va_e] + b_ + Xm_h[tr_e:va_e] @ Wm_ + Xva @ Wr_)

    sc24 = StandardScaler()
    Xtr24 = np.clip(sc24.fit_transform(Xr_h[:s2]), -5.0, 5.0)
    Xb25 = np.clip(sc24.transform(Xr_h[s2:]), -5.0, 5.0)
    a24, b24, Wm24, Wr24 = fit_logit_offset_linear_grouped(bl_h[:s2], Xm_h[:s2], Xtr24, y_hist[:s2], 100.0, 2000.0)
    p_v3_h_causal[s2:] = softmax_np(a24 * bl_h[s2:] + b24 + Xm_h[s2:] @ Wm24 + Xb25 @ Wr24)

    sc25 = StandardScaler()
    Xtr25 = np.clip(sc25.fit_transform(Xr_h[:n_hist]), -5.0, 5.0)
    X26s = np.clip(sc25.transform(Xr_26), -5.0, 5.0)
    a25, b25, Wm25, Wr25 = fit_logit_offset_linear_grouped(bl_h[:n_hist], Xm_h[:n_hist], Xtr25, y_hist[:n_hist], 100.0, 2000.0)
    p_v3_26_causal = softmax_np(a25 * bl_26 + b25 + Xm_26 @ Wm25 + X26s @ Wr25)

    print(f"    Causal Check | OOF 19-24 Brier: {brier_score(p_v3_h_causal[6500:s2], y_oh_hist[6500:s2]):.5f} | "
          f"Blind 24/25: {brier_score(p_v3_h_causal[s2:], y_oh_hist[s2:]):.5f} | "
          f"Blind 25/26: {brier_score(p_v3_26_causal, y26_oh):.5f}")

    # Production Layer 4 fit on ALL 2015-2026 (18,020 matches, strictly pre-2026/27)
    bl_all = np.vstack([bl_h, bl_26])
    Xm_all = np.vstack([Xm_h, Xm_26])
    Xr_all = np.vstack([Xr_h, Xr_26])
    y_all = np.concatenate([y_hist, y26])
    sc_prod = StandardScaler()
    Xr_all_s = np.clip(sc_prod.fit_transform(Xr_all), -5.0, 5.0)
    a_prod, b_prod, Wm_prod, Wr_prod = fit_logit_offset_linear_grouped(bl_all, Xm_all, Xr_all_s, y_all, 100.0, 2000.0)
    piano4_bundle = {
        "alpha": float(a_prod),
        "b": b_prod.astype(np.float64),
        "W_mot": Wm_prod.astype(np.float64),
        "W_rest": Wr_prod.astype(np.float64),
        "rest_mean": sc_prod.mean_.astype(np.float64),
        "rest_scale": sc_prod.scale_.astype(np.float64),
    }
    print(f"    Production Piano 4 alpha={a_prod:.4f}, b={[round(float(v), 4) for v in b_prod]}")

    # 5. Layer 5: Super-Buttafuori (1X2, O/U 2.5 & Asian Handicap, Ridge alpha=500, ZERO Pinnacle)
    print("\n[4/5] Fitting Layer 5 Super-Buttafuori (1X2, O/U 2.5 & AH, Ridge alpha=500, Zero Pinnacle) on 2019-2026...")
    mp = load_training_odds_map()
    r1x2 = []
    rou = []
    rah = []
    blocks = [
        (df_enr_hist["Division"].values[6500:n_hist], df_enr_hist["MatchDate"].values[6500:n_hist],
         df_enr_hist["HomeTeam"].values[6500:n_hist], df_enr_hist["AwayTeam"].values[6500:n_hist],
         df_enr_hist["giornata_stagione"].values[6500:n_hist],
         p_v3_h_causal[6500:n_hist], p_kal_h[6500:n_hist], po_h[6500:n_hist], pok_h[6500:n_hist],
         D_v3_h[6500:n_hist], D_kal_h[6500:n_hist],
         xt_hist["rot_h"][6500:n_hist], xt_hist["rot_a"][6500:n_hist],
         xt_net_h_hist[6500:n_hist], xt_net_a_hist[6500:n_hist],
         xt_hist["xt_f_h"][6500:n_hist], xt_hist["xt_f_a"][6500:n_hist]),
        (df26["Division"].values, df26["MatchDate"].values,
         df26["HomeTeam"].values, df26["AwayTeam"].values, md26,
         p_v3_26_causal, p_kal_26, po_26, pok_26,
         D_v3_26, D_kal_26,
         xt_26["rot_h"], xt_26["rot_a"],
         xt_net_h_26, xt_net_a_26,
         xt_26["xt_f_h"], xt_26["xt_f_a"]),
    ]
    for divs, dates, hts, ats, mds, pv, pk, pom, pok, dv3, dkal, rh_arr, ra_arr, xnh_arr, xna_arr, xfh_arr, xfa_arr in blocks:
        for i in range(len(divs)):
            mk = (divs[i], dates[i], canon_team(hts[i]), canon_team(ats[i]))
            it = mp.get(mk)
            if not it:
                continue
            rot_diff = float(rh_arr[i] - ra_arr[i])
            xt_diff = float(xnh_arr[i] - xna_arr[i])
            rot_sum = float(rh_arr[i] + ra_arr[i])
            xtf_sum = float(xfh_arr[i] + xfa_arr[i])
            is_core = 1.0 if (6 <= mds[i] <= 29) else 0.0

            if it["po"] is not None and it["pc"] is not None:
                qarr = it["q_it"]
                if all(np.isfinite(x) and x > 1.02 for x in qarr):
                    vig = sum(1.0 / x for x in qarr) - 1.0
                    evs = [pv[i, k] * qarr[k] - 1.0 for k in range(3)]
                    k = int(np.argmax(evs))
                    if 0.025 <= evs[k] <= 0.120:
                        q = qarr[k]
                        rot_b = rot_diff if k == 0 else (-rot_diff if k == 2 else -abs(rot_diff))
                        xt_b = xt_diff if k == 0 else (-xt_diff if k == 2 else -abs(xt_diff))
                        r1x2.append({
                            "vig": vig, "ev": evs[k], "odds": q,
                            "player_shift": pv[i, k] - pk[i, k],
                            "kalman_shift": pk[i, k] - it["po"][k],
                            "is_H": 1.0 if k == 0 else 0.0,
                            "is_X": 1.0 if k == 1 else 0.0,
                            "is_core": is_core,
                            "rot_bet": rot_b,
                            "xt_bet": xt_b,
                            "clv": it["pc"][k] * q - 1.0,
                        })

            po_op, po_cl = it["po_op"], it["po_cl"]
            qo, qu = it["qou_it"]
            if (
                po_op is not None and po_cl is not None
                and all(np.isfinite(x) for x in (po_op, po_cl, qo, qu))
                and 0.01 < po_op < 0.99 and 0.01 < po_cl < 0.99
                and qo > 1.02 and qu > 1.02
            ):
                vig_ou = 1.0 / qo + 1.0 / qu - 1.0
                ev_o = pom[i] * qo - 1.0
                ev_u = (1.0 - pom[i]) * qu - 1.0
                if ev_o >= ev_u and 0.025 <= ev_o <= 0.120:
                    side, pm, pkk, po_, pc_, q, ev = 1.0, pom[i], pok[i], po_op, po_cl, qo, ev_o
                elif ev_u > ev_o and 0.025 <= ev_u <= 0.120:
                    side, pm, pkk, po_, pc_, q, ev = 0.0, 1.0 - pom[i], 1.0 - pok[i], 1.0 - po_op, 1.0 - po_cl, qu, ev_u
                else:
                    side = None
                if side is not None:
                    sgn = 1.0 if side > 0.5 else -1.0
                    rou.append({
                        "vig": vig_ou, "ev": ev, "odds": q,
                        "player_shift": pm - pkk, "kalman_shift": pkk - po_,
                        "is_over": side,
                        "rot_bet": sgn * rot_sum,
                        "xt_bet": sgn * xtf_sum,
                        "clv": pc_ * q - 1.0,
                    })

            # Asian Handicap (B365_AH execution vs Pinnacle Closing AH)
            ahh = it.get("ahh", np.nan)
            ahch = it.get("ahch", np.nan)
            qh_ah, qa_ah = it.get("ah_b365", (np.nan, np.nan))
            qch_ah, qca_ah = it.get("ah_cl", (np.nan, np.nan))
            qoh_ah, qoa_ah = it.get("ah_op", (np.nan, np.nan))
            if (
                np.isfinite(ahh) and abs(ahh) <= 2.25
                and np.isfinite(qh_ah) and np.isfinite(qa_ah) and qh_ah > 1.05 and qa_ah > 1.05
                and np.isfinite(ahch) and np.isfinite(qch_ah) and np.isfinite(qca_ah)
                and qch_ah > 1.05 and qca_ah > 1.05
            ):
                pw_h, pp_h, pl_h = ah_probs_from_diff_dist(dv3[i], float(ahh))
                pw_k, pp_k, pl_k = ah_probs_from_diff_dist(dkal[i], float(ahh))
                p_eff_h = pw_h / max(1e-9, pw_h + pl_h)
                p_eff_a = pl_h / max(1e-9, pw_h + pl_h)
                p_kal_h_ah = pw_k / max(1e-9, pw_k + pl_k)
                p_kal_a_ah = pl_k / max(1e-9, pw_k + pl_k)
                ev_h = pw_h * (qh_ah - 1.0) - pl_h
                ev_a = pl_h * (qa_ah - 1.0) - pw_h
                if ev_h >= ev_a:
                    is_h_ah, q_ah, ev_ah, peff, pkal_ah = 1.0, qh_ah, ev_h, p_eff_h, p_kal_h_ah
                else:
                    is_h_ah, q_ah, ev_ah, peff, pkal_ah = 0.0, qa_ah, ev_a, p_eff_a, p_kal_a_ah
                if 0.020 <= ev_ah <= 0.120 and 1.45 <= q_ah <= 3.20:
                    vig_ah = (1.0 / qh_ah) + (1.0 / qa_ah) - 1.0
                    p_op_h = devig_two_way(qoh_ah, qoa_ah) if (np.isfinite(qoh_ah) and np.isfinite(qoa_ah)) else devig_two_way(qh_ah, qa_ah)
                    if p_op_h is None or not np.isfinite(p_op_h):
                        continue
                    p_op_ah = float(p_op_h if is_h_ah > 0.5 else (1.0 - p_op_h))
                    p_cl_h = devig_two_way(qch_ah, qca_ah)
                    if p_cl_h is None or not np.isfinite(p_cl_h):
                        continue
                    # Exact closing CLV (cross-line calibrated if closing line moved!)
                    d_close = calibrate_diff_dist_to_ah_close(dv3[i], float(ahch), float(p_cl_h))
                    pw_c, pp_c, pl_c = ah_probs_from_diff_dist(d_close, float(ahh))
                    clv_ah = (pw_c * (q_ah - 1.0) - pl_c) if is_h_ah > 0.5 else (pl_c * (q_ah - 1.0) - pw_c)
                    sgn = 1.0 if is_h_ah > 0.5 else -1.0
                    rah.append({
                        "vig": vig_ah, "ev": ev_ah, "odds": q_ah,
                        "player_shift": peff - pkal_ah,
                        "kalman_shift": pkal_ah - p_op_ah,
                        "abs_line": abs(float(ahh)),
                        "is_home": is_h_ah,
                        "p_push": pp_h,
                        "is_core": is_core,
                        "rot_bet": sgn * rot_diff,
                        "xt_bet": sgn * xt_diff,
                        "clv": float(clv_ah),
                    })

    D1 = pd.DataFrame(r1x2).dropna()
    D2 = pd.DataFrame(rou).dropna()
    D3 = pd.DataFrame(rah).dropna()

    sc1 = StandardScaler().fit(D1[BUTTAFUORI_1X2_COLS].values)
    m1 = Ridge(alpha=500.0).fit(sc1.transform(D1[BUTTAFUORI_1X2_COLS].values), D1["clv"].values)

    sc2 = StandardScaler().fit(D2[BUTTAFUORI_OU_COLS].values)
    m2 = Ridge(alpha=500.0).fit(sc2.transform(D2[BUTTAFUORI_OU_COLS].values), D2["clv"].values)

    sc3 = StandardScaler().fit(D3[BUTTAFUORI_AH_COLS].values)
    m3 = Ridge(alpha=500.0).fit(sc3.transform(D3[BUTTAFUORI_AH_COLS].values), D3["clv"].values)

    print(f"    Super-Buttafuori 1X2 (n={len(D1)}): intercept={m1.intercept_:+.4f}")
    for c, w in zip(BUTTAFUORI_1X2_COLS, m1.coef_):
        print(f"      {c:14s}: {w:+.4f}")
    print(f"    Super-Buttafuori O/U (n={len(D2)}): intercept={m2.intercept_:+.4f}")
    for c, w in zip(BUTTAFUORI_OU_COLS, m2.coef_):
        print(f"      {c:14s}: {w:+.4f}")
    print(f"    Super-Buttafuori AH  (n={len(D3)}): intercept={m3.intercept_:+.4f}")
    for c, w in zip(BUTTAFUORI_AH_COLS, m3.coef_):
        print(f"      {c:14s}: {w:+.4f}")

    buttafuori_bundle = {
        "1x2": {
            "features": list(BUTTAFUORI_1X2_COLS),
            "mean": sc1.mean_.astype(np.float64),
            "scale": sc1.scale_.astype(np.float64),
            "coef": m1.coef_.astype(np.float64),
            "intercept": float(m1.intercept_),
            "threshold": float(PORTFOLIO_CFG["thr_1x2"]),
        },
        "ou25": {
            "features": list(BUTTAFUORI_OU_COLS),
            "mean": sc2.mean_.astype(np.float64),
            "scale": sc2.scale_.astype(np.float64),
            "coef": m2.coef_.astype(np.float64),
            "intercept": float(m2.intercept_),
            "threshold": float(PORTFOLIO_CFG["thr_ou25"]),
        },
        "ah": {
            "features": list(BUTTAFUORI_AH_COLS),
            "mean": sc3.mean_.astype(np.float64),
            "scale": sc3.scale_.astype(np.float64),
            "coef": m3.coef_.astype(np.float64),
            "intercept": float(m3.intercept_),
            "threshold": float(PORTFOLIO_CFG["thr_ah"]),
        },
    }

    # 6. Save clean production bundle (DeepPitch v3.1 Full P5)
    bundle = {
        "version": "3.1.0",
        "brand": "DeepPitch v3.1",
        "built_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trained_through": str(df27["MatchDate"].max()),
        "kalman": kal_bundle,
        "players": players_state,
        "xt_state": xt_state_bundle,
        "marco": {"params": list(MARCO_DEFAULT_PARAMS)},
        "piano4": piano4_bundle,
        "buttafuori": buttafuori_bundle,
        "portfolio_cfg": dict(PORTFOLIO_CFG),
    }

    os.makedirs(os.path.dirname(DEFAULT_V3_BUNDLE_PATH), exist_ok=True)
    with open(DEFAULT_V3_BUNDLE_PATH, "wb") as fp:
        pickle.dump(bundle, fp, protocol=pickle.HIGHEST_PROTOCOL)

    sz_mb = os.path.getsize(DEFAULT_V3_BUNDLE_PATH) / 1e6
    print(f"\n[5/5] Saved production bundle -> {DEFAULT_V3_BUNDLE_PATH} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s")

    # Sanity Report: Top-10 Teams right now (2026-11-30) & Top-5 GKs
    recent_teams = [
        (t, st["att"] + st["def"], st["att"], st["def"], st["hfa"])
        for t, st in kal_bundle["team_state"].items()
        if kal_bundle["last_season"].get(t) == "2026/2027"
    ]
    recent_teams.sort(key=lambda x: -x[1])
    print("\n  Top-10 Active 2026/27 Teams (Kalman K2 Att + Def):")
    for rank, (t, tot, a, d, hfa) in enumerate(recent_teams[:10], 1):
        print(f"    {rank:2d}. {t:<20s} | Total={tot:+.3f} (Att={a:+.3f}, Def={d:+.3f}, StadHFA={hfa:+.3f})")


if __name__ == "__main__":
    main()
