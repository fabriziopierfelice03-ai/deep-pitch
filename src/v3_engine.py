"""
src/v3_engine.py
DeepPitch v3 — 5-Layer Probabilistic Football Pricing & Meta-Labeling Engine.

Zero deep learning, zero gradient-boosted trees, zero external black boxes.
Pure NumPy + SciPy statistical architecture:
  Layer 1: Kalman Riccati Dual-Gain + Promoted-Team Reset (Fix 2)
           + Dynamic League & Team Stadium HFA (K2)
  Layer 2: Player-Level Priors inside (lambda_H, lambda_A):
           - Goalkeepers: Opta npxGOT Empirical Bayes (M0=80, HL=inf, b_gk=+0.25)
           - 10 Outfield: Delta XI vs Rolling Team XI (4 Poisson-GLM features)
  Layer 3: Marco 9x9 Non-Stationary Markov Chain (coherent 1X2 & O/U 2.5)
  Layer 4: Grouped-Ridge Logit Offset on 1X2 ONLY (8 Motivation + 2 Rest/Congestion)
  Layer 5: Causal Ridge Meta-Labeler ("Il Buttafuori", alpha=500)
           - Dedicated 1X2 & O/U 2.5 CLV predictors filtering adverse selection
"""

import csv
import json
import math
import os
import pickle
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.v2_state_engine import (
    canon_team,
    devig_shin_single,
    devig_two_way,
    infer_market_lambdas,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_V3_BUNDLE_PATH = os.path.join(BASE_DIR, "models", "deep_pitch_v3_bundle.pkl")

TOP5_DIVS = ("E0", "I1", "SP1", "D1", "F1")
FOTMOB_LEAGUE_IDS = {"E0": 47, "I1": 55, "SP1": 87, "D1": 54, "F1": 53}
FOTMOB_LEAGUE_SLUGS = {
    "E0": "premier-league",
    "I1": "serie-a",
    "SP1": "laliga",
    "D1": "bundesliga",
    "F1": "ligue-1",
}


def fetch_fotmob_ssr_page_props(url: str, timeout: int = 15) -> Optional[Dict[str, Any]]:
    """Fetches a public FotMob SSR page and extracts Next.js __NEXT_DATA__ props.pageProps."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
        m = re.search(r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>', raw_html, re.DOTALL)
        if not m:
            return None
        parsed = json.loads(m.group(1))
        pp = (parsed.get("props") or {}).get("pageProps")
        return pp if isinstance(pp, dict) else None
    except Exception:
        return None

MOT_COLS = [
    "ex_mot_diff",
    "ex_off_diff",
    "ex_champ_diff",
    "ex_locked_diff",
    "ex_mrel_diff",
    "ex_drel_diff",
    "ex_deuro_diff",
    "ex_late_ramp",
]

BUTTAFUORI_1X2_COLS = [
    "vig",
    "ev",
    "odds",
    "player_shift",
    "kalman_shift",
    "is_H",
    "is_X",
    "is_core",
    "rot_bet",
    "xt_bet",
]

BUTTAFUORI_OU_COLS = [
    "vig",
    "ev",
    "odds",
    "player_shift",
    "kalman_shift",
    "is_over",
    "rot_bet",
    "xt_bet",
]

BUTTAFUORI_AH_COLS = [
    "vig",
    "ev",
    "odds",
    "player_shift",
    "kalman_shift",
    "abs_line",
    "is_home",
    "p_push",
    "is_core",
    "rot_bet",
    "xt_bet",
]

# Certified Marco 9x9 log-multipliers: (<= -2, -1, 0_early, 0_late, +1, >= +2, global_scale)
MARCO_DEFAULT_PARAMS = [
    math.log(1.010),
    math.log(1.098),
    math.log(0.978),
    math.log(0.924),
    math.log(0.966),
    math.log(0.950),
    math.log(1.023),
]

# Certified Kalman K2 + Fix 2 hyperparameters
KALMAN_CFG = {
    "R_pin": 1.0,
    "Q_match": 0.075,
    "Q_break": 0.10,
    "Q_summer": 0.75,
    "P_new": 1.50,
    "P_prom": 3.0,
    "prom_prior_shift": -0.18,
    "field_k_ratio": 0.12,
    "decay": 0.005,
    "lg_hfa_alpha": 0.015,
    "team_hfa_lr": 0.06,
    "team_hfa_decay": 0.03,
    "summer_hfa_regress": 0.80,
}

# Certified Layer 2 hyperparameters
PLAYER_CFG = {
    "M0_gk": 80.0,
    "b_gk": 0.25,
    "r0_gk": 0.970,
    "gamma_outfield": math.log(2.0) / 730.0,
    "M0_off": 900.0,
    "M0_rat": 900.0,
    "prior_off_per90": 0.75,
    "prior_rat": 6.55,
    "prior_def_per90": 4.50,
    "min_team_games": 3,
    "xi_clip": 0.45,
}

# Certified Layer 5 Portfolio & Sizing Rules (DeepPitch v3.1 Full P5 — Zero Pinnacle Dependency)
PORTFOLIO_CFG = {
    "ev_min": 0.025,
    "ev_max": 0.120,
    "ev_min_ah": 0.020,
    "ev_max_ah": 0.120,
    "odds_min": 1.25,
    "odds_max": 7.50,
    "odds_min_ah": 1.45,
    "odds_max_ah": 3.20,
    "thr_1x2": 0.005,
    "thr_ou25": 0.005,
    "thr_ah": 0.005,
    "kelly_1x2": 0.250,
    "cap_1x2": 0.020,
    "kelly_ou25": 0.125,
    "cap_ou25": 0.012,
    "kelly_ah": 1.0 / 6.0,
    "cap_ah": 0.015,
    "match_cap": 0.025,
    "bfe_it_commission": 0.045,
    "xt_alpha": 0.14,
    "rot_alpha": 0.12,
}


def norm_player_name(name: str) -> str:
    if not name:
        return ""
    s = "".join(
        c for c in unicodedata.normalize("NFD", str(name).lower())
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"[^a-z0-9]", "", s)


def bfe_it_net_odds(gross_odds: Optional[float], commission: float = 0.045) -> Optional[float]:
    if gross_odds is None or not np.isfinite(gross_odds) or gross_odds <= 1.01:
        return None
    return 1.0 + (float(gross_odds) - 1.0) * (1.0 - commission)


def softmax_vec(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    ez = np.exp(z)
    return ez / np.sum(ez)


def marco_predict_matrix(
    lam_h: float,
    lam_a: float,
    params: Optional[List[float]] = None,
    max_g: int = 8,
    n_steps: int = 45,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Exact 9x9 Non-Stationary Markov Chain (Layer 3: Marco) for a single match.
    Returns:
      - P: (S, S) full scoreline probability matrix (S = max_g + 1)
      - p1x2: np.ndarray([p_home, p_draw, p_away])
      - p_over25: float in (1e-6, 1 - 1e-6)
    """
    if params is None:
        params = MARCO_DEFAULT_PARAMS
    m_m2, m_m1, m_0_e, m_0_l, m_p1, m_p2, scale_g = params
    S = max_g + 1

    idx = np.arange(S)
    diff_h = np.clip(idx[:, None] - idx[None, :], -2, 2)
    diff_a = -diff_h

    def _build_m(dmat: np.ndarray, m0_val: float) -> np.ndarray:
        out = np.ones((S, S), dtype=np.float64)
        out[dmat == -2] = math.exp(m_m2)
        out[dmat == -1] = math.exp(m_m1)
        out[dmat == 0] = math.exp(m0_val)
        out[dmat == 1] = math.exp(m_p1)
        out[dmat == 2] = math.exp(m_p2)
        return out

    Mh_early = _build_m(diff_h, m_0_e)
    Ma_early = _build_m(diff_a, m_0_e)
    Mh_late = _build_m(diff_h, m_0_l)
    Ma_late = _build_m(diff_a, m_0_l)

    sg = math.exp(scale_g)
    rh_base = float(lam_h) * sg / n_steps
    ra_base = float(lam_a) * sg / n_steps

    time_w = np.ones(n_steps, dtype=np.float64)
    c1 = n_steps // 2
    c2 = int(n_steps * 5 / 6)
    time_w[:c1] = 0.89
    time_w[c1:c2] = 1.03
    time_w[c2:] = 1.28
    time_w *= n_steps / time_w.sum()

    P = np.zeros((S, S), dtype=np.float64)
    P[0, 0] = 1.0

    for step in range(n_steps):
        tw = time_w[step]
        if step >= c2:
            Mh, Ma = Mh_late, Ma_late
        else:
            Mh, Ma = Mh_early, Ma_early
        ph = rh_base * tw * Mh
        pa = ra_base * tw * Ma
        ph[-1, :] = 0.0
        pa[:, -1] = 0.0
        p_stay = np.maximum(0.0, 1.0 - ph - pa)

        P_next = P * p_stay
        P_next[1:, :] += P[:-1, :] * ph[:-1, :]
        P_next[:, 1:] += P[:, :-1] * pa[:, :-1]
        P = P_next

    tot = float(P.sum())
    if tot > 1e-12:
        P /= tot

    p1 = 0.0
    px = 0.0
    p2 = 0.0
    u25 = 0.0
    for h in range(S):
        for a in range(S):
            v = float(P[h, a])
            if h > a:
                p1 += v
            elif h == a:
                px += v
            else:
                p2 += v
            if h + a <= 2:
                u25 += v

    p1x2 = np.array([p1, px, p2], dtype=np.float64)
    p_over25 = float(np.clip(1.0 - u25, 1e-6, 1.0 - 1e-6))
    return P, p1x2, p_over25


def marco_predict_single(
    lam_h: float,
    lam_a: float,
    params: Optional[List[float]] = None,
    max_g: int = 8,
    n_steps: int = 45,
) -> Tuple[np.ndarray, float]:
    """Backward-compatible wrapper returning (p1x2, p_over25)."""
    _, p1x2, p_over25 = marco_predict_matrix(lam_h, lam_a, params, max_g=max_g, n_steps=n_steps)
    return p1x2, p_over25


def marco_predict_batch_with_matrix(
    lh_vec: np.ndarray,
    la_vec: np.ndarray,
    params: Optional[List[float]] = None,
    max_g: int = 8,
    n_steps: int = 45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Marco 9x9 returning (P_batch (N,S,S), p1x2 (N,3), p_over25 (N,))."""
    if params is None:
        params = MARCO_DEFAULT_PARAMS
    m_m2, m_m1, m_0_e, m_0_l, m_p1, m_p2, scale_g = params
    N = len(lh_vec)
    S = max_g + 1

    idx = np.arange(S)
    diff_h = np.clip(idx[:, None] - idx[None, :], -2, 2)
    diff_a = -diff_h

    def _build_m(dmat: np.ndarray, m0_val: float) -> np.ndarray:
        out = np.ones((S, S), dtype=np.float64)
        out[dmat == -2] = math.exp(m_m2)
        out[dmat == -1] = math.exp(m_m1)
        out[dmat == 0] = math.exp(m0_val)
        out[dmat == 1] = math.exp(m_p1)
        out[dmat == 2] = math.exp(m_p2)
        return out

    Mh_early = _build_m(diff_h, m_0_e)
    Ma_early = _build_m(diff_a, m_0_e)
    Mh_late = _build_m(diff_h, m_0_l)
    Ma_late = _build_m(diff_a, m_0_l)

    sg = math.exp(scale_g)
    rh_base = (lh_vec * sg / n_steps)[:, None, None]
    ra_base = (la_vec * sg / n_steps)[:, None, None]

    time_w = np.ones(n_steps, dtype=np.float64)
    c1 = n_steps // 2
    c2 = int(n_steps * 5 / 6)
    time_w[:c1] = 0.89
    time_w[c1:c2] = 1.03
    time_w[c2:] = 1.28
    time_w *= n_steps / time_w.sum()

    P = np.zeros((N, S, S), dtype=np.float64)
    P[:, 0, 0] = 1.0

    for step in range(n_steps):
        tw = time_w[step]
        if step >= c2:
            Mh, Ma = Mh_late, Ma_late
        else:
            Mh, Ma = Mh_early, Ma_early
        ph = rh_base * (tw * Mh[None, :, :])
        pa = ra_base * (tw * Ma[None, :, :])
        ph[:, -1, :] = 0.0
        pa[:, :, -1] = 0.0
        p_stay = np.maximum(0.0, 1.0 - ph - pa)

        P_next = P * p_stay
        P_next[:, 1:, :] += P[:, :-1, :] * ph[:, :-1, :]
        P_next[:, :, 1:] += P[:, :, :-1] * pa[:, :, :-1]
        P = P_next

    P /= np.maximum(1e-12, P.sum(axis=(1, 2), keepdims=True))

    p1 = np.zeros(N, dtype=np.float64)
    px = np.zeros(N, dtype=np.float64)
    p2 = np.zeros(N, dtype=np.float64)
    u25 = np.zeros(N, dtype=np.float64)
    for h in range(S):
        for a in range(S):
            if h > a:
                p1 += P[:, h, a]
            elif h == a:
                px += P[:, h, a]
            else:
                p2 += P[:, h, a]
            if h + a <= 2:
                u25 += P[:, h, a]

    return P, np.column_stack([p1, px, p2]), np.clip(1.0 - u25, 1e-6, 1.0 - 1e-6)


def marco_predict_batch(
    lh_vec: np.ndarray,
    la_vec: np.ndarray,
    params: Optional[List[float]] = None,
    max_g: int = 8,
    n_steps: int = 45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Marco 9x9 across N matches simultaneously."""
    _, p1x2, po25 = marco_predict_batch_with_matrix(lh_vec, la_vec, params, max_g=max_g, n_steps=n_steps)
    return p1x2, po25


_DIFF_VALS_9 = np.arange(-8, 9, dtype=np.float64)


def matrix_to_diff_dist(P: np.ndarray) -> np.ndarray:
    """Converts (S, S) or (N, S, S) scoreline matrix to goal-diff distribution over d in [-(S-1)..+(S-1)]."""
    if P.ndim == 2:
        S = P.shape[0]
        D = np.zeros(2 * S - 1, dtype=np.float64)
        off = S - 1
        for h in range(S):
            for a in range(S):
                D[(h - a) + off] += P[h, a]
        return D
    N, S, _ = P.shape
    D = np.zeros((N, 2 * S - 1), dtype=np.float64)
    off = S - 1
    for h in range(S):
        for a in range(S):
            D[:, (h - a) + off] += P[:, h, a]
    return D


def ah_probs_from_diff_dist(d_probs: np.ndarray, ah_home_line: float) -> Tuple[float, float, float]:
    """
    Exact Home Asian Handicap (p_win_H, p_push, p_lose_H) for any quarter/half/integer handicap line.
    For Away side (at line = -ah_home_line): (p_win_A, p_push_A, p_lose_A) = (p_lose_H, p_push, p_win_H).
    """
    max_d = (len(d_probs) - 1) // 2
    diff_vals = _DIFF_VALS_9 if max_d == 8 else np.arange(-max_d, max_d + 1, dtype=np.float64)
    q4 = int(round(ah_home_line * 4.0))
    sub_lines = (ah_home_line,) if (q4 % 2 == 0) else (ah_home_line - 0.25, ah_home_line + 0.25)
    pw = pp = pl = 0.0
    w = 1.0 / len(sub_lines)
    for L in sub_lines:
        adj = diff_vals + L
        pw += w * float(d_probs[adj > 1e-9].sum())
        pp += w * float(d_probs[np.abs(adj) <= 1e-9].sum())
        pl += w * float(d_probs[adj < -1e-9].sum())
    return pw, pp, pl


def format_ah_bet_label(is_home: bool, home_line: float) -> str:
    """Canonical AH bet label using backed team's own handicap: e.g. 'AH Home -0.5', 'AH Away +0.25', 'AH Home 0.0'."""
    own_line = float(home_line) if is_home else float(-home_line)
    if abs(own_line) < 1e-9:
        line_str = "0.0"
    else:
        q4 = int(round(own_line * 4.0))
        if q4 % 4 == 0:
            line_str = f"{own_line:+.1f}"
        elif q4 % 2 == 0:
            line_str = f"{own_line:+.1f}"
        else:
            line_str = f"{own_line:+.2f}"
    return f"AH {'Home' if is_home else 'Away'} {line_str}"


def parse_ah_bet_label(bet_str: str) -> Optional[Tuple[bool, float]]:
    """Parses 'AH Home -0.5' or 'AH Away +0.25' -> (is_home, backed_team_own_line), or None."""
    if not bet_str:
        return None
    m = re.match(r"^\s*AH\s+(Home|Away)\s+([+-]?\d+(?:\.\d+)?)\s*$", str(bet_str), re.IGNORECASE)
    if not m:
        return None
    is_home = m.group(1).lower() == "home"
    try:
        own_line = float(m.group(2))
    except ValueError:
        return None
    return is_home, own_line


def ah_settle_unit_pnl(
    home_score: int,
    away_score: int,
    is_home: bool,
    bet_own_line: float,
    odds: float,
) -> Tuple[str, float]:
    """
    Exact universal Asian Handicap settlement for integer, half, and quarter lines.
    Returns (result_label, unit_pnl) where unit_pnl is profit per 1.0 staked.
    """
    team_gd = float(home_score - away_score) if is_home else float(away_score - home_score)
    q4 = int(round(bet_own_line * 4.0))
    sub_lines = (bet_own_line,) if (q4 % 2 == 0) else (bet_own_line - 0.25, bet_own_line + 0.25)
    tot = 0.0
    wins = pushes = losses = 0
    for L in sub_lines:
        val = team_gd + L
        if val > 1e-9:
            tot += (odds - 1.0)
            wins += 1
        elif val < -1e-9:
            tot -= 1.0
            losses += 1
        else:
            pushes += 1
    unit_pnl = tot / len(sub_lines)
    if wins == len(sub_lines):
        lbl = "AH WIN"
    elif losses == len(sub_lines):
        lbl = "AH LOSS"
    elif pushes == len(sub_lines):
        lbl = "AH PUSH"
    elif wins > 0 and pushes > 0:
        lbl = "AH HALF-WIN"
    elif losses > 0 and pushes > 0:
        lbl = "AH HALF-LOSS"
    else:
        lbl = "AH PUSH"
    return lbl, unit_pnl


def calibrate_diff_dist_to_ah_close(
    d_base: np.ndarray,
    ah_close_line: float,
    p_eff_close_home: float,
) -> np.ndarray:
    """
    Minimal exponential tilt exp(beta * d) so conditional Home AH win prob at `ah_close_line`
    matches `p_eff_close_home` (used for exact cross-line AH Closing Line Value).
    """
    max_d = (len(d_base) - 1) // 2
    diff_vals = _DIFF_VALS_9 if max_d == 8 else np.arange(-max_d, max_d + 1, dtype=np.float64)
    target = float(np.clip(p_eff_close_home, 0.02, 0.98))
    lo, hi = -2.5, 2.5
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        w = np.exp(np.clip(mid * diff_vals, -20.0, 20.0))
        d_try = d_base * w
        d_try /= max(1e-12, float(d_try.sum()))
        pw, pp, pl = ah_probs_from_diff_dist(d_try, ah_close_line)
        denom = max(1e-9, pw + pl)
        if (pw / denom) < target:
            lo = mid
        else:
            hi = mid
    w = np.exp(np.clip(0.5 * (lo + hi) * diff_vals, -20.0, 20.0))
    d_out = d_base * w
    return d_out / max(1e-12, float(d_out.sum()))


def compute_live_motivation_vector(
    standings_rows: Optional[List[Dict[str, Any]]],
    home_team: str,
    away_team: str,
    total_games: int = 38,
    rel_pos_1idx: int = 18,
) -> np.ndarray:
    """Computes the exact 8 MOT_COLS features from live league standings."""
    zeros = np.zeros(8, dtype=np.float64)
    if not standings_rows or len(standings_rows) < 10:
        return zeros

    tab = {}
    for row in standings_rows:
        tname = canon_team(row.get("name", ""))
        if not tname:
            continue
        pts = int(row.get("pts", 0))
        gd = int(row.get("gd", 0))
        gf = int(row.get("gf", 0))
        gp = int(row.get("played", 0))
        tab[tname] = [pts, gd, gf, gp]

    ht = canon_team(home_team)
    at = canon_team(away_team)
    if ht not in tab or at not in tab:
        return zeros

    ranked = sorted(tab.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2]))
    pos_map = {t: i for i, (t, _) in enumerate(ranked)}
    pts_list = [v[0] for _, v in ranked]
    gp_list = [v[3] for _, v in ranked]
    n_t = len(ranked)
    rel_i = min(n_t - 1, max(1, rel_pos_1idx - 1))
    safe_i = rel_i - 1

    def _t_stat(tm: str) -> Dict[str, float]:
        pts, _, _, gp = tab[tm]
        rem = max(0, total_games - gp)
        if gp < 8 or n_t < 10:
            return {
                "champ": 0.0, "mrel": 0.0, "lucl": 0.0, "drel": 0.0,
                "deuro": 0.0, "off": 0.0, "mot": 0.5, "rem": float(rem),
            }
        pos = pos_map[tm]
        max_rem = 3 * rem
        p1 = pts_list[0]
        p2 = pts_list[1]
        p4 = pts_list[min(3, n_t - 1)]
        p5 = pts_list[min(4, n_t - 1)]
        p6 = pts_list[min(5, n_t - 1)]
        p7 = pts_list[min(6, n_t - 1)]
        p_safe = pts_list[min(safe_i, n_t - 1)]
        p_rel = pts_list[min(rel_i, n_t - 1)]

        rem_2nd = max(0, total_games - gp_list[1])
        math_champ = 1.0 if (pos == 0 and (pts - p2) > 3 * rem_2nd) else 0.0
        math_rel = 1.0 if (pos >= rel_i and (pts + max_rem) < p_safe) else 0.0

        rem_5th = max(0, total_games - gp_list[min(4, n_t - 1)])
        can_win_title = (pts + max_rem) >= p1
        safe_from_5th = (pos <= 3) and ((pts - p5) > 3 * rem_5th)
        math_locked_ucl = 1.0 if (1 <= pos <= 3 and (not can_win_title) and safe_from_5th) else 0.0

        rem_rel = max(0, total_games - gp_list[min(rel_i, n_t - 1)])
        safe_from_rel = (pos < rel_i) and ((pts - p_rel) > 3 * rem_rel)
        cant_reach_euro = (pos > 6) and ((pts + max_rem) < p7)
        math_dead = 1.0 if (safe_from_rel and cant_reach_euro) else 0.0

        soft_dead = 0.0
        if 1 <= rem <= 6 and math_champ == 0.0 and math_rel == 0.0:
            if (pts - p_rel) >= (2.0 * rem + 2.0) and (p6 - pts) >= (2.0 * rem + 2.0):
                soft_dead = 1.0

        desp_rel = 0.0
        if 1 <= rem <= 7 and math_rel == 0.0:
            gap_d = pts - p_rel
            gap_s = p_safe - pts
            if pos >= rel_i and gap_s <= max_rem:
                desp_rel = 1.0
            elif pos < rel_i and gap_d <= min(6, 2 * rem):
                desp_rel = max(0.0, 1.0 - gap_d / max(1.0, 2.0 * rem + 1.0))

        desp_euro = 0.0
        if 1 <= rem <= 7 and math_champ == 0.0 and math_locked_ucl == 0.0:
            if pos <= 6 and (p1 - pts) <= min(6, max_rem):
                desp_euro = 1.0
            elif abs(pts - p4) <= min(5, 2 * rem):
                desp_euro = 0.9
            elif abs(pts - p6) <= min(4, 2 * rem):
                desp_euro = 0.7

        switched_off = max(math_champ, math_rel, math_locked_ucl, math_dead, 0.75 * soft_dead)
        desperate = max(desp_rel, desp_euro)
        mot_index = 0.5 - 0.5 * switched_off + 0.5 * desperate * (1.0 - switched_off)
        return {
            "champ": math_champ, "mrel": math_rel, "lucl": math_locked_ucl,
            "drel": desp_rel, "deuro": desp_euro, "off": switched_off,
            "mot": mot_index, "rem": float(rem),
        }

    sh = _t_stat(ht)
    sa = _t_stat(at)
    lr = max(0.0, min(1.0, (8.0 - min(sh["rem"], sa["rem"])) / 7.0))
    return np.array([
        (sh["mot"] - sa["mot"]) * lr,
        (sa["off"] - sh["off"]) * lr,
        sa["champ"] - sh["champ"],
        sa["lucl"] - sh["lucl"],
        sa["mrel"] - sh["mrel"],
        (sh["drel"] - sa["drel"]) * lr,
        (sh["deuro"] - sa["deuro"]) * lr,
        lr,
    ], dtype=np.float64)


def extract_lineup_from_fotmob_match(match_json: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extracts starting GK + 10 outfield starters (FotMob player_id + name) from a FotMob matchDetails JSON.
    Works seamlessly for both 'predicted' (Friday) and 'confirmed' (T-45m) lineups.
    """
    empty = {
        "lineup_type": "unknown",
        "home_gk": None,
        "away_gk": None,
        "home_outfield": [],
        "away_outfield": [],
    }
    if not isinstance(match_json, dict):
        return empty
    pp = match_json.get("pageProps", match_json)
    lineup = pp.get("content", {}).get("lineup", {}) if isinstance(pp, dict) else {}
    if not isinstance(lineup, dict):
        return empty

    ltype = str(lineup.get("lineupType") or "unknown").strip()

    def _parse_side(team_blk: Any) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        if not isinstance(team_blk, dict):
            return None, []
        starters = team_blk.get("starters") or []
        if not isinstance(starters, list) or not starters:
            return None, []

        gk = None
        outfield = []
        for idx, pl in enumerate(starters):
            if not isinstance(pl, dict):
                continue
            pid_raw = pl.get("id")
            try:
                pid = int(pid_raw) if pid_raw is not None else None
            except Exception:
                pid = None
            pname = str(pl.get("name") or "").strip()
            pos_id = pl.get("positionId")
            usual_pos = pl.get("usualPlayingPositionId")
            role_str = str(pl.get("role") or "").lower()
            is_gk = (
                pos_id == 11
                or usual_pos == 0
                or "keeper" in role_str
                or "gk" == role_str
                or (idx == 0 and gk is None and pos_id in (None, 11, 0))
            )
            rec = {"id": pid, "name": pname}
            if is_gk and gk is None:
                gk = rec
            else:
                outfield.append(rec)

        if gk is None and outfield:
            gk = outfield.pop(0)
        return gk, outfield

    h_gk, h_out = _parse_side(lineup.get("homeTeam"))
    a_gk, a_out = _parse_side(lineup.get("awayTeam"))
    return {
        "lineup_type": ltype,
        "home_gk": h_gk,
        "away_gk": a_gk,
        "home_outfield": h_out,
        "away_outfield": a_out,
    }


def _linear_ridge_predict(model_dict: Dict[str, Any], x_raw: np.ndarray) -> float:
    mean = np.asarray(model_dict["mean"], dtype=np.float64)
    scale = np.asarray(model_dict["scale"], dtype=np.float64)
    coef = np.asarray(model_dict["coef"], dtype=np.float64)
    intercept = float(model_dict["intercept"])
    xs = (x_raw - mean) / np.maximum(1e-9, scale)
    return float(intercept + np.dot(xs, coef))


class DeepPitchV3Engine:
    """
    Production DeepPitch v3 inference & incremental update engine.
    Loads a compact, cross-version-safe pickle bundle (pure dicts & numpy arrays).
    """

    def __init__(self, bundle_path: str = DEFAULT_V3_BUNDLE_PATH):
        self.bundle_path = bundle_path
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"DeepPitch v3 bundle not found at {bundle_path}. Run `python src/train_v3.py` first."
            )
        with open(bundle_path, "rb") as fp:
            self.bundle = pickle.load(fp)

    @property
    def trained_through(self) -> str:
        return str(self.bundle.get("trained_through", "unknown"))

    def _get_team_kalman_state(
        self,
        team_canon: str,
        elo: Optional[float],
        day_ord: int,
        season: str,
    ) -> Dict[str, float]:
        kal = self.bundle["kalman"]
        ts_map = kal["team_state"]
        last_day = kal["last_day"]
        last_season = kal["last_season"]
        team_elo = kal["team_elo"]

        elo_val = float(elo) if (elo is not None and np.isfinite(elo)) else team_elo.get(team_canon, np.nan)
        cfg = KALMAN_CFG

        if team_canon not in ts_map:
            if np.isfinite(elo_val):
                ba = 0.18 * (elo_val - 1650.0) / 200.0
            else:
                ba = cfg["prom_prior_shift"]
            return {"att": ba, "def": ba, "P_att": cfg["P_prom"], "P_def": cfg["P_prom"], "hfa": 0.0}

        st = dict(ts_map[team_canon])
        gap = day_ord - int(last_day.get(team_canon, day_ord))
        if gap > 180:
            if gap <= 400 and np.isfinite(elo_val):
                ba = 0.18 * (elo_val - 1650.0) / 200.0
            else:
                ba = cfg["prom_prior_shift"]
            return {"att": ba, "def": ba, "P_att": cfg["P_prom"], "P_def": cfg["P_prom"], "hfa": 0.0}
        if last_season.get(team_canon) != season:
            en = (elo_val - 1650.0) / 200.0 if np.isfinite(elo_val) else 0.0
            st["att"] = 0.75 * st["att"] + 0.25 * (0.18 * en)
            st["def"] = 0.75 * st["def"] + 0.25 * (0.18 * en)
            st["hfa"] = cfg["summer_hfa_regress"] * st.get("hfa", 0.0)
        return st

    def _lookup_gk_delta(self, gk_rec: Optional[Dict[str, Any]]) -> Tuple[float, str]:
        if not gk_rec:
            return 0.0, "unknown"
        pl = self.bundle["players"]
        gk_state = pl["gk_state"]
        gk_name_map = pl.get("gk_name_to_id", {})
        lg_E = float(pl["lg_E"])
        lg_G = float(pl["lg_G"])
        M0 = float(PLAYER_CFG["M0_gk"])
        r_lg = lg_G / max(1.0, lg_E)

        pid = gk_rec.get("id")
        pname = str(gk_rec.get("name") or "")
        st = None
        if pid is not None and int(pid) in gk_state:
            st = gk_state[int(pid)]
        else:
            pnorm = norm_player_name(pname)
            mapped_id = gk_name_map.get(pnorm)
            if mapped_id is not None and mapped_id in gk_state:
                st = gk_state[mapped_id]

        if st is None:
            return 0.0, pname or "unknown"
        E_val, G_val = float(st[0]), float(st[1])
        r_hat = (G_val + M0 * r_lg) / (E_val + M0)
        delta_abs = math.log(max(0.5, min(2.0, r_hat / r_lg)))
        return delta_abs, pname or str(pid)

    def _lookup_outfield_profile(self, rec: Dict[str, Any], day_ord: int) -> Tuple[float, float, float, float, bool]:
        pl = self.bundle["players"]
        p_state = pl["outfield_state"]
        name_map = pl.get("outfield_name_to_id", {})
        cfg = PLAYER_CFG

        pid = rec.get("id")
        pname = str(rec.get("name") or "")
        st = None
        if pid is not None and int(pid) in p_state:
            st = p_state[int(pid)]
        else:
            pnorm = norm_player_name(pname)
            mapped_id = name_map.get(pnorm)
            if mapped_id is not None and mapped_id in p_state:
                st = p_state[mapped_id]

        if st is None:
            return cfg["prior_off_per90"], cfg["prior_rat"], cfg["prior_def_per90"], 0.0, False

        w = math.exp(-cfg["gamma_outfield"] * max(0, day_ord - int(st[6])))
        em = float(st[0]) * w
        eoff = float(st[1]) * w
        erm = float(st[2]) * w
        erat = float(st[3]) * w
        edef = float(st[4]) * w
        starts = float(st[5])

        o90 = (eoff + (cfg["M0_off"] / 90.0) * cfg["prior_off_per90"]) / ((em + cfg["M0_off"]) / 90.0)
        r_eb = (erat + cfg["M0_rat"] * cfg["prior_rat"]) / (erm + cfg["M0_rat"])
        d90 = (edef + (cfg["M0_off"] / 90.0) * cfg["prior_def_per90"]) / ((em + cfg["M0_off"]) / 90.0)
        exp_val = math.log1p(starts / 15.0)
        return o90, r_eb, d90, exp_val, True

    def _compute_delta_xi(
        self,
        team_canon: str,
        outfield_players: List[Dict[str, Any]],
        day_ord: int,
    ) -> Tuple[Tuple[float, float, float, float], int]:
        pl = self.bundle["players"]
        t_st = pl["team_xi"].get(team_canon)
        if not outfield_players or len(outfield_players) < 8 or t_st is None or int(t_st[4]) < PLAYER_CFG["min_team_games"]:
            return (0.0, 0.0, 0.0, 0.0), 0

        tot_off = 0.0
        tot_rat = 0.0
        tot_def = 0.0
        tot_exp = 0.0
        matched = 0
        cnt = 0
        for rec in outfield_players[:10]:
            o90, r_eb, d90, ex, found = self._lookup_outfield_profile(rec, day_ord)
            tot_off += o90
            tot_rat += r_eb
            tot_def += d90
            tot_exp += ex
            cnt += 1
            if found:
                matched += 1

        if cnt < 8:
            return (0.0, 0.0, 0.0, 0.0), matched

        cur_off = tot_off * (10.0 / cnt)
        cur_rat = tot_rat / cnt
        cur_def = tot_def * (10.0 / cnt)
        cur_exp = tot_exp / cnt

        return (
            cur_off - float(t_st[0]),
            cur_rat - float(t_st[1]),
            cur_def - float(t_st[2]),
            cur_exp - float(t_st[3]),
        ), matched

    def _compute_rot_sr(self, team_c: str, lineup_players: List[Dict[str, Any]], gk_rec: Optional[Dict[str, Any]]) -> float:
        """Causal Lineup Continuity / Turnover Rate: average rolling start-rate of today's starting XI."""
        pl = self.bundle.get("players", {})
        tsr = pl.get("team_start_rate", {}).get(team_c)
        if not tsr:
            return 0.65
        out_name_map = pl.get("outfield_name_to_id", {})
        gk_name_map = pl.get("gk_name_to_id", {})
        all_xi: List[Dict[str, Any]] = []
        if isinstance(gk_rec, dict):
            all_xi.append(gk_rec)
        for p in (lineup_players or [])[:10]:
            if isinstance(p, dict):
                all_xi.append(p)
        if len(all_xi) < 8:
            return 0.65
        vals = []
        for rec in all_xi[:11]:
            pid = rec.get("id")
            if pid is None and rec.get("name"):
                nm = norm_player_name(str(rec.get("name")))
                pid = out_name_map.get(nm) or gk_name_map.get(nm)
            if pid is not None:
                vals.append(float(tsr.get(int(pid), 0.0)))
            else:
                vals.append(0.0)
        return float(np.mean(vals)) if vals else 0.65

    def _get_team_xt(self, team_c: str) -> Tuple[float, float, float]:
        """Returns (xt_for, xt_ag, xt_net) causal EMA for a team (fallback neutral if unseen)."""
        xt_blk = self.bundle.get("xt_state") or {}
        t_xt = xt_blk.get("team_xt") or {}
        st = t_xt.get(team_c)
        if st is not None and len(st) >= 2:
            xf, xa = float(st[0]), float(st[1])
            return xf, xa, xf - xa
        prior_f = float(xt_blk.get("prior_xt_for", 1.80))
        return prior_f, prior_f, 0.0

    def predict_match(
        self,
        div: str,
        home_team: str,
        away_team: str,
        match_date_iso: Optional[str] = None,
        home_elo: Optional[float] = None,
        away_elo: Optional[float] = None,
        lineup: Optional[Dict[str, Any]] = None,
        standings_rows: Optional[List[Dict[str, Any]]] = None,
        total_games: int = 38,
        rel_pos_1idx: int = 18,
        rest_days_h: Optional[float] = None,
        rest_days_a: Optional[float] = None,
        matches_14d_h: Optional[float] = None,
        matches_14d_a: Optional[float] = None,
        matchday: float = 15.0,
        market_1x2_avg: Optional[Tuple[float, float, float]] = None,
        market_ou25_avg: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Full 5-layer DeepPitch v3 pricing for an upcoming Top-5 match.
        Returns complete layer-by-layer diagnostics + probabilities + Buttafuori scores.
        """
        if match_date_iso:
            try:
                dt_obj = datetime.strptime(match_date_iso[:10], "%Y-%m-%d")
            except Exception:
                dt_obj = datetime.now(timezone.utc)
        else:
            dt_obj = datetime.now(timezone.utc)

        day_ord = dt_obj.toordinal()
        if dt_obj.month >= 7:
            season = f"{dt_obj.year}/{dt_obj.year + 1}"
        else:
            season = f"{dt_obj.year - 1}/{dt_obj.year}"

        ht = canon_team(home_team)
        at = canon_team(away_team)
        kal = self.bundle["kalman"]
        div_key = div if div in kal["league_avg_lam"] else "E0"

        # --- LAYER 1: Kalman K2 + Fix 2 ---
        sh = self._get_team_kalman_state(ht, home_elo, day_ord, season)
        sa = self._get_team_kalman_state(at, away_elo, day_ord, season)
        mu = math.log(max(0.5, float(kal["league_avg_lam"][div_key])))
        hfa_eff = float(kal["league_hfa_lam"][div_key]) + float(sh.get("hfa", 0.0))

        lh_kal = math.exp(max(-1.5, min(1.8, mu + 0.5 * hfa_eff + sh["att"] - sa["def"])))
        la_kal = math.exp(max(-1.5, min(1.8, mu - 0.5 * hfa_eff + sa["att"] - sh["def"])))

        # Marco on pure Kalman (needed by Layer 5 Buttafuori to isolate player_shift vs kalman_shift!)
        marco_params = self.bundle["marco"]["params"]
        P_kal_mat, p_kal_1x2, p_kal_o25 = marco_predict_matrix(lh_kal, la_kal, marco_params)
        d_kal_dist = matrix_to_diff_dist(P_kal_mat)

        # --- LAYER 2: 11 Players (GK Empirical Bayes + 10 Outfield Delta XI) ---
        linfo = lineup or {}
        ltype = str(linfo.get("lineup_type") or "unknown")
        gk_d_h, gk_name_h = self._lookup_gk_delta(linfo.get("home_gk"))
        gk_d_a, gk_name_a = self._lookup_gk_delta(linfo.get("away_gk"))

        b_gk = float(PLAYER_CFG["b_gk"])
        lh_gk = float(np.clip(lh_kal * math.exp(b_gk * gk_d_a), 0.15, 6.0))
        la_gk = float(np.clip(la_kal * math.exp(b_gk * gk_d_h), 0.15, 6.0))

        # Apply Delta XI & Turnover XI ONLY when FotMob has an actual predicted/confirmed lineup (never lastStarting11)
        if ltype.lower() not in ("unknown", "laststarting11", ""):
            dh, h_matched = self._compute_delta_xi(ht, linfo.get("home_outfield") or [], day_ord)
            da, a_matched = self._compute_delta_xi(at, linfo.get("away_outfield") or [], day_ord)
            rot_sr_h = self._compute_rot_sr(ht, linfo.get("home_outfield") or [], linfo.get("home_gk"))
            rot_sr_a = self._compute_rot_sr(at, linfo.get("away_outfield") or [], linfo.get("away_gk"))
        else:
            dh, h_matched = (0.0, 0.0, 0.0, 0.0), 0
            da, a_matched = (0.0, 0.0, 0.0, 0.0), 0
            rot_sr_h, rot_sr_a = 0.65, 0.65

        xi_beta = np.asarray(self.bundle["players"]["xi_beta"], dtype=np.float64)
        xi_stds = np.asarray(self.bundle["players"]["xi_stds"], dtype=np.float64)
        clip_xi = float(PLAYER_CFG["xi_clip"])

        # Feature order: [own_d_off, own_d_rat, own_d_exp, opp_d_def]
        xh = np.array([dh[0], dh[1], dh[3], da[2]], dtype=np.float64) / np.maximum(1e-6, xi_stds)
        xa = np.array([da[0], da[1], da[3], dh[2]], dtype=np.float64) / np.maximum(1e-6, xi_stds)
        xi_shift_h = float(np.clip(np.dot(xh, xi_beta), -clip_xi, clip_xi))
        xi_shift_a = float(np.clip(np.dot(xa, xi_beta), -clip_xi, clip_xi))

        lh_v3 = float(np.clip(lh_gk * math.exp(xi_shift_h), 0.15, 6.0))
        la_v3 = float(np.clip(la_gk * math.exp(xi_shift_a), 0.15, 6.0))

        # --- LAYER 2B (v3.1): FREE Non-Shot xT Lambda Adjustment (pre-Marco) ---
        xt_f_h, xt_a_h, xt_net_h = self._get_team_xt(ht)
        xt_f_a, xt_a_a, xt_net_a = self._get_team_xt(at)
        xt_blk = self.bundle.get("xt_state") or {}
        w_xt = float(xt_blk.get("w_xt_lambda", 0.0))
        if abs(w_xt) > 1e-9:
            xt_mu = float(xt_blk.get("xt_net_mean", 0.0))
            xt_sd = max(1e-6, float(xt_blk.get("xt_net_std", 1.0)))
            zx_h = float(np.clip((xt_net_h - xt_mu) / xt_sd, -3.5, 3.5))
            zx_a = float(np.clip((xt_net_a - xt_mu) / xt_sd, -3.5, 3.5))
            lh_v3 = float(np.clip(lh_v3 * math.exp(float(np.clip(w_xt * zx_h, -0.20, 0.20))), 0.15, 6.0))
            la_v3 = float(np.clip(la_v3 * math.exp(float(np.clip(w_xt * zx_a, -0.20, 0.20))), 0.15, 6.0))

        # --- LAYER 3: Marco 9x9 Non-Stationary Markov Chain ---
        P_v3_mat, p_marco_1x2, p_marco_o25 = marco_predict_matrix(lh_v3, la_v3, marco_params)
        d_v3_dist = matrix_to_diff_dist(P_v3_mat)

        # --- LAYER 4: Grouped-Ridge Logit Offset on 1X2 ONLY ---
        mot_vec = compute_live_motivation_vector(
            standings_rows=standings_rows,
            home_team=home_team,
            away_team=away_team,
            total_games=total_games,
            rel_pos_1idx=rel_pos_1idx,
        )
        # Rest & congestion diff
        if rest_days_h is not None and rest_days_a is not None:
            r_diff = min(14.0, float(rest_days_h)) - min(14.0, float(rest_days_a))
        else:
            hd = kal["match_days"].get(ht, [])
            ad = kal["match_days"].get(at, [])
            rh = min(14.0, float(day_ord - hd[-1])) if hd else 7.0
            ra = min(14.0, float(day_ord - ad[-1])) if ad else 7.0
            r_diff = rh - ra

        if matches_14d_h is not None and matches_14d_a is not None:
            c_diff = float(matches_14d_h) - float(matches_14d_a)
        else:
            hd = kal["match_days"].get(ht, [])
            ad = kal["match_days"].get(at, [])
            ch = float(sum(1 for d_ in hd if 0 < (day_ord - d_) <= 14))
            ca = float(sum(1 for d_ in ad if 0 < (day_ord - d_) <= 14))
            c_diff = ch - ca

        p4 = self.bundle["piano4"]
        r_vec = np.array([r_diff, c_diff], dtype=np.float64)
        r_scaled = np.clip(
            (r_vec - np.asarray(p4["rest_mean"], dtype=np.float64))
            / np.maximum(1e-6, np.asarray(p4["rest_scale"], dtype=np.float64)),
            -5.0,
            5.0,
        )
        base_logits = np.log(np.clip(p_marco_1x2, 1e-6, 1.0))
        final_logits = (
            float(p4["alpha"]) * base_logits
            + np.asarray(p4["b"], dtype=np.float64)
            + mot_vec @ np.asarray(p4["W_mot"], dtype=np.float64)
            + r_scaled @ np.asarray(p4["W_rest"], dtype=np.float64)
        )
        p_v3_1x2 = softmax_vec(final_logits)
        p_v3_ou25 = (float(p_marco_o25), float(1.0 - p_marco_o25))

        # --- Market reference probabilities (for Layer 5 kalman_shift) ---
        p_shin_1x2 = None
        if market_1x2_avg is not None and len(market_1x2_avg) == 3:
            p_shin_1x2 = devig_shin_single(market_1x2_avg[0], market_1x2_avg[1], market_1x2_avg[2])

        p_mkt_o25 = None
        if market_ou25_avg is not None and len(market_ou25_avg) == 2:
            val_o = devig_two_way(market_ou25_avg[0], market_ou25_avg[1])
            if val_o is not None and np.isfinite(val_o) and 0.01 < val_o < 0.99:
                p_mkt_o25 = float(val_o)

        return {
            "engine": "v3.1",
            "division": div_key,
            "home_team": home_team,
            "away_team": away_team,
            "lineup_type": ltype,
            "lam_kal": (round(lh_kal, 4), round(la_kal, 4)),
            "lam_v3": (round(lh_v3, 4), round(la_v3, 4)),
            "hfa_eff": round(hfa_eff, 4),
            "gk_home": {"name": gk_name_h, "delta_abs": round(gk_d_h, 4)},
            "gk_away": {"name": gk_name_a, "delta_abs": round(gk_d_a, 4)},
            "xi_shift": (round(xi_shift_h, 4), round(xi_shift_a, 4)),
            "xi_matched": (h_matched, a_matched),
            "rot_sr": (round(rot_sr_h, 4), round(rot_sr_a, 4)),
            "xt_for": (round(xt_f_h, 4), round(xt_f_a, 4)),
            "xt_net": (round(xt_net_h, 4), round(xt_net_a, 4)),
            "d_kal_dist": d_kal_dist,
            "d_v3_dist": d_v3_dist,
            "p_kal_1x2": p_kal_1x2,
            "p_marco_1x2": p_marco_1x2,
            "p_v3_1x2": p_v3_1x2,
            "p_kal_ou25": (float(p_kal_o25), float(1.0 - p_kal_o25)),
            "p_v3_ou25": p_v3_ou25,
            "p_shin_1x2": p_shin_1x2,
            "p_mkt_o25": p_mkt_o25,
            "matchday": float(matchday),
            "rest_diff": float(r_diff),
            "cong_diff": float(c_diff),
        }

    def predict_ah(
        self,
        pred: Dict[str, Any],
        home_line: float,
    ) -> Dict[str, Any]:
        """Exact Marco 9x9 Asian Handicap pricing for a given Home handicap line."""
        d_v3 = pred["d_v3_dist"]
        d_kal = pred["d_kal_dist"]
        pw_h, pp, pl_h = ah_probs_from_diff_dist(d_v3, home_line)
        pw_k, pp_k, pl_k = ah_probs_from_diff_dist(d_kal, home_line)

        denom_h = max(1e-9, pw_h + pl_h)
        p_eff_h = pw_h / denom_h
        p_eff_a = pl_h / denom_h

        denom_k = max(1e-9, pw_k + pl_k)
        p_eff_kh = pw_k / denom_k
        p_eff_ka = pl_k / denom_k

        return {
            "home_line": float(home_line),
            "p_win_h": float(pw_h),
            "p_push": float(pp),
            "p_lose_h": float(pl_h),
            "p_eff_h": float(p_eff_h),
            "p_eff_a": float(p_eff_a),
            "p_eff_kal_h": float(p_eff_kh),
            "p_eff_kal_a": float(p_eff_ka),
            "fair_odds_h": float(1.0 / max(1e-6, p_eff_h)),
            "fair_odds_a": float(1.0 / max(1e-6, p_eff_a)),
        }

    def score_buttafuori_1x2(
        self,
        pred: Dict[str, Any],
        exec_odds_3: Tuple[float, float, float],
        sel_idx: int,
    ) -> Dict[str, Any]:
        """Evaluates Layer 5 Super-Buttafuori (1X2) for outcome index 0 ('1'), 1 ('X'), or 2 ('2')."""
        q1, qx, q2 = exec_odds_3
        q = float(exec_odds_3[sel_idx])
        vig = (1.0 / q1) + (1.0 / qx) + (1.0 / q2) - 1.0
        p_mod = float(pred["p_v3_1x2"][sel_idx])
        p_kal = float(pred["p_kal_1x2"][sel_idx])
        ev = p_mod * q - 1.0

        p_shin = pred.get("p_shin_1x2")
        if p_shin is not None:
            p_open = float(p_shin[sel_idx])
        else:
            inv_s = (1.0 / q1) + (1.0 / qx) + (1.0 / q2)
            p_open = (1.0 / q) / inv_s

        player_shift = p_mod - p_kal
        kalman_shift = p_kal - p_open
        is_H = 1.0 if sel_idx == 0 else 0.0
        is_X = 1.0 if sel_idx == 1 else 0.0
        md = float(pred.get("matchday", 15.0))
        is_core = 1.0 if (6.0 <= md <= 29.0) else 0.0

        rot_h, rot_a = pred.get("rot_sr", (0.65, 0.65))
        xt_h, xt_a = pred.get("xt_net", (0.0, 0.0))
        rot_diff = float(rot_h) - float(rot_a)
        xt_diff = float(xt_h) - float(xt_a)
        rot_bet = rot_diff if sel_idx == 0 else (-rot_diff if sel_idx == 2 else -abs(rot_diff))
        xt_bet = xt_diff if sel_idx == 0 else (-xt_diff if sel_idx == 2 else -abs(xt_diff))

        m1 = self.bundle["buttafuori"]["1x2"]
        if len(m1["coef"]) >= 10:
            x_vec = np.array(
                [vig, ev, q, player_shift, kalman_shift, is_H, is_X, is_core, rot_bet, xt_bet],
                dtype=np.float64,
            )
        else:
            x_vec = np.array(
                [vig, ev, q, player_shift, kalman_shift, is_H, is_X, is_core],
                dtype=np.float64,
            )
        score = _linear_ridge_predict(m1, x_vec)
        thr = float(m1.get("threshold", PORTFOLIO_CFG["thr_1x2"]))
        return {
            "score": score,
            "threshold": thr,
            "passed": score >= thr,
            "vig": vig,
            "ev": ev,
            "player_shift": player_shift,
            "kalman_shift": kalman_shift,
            "rot_bet": rot_bet,
            "xt_bet": xt_bet,
        }

    def score_buttafuori_ou25(
        self,
        pred: Dict[str, Any],
        exec_odds_2: Tuple[float, float],
        is_over: bool,
    ) -> Dict[str, Any]:
        """Evaluates Layer 5 Super-Buttafuori (O/U 2.5) for Over 2.5 (is_over=True) or Under 2.5."""
        qo, qu = exec_odds_2
        q = float(qo if is_over else qu)
        vig = (1.0 / qo) + (1.0 / qu) - 1.0

        idx = 0 if is_over else 1
        p_mod = float(pred["p_v3_ou25"][idx])
        p_kal = float(pred["p_kal_ou25"][idx])
        ev = p_mod * q - 1.0

        p_mkt_o = pred.get("p_mkt_o25")
        if p_mkt_o is not None:
            p_open = float(p_mkt_o if is_over else (1.0 - p_mkt_o))
        else:
            inv_s = (1.0 / qo) + (1.0 / qu)
            p_open = (1.0 / q) / inv_s

        player_shift = p_mod - p_kal
        kalman_shift = p_kal - p_open

        rot_h, rot_a = pred.get("rot_sr", (0.65, 0.65))
        xtf_h, xtf_a = pred.get("xt_for", (1.80, 1.80))
        sgn = 1.0 if is_over else -1.0
        rot_bet = sgn * (float(rot_h) + float(rot_a))
        xt_bet = sgn * (float(xtf_h) + float(xtf_a))

        m2 = self.bundle["buttafuori"]["ou25"]
        if len(m2["coef"]) >= 8:
            x_vec = np.array(
                [vig, ev, q, player_shift, kalman_shift, 1.0 if is_over else 0.0, rot_bet, xt_bet],
                dtype=np.float64,
            )
        else:
            x_vec = np.array(
                [vig, ev, q, player_shift, kalman_shift, 1.0 if is_over else 0.0],
                dtype=np.float64,
            )
        score = _linear_ridge_predict(m2, x_vec)
        thr = float(m2.get("threshold", PORTFOLIO_CFG["thr_ou25"]))
        return {
            "score": score,
            "threshold": thr,
            "passed": score >= thr,
            "vig": vig,
            "ev": ev,
            "player_shift": player_shift,
            "kalman_shift": kalman_shift,
            "rot_bet": rot_bet,
            "xt_bet": xt_bet,
        }

    def score_buttafuori_ah(
        self,
        pred: Dict[str, Any],
        home_line: float,
        exec_odds_2: Tuple[float, float],
        is_home: bool,
        market_ah_avg: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Evaluates Layer 5 Super-Buttafuori (Asian Handicap, Zero Pinnacle) for Home or Away side."""
        qh, qa = exec_odds_2
        q = float(qh if is_home else qa)
        vig = (1.0 / qh) + (1.0 / qa) - 1.0

        ah_p = self.predict_ah(pred, home_line)
        p_win = ah_p["p_win_h"] if is_home else ah_p["p_lose_h"]
        p_lose = ah_p["p_lose_h"] if is_home else ah_p["p_win_h"]
        p_push = ah_p["p_push"]
        p_eff = ah_p["p_eff_h"] if is_home else ah_p["p_eff_a"]
        p_kal = ah_p["p_eff_kal_h"] if is_home else ah_p["p_eff_kal_a"]
        # Unconditional EV per 1 unit staked (exact for quarter/half/integer AH!)
        ev = p_win * (q - 1.0) - p_lose

        if market_ah_avg is not None and len(market_ah_avg) == 2:
            po_h = devig_two_way(market_ah_avg[0], market_ah_avg[1])
            p_open = float(po_h if is_home else (1.0 - po_h)) if (po_h is not None and np.isfinite(po_h)) else ((1.0 / q) / ((1.0 / qh) + (1.0 / qa)))
        else:
            p_open = (1.0 / q) / ((1.0 / qh) + (1.0 / qa))

        player_shift = p_eff - p_kal
        kalman_shift = p_kal - p_open
        abs_line = abs(float(home_line))
        md = float(pred.get("matchday", 15.0))
        is_core = 1.0 if (6.0 <= md <= 29.0) else 0.0

        rot_h, rot_a = pred.get("rot_sr", (0.65, 0.65))
        xt_h, xt_a = pred.get("xt_net", (0.0, 0.0))
        sgn = 1.0 if is_home else -1.0
        rot_bet = sgn * (float(rot_h) - float(rot_a))
        xt_bet = sgn * (float(xt_h) - float(xt_a))

        m_ah = self.bundle["buttafuori"]["ah"]
        x_vec = np.array(
            [vig, ev, q, player_shift, kalman_shift, abs_line, 1.0 if is_home else 0.0, p_push, is_core, rot_bet, xt_bet],
            dtype=np.float64,
        )
        score = _linear_ridge_predict(m_ah, x_vec)
        thr = float(m_ah.get("threshold", PORTFOLIO_CFG["thr_ah"]))
        return {
            "score": score,
            "threshold": thr,
            "passed": score >= thr,
            "vig": vig,
            "ev": ev,
            "p_eff": p_eff,
            "p_win": p_win,
            "p_push": p_push,
            "p_lose": p_lose,
            "fair_odds": ah_p["fair_odds_h"] if is_home else ah_p["fair_odds_a"],
            "player_shift": player_shift,
            "kalman_shift": kalman_shift,
            "rot_bet": rot_bet,
            "xt_bet": xt_bet,
        }

    def update_kalman_with_completed_match(
        self,
        div: str,
        match_date_iso: str,
        home_team: str,
        away_team: str,
        gf_h: float,
        gf_a: float,
        npxg_h: Optional[float],
        npxg_a: Optional[float],
        lam_mh: Optional[float],
        lam_ma: Optional[float],
        home_elo: Optional[float] = None,
        away_elo: Optional[float] = None,
    ) -> bool:
        """Causally advances Layer 1 Kalman K2 + Fix 2 state by one completed match (idempotent)."""
        kal = self.bundle["kalman"]
        ht = canon_team(home_team)
        at = canon_team(away_team)
        mkey = (div, match_date_iso[:10], ht, at)
        ingested = kal.setdefault("ingested_match_keys", set())
        if mkey in ingested:
            return False

        dt_obj = datetime.strptime(match_date_iso[:10], "%Y-%m-%d")
        day_ord = dt_obj.toordinal()
        season = f"{dt_obj.year}/{dt_obj.year + 1}" if dt_obj.month >= 7 else f"{dt_obj.year - 1}/{dt_obj.year}"
        cfg = KALMAN_CFG

        team_state = kal["team_state"]
        team_elo = kal["team_elo"]
        last_season = kal["last_season"]
        last_day = kal["last_day"]
        match_days = kal["match_days"]

        h_elo = float(home_elo) if (home_elo is not None and np.isfinite(home_elo)) else team_elo.get(ht, np.nan)
        a_elo = float(away_elo) if (away_elo is not None and np.isfinite(away_elo)) else team_elo.get(at, np.nan)
        if home_elo is not None and np.isfinite(home_elo):
            team_elo[ht] = float(home_elo)
        if away_elo is not None and np.isfinite(away_elo):
            team_elo[at] = float(away_elo)

        def _init_st(elo_v: float, is_prom: bool = False) -> Dict[str, float]:
            if is_prom:
                if np.isfinite(elo_v):
                    ba = 0.18 * (elo_v - 1650.0) / 200.0
                else:
                    ba = cfg["prom_prior_shift"]
                return {"att": ba, "def": ba, "P_att": cfg["P_prom"], "P_def": cfg["P_prom"], "hfa": 0.0}
            en = (elo_v - 1650.0) / 200.0 if np.isfinite(elo_v) else 0.0
            return {"att": 0.18 * en, "def": 0.18 * en, "P_att": cfg["P_new"], "P_def": cfg["P_new"], "hfa": 0.0}

        for team, elo_v in ((ht, h_elo), (at, a_elo)):
            if team not in team_state:
                team_state[team] = _init_st(elo_v, is_prom=True)
                last_season[team] = season
                last_day[team] = day_ord
                match_days[team] = []
            else:
                gap = day_ord - int(last_day[team])
                if gap > 180:
                    team_state[team] = _init_st(elo_v if gap <= 400 else np.nan, is_prom=True)
                    last_season[team] = season
                elif last_season[team] != season:
                    st = team_state[team]
                    en = (elo_v - 1650.0) / 200.0 if np.isfinite(elo_v) else 0.0
                    st["att"] = 0.75 * st["att"] + 0.25 * (0.18 * en)
                    st["def"] = 0.75 * st["def"] + 0.25 * (0.18 * en)
                    st["P_att"] = min(max(cfg["P_new"], cfg["P_prom"]), st["P_att"] + cfg["Q_summer"])
                    st["P_def"] = min(max(cfg["P_new"], cfg["P_prom"]), st["P_def"] + cfg["Q_summer"])
                    st["hfa"] = cfg["summer_hfa_regress"] * st.get("hfa", 0.0)
                    last_season[team] = season
                else:
                    st = team_state[team]
                    extra_q = cfg["Q_break"] if gap >= 18 else 0.0
                    st["P_att"] = min(cfg["P_new"], st["P_att"] + cfg["Q_match"] + extra_q)
                    st["P_def"] = min(cfg["P_new"], st["P_def"] + cfg["Q_match"] + extra_q)
                last_day[team] = day_ord

        sh = team_state[ht]
        sa = team_state[at]
        mu = math.log(max(0.5, kal["league_avg_lam"][div]))
        hfa_eff = kal["league_hfa_lam"][div] + sh.get("hfa", 0.0)
        lh = math.exp(max(-1.5, min(1.8, mu + 0.5 * hfa_eff + sh["att"] - sa["def"])))
        la = math.exp(max(-1.5, min(1.8, mu - 0.5 * hfa_eff + sa["att"] - sh["def"])))

        match_days.setdefault(ht, []).append(day_ord)
        match_days.setdefault(at, []).append(day_ord)
        match_days[ht] = match_days[ht][-20:]
        match_days[at] = match_days[at][-20:]

        if npxg_h is not None and np.isfinite(npxg_h):
            nx_h = float(npxg_h)
        else:
            nx_h = min(3.5, 0.55 * float(gf_h) + 0.45 * kal["league_avg_npxg"][div])
        if npxg_a is not None and np.isfinite(npxg_a):
            nx_a = float(npxg_a)
        else:
            nx_a = min(3.5, 0.55 * float(gf_a) + 0.45 * kal["league_avg_npxg"][div])
        kal["league_avg_npxg"][div] = 0.996 * kal["league_avg_npxg"][div] + 0.004 * (0.5 * (nx_h + nx_a))

        if lam_mh is not None and lam_ma is not None and np.isfinite(lam_mh) and np.isfinite(lam_ma):
            kal["league_avg_lam"][div] = 0.996 * kal["league_avg_lam"][div] + 0.004 * (0.5 * (lam_mh + lam_ma))
            err_mf_h = max(-1.5, min(1.5, math.log(lam_mh) - math.log(lh)))
            err_mf_a = max(-1.5, min(1.5, math.log(lam_ma) - math.log(la)))
            hfa_surp = max(-0.8, min(0.8, err_mf_h - err_mf_a))
            kal["league_hfa_lam"][div] = max(0.05, min(0.50, kal["league_hfa_lam"][div] + cfg["lg_hfa_alpha"] * hfa_surp))
            sh["hfa"] = (1.0 - cfg["team_hfa_decay"]) * sh.get("hfa", 0.0) + cfg["team_hfa_lr"] * hfa_surp

            S_h = sh["P_att"] + sa["P_def"] + cfg["R_pin"]
            S_a = sa["P_att"] + sh["P_def"] + cfg["R_pin"]
            K_att_h, K_def_a = sh["P_att"] / S_h, sa["P_def"] / S_h
            K_att_a, K_def_h = sa["P_att"] / S_a, sh["P_def"] / S_a
            err_xg_h = max(-2.5, min(2.5, 1.06 * nx_h - lh))
            err_xg_a = max(-2.5, min(2.5, 1.06 * nx_a - la))

            sh["att"] = (1.0 - cfg["decay"]) * sh["att"] + K_att_h * err_mf_h + (cfg["field_k_ratio"] * K_att_h) * err_xg_h
            sa["def"] = (1.0 - cfg["decay"]) * sa["def"] - K_def_a * err_mf_h - (cfg["field_k_ratio"] * K_def_a) * err_xg_h
            sa["att"] = (1.0 - cfg["decay"]) * sa["att"] + K_att_a * err_mf_a + (cfg["field_k_ratio"] * K_att_a) * err_xg_a
            sh["def"] = (1.0 - cfg["decay"]) * sh["def"] - K_def_h * err_mf_a - (cfg["field_k_ratio"] * K_def_h) * err_xg_a

            sh["P_att"] = max(0.02, (1.0 - K_att_h) * sh["P_att"])
            sa["P_def"] = max(0.02, (1.0 - K_def_a) * sa["P_def"])
            sa["P_att"] = max(0.02, (1.0 - K_att_a) * sa["P_att"])
            sh["P_def"] = max(0.02, (1.0 - K_def_h) * sh["P_def"])

        ingested.add(mkey)
        if match_date_iso[:10] > self.bundle.get("trained_through", ""):
            self.bundle["trained_through"] = match_date_iso[:10]
        return True

    def sync_live_2026_2027(self, save_bundle: bool = True) -> Dict[str, int]:
        """
        Incrementally refreshes data/fd_cache/2627_*.csv and fetches newly completed 2026/27
        matches from FotMob to keep Kalman K2 + GK + Delta XI states up-to-date automatically on VPS!
        """
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.fotmob.com/",
        }
        fd_dir = os.path.join(BASE_DIR, "data", "fd_cache")
        os.makedirs(fd_dir, exist_ok=True)

        # 1. Refresh 2627 football-data CSVs (fast, 5 small files)
        fd_lookup: Dict[Tuple[str, str, str], List[Tuple[int, Dict[str, Any]]]] = {}
        for div in TOP5_DIVS:
            url = f"https://www.football-data.co.uk/mmz4281/2627/{div}.csv"
            fp = os.path.join(fd_dir, f"2627_{div}.csv")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw = resp.read()
                if len(raw) > 200:
                    with open(fp, "wb") as out_f:
                        out_f.write(raw)
            except Exception:
                pass

            if not os.path.exists(fp):
                continue
            with open(fp, "r", encoding="latin1", errors="replace") as f:
                for row in csv.DictReader(f):
                    d_str = str(row.get("Date", "")).strip()
                    if not d_str:
                        continue
                    try:
                        dt_obj = None
                        for fmt in ("%d/%m/%Y", "%d/%m/%y"):
                            try:
                                dt_obj = datetime.strptime(d_str, fmt)
                                break
                            except ValueError:
                                continue
                        if dt_obj is None:
                            continue
                        dt_iso = dt_obj.strftime("%Y-%m-%d")
                        ht_c = canon_team(row.get("HomeTeam", ""))
                        at_c = canon_team(row.get("AwayTeam", ""))
                        gf_h = float(row.get("FTHG", ""))
                        gf_a = float(row.get("FTAG", ""))
                    except Exception:
                        continue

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
                    rec = {
                        "div": div, "date": dt_iso, "ht": row.get("HomeTeam", ""), "at": row.get("AwayTeam", ""),
                        "ht_c": ht_c, "at_c": at_c, "gf_h": gf_h, "gf_a": gf_a,
                        "lam_mh": lam_mh, "lam_ma": lam_ma,
                    }
                    fd_lookup.setdefault((div, ht_c, at_c), []).append((dt_obj.toordinal(), rec))

        # 2. Fetch any new finished 2026/27 FotMob matches not yet in ingested_fotmob_ids
        ingested_fm = self.bundle["players"].setdefault("ingested_fotmob_ids", set())
        new_fm_events = []

        for div, lid in FOTMOB_LEAGUE_IDS.items():
            slug = FOTMOB_LEAGUE_SLUGS.get(div, "league")
            ssr_url = f"https://www.fotmob.com/leagues/{lid}/overview/{slug}"
            ldata = fetch_fotmob_ssr_page_props(ssr_url, timeout=15)
            if not ldata:
                url = f"https://www.fotmob.com/api/data/leagues?id={lid}&season={urllib.parse.quote('2026/2027')}"
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        ldata = json.loads(resp.read().decode("utf-8", errors="ignore"))
                except Exception:
                    continue
            all_m = (ldata.get("fixtures") or {}).get("allMatches") or (ldata.get("matches") or {}).get("allMatches") or []
            for m in all_m:
                st = m.get("status") or {}
                if not st.get("finished") or st.get("cancelled"):
                    continue
                mid = m.get("id")
                if mid is None or int(mid) in ingested_fm:
                    continue
                utc_t = st.get("utcTime") or ""
                purl = str(m.get("pageUrl") or "")
                new_fm_events.append((utc_t[:10], div, int(mid), purl))

        new_fm_events.sort()
        n_fm_updated = 0
        npxg_by_key: Dict[Tuple[str, str, str, str], Tuple[float, float]] = {}

        for mdate, div, mid, purl in new_fm_events:
            md = None
            if purl:
                full_url = f"https://www.fotmob.com{purl}" if purl.startswith("/") else purl
                md = fetch_fotmob_ssr_page_props(full_url, timeout=15)
            if md is None:
                try:
                    req = urllib.request.Request(
                        f"https://www.fotmob.com/api/data/matchDetails?matchId={mid}",
                        headers=headers,
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        md = json.loads(resp.read().decode("utf-8", errors="ignore"))
                except Exception:
                    continue
            if not isinstance(md, dict):
                continue
            ok, nx_pair, h_c, a_c, real_dt = self._ingest_single_fotmob_match(md, div, mid)
            if ok:
                n_fm_updated += 1
                if nx_pair is not None:
                    npxg_by_key[(div, real_dt, h_c, a_c)] = nx_pair

        # 3. Advance Kalman on any un-ingested football-data 2627 matches (in chronological order)
        all_fd_rows = []
        for lst in fd_lookup.values():
            for ord_d, rec in lst:
                all_fd_rows.append((ord_d, rec))
        all_fd_rows.sort(key=lambda x: (x[0], x[1]["div"], x[1]["ht_c"]))

        n_kal_updated = 0
        for _, rec in all_fd_rows:
            nx = npxg_by_key.get((rec["div"], rec["date"], rec["ht_c"], rec["at_c"]))
            if nx is None:
                # Check +/- 3 days fuzzy match on FotMob npxG
                r_ord = datetime.strptime(rec["date"], "%Y-%m-%d").toordinal()
                for (d_, dt_, hc_, ac_), val in npxg_by_key.items():
                    if d_ == rec["div"] and hc_ == rec["ht_c"] and ac_ == rec["at_c"]:
                        if abs(datetime.strptime(dt_, "%Y-%m-%d").toordinal() - r_ord) <= 3:
                            nx = val
                            break
            nx_h = nx[0] if nx is not None else None
            nx_a = nx[1] if nx is not None else None
            updated = self.update_kalman_with_completed_match(
                div=rec["div"],
                match_date_iso=rec["date"],
                home_team=rec["ht"],
                away_team=rec["at"],
                gf_h=rec["gf_h"],
                gf_a=rec["gf_a"],
                npxg_h=nx_h,
                npxg_a=nx_a,
                lam_mh=rec["lam_mh"],
                lam_ma=rec["lam_ma"],
            )
            if updated:
                n_kal_updated += 1

        if save_bundle and (n_fm_updated > 0 or n_kal_updated > 0):
            with open(self.bundle_path, "wb") as fp:
                pickle.dump(self.bundle, fp, protocol=pickle.HIGHEST_PROTOCOL)

        return {"kalman_new": n_kal_updated, "fotmob_new": n_fm_updated}

    def _ingest_single_fotmob_match(
        self,
        md: Dict[str, Any],
        div: str,
        mid: int,
    ) -> Tuple[bool, Optional[Tuple[float, float]], str, str, str]:
        """Updates Layer 2 GK & Outfield player states from one completed FotMob matchDetails JSON."""
        gen = md.get("general") or {}
        content = md.get("content") or {}
        utc = gen.get("matchTimeUTCDate") or ""
        if len(utc) < 10:
            return False, None, "", "", ""
        mdate = utc[:10]
        day_ord = datetime.strptime(mdate, "%Y-%m-%d").toordinal()
        season = "2026/2027"
        ht_name = (gen.get("homeTeam") or {}).get("name") or ""
        at_name = (gen.get("awayTeam") or {}).get("name") or ""
        h_tid = (gen.get("homeTeam") or {}).get("id")
        a_tid = (gen.get("awayTeam") or {}).get("id")
        ht_c = canon_team(ht_name)
        at_c = canon_team(at_name)

        pl = self.bundle["players"]
        gk_state = pl["gk_state"]
        gk_name_map = pl.setdefault("gk_name_to_id", {})
        p_state = pl["outfield_state"]
        p_name_map = pl.setdefault("outfield_name_to_id", {})
        team_xi = pl["team_xi"]
        cfg = PLAYER_CFG

        # Extract team npxG from stats
        nx_h = None
        nx_a = None
        stats_all = (content.get("stats") or {}).get("Periods", {}).get("All", {}).get("stats", []) or []
        for grp in stats_all:
            if not isinstance(grp, dict):
                continue
            for it in (grp.get("stats") or []):
                if isinstance(it, dict) and str(it.get("key") or "") == "expected_goals_non_penalty":
                    vals = it.get("stats")
                    if isinstance(vals, list) and len(vals) >= 2:
                        try:
                            nx_h, nx_a = float(vals[0]), float(vals[1])
                        except Exception:
                            pass

        # Parse lineup & playerStats
        lineup = content.get("lineup") or {}
        pstats = content.get("playerStats") or {}

        def _flat_stats(pinfo: Any) -> Dict[str, Any]:
            flat = {}
            if not isinstance(pinfo, dict):
                return flat
            for sec in (pinfo.get("stats") or []):
                if not isinstance(sec, dict):
                    continue
                for k, v in (sec.get("stats") or {}).items():
                    if isinstance(v, dict):
                        st = v.get("stat")
                        if isinstance(st, dict):
                            flat[k] = st.get("value")
                        else:
                            flat[k] = st
                    else:
                        flat[k] = v
            return flat

        gk_ids: Dict[str, Optional[int]] = {"home": None, "away": None}
        xi_by_side = {"home": [], "away": []}
        all_starters_by_side = {"home": set(), "away": set()}
        all_players_by_side = {"home": set(), "away": set()}
        xt_by_side = {"home": 0.0, "away": 0.0}
        appearances = []

        for side_key, side_lbl in (("homeTeam", "home"), ("awayTeam", "away")):
            blk = lineup.get(side_key) or {}
            if not isinstance(blk, dict):
                continue
            for is_st, group_key in ((1, "starters"), (0, "subs")):
                for p in (blk.get(group_key) or []):
                    if not isinstance(p, dict):
                        continue
                    pid_raw = p.get("id")
                    if pid_raw is None:
                        continue
                    pid = int(pid_raw)
                    pname = str(p.get("name") or "").strip()
                    pinfo = pstats.get(str(pid)) or {}
                    flat = _flat_stats(pinfo)
                    all_players_by_side[side_lbl].add(pid)
                    if is_st == 1:
                        all_starters_by_side[side_lbl].add(pid)

                    def _fv(k: str) -> float:
                        try:
                            return float(flat.get(k) or 0.0)
                        except Exception:
                            return 0.0

                    # Accumulate FREE Non-Shot xT proxy across all team players
                    xt_by_side[side_lbl] += (
                        0.012 * _fv("Passes into final third")
                        + 0.025 * _fv("Touches in opposition box")
                        + 0.070 * _fv("Chances created")
                        + 0.450 * _fv("Expected assists (xA)")
                    )

                    is_gk = (p.get("positionId") == 11) or (p.get("usualPlayingPositionId") == 0)
                    if is_gk:
                        if is_st == 1 and gk_ids[side_lbl] is None:
                            gk_ids[side_lbl] = pid
                        if pname:
                            gk_name_map[norm_player_name(pname)] = pid
                        continue

                    try:
                        mins = float(flat.get("Minutes played") or 0.0)
                    except Exception:
                        mins = 0.0
                    try:
                        rat = float(flat.get("FotMob rating")) if flat.get("FotMob rating") is not None else np.nan
                    except Exception:
                        rat = np.nan

                    off_v = (
                        0.30 * _fv("Chances created")
                        + 0.12 * _fv("Touches in opposition box")
                        + 0.04 * _fv("Passes into final third")
                        + 0.45 * _fv("Goals")
                        + 0.35 * _fv("Assists")
                    )
                    def_v = _fv("Defensive actions")
                    if is_st == 1:
                        xi_by_side[side_lbl].append({"id": pid, "name": pname})
                    appearances.append((pid, pname, is_st, mins, rat, off_v, def_v))

        # Update v3.1 causal FREE Non-Shot xT EMA & Lineup Continuity (Turnover) start-rate EMA
        xt_blk = self.bundle.setdefault("xt_state", {"team_xt": {}, "w_xt_lambda": 0.0, "xt_net_mean": 0.0, "xt_net_std": 1.0, "prior_xt_for": 1.80})
        t_xt = xt_blk.setdefault("team_xt", {})
        a_xt = float(PORTFOLIO_CFG.get("xt_alpha", 0.14))
        for tc, xf, xa_ in ((ht_c, xt_by_side["home"], xt_by_side["away"]), (at_c, xt_by_side["away"], xt_by_side["home"])):
            if xf > 0.0 or xa_ > 0.0:
                prev_xt = t_xt.get(tc)
                if prev_xt is None:
                    t_xt[tc] = [float(xf), float(xa_), 1]
                else:
                    n_xt = int(prev_xt[2])
                    a_eff = max(a_xt, 1.0 / (n_xt + 1))
                    prev_xt[0] = (1.0 - a_eff) * float(prev_xt[0]) + a_eff * float(xf)
                    prev_xt[1] = (1.0 - a_eff) * float(prev_xt[1]) + a_eff * float(xa_)
                    prev_xt[2] = n_xt + 1

        tsr_all = pl.setdefault("team_start_rate", {})
        a_sr = float(PORTFOLIO_CFG.get("rot_alpha", 0.12))
        for tc, side_lbl in ((ht_c, "home"), (at_c, "away")):
            st_set = all_starters_by_side[side_lbl]
            if len(st_set) >= 9:
                tsr = tsr_all.setdefault(tc, {})
                known = set(tsr.keys()) | all_players_by_side[side_lbl]
                for pid in known:
                    tsr[pid] = (1.0 - a_sr) * float(tsr.get(pid, 0.0)) + a_sr * (1.0 if pid in st_set else 0.0)

        # Update team_xi EWMA BEFORE updating individual player states (strictly causal!)
        for tc, side_lbl in ((ht_c, "home"), (at_c, "away")):
            out_list = xi_by_side[side_lbl]
            if len(out_list) >= 8:
                t_off = t_rat = t_def = t_exp = 0.0
                for rec in out_list[:10]:
                    o90, r_eb, d90, ex, _ = self._lookup_outfield_profile(rec, day_ord)
                    t_off += o90
                    t_rat += r_eb
                    t_def += d90
                    t_exp += ex
                cnt = min(10, len(out_list))
                ox = t_off * (10.0 / cnt)
                rx = t_rat / cnt
                dx = t_def * (10.0 / cnt)
                ex = t_exp / cnt
                prev = team_xi.get(tc)
                if prev is None or int(prev[4]) == 0:
                    team_xi[tc] = [ox, rx, dx, ex, 1, season]
                else:
                    a_e = 0.18 if int(prev[4]) >= 4 else (1.0 / (int(prev[4]) + 1))
                    prev[0] = (1.0 - a_e) * prev[0] + a_e * ox
                    prev[1] = (1.0 - a_e) * prev[1] + a_e * rx
                    prev[2] = (1.0 - a_e) * prev[2] + a_e * dx
                    prev[3] = (1.0 - a_e) * prev[3] + a_e * ex
                    prev[4] = int(prev[4]) + 1
                    prev[5] = season

        # Update outfield player states
        gamma = cfg["gamma_outfield"]
        for pid, pname, is_st, mins, rat, off_v, def_v in appearances:
            if pname:
                p_name_map[norm_player_name(pname)] = pid
            if mins <= 0.0:
                continue
            has_r = (not np.isnan(rat)) and rat > 0.0
            st = p_state.get(pid)
            if st is None:
                p_state[pid] = [
                    mins, off_v, mins if has_r else 0.0, (mins * rat) if has_r else 0.0,
                    def_v, 1 if is_st == 1 else 0, day_ord,
                ]
            else:
                w = math.exp(-gamma * max(0, day_ord - int(st[6])))
                st[0] = st[0] * w + mins
                st[1] = st[1] * w + off_v
                st[2] = st[2] * w + (mins if has_r else 0.0)
                st[3] = st[3] * w + ((mins * rat) if has_r else 0.0)
                st[4] = st[4] * w + def_v
                if is_st == 1:
                    st[5] += 1
                st[6] = day_ord

        # Update GK Empirical Bayes from shotmap non-penalty xGOT faced & non-penalty goals conceded
        shots = (content.get("shotmap") or {}).get("shots") or []
        gk_acc = {"home": [0.0, 0.0], "away": [0.0, 0.0]}
        for s in shots:
            if not isinstance(s, dict):
                continue
            if s.get("isOwnGoal"):
                continue
            if str(s.get("situation") or "").lower() == "penalty":
                continue
            tid = s.get("teamId")
            xgot = s.get("expectedGoalsOnTarget")
            is_goal = str(s.get("eventType") or "").lower() == "goal"
            xgot_v = float(xgot) if xgot is not None else 0.0
            if tid == a_tid:
                gk_acc["home"][0] += xgot_v
                if is_goal:
                    gk_acc["home"][1] += 1.0
            elif tid == h_tid:
                gk_acc["away"][0] += xgot_v
                if is_goal:
                    gk_acc["away"][1] += 1.0

        for side_lbl in ("home", "away"):
            gid = gk_ids[side_lbl]
            E_v, G_v = gk_acc[side_lbl]
            if gid is not None and E_v > 0.0:
                if gid not in gk_state:
                    gk_state[gid] = [E_v, G_v, 1]
                else:
                    gk_state[gid][0] += E_v
                    gk_state[gid][1] += G_v
                    gk_state[gid][2] += 1
                pl["lg_E"] = float(pl["lg_E"]) + E_v
                pl["lg_G"] = float(pl["lg_G"]) + G_v

        pl.setdefault("ingested_fotmob_ids", set()).add(int(mid))
        nx_pair = (nx_h, nx_a) if (nx_h is not None and nx_a is not None) else None
        return True, nx_pair, ht_c, at_c, mdate
