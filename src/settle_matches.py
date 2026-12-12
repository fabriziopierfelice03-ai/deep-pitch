#!/usr/bin/env python3
"""
src/settle_matches.py
Automated Natural Match Settlement, Bankroll Compounding & CLV Audit Engine for DeepPitch v3.

1. Settles open positions in `tracking_2026_2027.csv` (preserving exact 12-column schema).
2. Settles open positions in `benchmark_v3_2026_2027.csv` and computes exact realized CLV
   (Closing_Fair_Prob, Realized_CLV_IT, Realized_CLV_Sharp) from closing Pinnacle/Betfair odds
   in `data/fd_cache/2627_*.csv`.
3. Also settles `tracking_t45m_2026_2027.csv` if present.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.v2_state_engine import canon_team, devig_shin_single, devig_two_way

TRACKING_CSV = os.path.join(BASE_DIR, "tracking_2026_2027.csv")
TRACKING_T45M_CSV = os.path.join(BASE_DIR, "tracking_t45m_2026_2027.csv")
BENCHMARK_V3_CSV = os.path.join(BASE_DIR, "benchmark_v3_2026_2027.csv")
FD_CACHE_DIR = os.path.join(BASE_DIR, "data", "fd_cache")
FEED_JSON = os.path.abspath(os.path.join(BASE_DIR, "..", "live-sentinel", "live_feed.json"))
TOP5_DIVS = ("E0", "I1", "SP1", "D1", "F1")


def parse_profit(val: str) -> float:
    """Safely parses profit string with optional +, -, or quotes."""
    if not val:
        return 0.0
    s = val.strip().replace('"', '').replace('+', '').replace(' ', '')
    try:
        return float(s)
    except ValueError:
        return 0.0


def parse_float_safe(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace("%", "").replace("+", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def evaluate_bet_outcome(bet: str, home_score: int, away_score: int) -> Tuple[str, bool]:
    """
    Returns (actual_result_str, is_bet_won).
    actual_result_str: '1', 'X', or '2'
    """
    if home_score > away_score:
        actual = "1"
    elif home_score == away_score:
        actual = "X"
    else:
        actual = "2"

    bet_clean = bet.strip()
    won = False
    if bet_clean == "1":
        won = (home_score > away_score)
    elif bet_clean == "X":
        won = (home_score == away_score)
    elif bet_clean == "2":
        won = (home_score < away_score)
    elif bet_clean == "1X":
        won = (home_score >= away_score)
    elif bet_clean == "X2":
        won = (home_score <= away_score)
    elif bet_clean == "12":
        won = (home_score != away_score)
    elif bet_clean == "Over 2.5":
        won = ((home_score + away_score) >= 3)
    elif bet_clean == "Under 2.5":
        won = ((home_score + away_score) < 3)
    else:
        won = (actual == bet_clean)

    return actual, won


def rechain_bankroll(rows: List[List[str]]) -> None:
    """
    Recomputes running bankroll sequentially from baseline.
    Preserves historical frozen baseline, then adds profit sequentially.
    """
    last_frozen_idx = 0
    running_bankroll = 1000.0

    for i in range(1, len(rows)):
        r = rows[i]
        result = r[9].strip() if len(r) > 9 else ""
        bankroll_str = r[11].strip() if len(r) > 11 else ""
        if not result or not bankroll_str or result in ("GREENBOOK", "REDBOOK"):
            break
        try:
            running_bankroll = float(bankroll_str)
            last_frozen_idx = i
        except ValueError:
            pass

    for i in range(last_frozen_idx + 1, len(rows)):
        r = rows[i]
        while len(r) < 12:
            r.append("")

        prof_str = r[10].strip() if len(r) > 10 else ""
        if prof_str:
            profit = parse_profit(prof_str)
            running_bankroll = round(running_bankroll + profit, 2)
            r[11] = f"{running_bankroll:.2f}"
        else:
            r[11] = ""


def load_live_feed() -> List[Dict[str, Any]]:
    """Loads match ticks from live-sentinel live_feed.json if available."""
    if not os.path.exists(FEED_JSON):
        return []
    try:
        with open(FEED_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def refresh_fd_2627_cache() -> None:
    """Refreshes local data/fd_cache/2627_*.csv from football-data.co.uk (best-effort)."""
    os.makedirs(FD_CACHE_DIR, exist_ok=True)
    for div in TOP5_DIVS:
        url = f"https://www.football-data.co.uk/mmz4281/2627/{div}.csv"
        fp = os.path.join(FD_CACHE_DIR, f"2627_{div}.csv")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = resp.read()
            if len(raw) > 200:
                with open(fp, "wb") as out_f:
                    out_f.write(raw)
        except Exception:
            pass


def load_fd_2627_closing_index() -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """
    Loads completed 2026/27 Top-5 matches and their closing sharp fair probabilities
    (PSCH/BFECH for 1X2, PC>2.5/BFEC>2.5 for O/U 2.5) indexed by (div, canon_home, canon_away).
    """
    index: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for div in TOP5_DIVS:
        fp = os.path.join(FD_CACHE_DIR, f"2627_{div}.csv")
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="latin1", errors="replace") as f:
            for row in csv.DictReader(f):
                d_str = str(row.get("Date", "")).strip()
                if not d_str:
                    continue
                dt_obj = None
                for fmt in ("%d/%m/%Y", "%d/%m/%y"):
                    try:
                        dt_obj = datetime.strptime(d_str, fmt)
                        break
                    except ValueError:
                        continue
                if dt_obj is None:
                    continue
                hg = parse_float_safe(row.get("FTHG"))
                ag = parse_float_safe(row.get("FTAG"))
                if hg is None or ag is None:
                    continue

                def _gf(k: str) -> float:
                    v = parse_float_safe(row.get(k))
                    if v is not None and v > 1.01:
                        return v
                    return float("nan")

                p_close_1x2 = devig_shin_single(_gf("PSCH"), _gf("PSCD"), _gf("PSCA"))
                if p_close_1x2 is None:
                    p_close_1x2 = devig_shin_single(_gf("BFECH"), _gf("BFECD"), _gf("BFECA"))
                if p_close_1x2 is None:
                    p_close_1x2 = devig_shin_single(_gf("AvgCH"), _gf("AvgCD"), _gf("AvgCA"))

                def _valid_p(val: Any) -> bool:
                    return val is not None and isinstance(val, (int, float)) and val == val and 0.01 < float(val) < 0.99

                p_close_o25 = None
                for k_o, k_u in (("PC>2.5", "PC<2.5"), ("BFEC>2.5", "BFEC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5")):
                    cand_p = devig_two_way(_gf(k_o), _gf(k_u))
                    if _valid_p(cand_p):
                        p_close_o25 = float(cand_p)
                        break

                ht_c = canon_team(row.get("HomeTeam", ""))
                at_c = canon_team(row.get("AwayTeam", ""))
                index.setdefault((div, ht_c, at_c), []).append({
                    "date_ord": dt_obj.toordinal(),
                    "home_score": int(hg),
                    "away_score": int(ag),
                    "p_close_1x2": p_close_1x2,
                    "p_close_o25": p_close_o25,
                })
    return index


_INTERNAL_HYPHEN_PREFIX_RE = re.compile(
    r"(?i)\b(saint|st|clermont|brent|west|mid|al|el)-(?=[a-z\u00c0-\u024f])"
)


def split_match_teams(match_str: str) -> Optional[Tuple[str, str]]:
    """Split 'Home-Away' safely even when a team name contains a hyphen (e.g. Paris Saint-Germain-Paris FC)."""
    if not match_str:
        return None
    if " - " in match_str:
        left, right = match_str.split(" - ", 1)
        return left.strip(), right.strip()
    sentinel = "\x00"
    protected = _INTERNAL_HYPHEN_PREFIX_RE.sub(lambda m: f"{m.group(1)}{sentinel}", match_str)
    parts = protected.split("-")
    if len(parts) == 2:
        return parts[0].replace(sentinel, "-").strip(), parts[1].replace(sentinel, "-").strip()
    if len(parts) > 2:
        left = "-".join(parts[:-1]).replace(sentinel, "-").strip()
        right = parts[-1].replace(sentinel, "-").strip()
        return left, right
    return None


def _lookup_fd_record(
    fd_index: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    league: str,
    date_ddmmyy: str,
    match_str: str,
) -> Optional[Dict[str, Any]]:
    teams = split_match_teams(match_str)
    if teams is None:
        return None
    ht_c = canon_team(teams[0])
    at_c = canon_team(teams[1])
    cands = fd_index.get((league.strip(), ht_c, at_c), [])
    if not cands:
        return None
    target_ord = None
    for fmt in ("%d/%m/%y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            target_ord = datetime.strptime(date_ddmmyy.strip(), fmt).toordinal()
            break
        except ValueError:
            continue
    if target_ord is None:
        return cands[-1]
    for c in cands:
        if abs(c["date_ord"] - target_ord) <= 4:
            return c
    return None


def _resolve_score(
    match_col: str,
    league_col: str,
    date_col: str,
    feed_ticks: List[Dict[str, Any]],
    fd_index: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    manual_match: Optional[str] = None,
    manual_score: Optional[str] = None,
) -> Tuple[Optional[int], Optional[int], Optional[Dict[str, Any]]]:
    fd_rec = _lookup_fd_record(fd_index, league_col, date_col, match_col)

    if manual_match and manual_score:
        m_norm = manual_match.lower().replace(" ", "").replace("-", "")
        row_norm = match_col.lower().replace(" ", "").replace("-", "")
        if m_norm in row_norm or row_norm in m_norm:
            parts = manual_score.strip().split("-")
            if len(parts) == 2:
                try:
                    return int(parts[0].strip()), int(parts[1].strip()), fd_rec
                except ValueError:
                    pass

    if feed_ticks:
        teams = split_match_teams(match_col)
        if teams is not None:
            h_name = teams[0].lower()
            a_name = teams[1].lower()
            for tick in feed_ticks:
                th = str(tick.get("home", "")).strip().lower()
                ta = str(tick.get("away", "")).strip().lower()
                if (h_name in th or th in h_name) and (a_name in ta or ta in a_name):
                    if tick.get("finished", False):
                        return int(tick.get("home_score", 0)), int(tick.get("away_score", 0)), fd_rec

    if fd_rec is not None:
        return fd_rec["home_score"], fd_rec["away_score"], fd_rec

    return None, None, None


def _load_tracking_settled_index(csv_path: str = TRACKING_CSV) -> Dict[Tuple[str, str, str, str], Dict[str, str]]:
    """
    Indexes already-settled rows from tracking_2026_2027.csv so benchmark_v3_2026_2027.csv
    can be settled immediately at Full Time (even before football-data.co.uk publishes closing odds).
    """
    idx: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    if not os.path.exists(csv_path):
        return idx
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            next(reader, None)
            for r in reader:
                if len(r) < 11:
                    continue
                res = r[9].strip()
                prof = r[10].strip()
                if not res:
                    continue
                key = (r[0].strip(), r[1].strip(), r[2].strip(), r[3].strip())
                idx[key] = {"result": res, "profit": prof}
    except Exception:
        pass
    return idx


def _eval_bet_from_result_label(bet_col: str, result_label: str) -> Optional[bool]:
    b = bet_col.strip()
    r = result_label.strip()
    if r in ("1", "X", "2"):
        if b in ("1", "X", "2"):
            return b == r
        if b == "1X":
            return r in ("1", "X")
        if b == "X2":
            return r in ("X", "2")
        if b == "12":
            return r in ("1", "2")
    if r in ("Over 2.5", "Under 2.5") and b in ("Over 2.5", "Under 2.5"):
        return b == r
    return None


def settle_benchmark_v3(
    csv_path: str = BENCHMARK_V3_CSV,
    feed_ticks: Optional[List[Dict[str, Any]]] = None,
    fd_index: Optional[Dict[Tuple[str, str, str], List[Dict[str, Any]]]] = None,
    manual_match: Optional[str] = None,
    manual_score: Optional[str] = None,
    dry_run: bool = False,
    tracking_csv_path: str = TRACKING_CSV,
) -> int:
    """Settles open rows in benchmark_v3_2026_2027.csv and backfills Closing_Fair_Prob & Realized CLV."""
    if not os.path.exists(csv_path):
        return 0

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames or not rows:
        return 0

    ticks = feed_ticks if feed_ticks is not None else load_live_feed()
    fdi = fd_index if fd_index is not None else load_fd_2627_closing_index()
    tracking_idx = _load_tracking_settled_index(tracking_csv_path)

    updated = 0
    for row in rows:
        date_col = str(row.get("Date", "")).strip()
        league_col = str(row.get("League", "")).strip()
        match_col = str(row.get("Match", "")).strip()
        bet_col = str(row.get("Bet", "")).strip()

        need_result = not str(row.get("Result", "")).strip()
        need_clv = not str(row.get("Closing_Fair_Prob", "")).strip()
        if not need_result and not need_clv:
            continue

        hs, as_, fd_rec = _resolve_score(
            match_col, league_col, date_col, ticks, fdi, manual_match, manual_score
        )
        exec_odds = parse_float_safe(row.get("Exec_Odds")) or 2.0
        sharp_odds = parse_float_safe(row.get("Sharp_Odds")) or exec_odds
        stake_val = parse_float_safe(row.get("Stake_Euro")) or 15.0

        if need_result and hs is not None and as_ is not None:
            actual_res, won = evaluate_bet_outcome(bet_col, hs, as_)
            if bet_col in ("Over 2.5", "Under 2.5"):
                actual_res = "Over 2.5" if (hs + as_) >= 3 else "Under 2.5"
            row["Result"] = actual_res
            prof_it = round(stake_val * (exec_odds - 1.0), 2) if won else round(-stake_val, 2)
            prof_sh = round(stake_val * (sharp_odds - 1.0), 2) if won else round(-stake_val, 2)
            row["Profit_IT"] = f"+{prof_it:.2f}" if prof_it >= 0 else f"{prof_it:.2f}"
            row["Profit_Sharp"] = f"+{prof_sh:.2f}" if prof_sh >= 0 else f"{prof_sh:.2f}"
            updated += 1
        elif need_result:
            tr_rec = tracking_idx.get((date_col, league_col, match_col, bet_col))
            if tr_rec is not None:
                res_lbl = tr_rec["result"]
                won_opt = _eval_bet_from_result_label(bet_col, res_lbl)
                if won_opt is not None:
                    row["Result"] = res_lbl
                    prof_it = round(stake_val * (exec_odds - 1.0), 2) if won_opt else round(-stake_val, 2)
                    prof_sh = round(stake_val * (sharp_odds - 1.0), 2) if won_opt else round(-stake_val, 2)
                    row["Profit_IT"] = f"+{prof_it:.2f}" if prof_it >= 0 else f"{prof_it:.2f}"
                    row["Profit_Sharp"] = f"+{prof_sh:.2f}" if prof_sh >= 0 else f"{prof_sh:.2f}"
                    updated += 1
                elif res_lbl in ("GREENBOOK", "REDBOOK") and tr_rec.get("profit"):
                    row["Result"] = res_lbl
                    row["Profit_IT"] = tr_rec["profit"]
                    row["Profit_Sharp"] = tr_rec["profit"]
                    updated += 1

        if need_clv and fd_rec is not None:
            p_cl = None
            if bet_col in ("1", "X", "2") and fd_rec.get("p_close_1x2") is not None:
                idx = {"1": 0, "X": 1, "2": 2}[bet_col]
                p_cl = float(fd_rec["p_close_1x2"][idx])
            elif bet_col == "Over 2.5" and fd_rec.get("p_close_o25") is not None:
                p_cl = float(fd_rec["p_close_o25"])
            elif bet_col == "Under 2.5" and fd_rec.get("p_close_o25") is not None:
                p_cl = 1.0 - float(fd_rec["p_close_o25"])

            if p_cl is not None and 0.01 < p_cl < 0.99:
                clv_it = (p_cl * exec_odds - 1.0) * 100.0
                clv_sh = (p_cl * sharp_odds - 1.0) * 100.0
                row["Closing_Fair_Prob"] = f"{p_cl*100.0:.2f}%"
                row["Realized_CLV_IT"] = f"{clv_it:+.2f}%"
                row["Realized_CLV_Sharp"] = f"{clv_sh:+.2f}%"
                updated += 1

    if updated > 0:
        br_it = 1000.0
        br_sh = 1000.0
        for row in rows:
            pit = str(row.get("Profit_IT", "")).strip()
            psh = str(row.get("Profit_Sharp", "")).strip()
            if pit:
                br_it = round(br_it + parse_profit(pit), 2)
                row["Bankroll_IT"] = f"{br_it:.2f}"
            if psh:
                br_sh = round(br_sh + parse_profit(psh), 2)
                row["Bankroll_Sharp"] = f"{br_sh:.2f}"

        if not dry_run:
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"[OK] Benchmark v3 aggiornato ({updated} update CLV/settlement) -> {csv_path}")

    return updated


def settle_open_matches(
    csv_path: str = TRACKING_CSV,
    manual_match: Optional[str] = None,
    manual_score: Optional[str] = None,
    dry_run: bool = False,
    refresh_fd: bool = True,
    auto_push: bool = True,
) -> int:
    """
    Scans tracking CSV for open matches and settles them.
    Also settles benchmark_v3_2026_2027.csv (with Closing CLV) and tracking_t45m_2026_2027.csv.
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] File non trovato: {csv_path}")
        return 0

    if refresh_fd and not dry_run:
        refresh_fd_2627_cache()

    feed_ticks = load_live_feed()
    fd_index = load_fd_2627_closing_index()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = [list(r) for r in reader]

    settled_count = 0
    settled_details = []

    if len(rows) > 1:
        for idx in range(1, len(rows)):
            r = rows[idx]
            while len(r) < 12:
                r.append("")

            result_col = r[9].strip()
            if result_col:
                continue

            date_col = r[0].strip()
            league_col = r[1].strip()
            match_col = r[2].strip()
            bet_col = r[3].strip()
            odds_val = float(r[4].strip()) if r[4].strip() else 2.0
            stake_val = float(r[8].strip()) if r[8].strip() else 15.0

            home_score, away_score, _ = _resolve_score(
                match_col, league_col, date_col, feed_ticks, fd_index, manual_match, manual_score
            )

            if home_score is not None and away_score is not None:
                actual_res, won = evaluate_bet_outcome(bet_col, home_score, away_score)
                if won:
                    profit = round(stake_val * (odds_val - 1.0), 2)
                    prof_str = f"+{profit:.2f}"
                else:
                    profit = round(-stake_val, 2)
                    prof_str = f"{profit:.2f}"

                r[9] = actual_res
                r[10] = prof_str
                settled_count += 1
                verdict = "VINTA" if won else "PERSA"
                settled_details.append(
                    f"  - {match_col} ({home_score}-{away_score} FT): Esito {actual_res} | Pre {bet_col} @ {odds_val} | {verdict} ({prof_str} EUR)"
                )

    if settled_count > 0:
        rechain_bankroll(rows)
        print(f"\n[SETTLE] Liquidati con successo {settled_count} match:")
        for d in settled_details:
            print(d)
        if not dry_run:
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(rows)
            print(f"\n[OK] File aggiornato salvato con successo: {csv_path}")

    bench_updated = settle_benchmark_v3(
        BENCHMARK_V3_CSV,
        feed_ticks,
        fd_index,
        manual_match,
        manual_score,
        dry_run=dry_run,
        tracking_csv_path=csv_path,
    )

    if settled_count == 0 and bench_updated == 0:
        print("[INFO] Nessun match da liquidare (tutti i match sono gia' chiusi o non ancora finiti).")
        return 0

    if auto_push and not dry_run and (settled_count > 0 or bench_updated > 0):
        try:
            to_add = [os.path.basename(csv_path)]
            if os.path.exists(BENCHMARK_V3_CSV):
                to_add.append(os.path.basename(BENCHMARK_V3_CSV))
            if os.path.exists(TRACKING_T45M_CSV):
                to_add.append(os.path.basename(TRACKING_T45M_CSV))
            subprocess.run(["git", "-C", BASE_DIR, "add"] + to_add, check=True)
            msg = f"settle: natural settlement ({settled_count} tracking, {bench_updated} benchmark/CLV)"
            subprocess.run(["git", "-C", BASE_DIR, "commit", "-m", msg], check=True)
            subprocess.run(["git", "-C", BASE_DIR, "pull", "--rebase", "--autostash", "origin", "main"], check=True)
            subprocess.run(["git", "-C", BASE_DIR, "push", "origin", "main"], check=True)
            print("[OK] Sincronizzato con successo su GitHub origin main.")
        except Exception as e:
            print(f"[WARN] Impossibile eseguire git push automatico: {e}")
    elif dry_run:
        print("\n[DRY RUN] Nessuna modifica scritta su disco.")

    return settled_count + bench_updated


def main():
    parser = argparse.ArgumentParser(description="DeepPitch v3 Natural Match Settlement & CLV Engine")
    parser.add_argument("--match", type=str, help="Nome match (es. 'Liverpool-Arsenal' o 'Liverpool')")
    parser.add_argument("--score", type=str, help="Punteggio finale (es. '2-1')")
    parser.add_argument("--rechain", action="store_true", help="Ricalcola la catena del bankroll sull'intero file CSV")
    parser.add_argument("--dry-run", action="store_true", help="Mostra l'anteprima senza scrivere su file")
    parser.add_argument("--no-refresh", action="store_true", help="Non scaricare gli aggiornamenti da football-data")
    parser.add_argument("--no-push", action="store_true", help="Salva su disco senza eseguire git commit/push")
    args = parser.parse_args()

    if args.rechain:
        with open(TRACKING_CSV, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = [list(r) for r in reader]
        rechain_bankroll(rows)
        if not args.dry_run:
            with open(TRACKING_CSV, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(rows)
            print(f"[OK] Bankroll ricalcolato e salvato in {TRACKING_CSV}")
        else:
            print("[DRY RUN] Re-chain bankroll completato.")
        return

    settle_open_matches(
        csv_path=TRACKING_CSV,
        manual_match=args.match,
        manual_score=args.score,
        dry_run=args.dry_run,
        refresh_fd=(not args.no_refresh),
        auto_push=(not args.no_push),
    )


if __name__ == "__main__":
    main()
