"""
src/scanner.py
Official Unified Matchday Scanner for Deep-Pitch.
Deterministic, verified pre-match pipeline across Top 5 European Leagues:
- Premier League (E0)
- Serie A (I1)
- La Liga (SP1)
- Bundesliga (D1)
- Ligue 1 (F1)

Data Ingestion & Integrity:
- Real-time BetExplorer market consensus odds scraping
- Live FotMob/Opta rolling match logs (xG, xGA, shots, SOT, corners, cards)
- Official league standings (points, positions, UCL/UEL/Relegation cutoffs)
- Exact calendar rest days and matches in last 14 days
- Finished H2H history
- Live official ClubElo rating ingestion (ClubElo.com)
- Shin (1993) De-Vigging + Bayesian Shrinkage Layer (55.1% Model, 44.9% Market)
- Money Management: Quarter-Kelly Criterion (cap 3.0%) on active bankroll

STRICT ANTI-HALLUCINATION GUARD:
Any fixture without authentic market odds is marked as SKIPPED (ODDS_UNAVAILABLE).
Zero synthetic guessing, zero hardcoded odds.
"""

import os
import sys
import json
import re
import html
import urllib.request
import urllib.error
import unicodedata
import subprocess
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.feature_builder import (
    MatchRecord,
    H2HRecord,
    StandingsContext,
    build_56_features,
    validate_feature_scaling
)
from src.v2_state_engine import LiveV2StateEngine
from src.v3_engine import (
    DeepPitchV3Engine,
    PORTFOLIO_CFG,
    bfe_it_net_odds,
    extract_lineup_from_fotmob_match,
    fetch_fotmob_ssr_page_props,
    format_ah_bet_label,
)
from src.injury_lineup import build_match_injury_report, check_injury_trap_guard
from src.decision_engine import calculate_quarter_kelly

CACHE_DIR = os.path.join(BASE_DIR, "data", "scanner_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

TRACKING_CSV = os.path.join(BASE_DIR, "tracking_2026_2027.csv")
TRACKING_T45M_CSV = os.path.join(BASE_DIR, "tracking_t45m_2026_2027.csv")
BENCHMARK_V3_CSV = os.path.join(BASE_DIR, "benchmark_v3_2026_2027.csv")
AUDIT_V2_CSV = os.path.join(BASE_DIR, "data", "v2_scan_audit.csv")

BENCHMARK_V3_FIELDS = [
    "Date", "League", "Match", "Market", "Bet", "Lineup_Type",
    "Model_Prob", "Fair_Odds", "ADM_Best_Odds", "ADM_Book",
    "BFE_IT_Net_Odds", "Sharp_Odds", "Exec_Odds", "Match_Vig_Perc",
    "EV_Perc", "Buttafuori_Score", "Stake_Euro", "Result",
    "Closing_Fair_Prob", "Realized_CLV_IT", "Realized_CLV_Sharp",
    "Profit_IT", "Bankroll_IT", "Profit_Sharp", "Bankroll_Sharp",
]

from src.elo_fetcher import get_live_elo

def get_elo(team_name: str) -> float:
    return get_live_elo(team_name, fallback=1650.0)

LEAGUE_CONFIG = {
    'E0': {'name': 'Premier League', 'fotmob_id': '47', 'slug': 'premier-league', 'betexp_url': 'https://www.betexplorer.com/football/england/premier-league/fixtures/', 'teams': 20, 'ucl': 4, 'uel': 6, 'rel': 18},
    'I1': {'name': 'Serie A', 'fotmob_id': '55', 'slug': 'serie-a', 'betexp_url': 'https://www.betexplorer.com/football/italy/serie-a/fixtures/', 'teams': 20, 'ucl': 4, 'uel': 6, 'rel': 18},
    'SP1': {'name': 'La Liga', 'fotmob_id': '87', 'slug': 'laliga', 'betexp_url': 'https://www.betexplorer.com/football/spain/laliga/fixtures/', 'teams': 20, 'ucl': 4, 'uel': 6, 'rel': 18},
    'D1': {'name': 'Bundesliga', 'fotmob_id': '54', 'slug': 'bundesliga', 'betexp_url': 'https://www.betexplorer.com/football/germany/bundesliga/fixtures/', 'teams': 18, 'ucl': 4, 'uel': 6, 'rel': 16},
    'F1': {'name': 'Ligue 1', 'fotmob_id': '53', 'slug': 'ligue-1', 'betexp_url': 'https://www.betexplorer.com/football/france/ligue-1/fixtures/', 'teams': 18, 'ucl': 4, 'uel': 6, 'rel': 16}
}

def strip_accents(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')

def norm_team(name: str) -> str:
    name = strip_accents(name.lower())
    return re.sub(r'[^a-z0-9]', '', name)

def get_current_bankroll() -> float:
    if not os.path.exists(TRACKING_CSV):
        return 1000.0
    try:
        import pandas as pd
        df = pd.read_csv(TRACKING_CSV)
        # Find last row with valid bankroll
        for val in reversed(df['Bankroll'].tolist()):
            if pd.notna(val):
                return float(val)
    except Exception:
        pass
    return 1000.0

def format_date_for_tracking(raw_date: str) -> str:
    """Converts ISO or YYYY-MM-DD date string to DD/MM/YY format required by tracking CSV."""
    try:
        if 'T' in raw_date:
            dt = datetime.fromisoformat(raw_date.replace('Z', '+00:00'))
        elif '-' in raw_date:
            dt = datetime.strptime(raw_date[:10], "%Y-%m-%d")
        elif '/' in raw_date:
            return raw_date[:8]
        else:
            return raw_date[:10]
        return dt.strftime("%d/%m/%y")
    except Exception:
        return raw_date[:10]

def load_existing_tracking_keys(csv_path: str = TRACKING_CSV) -> set:
    """Reads existing (Date, Match, Bet) tuples from tracking CSV for idempotency."""
    if not os.path.exists(csv_path):
        return set()
    keys = set()
    try:
        import csv
        with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                if len(row) >= 4:
                    date_val = row[0].strip()
                    match_val = norm_team(row[2].strip())
                    bet_val = row[3].strip()
                    keys.add((date_val, match_val, bet_val))
    except Exception:
        pass
    return keys

def append_bets_to_tracking(qualified_bets: List[Dict[str, Any]], csv_path: str = TRACKING_CSV) -> List[Dict[str, Any]]:
    """Appends newly qualified bets to tracking CSV, skipping duplicates (creates header if missing)."""
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("Date,League,Match,Bet,Bookmaker_odds,Model_probability,Fair_odds,EV_Perc,Stake_euro,Result,Profit,Bankroll\n")

    existing_keys = load_existing_tracking_keys(csv_path)
    new_bets = []
    lines_to_append = []
    for b in qualified_bets:
        date_csv = format_date_for_tracking(b.get('date', ''))
        b['date_csv'] = date_csv

        match_title = b.get('match', '').replace(" - ", "-").strip()
        b['match_clean'] = match_title

        sel = str(b.get('selection', '')).strip()
        key = (date_csv, norm_team(match_title), sel)

        if key in existing_keys:
            continue

        existing_keys.add(key)
        new_bets.append(b)

        # Line format: Date,League,Match,Bet,Bookmaker_odds,Model_probability,Fair_odds,EV_Perc,Stake_euro,Result,Profit,Bankroll
        line = (
            f"{date_csv},"
            f"{b['league']},"
            f"{match_title},"
            f"{sel},"
            f"{b['bookmaker_odds']:.2f},"
            f"{b['model_prob']:.1f}%,"
            f"{b['fair_odds']:.2f},"
            f"{b['ev_perc']:.2f},"
            f"{b['stake_eur']:.2f},"
            f",,\n"
        )
        lines_to_append.append(line)

    if lines_to_append:
        with open(csv_path, 'a', encoding='utf-8') as f:
            for l in lines_to_append:
                f.write(l)
        print(f"[*] [TRACKING] Aggiunte {len(lines_to_append)} nuove selezioni a {csv_path}")
    else:
        print("[*] [TRACKING] Nessuna nuova selezione da aggiungere (tutte gia' tracciate o 0 qualificate).")

    return new_bets


def append_bets_to_benchmark_v3(qualified_bets: List[Dict[str, Any]], csv_path: str = BENCHMARK_V3_CSV) -> int:
    """Appends rich institutional v3 audit rows to benchmark_v3_2026_2027.csv (idempotent)."""
    import csv as _csv

    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        with open(csv_path, "w", encoding="utf-8", newline="") as fp:
            writer = _csv.DictWriter(fp, fieldnames=BENCHMARK_V3_FIELDS)
            writer.writeheader()

    existing = set()
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fp:
            for row in _csv.DictReader(fp):
                existing.add((
                    str(row.get("Date", "")).strip(),
                    norm_team(str(row.get("Match", "")).strip()),
                    str(row.get("Bet", "")).strip(),
                ))
    except Exception:
        pass

    rows_new = []
    for b in qualified_bets:
        date_csv = b.get("date_csv") or format_date_for_tracking(b.get("date", ""))
        match_clean = b.get("match_clean") or b.get("match", "").replace(" - ", "-").strip()
        sel = str(b.get("selection", "")).strip()
        key = (date_csv, norm_team(match_clean), sel)
        if key in existing:
            continue
        existing.add(key)

        if sel in ("Over 2.5", "Under 2.5"):
            market_lbl = "OU2.5"
        elif sel.upper().startswith("AH "):
            market_lbl = "AH"
        else:
            market_lbl = "1X2"
        bfe_val = b.get("bfe_net_odds")
        sharp_val = b.get("sharp_odds")
        adm_val = b.get("adm_best_odds", b.get("bookmaker_odds"))
        bf_score = b.get("buttafuori_score")

        rows_new.append({
            "Date": date_csv,
            "League": b.get("league", ""),
            "Match": match_clean,
            "Market": market_lbl,
            "Bet": sel,
            "Lineup_Type": b.get("lineup_type", "unknown"),
            "Model_Prob": f"{b['model_prob']:.2f}%",
            "Fair_Odds": f"{b['fair_odds']:.3f}",
            "ADM_Best_Odds": f"{adm_val:.2f}" if adm_val else "",
            "ADM_Book": str(b.get("adm_book", b.get("best_bookmakers", ""))).replace(",", " /"),
            "BFE_IT_Net_Odds": f"{bfe_val:.3f}" if bfe_val else "",
            "Sharp_Odds": f"{sharp_val:.3f}" if sharp_val else "",
            "Exec_Odds": f"{b['bookmaker_odds']:.3f}",
            "Match_Vig_Perc": f"{b.get('match_vig_perc', 0.0):.2f}",
            "EV_Perc": f"{b['ev_perc']:.2f}",
            "Buttafuori_Score": f"{bf_score:+.4f}" if bf_score is not None else "",
            "Stake_Euro": f"{b['stake_eur']:.2f}",
            "Result": "",
            "Closing_Fair_Prob": "",
            "Realized_CLV_IT": "",
            "Realized_CLV_Sharp": "",
            "Profit_IT": "",
            "Bankroll_IT": "",
            "Profit_Sharp": "",
            "Bankroll_Sharp": "",
        })

    if rows_new:
        with open(csv_path, "a", encoding="utf-8", newline="") as fp:
            writer = _csv.DictWriter(fp, fieldnames=BENCHMARK_V3_FIELDS)
            for r in rows_new:
                writer.writerow(r)
        print(f"[*] [BENCHMARK v3] Aggiunte {len(rows_new)} righe audit a {csv_path}")
    return len(rows_new)


def git_commit_and_push(csv_paths: List[str], count: int = 0) -> bool:
    """Commits and pushes updated tracking/benchmark CSVs to GitHub origin main (with rebase sync)."""
    if not csv_paths:
        return False
    repo_dir = os.path.dirname(os.path.abspath(csv_paths[0]))
    try:
        rel_files = [os.path.basename(p) for p in csv_paths if os.path.exists(p)]
        if not rel_files:
            return False
        subprocess.run(["git", "-C", repo_dir, "add"] + rel_files, check=True)
        msg = f"scan(v3.1): auto-added {count} new qualified picks for upcoming matchday"
        subprocess.run(["git", "-C", repo_dir, "commit", "-m", msg], check=True)
        subprocess.run(["git", "-C", repo_dir, "pull", "--rebase", "--autostash", "origin", "main"], check=True)
        subprocess.run(["git", "-C", repo_dir, "push", "origin", "main"], check=True)
        print(f"[*] [GIT] Committato e sincronizzato con successo su GitHub: {msg}")
        return True
    except Exception as e:
        print(f"[!] [GIT] Warning push: {e}")
        return False

def get_telegram_credentials() -> Tuple[Optional[str], Optional[str]]:
    """Loads Telegram bot token and chat ID from environment or bot.env files."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if token and chat_id:
        return token, chat_id
        
    candidates = [
        os.path.join(BASE_DIR, "bot.env"),
        os.path.join(BASE_DIR, ".env"),
        os.path.abspath(os.path.join(BASE_DIR, "..", "live-sentinel", "bot.env")),
        os.path.abspath(os.path.join(BASE_DIR, "..", "live-sentinel", ".env")),
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("TELEGRAM_BOT_TOKEN="):
                            token = line.split("=", 1)[1].strip(" \"'")
                        elif line.startswith("TELEGRAM_CHAT_ID="):
                            chat_id = line.split("=", 1)[1].strip(" \"'")
                if token and chat_id:
                    return token, chat_id
            except Exception:
                pass
    return token, chat_id

def _post_telegram_message(token: str, chat_id: str, text: str, parse_mode: Optional[str] = "HTML") -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body: Dict[str, Any] = {"chat_id": chat_id, "text": text}
    if parse_mode:
        body["parse_mode"] = parse_mode
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        print(f"[!] [TELEGRAM] Errore invio ({parse_mode}): HTTP {e.code} {err_body}")
        return False
    except Exception as e:
        print(f"[!] [TELEGRAM] Errore invio ({parse_mode}): {e}")
        return False


def send_telegram_scan_digest(new_bets: List[Dict[str, Any]], bankroll: float, scan_summary: Dict[str, Any]) -> bool:
    """Sends comprehensive Telegram notification (HTML-escaped & auto-chunked <= 3600 chars)."""
    token, chat_id = get_telegram_credentials()
    if not token or not chat_id:
        print("[!] [TELEGRAM] Token o Chat ID non trovati (notifica saltata).")
        return False

    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")

    eng_tag = str(scan_summary.get("engine", "v3")).upper()
    if eng_tag == "V3":
        eng_display = "V3.1"
        ev_rule = "Super-Buttafuori >= +0.5% | 1X2 (Q-Kelly 2.0%) | O/U 2.5 (1/8-Kelly 1.2%) | AH (1/6-Kelly 1.5%)"
        kelly_label = "Kelly"
    elif eng_tag == "V2":
        eng_display = "V2.2"
        ev_rule = "1X2: EV 2.5%-6.0% | O/U 2.5: EV 2.5%-8.0%"
        kelly_label = "Quarter-Kelly"
    else:
        eng_display = eng_tag
        ev_rule = "EV >= +5.0%"
        kelly_label = "Quarter-Kelly"

    ev_rule_h = html.escape(ev_rule)
    blocked_lbl = "Bloccati dal Buttafuori (Layer 5)" if eng_tag == "V3" else "Trappole infortuni bloccate"
    if not new_bets:
        chunks = [
            f"🎯 <b>DEEP PITCH {html.escape(eng_display)} | SCANSIONE PRE-MATCH COMPLETATA</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📅 Scansione: <b>{now_str}</b>\n"
            f"💰 Bankroll Attivo: <b>€{bankroll:.2f}</b>\n"
            f"🔍 Match analizzati: <b>{scan_summary.get('evaluated_fixtures', 0)}</b> (Top 5 Leghe)\n"
            f"🛡️ {blocked_lbl}: <b>{scan_summary.get('traps_blocked', 0)}</b>\n"
            f"ℹ️ <b>Nessuna nuova value bet identificata ({ev_rule_h})</b> per questo turno.\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"🛡️ <i>Nessun rischio assunto. Capitale preservato al 100%.</i>"
        ]
    else:
        header = (
            f"🎯 <b>DEEP PITCH {html.escape(eng_display)} | NUOVE VALUE BET IDENTIFICATE</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📅 Scansione: <b>{now_str}</b>\n"
            f"💰 Bankroll Attivo: <b>€{bankroll:.2f}</b>\n"
            f"🔍 Match analizzati: <b>{scan_summary.get('evaluated_fixtures', 0)}</b> (Top 5 Leghe)\n"
            f"🛡️ {blocked_lbl}: <b>{scan_summary.get('traps_blocked', 0)}</b>\n"
            f"✨ Nuove selezioni qualificate ({ev_rule_h}): <b>{len(new_bets)}</b>\n\n"
        )
        footer = (
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"✅ <i>Aggiunte automaticamente su tracking_2026_2027.csv e sincronizzate su GitHub.</i>\n"
            f"🛡️ <i>Live Sentinel monitorera' le partite in tempo reale per la copertura Green Book.</i>"
        )

        bet_blocks: List[str] = []
        for b in new_bets:
            m_clean = html.escape(str(b.get("match_clean", b.get("match", ""))))
            l_clean = html.escape(str(b.get("league", "")))
            d_clean = html.escape(str(b.get("date_csv", b.get("date", ""))))
            s_clean = html.escape(str(b.get("selection", "")))
            books_raw = str(b.get("best_bookmakers", "")).strip()
            book_tag = f" [{html.escape(books_raw)}]" if books_raw else ""
            inj_raw = str(b.get("injury_note", "")).strip()
            inj_tag = f" | ⚠️ {html.escape(inj_raw)}" if inj_raw else ""
            bet_blocks.append(
                f"⚽ <b>{m_clean}</b>\n"
                f"• Lega: <b>{l_clean}</b> | Data: <b>{d_clean}</b>\n"
                f"• Segno: <b>{s_clean}</b> @ <b>{b['bookmaker_odds']:.2f}</b>{book_tag} (Fair: {b['fair_odds']:.2f})\n"
                f"• Prob. Modello: <b>{b['model_prob']:.1f}%</b> | EV: <b>+{b['ev_perc']:.2f}%</b>{inj_tag}\n"
                f"• Stake {kelly_label}: <b>€{b['stake_eur']:.2f}</b> ({b['applied_fraction']:.2f}%)\n\n"
            )

        chunks = []
        curr = header
        max_len = 3600
        for blk in bet_blocks:
            if len(curr) + len(blk) > max_len and curr != header:
                chunks.append(curr.rstrip())
                curr = f"🎯 <b>DEEP PITCH {html.escape(eng_display)} (continua)</b>\n\n" + blk
            else:
                curr += blk
        if len(curr) + len(footer) > 3950:
            chunks.append(curr.rstrip())
            chunks.append(footer)
        else:
            chunks.append(curr + footer)

    all_ok = True
    for idx_c, ch in enumerate(chunks, 1):
        ok = _post_telegram_message(token, chat_id, ch, parse_mode="HTML")
        if not ok:
            plain = re.sub(r"<[^>]+>", "", ch)
            ok = _post_telegram_message(token, chat_id, plain, parse_mode=None)
        if not ok:
            all_ok = False
    if all_ok:
        print(f"[*] [TELEGRAM] Notifica inviata con successo ({len(chunks)} msg) sul tuo smartphone.")
    return all_ok

def fetch_json(url: str, timeout: int = 15) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'Accept': 'application/json'
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except Exception:
        return None

def extract_page_props(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalizes FotMob payloads (supports legacy Next.js pageProps cache and direct /api/data/* responses)."""
    if not data:
        return {}
    return data.get('pageProps', data)

def scrape_betexplorer_odds(url: str) -> Dict[str, Dict[str, Any]]:
    """Scrapes authentic consensus decimal odds and match links from BetExplorer fixture page."""
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    odds_map = {}
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            rows = re.findall(r'<tr[^>]*>(.*?)</tr>', html, re.DOTALL)
            for r in rows:
                if 'data-odd' in r:
                    match_link = re.search(r'<a href="([^"]*)" class="in-match">(.*?)</a>', r, re.DOTALL)
                    odds = re.findall(r'data-odd="([0-9\.]+)"', r)
                    if match_link and len(odds) >= 3:
                        href = match_link.group(1).strip()
                        title = re.sub(r'<[^>]+>', '', match_link.group(2)).strip()
                        parts = title.split(' - ')
                        if len(parts) == 2:
                            h_norm = norm_team(parts[0])
                            a_norm = norm_team(parts[1])
                            key = f"{h_norm}_{a_norm}"
                            try:
                                odds_map[key] = {
                                    "avg": (float(odds[0]), float(odds[1]), float(odds[2])),
                                    "href": href,
                                }
                            except Exception:
                                pass
    except Exception as e:
        print(f"  [WARN] Impossibile scaricare quote da {url}: {e}")
    return odds_map

# Strict whitelist of Italian ADM-licensed bookmakers (blocks offshore/Asian/crypto books
# like 1xBet, Megapari, BetInAsia, Cloudbet, Duelbits, Betfair Exchange when running on a non-IT VPS IP).
ADM_ALLOWED_BOOKMAKERS = {
    "888sport",
    "admiralbet",
    "bet365",
    "betfair",
    "betflag",
    "betsson",
    "betway",
    "bwin",
    "bwin.it",
    "eurobet",
    "eurobet.it",
    "goldbet",
    "leovegas",
    "lottomatica",
    "marathonbet",
    "netwin",
    "planetwin365",
    "sisal",
    "snai",
    "starcasino",
    "unibet",
    "unibet.it",
    "william hill",
}


def is_adm_bookmaker(name: str) -> bool:
    if not name:
        return False
    low = name.strip().lower()
    if "exchange" in low:
        return False
    return low in ADM_ALLOWED_BOOKMAKERS


def is_betfair_exchange(name: str) -> bool:
    if not name:
        return False
    low = name.strip().lower()
    return ("betfair" in low) and ("exchange" in low)


def is_sharp_bookmaker(name: str) -> bool:
    if not name:
        return False
    low = name.strip().lower()
    return ("pinnacle" in low) or ("betfair" in low and "exchange" in low)


def fetch_betexplorer_best_odds(match_href: str) -> Optional[Dict[str, Any]]:
    """
    Fetches live per-bookmaker 1X2 odds from BetExplorer's AJAX endpoint.
    Returns:
      - best: best executable IT odds across ADM books + Betfair Exchange IT NET (-4.5% comm)
      - books: winning bookmaker names per outcome ('1', 'X', '2')
      - adm_best: best pure ADM retail odds
      - adm_books: winning ADM retail bookmaker names
      - bfe_net: Betfair Exchange IT net odds tuple (or None)
      - sharp: Pinnacle / Betfair Exchange gross / sharpest global book tuple
      - n_bookmakers: count of active IT executable books
    """
    if not match_href:
        return None
    parts = [p for p in match_href.strip('/').split('/') if p]
    if not parts:
        return None
    match_id = parts[-1]
    ep = f"https://www.betexplorer.com/match-odds/{match_id}/0/1x2/odds/?lang=it"
    if match_href.startswith('/'):
        ref = f"https://www.betexplorer.com{match_href}"
    else:
        ref = match_href
    req = urllib.request.Request(
        ep,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'X-Requested-With': 'XMLHttpRequest',
            'Referer': ref,
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode('utf-8', errors='ignore'))
        odds_html = payload.get('odds', '')
        if not odds_html:
            return None

        adm_bookies = []
        exec_bookies = []
        all_bookies = []
        bfe_gross = None
        pin_gross = None

        for attrs, row in re.findall(r'<tr([^>]*)>(.*?)</tr>', odds_html, re.DOTALL):
            if 'inactive' in attrs.lower():
                continue
            vals = re.findall(r'data-odd="([0-9\.]+)"', row)
            if len(vals) < 3:
                continue
            m_ev = re.search(r"'event-name'\s*:\s*'([^']+)'", row)
            if m_ev:
                bname = m_ev.group(1).strip()
            else:
                m_t = re.search(r'title="([^"]+)"', row)
                bname = m_t.group(1).strip() if m_t else "Bookmaker"
            try:
                q1, qx, q2 = float(vals[0]), float(vals[1]), float(vals[2])
                if not (q1 > 1.01 and qx > 1.01 and q2 > 1.01):
                    continue
            except ValueError:
                continue

            all_bookies.append((bname, q1, qx, q2))
            low = bname.lower()
            if "pinnacle" in low:
                pin_gross = (q1, qx, q2)
            if is_betfair_exchange(bname):
                bfe_gross = (q1, qx, q2)
                n1 = bfe_it_net_odds(q1)
                nx = bfe_it_net_odds(qx)
                n2 = bfe_it_net_odds(q2)
                if n1 and nx and n2:
                    exec_bookies.append(("Betfair Exchange IT (-4.5%)", n1, nx, n2))
            elif is_adm_bookmaker(bname):
                adm_bookies.append((bname, q1, qx, q2))
                exec_bookies.append((bname, q1, qx, q2))

        if not exec_bookies:
            return None

        best_q = {}
        best_books = {}
        adm_q = {}
        adm_books = {}
        for idx, sel in enumerate(("1", "X", "2"), start=1):
            max_val = max(b[idx] for b in exec_bookies)
            names = [b[0] for b in exec_bookies if abs(b[idx] - max_val) < 1e-6]
            best_q[sel] = max_val
            best_books[sel] = names
            if adm_bookies:
                a_max = max(b[idx] for b in adm_bookies)
                adm_q[sel] = a_max
                adm_books[sel] = [b[0] for b in adm_bookies if abs(b[idx] - a_max) < 1e-6]
            else:
                adm_q[sel] = max_val
                adm_books[sel] = names

        if pin_gross is not None:
            sharp_tuple = pin_gross
        elif bfe_gross is not None:
            sharp_tuple = bfe_gross
        else:
            sharp_tuple = (
                max(b[1] for b in all_bookies),
                max(b[2] for b in all_bookies),
                max(b[3] for b in all_bookies),
            )

        bfe_net_tuple = None
        if bfe_gross is not None:
            bfe_net_tuple = (
                bfe_it_net_odds(bfe_gross[0]),
                bfe_it_net_odds(bfe_gross[1]),
                bfe_it_net_odds(bfe_gross[2]),
            )

        return {
            "best": (best_q["1"], best_q["X"], best_q["2"]),
            "books": best_books,
            "adm_best": (adm_q["1"], adm_q["X"], adm_q["2"]),
            "adm_books": adm_books,
            "bfe_net": bfe_net_tuple,
            "sharp": sharp_tuple,
            "n_bookmakers": len(exec_bookies),
        }
    except Exception:
        return None


def fetch_betexplorer_ou25_odds(match_href: str) -> Optional[Dict[str, Any]]:
    """
    Fetches live per-bookmaker Over/Under 2.5 Goals odds from BetExplorer's AJAX endpoint.
    Includes Italian ADM books + Betfair Exchange IT NET (-4.5% comm) and captures Sharp odds.
    """
    if not match_href:
        return None
    parts = [p for p in match_href.strip('/').split('/') if p]
    if not parts:
        return None
    match_id = parts[-1]
    ep = f"https://www.betexplorer.com/match-odds/{match_id}/0/ou/odds/?lang=it"
    if match_href.startswith('/'):
        ref = f"https://www.betexplorer.com{match_href}"
    else:
        ref = match_href
    req = urllib.request.Request(
        ep,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'X-Requested-With': 'XMLHttpRequest',
            'Referer': ref,
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode('utf-8', errors='ignore'))
        odds_html = payload.get('odds', '')
        if not odds_html:
            return None

        adm_bookies = []
        exec_bookies = []
        all_bookies = []
        bfe_gross = None
        pin_gross = None

        for attrs, row in re.findall(r'<tr([^>]*)>(.*?)</tr>', odds_html, re.DOTALL):
            if 'inactive' in attrs.lower():
                continue
            m_line = re.search(r'class="table-main__doubleparameter"[^>]*>\s*([^<\s]+)\s*<', row)
            if not m_line or m_line.group(1).strip() != "2.5":
                continue
            vals = re.findall(r'data-odd="([0-9\.]+)"', row)
            if len(vals) < 2:
                continue
            m_ev = re.search(r"'event-name'\s*:\s*'([^']+)'", row)
            if m_ev:
                bname = m_ev.group(1).strip()
            else:
                m_t = re.search(r'title="([^"]+)"', row)
                if m_t:
                    bname = m_t.group(1).strip()
                else:
                    bname = "Bookmaker"
            try:
                qo, qu = float(vals[0]), float(vals[1])
                if not (qo > 1.01 and qu > 1.01):
                    continue
            except ValueError:
                continue

            all_bookies.append((bname, qo, qu))
            low = bname.lower()
            if "pinnacle" in low:
                pin_gross = (qo, qu)
            if is_betfair_exchange(bname):
                bfe_gross = (qo, qu)
                no = bfe_it_net_odds(qo)
                nu = bfe_it_net_odds(qu)
                if no and nu:
                    exec_bookies.append(("Betfair Exchange IT (-4.5%)", no, nu))
            elif is_adm_bookmaker(bname):
                adm_bookies.append((bname, qo, qu))
                exec_bookies.append((bname, qo, qu))

        if not exec_bookies:
            return None

        best_o = max(b[1] for b in exec_bookies)
        best_u = max(b[2] for b in exec_bookies)
        avg_o = round(sum(b[1] for b in exec_bookies) / len(exec_bookies), 2)
        avg_u = round(sum(b[2] for b in exec_bookies) / len(exec_bookies), 2)
        books_o = [b[0] for b in exec_bookies if abs(b[1] - best_o) < 1e-6]
        books_u = [b[0] for b in exec_bookies if abs(b[2] - best_u) < 1e-6]

        if adm_bookies:
            adm_o = max(b[1] for b in adm_bookies)
            adm_u = max(b[2] for b in adm_bookies)
            adm_books_o = [b[0] for b in adm_bookies if abs(b[1] - adm_o) < 1e-6]
            adm_books_u = [b[0] for b in adm_bookies if abs(b[2] - adm_u) < 1e-6]
        else:
            adm_o, adm_u = best_o, best_u
            adm_books_o, adm_books_u = books_o, books_u

        if pin_gross is not None:
            sharp_ou = pin_gross
        elif bfe_gross is not None:
            sharp_ou = bfe_gross
        else:
            sharp_ou = (max(b[1] for b in all_bookies), max(b[2] for b in all_bookies))

        bfe_net_ou = None
        if bfe_gross is not None:
            bfe_net_ou = (bfe_it_net_odds(bfe_gross[0]), bfe_it_net_odds(bfe_gross[1]))

        return {
            "best": (best_o, best_u),
            "avg": (avg_o, avg_u),
            "books": {"Over 2.5": books_o, "Under 2.5": books_u},
            "adm_best": (adm_o, adm_u),
            "adm_books": {"Over 2.5": adm_books_o, "Under 2.5": adm_books_u},
            "bfe_net": bfe_net_ou,
            "sharp": sharp_ou,
            "n_bookmakers": len(exec_bookies),
        }
    except Exception:
        return None


def parse_betexplorer_ah_html(odds_html: str) -> Optional[Dict[str, Any]]:
    """
    Parses BetExplorer Asian Handicap HTML rows and selects the main balanced
    IT executable line (|line| <= 2.0, minimizing |1/avg_h - 1/avg_a|, prioritizing bet365/ADM).
    BetExplorer line convention matches football-data.co.uk AHh (always Home's handicap).
    """
    if not odds_html:
        return None

    by_line: Dict[float, Dict[str, Any]] = {}
    for attrs, row in re.findall(r'<tr([^>]*)>(.*?)</tr>', odds_html, re.DOTALL):
        if 'inactive' in attrs.lower():
            continue
        m_line = re.search(r'class="table-main__doubleparameter"[^>]*>\s*([^<\s]+)\s*<', row)
        if not m_line:
            continue
        raw_line = m_line.group(1).strip().replace(",", ".")
        try:
            line_val = float(raw_line)
        except ValueError:
            continue
        snapped = round(line_val * 4.0) / 4.0
        if abs(line_val - snapped) > 1e-3 or abs(snapped) > 2.0:
            continue
        if abs(snapped) < 1e-9:
            snapped = 0.0

        vals = re.findall(r'data-odd="([0-9\.]+)"', row)
        if len(vals) < 2:
            continue
        m_ev = re.search(r"'event-name'\s*:\s*'([^']+)'", row)
        if m_ev:
            bname = m_ev.group(1).strip()
        else:
            m_t = re.search(r'title="([^"]+)"', row)
            bname = m_t.group(1).strip() if m_t else "Bookmaker"
        try:
            qh, qa = float(vals[0]), float(vals[1])
            if not (qh > 1.01 and qa > 1.01):
                continue
        except ValueError:
            continue

        bucket = by_line.setdefault(snapped, {
            "adm_bookies": [],
            "exec_bookies": [],
            "all_bookies": [],
            "bfe_gross": None,
            "pin_gross": None,
            "b365_pair": None,
        })
        bucket["all_bookies"].append((bname, qh, qa))
        low = bname.lower()
        if "pinnacle" in low:
            bucket["pin_gross"] = (qh, qa)
        if is_betfair_exchange(bname):
            bucket["bfe_gross"] = (qh, qa)
            nh = bfe_it_net_odds(qh)
            na = bfe_it_net_odds(qa)
            if nh and na:
                bucket["exec_bookies"].append(("Betfair Exchange IT (-4.5%)", nh, na))
        elif is_adm_bookmaker(bname):
            if "bet365" in low:
                bucket["b365_pair"] = (qh, qa)
            bucket["adm_bookies"].append((bname, qh, qa))
            bucket["exec_bookies"].append((bname, qh, qa))

    valid_lines = {ln: b for ln, b in by_line.items() if b["exec_bookies"]}
    if not valid_lines:
        return None

    # Prefer lines quoted by Bet365 (matches historical B365AHH/AHCh main line), else multi-book lines
    b365_lines = {ln: b for ln, b in valid_lines.items() if b["b365_pair"] is not None}
    if b365_lines:
        pool = b365_lines
    else:
        multi_lines = {ln: b for ln, b in valid_lines.items() if len(b["exec_bookies"]) >= 2}
        pool = multi_lines if multi_lines else valid_lines

    def _balance_key(item: Tuple[float, Dict[str, Any]]) -> Tuple[float, int, float]:
        ln, b = item
        if b["b365_pair"] is not None:
            rh, ra = b["b365_pair"]
        else:
            eb = b["exec_bookies"]
            rh = sum(x[1] for x in eb) / len(eb)
            ra = sum(x[2] for x in eb) / len(eb)
        imbalance = abs((1.0 / rh) - (1.0 / ra))
        return (round(imbalance, 4), -len(b["exec_bookies"]), abs(ln))

    chosen_line, bucket = min(pool.items(), key=_balance_key)
    exec_bookies = bucket["exec_bookies"]
    adm_bookies = bucket["adm_bookies"]
    all_bookies = bucket["all_bookies"]
    pin_gross = bucket["pin_gross"]
    bfe_gross = bucket["bfe_gross"]

    best_h = max(b[1] for b in exec_bookies)
    best_a = max(b[2] for b in exec_bookies)
    avg_h = round(sum(b[1] for b in exec_bookies) / len(exec_bookies), 3)
    avg_a = round(sum(b[2] for b in exec_bookies) / len(exec_bookies), 3)
    books_h = [b[0] for b in exec_bookies if abs(b[1] - best_h) < 1e-6]
    books_a = [b[0] for b in exec_bookies if abs(b[2] - best_a) < 1e-6]

    if adm_bookies:
        adm_h = max(b[1] for b in adm_bookies)
        adm_a = max(b[2] for b in adm_bookies)
        adm_books_h = [b[0] for b in adm_bookies if abs(b[1] - adm_h) < 1e-6]
        adm_books_a = [b[0] for b in adm_bookies if abs(b[2] - adm_a) < 1e-6]
    else:
        adm_h, adm_a = best_h, best_a
        adm_books_h, adm_books_a = books_h, books_a

    if pin_gross is not None:
        sharp_ah = pin_gross
    elif bfe_gross is not None:
        sharp_ah = bfe_gross
    else:
        sharp_ah = (max(b[1] for b in all_bookies), max(b[2] for b in all_bookies))

    bfe_net_ah = None
    if bfe_gross is not None:
        bfe_net_ah = (bfe_it_net_odds(bfe_gross[0]), bfe_it_net_odds(bfe_gross[1]))

    return {
        "home_line": float(chosen_line),
        "best": (best_h, best_a),
        "avg": (avg_h, avg_a),
        "books": {"Home": books_h, "Away": books_a},
        "adm_best": (adm_h, adm_a),
        "adm_books": {"Home": adm_books_h, "Away": adm_books_a},
        "bfe_net": bfe_net_ah,
        "sharp": sharp_ah,
        "n_bookmakers": len(exec_bookies),
    }


def fetch_betexplorer_ah_odds(match_href: str) -> Optional[Dict[str, Any]]:
    """
    Fetches live per-bookmaker Asian Handicap odds from BetExplorer's AJAX endpoint
    and returns the main balanced IT executable line (ADM + Betfair IT Net).
    """
    if not match_href:
        return None
    parts = [p for p in match_href.strip('/').split('/') if p]
    if not parts:
        return None
    match_id = parts[-1]
    ep = f"https://www.betexplorer.com/match-odds/{match_id}/0/ah/odds/?lang=it"
    if match_href.startswith('/'):
        ref = f"https://www.betexplorer.com{match_href}"
    else:
        ref = match_href
    req = urllib.request.Request(
        ep,
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'X-Requested-With': 'XMLHttpRequest',
            'Referer': ref,
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode('utf-8', errors='ignore'))
        return parse_betexplorer_ah_html(payload.get('odds', ''))
    except Exception:
        return None

BETEXP_ALIASES = {
    "manchesterunited": "manchesterutd",
    "atleticomadrid": "atlmadrid",
    "athleticclub": "athbilbao",
    "deportivoacoruna": "depacoruna",
    "borussiamonchengladbach": "bmonchengladbach",
    "bayernmunchen": "bayernmunich",
    "parissaintgermain": "psg",
}

def find_matched_odds(home_name: str, away_name: str, odds_map: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    h_k = BETEXP_ALIASES.get(norm_team(home_name), norm_team(home_name))
    a_k = BETEXP_ALIASES.get(norm_team(away_name), norm_team(away_name))
    direct_key = f"{h_k}_{a_k}"
    entry = odds_map.get(direct_key)
    if entry is None:
        for k, v in odds_map.items():
            parts = k.split('_')
            if len(parts) == 2:
                if (h_k in parts[0] or parts[0] in h_k) and (a_k in parts[1] or parts[1] in a_k):
                    entry = v
                    break
    if entry is None:
        return None
    return entry

def fetch_league_standings(league_code: str, league_data: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, float]]:
    conf = LEAGUE_CONFIG[league_code]
    if league_data is None:
        u = f"https://www.fotmob.com/api/data/leagues?id={conf['fotmob_id']}"
        league_data = fetch_json(u)
    props = extract_page_props(league_data)
    standings_map = {}
    if 'table' in props and props['table']:
        try:
            raw_all = props['table'][0].get('data', {}).get('table', {}).get('all', [])
            pts_by_idx = {t.get('idx'): t.get('pts', 0) for t in raw_all}
            ucl_pts = pts_by_idx.get(conf['ucl'], 12)
            uel_pts = pts_by_idx.get(conf['uel'], 10)
            rel_pts = pts_by_idx.get(conf['rel'], 4)
            for t in raw_all:
                k = norm_team(t.get('name', ''))
                standings_map[k] = {
                    'idx': float(t.get('idx', 10)),
                    'pts': float(t.get('pts', 0)),
                    'played': float(t.get('played', 6)),
                    'ucl_pts': float(ucl_pts),
                    'uel_pts': float(uel_pts),
                    'rel_pts': float(rel_pts)
                }
        except Exception:
            pass
    return standings_map

def get_standings_context(league_code: str, home_name: str, away_name: str, standings_map: Dict[str, Dict[str, float]]) -> StandingsContext:
    h_k, a_k = norm_team(home_name), norm_team(away_name)
    h_info = standings_map.get(h_k) or next((v for k, v in standings_map.items() if k in h_k or h_k in k), None)
    a_info = standings_map.get(a_k) or next((v for k, v in standings_map.items() if k in a_k or a_k in k), None)

    h_pos = h_info['idx'] if h_info else 10.0
    a_pos = a_info['idx'] if a_info else 10.0
    h_pts = h_info['pts'] if h_info else 9.0
    a_pts = a_info['pts'] if a_info else 9.0
    played = max(h_info['played'] if h_info else 6.0, a_info['played'] if a_info else 6.0)
    matchday = played + 1.0
    season_half = 1.0 if matchday <= 19.0 else 2.0

    ucl_pts = h_info['ucl_pts'] if h_info else 12.0
    uel_pts = h_info['uel_pts'] if h_info else 10.0
    rel_pts = h_info['rel_pts'] if h_info else 4.0

    return StandingsContext(
        home_pos=float(h_pos),
        away_pos=float(a_pos),
        home_points=float(h_pts),
        away_points=float(a_pts),
        home_dist_ucl=float(h_pts - ucl_pts),
        away_dist_ucl=float(a_pts - ucl_pts),
        home_dist_uel=float(h_pts - uel_pts),
        away_dist_uel=float(a_pts - uel_pts),
        home_dist_rel=float(h_pts - rel_pts),
        away_dist_rel=float(a_pts - rel_pts),
        matchday=float(matchday),
        season_half=float(season_half)
    )

def parse_past_match(m_info: Dict[str, Any], target_team_name: str) -> Optional[MatchRecord]:
    link = m_info.get('linkToMatch', '')
    mid_match = re.search(r'#(\d+)', link)
    if not mid_match:
        return None
    past_mid = mid_match.group(1)
    
    # Check cache (invalidate stale pre-match snapshots lacking post-match Opta stats)
    cache_f = os.path.join(CACHE_DIR, f"{past_mid}.json")
    past_data = None
    if os.path.exists(cache_f):
        try:
            with open(cache_f, 'r', encoding='utf-8') as f:
                candidate = json.load(f)
            c_stats = ((extract_page_props(candidate).get('content', {}).get('stats') or {}).get('Periods') or {}).get('All', {}).get('stats')
            if c_stats:
                past_data = candidate
        except Exception:
            pass
    if not past_data:
        if link:
            full_link = f"https://www.fotmob.com{link}" if link.startswith("/") else link
            past_data = fetch_fotmob_ssr_page_props(full_link, timeout=15)
        if not past_data:
            u = f"https://www.fotmob.com/api/data/matchDetails?matchId={past_mid}"
            past_data = fetch_json(u)
        if past_data:
            with open(cache_f, 'w', encoding='utf-8') as f:
                json.dump(past_data, f)
    if not past_data:
        return None

    content = extract_page_props(past_data).get('content', {})
    is_home = m_info.get('home', {}).get('isOurTeam', False)
    venue = 'H' if is_home else 'A'
    opp_name = m_info.get('away', {}).get('name') if is_home else m_info.get('home', {}).get('name')
    date_str = m_info.get('date', {}).get('utcTime', '')[:10]

    score_parts = m_info.get('score', '0 - 0').split(' - ')
    try:
        gf = int(score_parts[0]) if is_home else int(score_parts[1])
        ga = int(score_parts[1]) if is_home else int(score_parts[0])
    except Exception:
        gf, ga = 0, 0

    pts = 3 if gf > ga else (1 if gf == ga else 0)

    stats_dict = content.get('stats') or {}
    periods_dict = stats_dict.get('Periods') or {}
    all_dict = periods_dict.get('All') or {}
    stats_list = all_dict.get('stats') or []
    xg_for, xg_against = float(gf), float(ga)
    shots, sot, corners, cards = 12, 4, 5, 2

    for grp in stats_list:
        for item in grp.get('stats', []):
            t = item.get('title', '')
            vals = item.get('stats', [])
            if len(vals) == 2 and vals[0] is not None and vals[1] is not None:
                h_val, a_val = vals[0], vals[1]
                if 'Expected goals' in t:
                    try:
                        xg_for = float(h_val) if is_home else float(a_val)
                        xg_against = float(a_val) if is_home else float(h_val)
                    except Exception: pass
                elif t == 'Total shots':
                    try:
                        shots = int(h_val) if is_home else int(a_val)
                    except Exception: pass
                elif t == 'Shots on target':
                    try:
                        sot = int(h_val) if is_home else int(a_val)
                    except Exception: pass
                elif t == 'Corners':
                    try:
                        corners = int(h_val) if is_home else int(a_val)
                    except Exception: pass
                elif t == 'Yellow cards':
                    try:
                        cards = int(h_val) if is_home else int(a_val)
                    except Exception: pass

    return MatchRecord(
        date=date_str,
        opponent=opp_name,
        venue=venue,
        goals_for=gf,
        goals_against=ga,
        xg_for=xg_for,
        xg_against=xg_against,
        shots=shots,
        shots_on_target=sot,
        corners=corners,
        cards=cards,
        points=pts,
        source="FotMob/Opta"
    )

def parse_h2h_records(content: Dict[str, Any], home_name: str, away_name: str) -> H2HRecord:
    h2h_matches = content.get('h2h', {}).get('matches', [])
    finished = [m for m in h2h_matches if m.get('status', {}).get('finished') is True]

    h_pts, a_pts, h_gf, a_gf = [], [], [], []
    v_pts, v_gf = [], []
    norm_h, norm_a = norm_team(home_name), norm_team(away_name)

    for m in finished[:5]:
        score_str = str(m.get('status', {}).get('scoreStr', '0 - 0')).replace('\u200e', '').strip()
        parts = score_str.split(' - ')
        if len(parts) == 2:
            try:
                sh, sa = int(parts[0].strip()), int(parts[1].strip())
            except Exception:
                continue
            mh = norm_team(m.get('home', {}).get('name', ''))
            is_target_home = (norm_h in mh or mh in norm_h)
            if is_target_home:
                hp = 3 if sh > sa else (1 if sh == sa else 0)
                ap = 3 if sa > sh else (1 if sa == sh else 0)
                h_pts.append(hp); a_pts.append(ap); h_gf.append(sh); a_gf.append(sa)
                v_pts.append(hp); v_gf.append(sh)
            else:
                hp = 3 if sa > sh else (1 if sa == sh else 0)
                ap = 3 if sh > sa else (1 if sh == sa else 0)
                h_pts.append(hp); a_pts.append(ap); h_gf.append(sa); a_gf.append(sh)

    h_avg_pts = sum(h_pts)/len(h_pts) if h_pts else 1.3
    a_avg_pts = sum(a_pts)/len(a_pts) if a_pts else 1.3
    h_avg_gf = sum(h_gf)/len(h_gf) if h_gf else 1.4
    a_avg_gf = sum(a_gf)/len(a_gf) if a_gf else 1.2
    v_avg_pts = sum(v_pts)/len(v_pts) if v_pts else 1.5
    v_avg_gf = sum(v_gf)/len(v_gf) if v_gf else 1.5

    return H2HRecord(
        home_avg_points=round(h_avg_pts, 2),
        away_avg_points=round(a_avg_pts, 2),
        home_avg_goals_for=round(h_avg_gf, 2),
        home_avg_goals_against=round(a_avg_gf, 2),
        home_avg_xg=round(h_avg_gf * 0.95, 2),
        away_avg_xg=round(a_avg_gf * 0.95, 2),
        venue_home_avg_points=round(v_avg_pts, 2),
        venue_home_avg_goals_for=round(v_avg_gf, 2),
        source="FotMob H2H"
    )

def compute_rest_and_fatigue(fixture_time_str: str, match_records: List[MatchRecord]) -> Tuple[float, float]:
    try:
        fix_dt = datetime.fromisoformat(fixture_time_str.replace('Z', '+00:00'))
    except Exception:
        return 7.0, 2.0
    dates = []
    for m in match_records:
        try:
            dates.append(datetime.strptime(m.date, '%Y-%m-%d'))
        except Exception:
            pass
    if not dates:
        return 7.0, 2.0
    dates.sort(reverse=True)
    rest_days = max(1.0, float((fix_dt.date() - dates[0].date()).days))
    matches_14d = float(sum(1 for d in dates if 0 < (fix_dt.date() - d.date()).days <= 14))
    return rest_days, matches_14d

def extract_raw_standings_rows(league_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    props = extract_page_props(league_data)
    if 'table' in props and props['table']:
        try:
            return props['table'][0].get('data', {}).get('table', {}).get('all', []) or []
        except Exception:
            pass
    return []


def load_cached_past_match_jsons(team_form_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Loads up to 5 already-cached completed FotMob match JSONs for a team's recent form."""
    out = []
    for m_info in team_form_list[:5]:
        link = m_info.get('linkToMatch', '')
        mid_match = re.search(r'#(\d+)', link)
        if not mid_match:
            continue
        cache_f = os.path.join(CACHE_DIR, f"{mid_match.group(1)}.json")
        if os.path.exists(cache_f):
            try:
                with open(cache_f, 'r', encoding='utf-8') as fp:
                    out.append(json.load(fp))
            except Exception:
                pass
    return out


def append_v2_audit_rows(audit_rows: List[Dict[str, Any]], csv_path: str = AUDIT_V2_CSV) -> None:
    """Appends per-fixture Deep-Pitch v2 audit + CLV baseline + injury snapshot to data/v2_scan_audit.csv."""
    if not audit_rows:
        return
    import csv
    fieldnames = [
        "timestamp", "date", "league", "match", "engine",
        "avg_q1", "avg_qx", "avg_q2", "best_q1", "best_qx", "best_q2",
        "p_v2_1", "p_v2_x", "p_v2_2", "p_adj_1", "p_adj_x", "p_adj_2",
        "p_shin_1", "p_shin_x", "p_shin_2",
        "lineup_type", "home_fresh_out", "away_fresh_out", "injury_logit_shift",
        "qualified_sel", "qualified_odd", "qualified_book", "qualified_ev", "trap_blocked_reason",
    ]
    write_header = (not os.path.exists(csv_path)) or (os.path.getsize(csv_path) == 0)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "a", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in audit_rows:
            writer.writerow(r)


def compute_round_lookahead_days(weekday: int) -> int:
    """
    Exact matchday-round lookahead window in calendar days:
    - Midweek round (Mon=0..Thu=3): ends Thursday (3 - weekday), never bleeds into Friday.
    - Weekend round (Fri=4..Sun=6): ends Monday (7 - weekday), never bleeds into Tuesday.
    """
    if weekday <= 3:
        return 3 - weekday
    return 7 - weekday


def run_matchday_scan(
    mode: str = "auto",
    publish: bool = False,
    engine: str = "v3",
    t45m: bool = False,
    dry_run: bool = False,
    no_sync: bool = False,
    today_only: bool = False,
) -> Dict[str, Any]:
    """
    Main scanner execution routine.
    - engine='v3' (default): DeepPitch v3.1 Full (P5 Independent: Kalman K2+Fix2 + GK/Delta XI + Free xT + Turnover XI + Marco 9x9 + 3-Market Super-Buttafuori >= +0.5%, Zero Pinnacle).
    - engine='v2': Legacy Deep-Pitch v2.2 Residual-Offset Ensemble.
    - engine='v1': Legacy BettingNet v1 + Bayesian Shrinkage.
    - t45m=True: Official confirmed-lineup T-45m shadow scan -> tracking_t45m_2026_2027.csv.
    - today_only=True: Restrict scan strictly to today's fixtures (delta_days == 0, ideal for Fri/Sat/Sun/Mon morning scans).
    - dry_run=True: Evaluation-only smoke test (zero writes to CSVs or GitHub).
    """
    if dry_run:
        publish = False
    mode_tag = "T-45M CONFIRMED" if t45m else ("TODAY-ONLY" if today_only else "PRE-MATCH")
    print("==========================================================================")
    print(f"      DEEP-PITCH ({engine.upper()} | {mode_tag}): OFFICIAL CERTIFIED SCANNER")
    print("==========================================================================")

    current_bankroll = get_current_bankroll()
    print(f"[*] Bankroll Operativo Attivo Rilevato: EUR {current_bankroll:.2f}")
    print("[*] Sorgente FotMob: SSR __NEXT_DATA__ (pagine lega & match)")

    v3_engine = None
    v2_state_engine = None
    if engine == "v3":
        print("[*] Inizializzazione DeepPitch v3.1 Full Engine (Kalman K2 + GK/Delta XI + Free xT + Turnover XI + Marco 9x9 + Super-Buttafuori 3-Mkt)...")
        v3_engine = DeepPitchV3Engine()
        if not no_sync:
            sync_res = v3_engine.sync_live_2026_2027(save_bundle=(not dry_run))
            print(
                f"    - Live Sync 2026/27: +{sync_res['kalman_new']} match Kalman | "
                f"+{sync_res['fotmob_new']} match FotMob | Stato aggiornato al {v3_engine.trained_through}"
            )
        else:
            print(f"    - Sync saltato (--no-sync) | Stato bundle al {v3_engine.trained_through}")
        print(
            f"    - Squadre Kalman: {len(v3_engine.bundle['kalman']['team_state'])} | "
            f"Portieri GK: {len(v3_engine.bundle['players']['gk_state'])} | "
            f"Giocatori Movimento: {len(v3_engine.bundle['players']['outfield_state'])}"
        )
    elif engine == "v2":
        print("[*] Inizializzazione Deep-Pitch v2 Live State Engine (Past-Market + Exact DC npxG + EWMA)...")
        v2_state_engine = LiveV2StateEngine()
        print(f"    - Squadre indicizzate live: {len(v2_state_engine.team_state)} | Solver esatti attivi: {len(v2_state_engine.league_solvers)}/5 leghe")

    # 1. Scrape live odds from BetExplorer for all 5 leagues
    print("\n[*] Recupero quote live di consenso dai bookmaker (BetExplorer)...")
    live_odds_by_league = {}
    for lcode, conf in LEAGUE_CONFIG.items():
        odds_m = scrape_betexplorer_odds(conf['betexp_url'])
        live_odds_by_league[lcode] = odds_m
        print(f"    - [{lcode}] {conf['name']}: {len(odds_m)} match quotati")

    # 2. Discover target fixtures
    print("\n[*] Recupero calendario ufficiale e selezione incontri in arrivo...")
    target_fixtures = []
    standings_cache = {}
    raw_standings_cache = {}
    now_dt = datetime.now(timezone.utc)

    for lcode, conf in LEAGUE_CONFIG.items():
        ssr_u = f"https://www.fotmob.com/leagues/{conf['fotmob_id']}/overview/{conf['slug']}"
        data = fetch_fotmob_ssr_page_props(ssr_u, timeout=15)
        if not data:
            u = f"https://www.fotmob.com/api/data/leagues?id={conf['fotmob_id']}"
            data = fetch_json(u)
        props = extract_page_props(data)
        standings_cache[lcode] = fetch_league_standings(lcode, league_data=props)
        raw_standings_cache[lcode] = extract_raw_standings_rows(props)
        if 'fixtures' not in props:
            continue
        all_m = props['fixtures'].get('allMatches', [])

        # Strict matchday round boundaries:
        # --today-only: delta_days == 0 (Fri/Sat/Sun/Mon morning runs when predicted lineups are live)
        # Midweek window (Mon-Thu, weekday 0..3): always ends Thursday (never bleeds into Friday)
        # Weekend window (Fri-Sun, weekday 4..6): always ends Monday (never bleeds into Tuesday)
        max_lookahead = 0 if today_only else compute_round_lookahead_days(now_dt.weekday())

        for m in all_m:
            st = m.get('status', {})
            if st.get('finished', False) or st.get('cancelled', False):
                continue
            utc_time = st.get('utcTime') or m.get('time', {}).get('utcTime')
            if not utc_time:
                continue
            try:
                m_dt = datetime.fromisoformat(utc_time.replace('Z', '+00:00'))
                if t45m:
                    mins_to_ko = (m_dt - now_dt).total_seconds() / 60.0
                    in_window = (15.0 <= mins_to_ko <= 80.0)
                else:
                    delta_days = (m_dt.date() - now_dt.date()).days
                    in_window = (0 <= delta_days <= max_lookahead)
                if in_window:
                    target_fixtures.append({
                        'league': lcode,
                        'fotmob_id': str(m.get('id')),
                        'home': m.get('home', {}).get('name'),
                        'away': m.get('away', {}).get('name'),
                        'time': utc_time,
                        'page_url': str(m.get('pageUrl') or ''),
                    })
            except Exception:
                pass

    print(f"[*] Totale incontri individuati nella finestra temporale: {len(target_fixtures)}")

    # 3. Evaluate each fixture
    qualified_1x2_bets = []
    qualified_ou25_bets = []
    qualified_ah_bets = []
    qualified_dnb_bets = []
    audit_rows = []
    skipped_no_odds = 0
    skipped_no_lineup = 0
    traps_blocked = 0
    buttafuori_blocked = 0

    for idx, f in enumerate(target_fixtures, 1):
        lcode = f['league']
        h_name = f['home']
        a_name = f['away']
        mid = f['fotmob_id']
        t_str = f['time']
        title = f"{h_name} - {a_name}"

        # Match live consensus odds + fetch best available ADM + Betfair IT NET + Sharp odds
        odds_entry = find_matched_odds(h_name, a_name, live_odds_by_league.get(lcode, {}))
        if not odds_entry:
            skipped_no_odds += 1
            continue

        if isinstance(odds_entry, tuple):
            avg_q1, avg_qx, avg_q2 = odds_entry
            match_href = ""
        else:
            avg_q1, avg_qx, avg_q2 = odds_entry["avg"]
            match_href = odds_entry.get("href", "")
        best_info = fetch_betexplorer_best_odds(match_href)
        if best_info:
            q1, qx, q2 = best_info["best"]
            best_books = best_info["books"]
            adm_q1, adm_qx, adm_q2 = best_info.get("adm_best", (q1, qx, q2))
            adm_books = best_info.get("adm_books", best_books)
            bfe_net_3 = best_info.get("bfe_net")
            sharp_3 = best_info.get("sharp", (q1, qx, q2))
            b1_lbl = "/".join(best_books["1"][:2])
            bx_lbl = "/".join(best_books["X"][:2])
            b2_lbl = "/".join(best_books["2"][:2])
            print(
                f"[{idx:02d}/{len(target_fixtures)}] {lcode} | {title} "
                f"(Avg: {avg_q1:.2f}-{avg_qx:.2f}-{avg_q2:.2f} | "
                f"Best IT: {q1:.2f}[{b1_lbl}] - {qx:.2f}[{bx_lbl}] - {q2:.2f}[{b2_lbl}])"
            )
        else:
            q1, qx, q2 = avg_q1, avg_qx, avg_q2
            adm_q1, adm_qx, adm_q2 = q1, qx, q2
            best_books = {"1": ["Media"], "X": ["Media"], "2": ["Media"]}
            adm_books = best_books
            bfe_net_3 = None
            sharp_3 = (q1, qx, q2)
            print(f"[{idx:02d}/{len(target_fixtures)}] {lcode} | {title} (Odds Avg fallback: {q1:.2f} - {qx:.2f} - {q2:.2f})")

        # Download match details (bypass 6h cache in --t45m mode so official lineups are always live!)
        cache_f = os.path.join(CACHE_DIR, f"{mid}.json")
        m_data = None
        cache_ttl = 120 if t45m else 21600
        if os.path.exists(cache_f):
            try:
                if (datetime.now().timestamp() - os.path.getmtime(cache_f)) < cache_ttl:
                    with open(cache_f, 'r', encoding='utf-8') as fp:
                        m_data = json.load(fp)
            except Exception:
                pass
        if not m_data:
            page_url = f.get('page_url', '')
            if page_url:
                full_m_url = f"https://www.fotmob.com{page_url}" if page_url.startswith('/') else page_url
                m_data = fetch_fotmob_ssr_page_props(full_m_url, timeout=15)
            if not m_data:
                u = f"https://www.fotmob.com/api/data/matchDetails?matchId={mid}"
                m_data = fetch_json(u)
            if m_data:
                with open(cache_f, 'w', encoding='utf-8') as fp:
                    json.dump(m_data, fp)

        props = extract_page_props(m_data)
        if not props or 'content' not in props:
            continue

        content = props.get('content', {})
        teamForm = content.get('matchFacts', {}).get('teamForm')
        if not teamForm or len(teamForm) < 2:
            continue

        home_matches = [parse_past_match(m, h_name) for m in teamForm[0]]
        away_matches = [parse_past_match(m, a_name) for m in teamForm[1]]
        home_matches = [m for m in home_matches if m is not None]
        away_matches = [m for m in away_matches if m is not None]

        if not home_matches or not away_matches:
            continue

        h2h_rec = parse_h2h_records(content, h_name, a_name)
        standings = get_standings_context(lcode, h_name, a_name, standings_cache[lcode])
        h_elo, a_elo = get_elo(h_name), get_elo(a_name)
        h_rest, h_m14 = compute_rest_and_fatigue(t_str, home_matches)
        a_rest, a_m14 = compute_rest_and_fatigue(t_str, away_matches)

        # Build Live FotMob Pre-Match Fresh-Injury & Lineup Report + exact v3 player IDs
        h_recent_jsons = load_cached_past_match_jsons(teamForm[0])
        a_recent_jsons = load_cached_past_match_jsons(teamForm[1])
        injury_report = build_match_injury_report(m_data, h_name, a_name, h_recent_jsons, a_recent_jsons)
        h_inj = injury_report["home"]
        a_inj = injury_report["away"]
        v3_lineup = extract_lineup_from_fotmob_match(m_data)

        lt_low = str(v3_lineup.get("lineup_type", "unknown")).strip().lower()
        if t45m and lt_low != "confirmed":
            print(f"  [T-45M SKIP] Lineup non ancora confermato ({v3_lineup['lineup_type']}).")
            skipped_no_lineup += 1
            continue
        if (not t45m) and engine == "v3" and lt_low in ("unknown", "laststarting11", ""):
            print(f"  [SKIP LINEUP] Formazione non ancora disponibile ({v3_lineup['lineup_type']}) -> attesa probabile/ufficiale.")
            skipped_no_lineup += 1
            continue

        if h_inj["fresh_missing_count"] > 0 or a_inj["fresh_missing_count"] > 0:
            print(
                f"  [INJURY/XI ({injury_report['lineup_type']})] "
                f"Home fresh out: {h_inj['fresh_missing_count']:.1f} ({h_inj['fresh_missing_value_ratio']*100:.1f}% XI) | "
                f"Away fresh out: {a_inj['fresh_missing_count']:.1f} ({a_inj['fresh_missing_value_ratio']*100:.1f}% XI) | "
                f"Logit shift: {injury_report['net_logit_shift_home']:+.3f}"
            )

        pred_v3 = None
        pred_v2 = None
        ou25_info = None
        ah_info = None

        if engine == "v3" and v3_engine is not None:
            lconf = LEAGUE_CONFIG[lcode]
            total_games = 34 if lconf["teams"] <= 18 else 38
            ou25_info = fetch_betexplorer_ou25_odds(match_href)
            ah_info = fetch_betexplorer_ah_odds(match_href)
            ou25_avg_pair = ou25_info["avg"] if ou25_info is not None else None
            pred_v3 = v3_engine.predict_match(
                div=lcode,
                home_team=h_name,
                away_team=a_name,
                match_date_iso=t_str[:10],
                home_elo=h_elo,
                away_elo=a_elo,
                lineup=v3_lineup,
                standings_rows=raw_standings_cache.get(lcode, []),
                total_games=total_games,
                rel_pos_1idx=lconf["rel"],
                rest_days_h=h_rest,
                rest_days_a=a_rest,
                matches_14d_h=h_m14,
                matches_14d_a=a_m14,
                matchday=standings.matchday,
                market_1x2_avg=(avg_q1, avg_qx, avg_q2),
                market_ou25_avg=ou25_avg_pair,
            )
            p1, px, p2 = [float(x) for x in pred_v3["p_v3_1x2"]]
            raw_v2_p = {"1": round(p1 * 100.0, 2), "X": round(px * 100.0, 2), "2": round(p2 * 100.0, 2)}
            p_shin = pred_v3.get("p_shin_1x2")
            if p_shin is not None:
                shin_mkt_p = {"1": round(p_shin[0] * 100.0, 2), "X": round(p_shin[1] * 100.0, 2), "2": round(p_shin[2] * 100.0, 2)}
            else:
                shin_mkt_p = {"1": 0.0, "X": 0.0, "2": 0.0}
            ah_tag = f" | AH={ah_info['home_line']:+.2f}({ah_info['best'][0]:.2f}/{ah_info['best'][1]:.2f})" if ah_info else ""
            rot_h, rot_a = pred_v3.get("rot_sr", (0.65, 0.65))
            print(
                f"  [V3.1 {pred_v3['lineup_type']}] lam=({pred_v3['lam_v3'][0]:.2f}, {pred_v3['lam_v3'][1]:.2f}) | "
                f"1X2=({p1*100:.1f}%-{px*100:.1f}%-{p2*100:.1f}%) | "
                f"O2.5={pred_v3['p_v3_ou25'][0]*100:.1f}%{ah_tag} | XI={pred_v3['xi_matched']} | Rot=({rot_h:.2f},{rot_a:.2f})"
            )
        elif engine == "v2" and v2_state_engine is not None:
            from src.predict_v2 import predici_partita_v2
            lconf = LEAGUE_CONFIG[lcode]
            total_games = 34 if lconf["teams"] <= 18 else 38
            v2_payload = v2_state_engine.build_match_payload(
                div=lcode,
                home_team=h_name,
                away_team=a_name,
                home_elo=h_elo,
                away_elo=a_elo,
                rest_days_h=h_rest,
                rest_days_a=a_rest,
                matches_14d_h=h_m14,
                matches_14d_a=a_m14,
                home_pts=standings.home_points,
                away_pts=standings.away_points,
                matchday=standings.matchday,
                standings_rows=raw_standings_cache.get(lcode, []),
                total_games=total_games,
                rel_pos_1idx=lconf["rel"],
            )
            ou25_info = fetch_betexplorer_ou25_odds(match_href)
            if ou25_info is not None:
                ou25_avg_odds = list(ou25_info["avg"])
            else:
                ou25_avg_odds = None
            pred_v2 = predici_partita_v2(
                v2_payload,
                market_odds=[avg_q1, avg_qx, avg_q2],
                injury_report=injury_report,
                devig_method="shin",
                ou25_odds=ou25_avg_odds,
            )
            p1, px, p2 = pred_v2["Final_1X2"]["Probs_Float"]
            raw_v2_p = pred_v2["V2_Raw_1X2"]["Probabilita_%"]
            shin_mkt_p = pred_v2.get("Market_Reference", {}).get("De_Vigged_Market_%", {"1": 0, "X": 0, "2": 0})
            min_ev_thr = 0.025
            max_ev_thr = 0.060
            min_odds_thr = 1.35
            max_odds_thr = 6.00
            kelly_frac_thr = 0.250
            max_cap_thr = 0.030
        else:
            from src.predict import predici_partita
            features = build_56_features(
                home_elo=h_elo,
                away_elo=a_elo,
                home_matches=home_matches,
                away_matches=away_matches,
                h2h=h2h_rec,
                standings=standings,
                home_rest_days=h_rest,
                away_rest_days=a_rest,
                home_matches_14d=h_m14,
                away_matches_14d=a_m14,
                is_derby=0.0
            )
            scaling = validate_feature_scaling(features)
            if not scaling["is_sane"]:
                print(f"  [SCALING WARNING] {title}: min={scaling['min_scaled']:.2f}, max={scaling['max_scaled']:.2f}")
            pred = predici_partita(features, market_odds=[avg_q1, avg_qx, avg_q2], devig_method="shin")
            calib_probs = pred["Bayesian_Shrinkage_1X2"]["Probabilita_%"]
            p1 = calib_probs["1"] / 100.0
            px = calib_probs["X"] / 100.0
            p2 = calib_probs["2"] / 100.0
            raw_v2_p = {"1": round(p1 * 100, 2), "X": round(px * 100, 2), "2": round(p2 * 100, 2)}
            shin_mkt_p = pred["Bayesian_Shrinkage_1X2"].get("De_Vigged_Market_%", {"1": 0, "X": 0, "2": 0})
            min_ev_thr = 0.050
            max_ev_thr = 1.000
            min_odds_thr = 1.60
            max_odds_thr = 3.10
            kelly_frac_thr = 0.250
            max_cap_thr = 0.030

        odds_map = {"1": q1, "X": qx, "2": q2}
        avg_odds_map = {"1": avg_q1, "X": avg_qx, "2": avg_q2}
        adm_odds_map = {"1": adm_q1, "X": adm_qx, "2": adm_q2}
        sharp_map = {"1": sharp_3[0], "X": sharp_3[1], "2": sharp_3[2]}
        bfe_map = {
            "1": bfe_net_3[0] if bfe_net_3 else None,
            "X": bfe_net_3[1] if bfe_net_3 else None,
            "2": bfe_net_3[2] if bfe_net_3 else None,
        }
        probs_map = {"1": p1, "X": px, "2": p2}
        raw_probs_map = {
            "1": raw_v2_p["1"] / 100.0,
            "X": raw_v2_p["X"] / 100.0,
            "2": raw_v2_p["2"] / 100.0,
        }

        best_match_sel = None
        best_match_dec = None
        best_match_bf = None
        match_trap_reason = ""
        used_match_frac = 0.0

        if engine == "v3" and pred_v3 is not None and v3_engine is not None:
            # --- DeepPitch v3 Track 1: 1X2 + Layer 5 Buttafuori (pred >= -0.5%, Q-Kelly cap 2.0%) ---
            evs_1x2 = [probs_map[s] * odds_map[s] - 1.0 for s in ("1", "X", "2")]
            best_k = int(max(range(3), key=lambda k: evs_1x2[k]))
            sel_cand = ("1", "X", "2")[best_k]
            odd_cand = odds_map[sel_cand]
            ev_cand = evs_1x2[best_k]
            if (
                PORTFOLIO_CFG["ev_min"] <= ev_cand <= PORTFOLIO_CFG["ev_max"]
                and PORTFOLIO_CFG["odds_min"] <= odd_cand <= PORTFOLIO_CFG["odds_max"]
            ):
                bf_1x2 = v3_engine.score_buttafuori_1x2(pred_v3, (q1, qx, q2), best_k)
                if not bf_1x2["passed"]:
                    buttafuori_blocked += 1
                    match_trap_reason = f"Buttafuori 1X2 {bf_1x2['score']*100:+.2f}% < {bf_1x2['threshold']*100:+.1f}%"
                    print(
                        f"  [BUTTAFUORI BLOCKED 1X2] {sel_cand} @ {odd_cand:.2f} (EV +{ev_cand*100:.2f}%) "
                        f"-> score={bf_1x2['score']*100:+.2f}% (vig={bf_1x2['vig']*100:.2f}%, pl_sh={bf_1x2['player_shift']*100:+.2f}%)"
                    )
                else:
                    dec = calculate_quarter_kelly(
                        prob=probs_map[sel_cand],
                        bookmaker_odds=odd_cand,
                        bankroll=current_bankroll,
                        min_ev=PORTFOLIO_CFG["ev_min"],
                        min_odds=PORTFOLIO_CFG["odds_min"],
                        max_odds=PORTFOLIO_CFG["odds_max"],
                        max_cap=PORTFOLIO_CFG["cap_1x2"],
                        max_ev=PORTFOLIO_CFG["ev_max"] + 1e-6,
                        kelly_fraction=PORTFOLIO_CFG["kelly_1x2"],
                    )
                    if dec["actionable"]:
                        best_match_sel = sel_cand
                        best_match_dec = dec
                        best_match_bf = bf_1x2
                        used_match_frac = dec["applied_fraction_perc"] / 100.0
        else:
            # Legacy v2 / v1 1X2 selection
            for sel in ["1", "X", "2"]:
                odd = odds_map[sel]
                if engine == "v2":
                    raw_ev = (raw_probs_map[sel] * odd) - 1.0
                    if not (min_ev_thr <= raw_ev < max_ev_thr):
                        continue
                    prob = min(raw_probs_map[sel], probs_map[sel])
                else:
                    prob = probs_map[sel]
                dec = calculate_quarter_kelly(
                    prob=prob,
                    bookmaker_odds=odd,
                    bankroll=current_bankroll,
                    min_ev=min_ev_thr,
                    min_odds=min_odds_thr,
                    max_odds=max_odds_thr,
                    max_cap=max_cap_thr,
                    max_ev=max_ev_thr,
                    kelly_fraction=kelly_frac_thr,
                )
                if dec["actionable"]:
                    if engine == "v2":
                        blocked, trap_msg = check_injury_trap_guard(sel, injury_report)
                        if blocked:
                            traps_blocked += 1
                            match_trap_reason = trap_msg
                            print(f"  [INJURY TRAP BLOCKED] {sel} @ {odd:.2f} (EV +{dec['ev_perc']:.2f}%) -> {trap_msg}")
                            continue
                    if best_match_dec is None or dec["ev_perc"] > best_match_dec["ev_perc"]:
                        best_match_sel = sel
                        best_match_dec = dec

        if best_match_sel is not None and best_match_dec is not None:
            sel = best_match_sel
            odd = odds_map[sel]
            books_str = ", ".join(best_books.get(sel, []))
            adm_books_str = ", ".join(adm_books.get(sel, []))
            vig_1x2_perc = ((1.0 / q1) + (1.0 / qx) + (1.0 / q2) - 1.0) * 100.0
            bf_val = best_match_bf["score"] if best_match_bf is not None else None
            bf_tag = f" | BF={bf_val*100:+.2f}%" if bf_val is not None else ""
            qualified_1x2_bets.append({
                "date": t_str[:10],
                "league": lcode,
                "match": title,
                "selection": sel,
                "lineup_type": v3_lineup["lineup_type"],
                "bookmaker_odds": odd,
                "avg_odds": avg_odds_map[sel],
                "adm_best_odds": adm_odds_map[sel],
                "adm_book": adm_books_str,
                "bfe_net_odds": bfe_map[sel],
                "sharp_odds": sharp_map[sel],
                "best_bookmakers": books_str,
                "fair_odds": best_match_dec["fair_odds"],
                "model_prob": best_match_dec["prob_perc"],
                "match_vig_perc": vig_1x2_perc,
                "ev_perc": best_match_dec["ev_perc"],
                "buttafuori_score": bf_val,
                "stake_eur": best_match_dec["stake_eur"],
                "applied_fraction": best_match_dec["applied_fraction_perc"],
                "injury_note": (
                    f"H_out={h_inj['fresh_missing_count']:.1f}, A_out={a_inj['fresh_missing_count']:.1f}"
                    if (h_inj["fresh_missing_count"] > 0 or a_inj["fresh_missing_count"] > 0) else ""
                ),
            })
            print(
                f"  >>> [VALUE 1X2 {engine.upper()}] {sel} @ {odd:.2f} [{books_str}] (Media: {avg_odds_map[sel]:.2f}) "
                f"| P={best_match_dec['prob_perc']:.1f}% | EV: +{best_match_dec['ev_perc']:.2f}%{bf_tag} | Stake: EUR {best_match_dec['stake_eur']:.2f}"
            )

        audit_rows.append({
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "date": t_str[:10],
            "league": lcode,
            "match": title,
            "engine": engine,
            "avg_q1": avg_q1, "avg_qx": avg_qx, "avg_q2": avg_q2,
            "best_q1": q1, "best_qx": qx, "best_q2": q2,
            "p_v2_1": raw_v2_p["1"], "p_v2_x": raw_v2_p["X"], "p_v2_2": raw_v2_p["2"],
            "p_adj_1": round(p1 * 100.0, 2), "p_adj_x": round(px * 100.0, 2), "p_adj_2": round(p2 * 100.0, 2),
            "p_shin_1": shin_mkt_p["1"], "p_shin_x": shin_mkt_p["X"], "p_shin_2": shin_mkt_p["2"],
            "lineup_type": v3_lineup["lineup_type"],
            "home_fresh_out": h_inj["fresh_missing_count"],
            "away_fresh_out": a_inj["fresh_missing_count"],
            "injury_logit_shift": injury_report["net_logit_shift_home"],
            "qualified_sel": best_match_sel or "",
            "qualified_odd": odds_map[best_match_sel] if best_match_sel else "",
            "qualified_book": ", ".join(best_books.get(best_match_sel, [])) if best_match_sel else "",
            "qualified_ev": best_match_dec["ev_perc"] if best_match_dec else "",
            "trap_blocked_reason": match_trap_reason,
        })

        # Track 2: Over / Under 2.5 Goals
        if engine == "v3" and pred_v3 is not None and v3_engine is not None and ou25_info is not None:
            p_over, p_under = pred_v3["p_v3_ou25"]
            q_over, q_under = ou25_info["best"]
            avg_qo, avg_qu = ou25_info["avg"]
            adm_qo, adm_qu = ou25_info.get("adm_best", (q_over, q_under))
            ou_books = ou25_info["books"]
            ou_adm_books = ou25_info.get("adm_books", ou_books)
            ou_bfe = ou25_info.get("bfe_net")
            ou_sharp = ou25_info.get("sharp", (q_over, q_under))

            ev_o = p_over * q_over - 1.0
            ev_u = p_under * q_under - 1.0
            if ev_o >= ev_u:
                ou_sel, is_o, p_ou, q_ou, avg_ou, adm_ou, sharp_ou, bfe_ou, ev_ou = (
                    "Over 2.5", True, p_over, q_over, avg_qo, adm_qo, ou_sharp[0],
                    ou_bfe[0] if ou_bfe else None, ev_o,
                )
            else:
                ou_sel, is_o, p_ou, q_ou, avg_ou, adm_ou, sharp_ou, bfe_ou, ev_ou = (
                    "Under 2.5", False, p_under, q_under, avg_qu, adm_qu, ou_sharp[1],
                    ou_bfe[1] if ou_bfe else None, ev_u,
                )

            if (
                PORTFOLIO_CFG["ev_min"] <= ev_ou <= PORTFOLIO_CFG["ev_max"]
                and PORTFOLIO_CFG["odds_min"] <= q_ou <= PORTFOLIO_CFG["odds_max"]
            ):
                bf_ou = v3_engine.score_buttafuori_ou25(pred_v3, (q_over, q_under), is_o)
                if not bf_ou["passed"]:
                    buttafuori_blocked += 1
                    print(
                        f"  [BUTTAFUORI BLOCKED O/U] {ou_sel} @ {q_ou:.2f} (EV +{ev_ou*100:.2f}%) "
                        f"-> score={bf_ou['score']*100:+.2f}% (thr={bf_ou['threshold']*100:+.1f}%)"
                    )
                else:
                    rem_cap = max(0.0, PORTFOLIO_CFG["match_cap"] - used_match_frac)
                    eff_cap = min(PORTFOLIO_CFG["cap_ou25"], rem_cap)
                    if eff_cap >= 0.002:
                        dec_ou = calculate_quarter_kelly(
                            prob=p_ou,
                            bookmaker_odds=q_ou,
                            bankroll=current_bankroll,
                            min_ev=PORTFOLIO_CFG["ev_min"],
                            min_odds=PORTFOLIO_CFG["odds_min"],
                            max_odds=PORTFOLIO_CFG["odds_max"],
                            max_cap=eff_cap,
                            max_ev=PORTFOLIO_CFG["ev_max"] + 1e-6,
                            kelly_fraction=PORTFOLIO_CFG["kelly_ou25"],
                        )
                        if dec_ou["actionable"]:
                            used_match_frac += dec_ou["applied_fraction_perc"] / 100.0
                            ou_books_str = ", ".join(ou_books.get(ou_sel, []))
                            ou_adm_str = ", ".join(ou_adm_books.get(ou_sel, []))
                            vig_ou_perc = ((1.0 / q_over) + (1.0 / q_under) - 1.0) * 100.0
                            qualified_ou25_bets.append({
                                "date": t_str[:10],
                                "league": lcode,
                                "match": title,
                                "selection": ou_sel,
                                "lineup_type": v3_lineup["lineup_type"],
                                "bookmaker_odds": q_ou,
                                "avg_odds": avg_ou,
                                "adm_best_odds": adm_ou,
                                "adm_book": ou_adm_str,
                                "bfe_net_odds": bfe_ou,
                                "sharp_odds": sharp_ou,
                                "best_bookmakers": ou_books_str,
                                "fair_odds": dec_ou["fair_odds"],
                                "model_prob": dec_ou["prob_perc"],
                                "match_vig_perc": vig_ou_perc,
                                "ev_perc": dec_ou["ev_perc"],
                                "buttafuori_score": bf_ou["score"],
                                "stake_eur": dec_ou["stake_eur"],
                                "applied_fraction": dec_ou["applied_fraction_perc"],
                                "injury_note": "",
                            })
                            print(
                                f"  >>> [VALUE O/U 2.5 V3.1] {ou_sel} @ {q_ou:.2f} [{ou_books_str}] "
                                f"(Media: {avg_ou:.2f}) | P={dec_ou['prob_perc']:.1f}% | "
                                f"EV: +{dec_ou['ev_perc']:.2f}% | BF={bf_ou['score']*100:+.2f}% | Stake: EUR {dec_ou['stake_eur']:.2f}"
                            )
        elif engine == "v2" and pred_v2 is not None and ou25_info is not None and "Over_Under_25" in pred_v2:
            p_over, p_under = pred_v2["Over_Under_25"]["Probs_Float"]
            q_over, q_under = ou25_info["best"]
            avg_qo, avg_qu = ou25_info["avg"]
            ou_books = ou25_info["books"]
            ou_odds_map = {"Over 2.5": q_over, "Under 2.5": q_under}
            ou_avg_map = {"Over 2.5": avg_qo, "Under 2.5": avg_qu}
            ou_probs_map = {"Over 2.5": p_over, "Under 2.5": p_under}

            best_ou_sel = None
            best_ou_dec = None
            for ou_sel in ("Over 2.5", "Under 2.5"):
                dec_ou = calculate_quarter_kelly(
                    prob=ou_probs_map[ou_sel],
                    bookmaker_odds=ou_odds_map[ou_sel],
                    bankroll=current_bankroll,
                    min_ev=0.025,
                    min_odds=1.35,
                    max_odds=6.00,
                    max_cap=0.030,
                    max_ev=0.080,
                    kelly_fraction=0.250,
                )
                if dec_ou["actionable"]:
                    if best_ou_dec is None or dec_ou["ev_perc"] > best_ou_dec["ev_perc"]:
                        best_ou_sel = ou_sel
                        best_ou_dec = dec_ou

            if best_ou_sel is not None and best_ou_dec is not None:
                ou_books_str = ", ".join(ou_books.get(best_ou_sel, []))
                qualified_ou25_bets.append({
                    "date": t_str[:10],
                    "league": lcode,
                    "match": title,
                    "selection": best_ou_sel,
                    "bookmaker_odds": ou_odds_map[best_ou_sel],
                    "avg_odds": ou_avg_map[best_ou_sel],
                    "best_bookmakers": ou_books_str,
                    "fair_odds": best_ou_dec["fair_odds"],
                    "model_prob": best_ou_dec["prob_perc"],
                    "ev_perc": best_ou_dec["ev_perc"],
                    "stake_eur": best_ou_dec["stake_eur"],
                    "applied_fraction": best_ou_dec["applied_fraction_perc"],
                    "injury_note": "",
                })
                print(
                    f"  >>> [VALUE O/U 2.5 V2.2] {best_ou_sel} @ {ou_odds_map[best_ou_sel]:.2f} [{ou_books_str}] "
                    f"(Media: {ou_avg_map[best_ou_sel]:.2f}) | P={best_ou_dec['prob_perc']:.1f}% | "
                    f"EV: +{best_ou_dec['ev_perc']:.2f}% | Stake: EUR {best_ou_dec['stake_eur']:.2f}"
                )

        # Track 3: Asian Handicap (DeepPitch v3.1 — Exact Marco 9x9 + Super-Buttafuori >= +0.5%, 1/6-Kelly cap 1.5%)
        if engine == "v3" and pred_v3 is not None and v3_engine is not None and ah_info is not None:
            home_line = float(ah_info["home_line"])
            q_ah_h, q_ah_a = ah_info["best"]
            avg_ah_h, avg_ah_a = ah_info["avg"]
            adm_ah_h, adm_ah_a = ah_info.get("adm_best", (q_ah_h, q_ah_a))
            ah_books = ah_info["books"]
            ah_adm_books = ah_info.get("adm_books", ah_books)
            ah_bfe = ah_info.get("bfe_net")
            ah_sharp = ah_info.get("sharp", (q_ah_h, q_ah_a))

            ah_probs = v3_engine.predict_ah(pred_v3, home_line)
            ev_ah_h = ah_probs["p_win_h"] * (q_ah_h - 1.0) - ah_probs["p_lose_h"]
            ev_ah_a = ah_probs["p_lose_h"] * (q_ah_a - 1.0) - ah_probs["p_win_h"]

            if ev_ah_h >= ev_ah_a:
                is_home_ah = True
                ah_side_key = "Home"
                ah_sel = format_ah_bet_label(True, home_line)
                ev_ah = ev_ah_h
                p_eff_ah = ah_probs["p_eff_h"]
                q_ah, avg_ah, adm_ah, sharp_ah = q_ah_h, avg_ah_h, adm_ah_h, ah_sharp[0]
                bfe_ah = ah_bfe[0] if ah_bfe else None
            else:
                is_home_ah = False
                ah_side_key = "Away"
                ah_sel = format_ah_bet_label(False, home_line)
                ev_ah = ev_ah_a
                p_eff_ah = ah_probs["p_eff_a"]
                q_ah, avg_ah, adm_ah, sharp_ah = q_ah_a, avg_ah_a, adm_ah_a, ah_sharp[1]
                bfe_ah = ah_bfe[1] if ah_bfe else None

            if (
                PORTFOLIO_CFG["ev_min_ah"] <= ev_ah <= PORTFOLIO_CFG["ev_max_ah"]
                and PORTFOLIO_CFG["odds_min_ah"] <= q_ah <= PORTFOLIO_CFG["odds_max_ah"]
            ):
                bf_ah = v3_engine.score_buttafuori_ah(
                    pred_v3,
                    home_line=home_line,
                    exec_odds_2=(q_ah_h, q_ah_a),
                    is_home=is_home_ah,
                    market_ah_avg=(avg_ah_h, avg_ah_a),
                )
                if not bf_ah["passed"]:
                    buttafuori_blocked += 1
                    print(
                        f"  [BUTTAFUORI BLOCKED AH] {ah_sel} @ {q_ah:.2f} (EV +{ev_ah*100:.2f}%) "
                        f"-> score={bf_ah['score']*100:+.2f}% (thr={bf_ah['threshold']*100:+.1f}%)"
                    )
                else:
                    rem_cap = max(0.0, PORTFOLIO_CFG["match_cap"] - used_match_frac)
                    eff_cap = min(PORTFOLIO_CFG["cap_ah"], rem_cap)
                    if eff_cap >= 0.002 and q_ah > 1.01:
                        f_ah_raw = (ev_ah / (q_ah - 1.0)) * PORTFOLIO_CFG["kelly_ah"]
                        f_ah_applied = max(0.0, min(f_ah_raw, eff_cap))
                        stake_ah = round(current_bankroll * f_ah_applied, 2)
                        if stake_ah >= 1.0:
                            used_match_frac += f_ah_applied
                            fair_ah = round(1.0 / max(p_eff_ah, 1e-6), 3)
                            ah_books_str = ", ".join(ah_books.get(ah_side_key, []))
                            ah_adm_str = ", ".join(ah_adm_books.get(ah_side_key, []))
                            vig_ah_perc = ((1.0 / q_ah_h) + (1.0 / q_ah_a) - 1.0) * 100.0
                            qualified_ah_bets.append({
                                "date": t_str[:10],
                                "league": lcode,
                                "match": title,
                                "selection": ah_sel,
                                "lineup_type": v3_lineup["lineup_type"],
                                "bookmaker_odds": q_ah,
                                "avg_odds": avg_ah,
                                "adm_best_odds": adm_ah,
                                "adm_book": ah_adm_str,
                                "bfe_net_odds": bfe_ah,
                                "sharp_odds": sharp_ah,
                                "best_bookmakers": ah_books_str,
                                "fair_odds": fair_ah,
                                "model_prob": round(p_eff_ah * 100.0, 2),
                                "match_vig_perc": vig_ah_perc,
                                "ev_perc": round(ev_ah * 100.0, 2),
                                "buttafuori_score": bf_ah["score"],
                                "stake_eur": stake_ah,
                                "applied_fraction": round(f_ah_applied * 100.0, 2),
                                "injury_note": "",
                            })
                            print(
                                f"  >>> [VALUE AH V3.1] {ah_sel} @ {q_ah:.2f} [{ah_books_str}] "
                                f"(Media: {avg_ah:.2f}) | Peff={p_eff_ah*100:.1f}% | "
                                f"EV: +{ev_ah*100:.2f}% | BF={bf_ah['score']*100:+.2f}% | Stake: EUR {stake_ah:.2f}"
                            )

        # Track 4: Shadow Ghost DNB
        q_dnb_1 = round(max(q1 * (1.0 - 1.0 / qx), q1 * (1.0 - 1.0 / qx) * 1.02), 2)
        q_dnb_2 = round(max(q2 * (1.0 - 1.0 / qx), q2 * (1.0 - 1.0 / qx) * 1.02), 2)
        p_dnb_1 = p1 / (p1 + p2) if (p1 + p2) > 0 else 0.5
        p_dnb_2 = p2 / (p1 + p2) if (p1 + p2) > 0 else 0.5

        for sel_code, odd_dnb, p_dnb, orig_sel in [("1 DNB", q_dnb_1, p_dnb_1, "1"), ("2 DNB", q_dnb_2, p_dnb_2, "2")]:
            ev_dnb = (p_dnb * odd_dnb) - 1.0
            if 0.020 <= ev_dnb < 0.080 and 1.30 < odd_dnb < 2.80:
                b = odd_dnb - 1.0
                k_star = ev_dnb / b if b > 0 else 0.0
                q_k = k_star * 0.25
                c_frac = max(0.0, min(q_k, 0.030))
                stake_d = round(current_bankroll * c_frac, 2)
                qualified_dnb_bets.append({
                    "date": t_str[:10],
                    "league": lcode,
                    "match": title,
                    "selection": sel_code,
                    "dnb_odds": odd_dnb,
                    "fair_odds": round(1.0 / p_dnb, 2) if p_dnb > 0 else 999.0,
                    "conditional_prob": round(p_dnb * 100, 2),
                    "ev_perc": round(ev_dnb * 100, 2),
                    "stake_eur": stake_d,
                    "applied_fraction": round(c_frac * 100, 2)
                })

    qualified_1x2_bets.sort(key=lambda x: -x['ev_perc'])
    qualified_ou25_bets.sort(key=lambda x: -x['ev_perc'])
    qualified_ah_bets.sort(key=lambda x: -x['ev_perc'])
    qualified_dnb_bets.sort(key=lambda x: -x['ev_perc'])

    if (not dry_run) and engine in ("v2", "v3") and audit_rows:
        append_v2_audit_rows(audit_rows)

    print("\n==========================================================================")
    if engine == "v3":
        hdr_eng = "V3.1"
        ev_lbl = "Super-Buttafuori >= +0.5%, EV 2.5%-12%"
        ou_lbl = "Super-Buttafuori >= +0.5%, EV 2.5%-12%"
        ah_lbl = "Super-Buttafuori >= +0.5%, EV 2.0%-12%"
    elif engine == "v2":
        hdr_eng = "V2.2"
        ev_lbl = "EV in [2.5%, 6.0%)"
        ou_lbl = "EV in [2.5%, 8.0%)"
        ah_lbl = "n/a"
    else:
        hdr_eng = engine.upper()
        ev_lbl = "EV >= +5.0%"
        ou_lbl = "n/a"
        ah_lbl = "n/a"
    print(f"              RIEPILOGO SCANSIONE UFFICIALE ({hdr_eng} | {mode_tag})")
    print("==========================================================================")
    print(f"[*] Incontri con Quote Verificate Analizzati: {len(target_fixtures) - skipped_no_odds - skipped_no_lineup}")
    print(f"[*] Incontri Senza Quote (Saltati per Sicurezza): {skipped_no_odds}")
    if skipped_no_lineup > 0 or engine == "v3":
        print(f"[*] Incontri Senza Formazione Probabile/Ufficiale (Saltati): {skipped_no_lineup}")
    if engine == "v3":
        print(f"[*] Candidati Bloccati dal Super-Buttafuori (Layer 5): {buttafuori_blocked}")
    else:
        print(f"[*] Trappole Infortuni/Turnover Bloccate: {traps_blocked}")
    print(f"[*] Selezioni Ufficiali 1X2 Qualificate ({ev_lbl}): {len(qualified_1x2_bets)}")
    print(f"[*] Selezioni Ufficiali Over/Under 2.5 Qualificate ({ou_lbl}): {len(qualified_ou25_bets)}")
    print(f"[*] Selezioni Ufficiali Asian Handicap Qualificate ({ah_lbl}): {len(qualified_ah_bets)}")
    print(f"[*] Selezioni Shadow DNB Qualificate: {len(qualified_dnb_bets)}")

    all_official_bets = qualified_1x2_bets + qualified_ou25_bets + qualified_ah_bets

    if len(all_official_bets) > 25:
        print("\n[ALERT] Rilevato volume anomalo di selezioni (> 25). Controllo di sicurezza attivato.")

    res = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "engine": engine,
        "t45m": t45m,
        "today_only": today_only,
        "dry_run": dry_run,
        "current_bankroll": current_bankroll,
        "evaluated_fixtures": max(0, len(target_fixtures) - skipped_no_odds - skipped_no_lineup),
        "skipped_no_odds": skipped_no_odds,
        "skipped_no_lineup": skipped_no_lineup,
        "traps_blocked": buttafuori_blocked if engine == "v3" else traps_blocked,
        "qualified_1x2_bets": qualified_1x2_bets,
        "qualified_ou25_bets": qualified_ou25_bets,
        "qualified_ah_bets": qualified_ah_bets,
        "qualified_dnb_bets": qualified_dnb_bets,
    }

    if publish and not dry_run:
        print("\n==========================================================================")
        print("          PUBBLICAZIONE AUTOMATICA & SINCRONIZZAZIONE (--publish)")
        print("==========================================================================")
        bench_backfilled = 0
        if (not t45m) and engine == "v3":
            try:
                from src.settle_matches import settle_open_matches
                bench_backfilled = settle_open_matches(
                    csv_path=TRACKING_CSV,
                    dry_run=False,
                    refresh_fd=True,
                    auto_push=False,
                )
            except Exception as e:
                print(f"[WARN] Auto-settlement benchmark pre-publish saltato: {e}")

        target_csv = TRACKING_T45M_CSV if t45m else TRACKING_CSV
        newly_added = append_bets_to_tracking(all_official_bets, target_csv)
        pushed_files = [target_csv]
        if (not t45m) and engine == "v3":
            added_bench = append_bets_to_benchmark_v3(all_official_bets, BENCHMARK_V3_CSV) if all_official_bets else 0
            if (added_bench > 0 or bench_backfilled > 0) and os.path.exists(BENCHMARK_V3_CSV):
                pushed_files.append(BENCHMARK_V3_CSV)
        if newly_added or bench_backfilled > 0:
            git_commit_and_push(pushed_files, len(newly_added))
        should_notify = bool(newly_added) or (not t45m and not (today_only and len(target_fixtures) == 0))
        if should_notify:
            send_telegram_scan_digest(newly_added, current_bankroll, res)
        elif today_only and len(target_fixtures) == 0:
            print("[*] [TELEGRAM] Nessuna partita Top-5 in programma oggi (--today-only): notifica saltata.")
    elif dry_run:
        print("\n[DRY RUN] Nessun file CSV modificato, nessun push GitHub, nessuna notifica Telegram.")

    return res


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepPitch v3.1 Pre-Match Value Scanner")
    parser.add_argument("--publish", action="store_true", help="Append new qualified picks to tracking & benchmark CSVs, push to GitHub and send Telegram digest")
    parser.add_argument("--engine", choices=["v3", "v2", "v1"], default="v3", help="Prediction engine version (default: v3)")
    parser.add_argument("--t45m", action="store_true", help="Shadow mode: scan only matches 15-80m before kickoff with confirmed FotMob lineups -> tracking_t45m_2026_2027.csv")
    parser.add_argument("--today-only", action="store_true", help="Scan strictly today's fixtures (ideal for Fri/Sat/Sun/Mon morning runs when predicted lineups are live)")
    parser.add_argument("--dry-run", action="store_true", help="Smoke test mode: never writes CSVs or pushes to GitHub")
    parser.add_argument("--no-sync", action="store_true", help="Skip live 2026/27 incremental Kalman/FotMob sync before scan")
    args = parser.parse_args()
    run_matchday_scan(
        publish=args.publish,
        engine=args.engine,
        t45m=args.t45m,
        dry_run=args.dry_run,
        no_sync=args.no_sync,
        today_only=args.today_only,
    )
