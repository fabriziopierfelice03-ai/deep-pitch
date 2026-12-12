"""
tests/test_v3_engine.py
Unit tests for DeepPitch v3 5-Layer Probabilistic Engine & Piano 5 Buttafuori.
"""

import os
import sys
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.v3_engine import (
    DeepPitchV3Engine,
    bfe_it_net_odds,
    marco_predict_single,
)


def test_bfe_it_net_commission():
    assert abs(bfe_it_net_odds(2.00) - 1.955) < 1e-6
    assert abs(bfe_it_net_odds(3.00) - 2.910) < 1e-6
    assert bfe_it_net_odds(1.00) is None
    assert bfe_it_net_odds(None) is None


def test_marco_9x9_properties():
    p1x2, po25 = marco_predict_single(1.65, 1.15)
    assert len(p1x2) == 3
    assert abs(float(np.sum(p1x2)) - 1.0) < 1e-6
    assert 0.0 < po25 < 1.0
    assert p1x2[0] > p1x2[2]

    # Monotonicity: increasing home lambda must increase P(Home) and P(Over 2.5)
    p1x2_hi, po25_hi = marco_predict_single(2.20, 1.15)
    assert p1x2_hi[0] > p1x2[0]
    assert po25_hi > po25


def test_v3_engine_bundle_and_inference():
    eng = DeepPitchV3Engine()
    assert eng.bundle["version"] == "3.0.0"
    assert len(eng.bundle["kalman"]["team_state"]) >= 100
    assert len(eng.bundle["players"]["gk_state"]) >= 400
    assert len(eng.bundle["players"]["outfield_state"]) >= 3000

    pred = eng.predict_match(
        div="I1",
        home_team="Inter",
        away_team="Juventus",
        market_1x2_avg=(1.85, 3.60, 4.40),
        market_ou25_avg=(1.92, 1.90),
    )
    p1x2 = pred["p_v3_1x2"]
    assert abs(float(np.sum(p1x2)) - 1.0) < 1e-6
    assert 0.0 < pred["p_v3_ou25"][0] < 1.0
    assert abs(pred["p_v3_ou25"][0] + pred["p_v3_ou25"][1] - 1.0) < 1e-6

    # Layer 5 Buttafuori: higher vig must reduce predicted CLV score
    bf_low_vig = eng.score_buttafuori_1x2(pred, (1.92, 3.80, 4.65), 0)
    bf_high_vig = eng.score_buttafuori_1x2(pred, (1.80, 3.40, 4.10), 0)
    assert np.isfinite(bf_low_vig["score"])
    assert bf_low_vig["score"] > bf_high_vig["score"]

    bf_ou = eng.score_buttafuori_ou25(pred, (1.95, 1.93), True)
    assert np.isfinite(bf_ou["score"])


def test_scanner_round_lookahead_boundaries():
    from src.scanner import compute_round_lookahead_days

    # Midweek scans (Mon..Thu) must end on Thursday (weekday=3), never bleeding into Friday (weekday=4)
    assert compute_round_lookahead_days(0) == 3  # Mon -> Thu
    assert compute_round_lookahead_days(1) == 2  # Tue -> Thu
    assert compute_round_lookahead_days(2) == 1  # Wed -> Thu (excludes Friday openers!)
    assert compute_round_lookahead_days(3) == 0  # Thu -> Thu only
    # Weekend scans (Fri..Sun) must end on Monday (weekday=7 mod 7), never bleeding into Tuesday
    assert compute_round_lookahead_days(4) == 3  # Fri -> Mon
    assert compute_round_lookahead_days(5) == 2  # Sat -> Mon
    assert compute_round_lookahead_days(6) == 1  # Sun -> Mon


def test_benchmark_v3_auto_settles_from_tracking_csv(tmp_path):
    from src.settle_matches import settle_benchmark_v3

    tr = tmp_path / "tracking.csv"
    tr.write_text(
        "Date,League,Match,Bet,Bookmaker_odds,Model_probability,Fair_odds,EV_Perc,Stake_euro,Result,Profit,Bankroll\n"
        "02/12/26,E0,AFC Bournemouth-Brighton & Hove Albion,X,3.85,27.2%,3.68,4.61,4.63,X,+13.20,1158.13\n",
        encoding="utf-8",
    )
    bm = tmp_path / "benchmark.csv"
    bm.write_text(
        "Date,League,Match,Market,Bet,Lineup_Type,Model_Prob,Fair_Odds,ADM_Best_Odds,ADM_Book,BFE_IT_Net_Odds,Sharp_Odds,Exec_Odds,Match_Vig_Perc,EV_Perc,Buttafuori_Score,Stake_Euro,Result,Closing_Fair_Prob,Realized_CLV_IT,Realized_CLV_Sharp,Profit_IT,Bankroll_IT,Profit_Sharp,Bankroll_Sharp\n"
        "02/12/26,E0,AFC Bournemouth-Brighton & Hove Albion,1X2,X,predicted,27.17%,3.680,3.85,Unibet,3.407,3.520,3.850,1.90,4.61,+0.0033,4.63,,,,,,,,\n",
        encoding="utf-8",
    )

    updated = settle_benchmark_v3(
        csv_path=str(bm),
        feed_ticks=[],
        fd_index={},
        dry_run=False,
        tracking_csv_path=str(tr),
    )
    assert updated == 1
    lines = bm.read_text(encoding="utf-8").strip().splitlines()
    assert ",X,,,,+13.20,1013.20,+11.67,1011.67" in lines[1]


def test_ou25_closing_clv_fallback_when_pinnacle_missing(tmp_path, monkeypatch):
    from src import settle_matches as sm

    fd_dir = tmp_path / "fd_cache"
    fd_dir.mkdir()
    (fd_dir / "2627_E0.csv").write_text(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,BFECH,BFECD,BFECA,BFEC>2.5,BFEC<2.5\n"
        "06/12/2026,Newcastle,Sunderland,0,1,1.80,3.80,4.80,2.10,1.80\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sm, "FD_CACHE_DIR", str(fd_dir))
    idx = sm.load_fd_2627_closing_index()
    rec = sm._lookup_fd_record(idx, "E0", "06/12/26", "Newcastle United-Sunderland")
    assert rec is not None
    assert rec["p_close_o25"] is not None
    # devig_two_way(2.10, 1.80): po = (1/2.10) / (1/2.10 + 1/1.80) = 1.80 / 3.90 = 0.461538...
    assert abs(rec["p_close_o25"] - (1.80 / 3.90)) < 1e-6


def test_telegram_scan_digest_v3_formats_without_error(monkeypatch):
    from src import scanner as sc

    sent = []
    monkeypatch.setattr(sc, "get_telegram_credentials", lambda: ("fake_tok", "fake_chat"))
    monkeypatch.setattr(sc, "_post_telegram_message", lambda tok, cid, txt, parse_mode="HTML": sent.append(txt) or True)

    ok_empty = sc.send_telegram_scan_digest([], 1162.94, {"engine": "v3", "evaluated_fixtures": 0, "traps_blocked": 0})
    assert ok_empty is True
    assert len(sent) == 1
    assert "Bloccati dal Buttafuori (Layer 5)" in sent[0]

    ok_nonempty = sc.send_telegram_scan_digest(
        [{
            "match_clean": "Inter-Milan",
            "league": "I1",
            "date_csv": "12/12/26",
            "selection": "1",
            "bookmaker_odds": 2.10,
            "fair_odds": 1.95,
            "model_prob": 51.3,
            "ev_perc": 7.73,
            "stake_eur": 15.0,
            "applied_fraction": 1.29,
            "best_bookmakers": "bet365",
        }],
        1162.94,
        {"engine": "v3", "evaluated_fixtures": 10, "traps_blocked": 4},
    )
    assert ok_nonempty is True
    assert len(sent) == 2
    assert "Inter-Milan" in sent[1]


def test_split_match_teams_handles_hyphenated_names():
    from src.settle_matches import split_match_teams

    assert split_match_teams("Paris Saint-Germain-Paris FC") == ("Paris Saint-Germain", "Paris FC")
    assert split_match_teams("Paris FC-Paris Saint-Germain") == ("Paris FC", "Paris Saint-Germain")
    assert split_match_teams("Paris Saint-Germain-AS Saint-Étienne") == ("Paris Saint-Germain", "AS Saint-Étienne")
    assert split_match_teams("Cagliari-Venezia") == ("Cagliari", "Venezia")
    assert split_match_teams("Paris Saint-Germain - Paris FC") == ("Paris Saint-Germain", "Paris FC")

