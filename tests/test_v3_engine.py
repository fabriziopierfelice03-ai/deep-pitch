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
    PORTFOLIO_CFG,
    ah_settle_unit_pnl,
    bfe_it_net_odds,
    format_ah_bet_label,
    marco_predict_single,
    parse_ah_bet_label,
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
    assert eng.bundle["version"] == "3.1.0"
    assert len(eng.bundle["kalman"]["team_state"]) >= 100
    assert len(eng.bundle["players"]["gk_state"]) >= 400
    assert len(eng.bundle["players"]["outfield_state"]) >= 3000
    assert len(eng.bundle["players"]["team_start_rate"]) >= 100
    assert len(eng.bundle["xt_state"]["team_xt"]) >= 100

    # Zero Pinnacle dependency: all 3 Super-Buttafuori thresholds == +0.5% and zero sharp_gap feature
    for mkt in ("1x2", "ou25", "ah"):
        bf_cfg = eng.bundle["buttafuori"][mkt]
        assert abs(float(bf_cfg["threshold"]) - 0.005) < 1e-9
        assert "sharp_gap" not in bf_cfg["features"]
        assert "rot_bet" in bf_cfg["features"]
        assert "xt_bet" in bf_cfg["features"]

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
    assert "d_v3_dist" in pred and len(pred["d_v3_dist"]) == 17
    assert "rot_sr" in pred and "xt_net" in pred

    # Layer 5 Buttafuori: higher vig must reduce predicted CLV score
    bf_low_vig = eng.score_buttafuori_1x2(pred, (1.92, 3.80, 4.65), 0)
    bf_high_vig = eng.score_buttafuori_1x2(pred, (1.80, 3.40, 4.10), 0)
    assert np.isfinite(bf_low_vig["score"])
    assert bf_low_vig["score"] > bf_high_vig["score"]

    bf_ou = eng.score_buttafuori_ou25(pred, (1.95, 1.93), True)
    assert np.isfinite(bf_ou["score"])

    # Track 3 Asian Handicap pricing & Super-Buttafuori AH
    ah_p = eng.predict_ah(pred, home_line=-0.5)
    assert 0.0 < ah_p["p_eff_h"] < 1.0
    assert abs(ah_p["p_eff_h"] + ah_p["p_eff_a"] - 1.0) < 1e-6
    assert abs(ah_p["p_eff_h"] - pred["p_marco_1x2"][0]) < 1e-5  # AH Home -0.5 == Marco 9x9 Home Win
    bf_ah = eng.score_buttafuori_ah(pred, -0.5, (1.95, 1.92), True, (1.92, 1.90))
    assert np.isfinite(bf_ah["score"])
    assert abs(bf_ah["threshold"] - PORTFOLIO_CFG["thr_ah"]) < 1e-9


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


def test_ah_label_and_exact_settlement():
    assert format_ah_bet_label(True, -0.5) == "AH Home -0.5"
    assert format_ah_bet_label(False, -0.25) == "AH Away +0.25"
    assert format_ah_bet_label(True, 0.0) == "AH Home 0.0"
    assert format_ah_bet_label(False, 0.0) == "AH Away 0.0"

    assert parse_ah_bet_label("AH Home -0.5") == (True, -0.5)
    assert parse_ah_bet_label("AH Away +0.25") == (False, 0.25)
    assert parse_ah_bet_label("1") is None

    # All 5 Asian Handicap settlement states
    lbl_win, pnl_win = ah_settle_unit_pnl(2, 1, True, -0.5, 1.95)
    assert lbl_win == "AH WIN" and abs(pnl_win - 0.95) < 1e-6

    lbl_hw, pnl_hw = ah_settle_unit_pnl(1, 1, False, 0.25, 2.00)
    assert lbl_hw == "AH HALF-WIN" and abs(pnl_hw - 0.50) < 1e-6

    lbl_push, pnl_push = ah_settle_unit_pnl(0, 0, True, 0.0, 1.85)
    assert lbl_push == "AH PUSH" and abs(pnl_push - 0.0) < 1e-6

    lbl_hl, pnl_hl = ah_settle_unit_pnl(1, 1, True, -0.25, 1.90)
    assert lbl_hl == "AH HALF-LOSS" and abs(pnl_hl - (-0.50)) < 1e-6

    lbl_loss, pnl_loss = ah_settle_unit_pnl(0, 2, True, -0.5, 1.95)
    assert lbl_loss == "AH LOSS" and abs(pnl_loss - (-1.0)) < 1e-6


def test_parse_betexplorer_ah_html_selects_main_balanced_line():
    from src.scanner import parse_betexplorer_ah_html

    sample_html = """
    <table>
      <tr class="active">
        <td class="table-main__doubleparameter">-1.5</td>
        <td><a title="bet365">bet365</a></td>
        <td data-odd="2.75">2.75</td>
        <td data-odd="1.42">1.42</td>
      </tr>
      <tr class="active">
        <td class="table-main__doubleparameter">-0.5</td>
        <td><a title="bet365">bet365</a></td>
        <td data-odd="1.92">1.92</td>
        <td data-odd="1.94">1.94</td>
      </tr>
      <tr class="active">
        <td class="table-main__doubleparameter">-0.5</td>
        <td><a title="888sport">888sport</a></td>
        <td data-odd="1.95">1.95</td>
        <td data-odd="1.90">1.90</td>
      </tr>
      <tr class="active">
        <td class="table-main__doubleparameter">-0.5</td>
        <td><a title="1xBet">1xBet</a></td>
        <td data-odd="2.20">2.20</td>
        <td data-odd="2.20">2.20</td>
      </tr>
      <tr class="active">
        <td class="table-main__doubleparameter">-0.5</td>
        <td><a title="Pinnacle">Pinnacle</a></td>
        <td data-odd="1.96">1.96</td>
        <td data-odd="1.95">1.95</td>
      </tr>
    </table>
    """
    res = parse_betexplorer_ah_html(sample_html)
    assert res is not None
    assert abs(res["home_line"] - (-0.5)) < 1e-6
    # Offshore 1xBet (2.20) must be blocked; best ADM must be 888sport (1.95) / bet365 (1.94)
    assert abs(res["best"][0] - 1.95) < 1e-6
    assert abs(res["best"][1] - 1.94) < 1e-6
    assert res["books"]["Home"] == ["888sport"]
    assert res["books"]["Away"] == ["bet365"]
    assert abs(res["sharp"][0] - 1.96) < 1e-6


def test_benchmark_v3_ah_settlement_and_clv_same_and_cross_line(tmp_path, monkeypatch):
    from src import settle_matches as sm

    fd_dir = tmp_path / "fd_cache"
    fd_dir.mkdir()
    (fd_dir / "2627_E0.csv").write_text(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,PSCH,PSCD,PSCA,AHCh,PCAHH,PCAHA\n"
        "14/12/2026,Arsenal,Everton,2,1,1.55,4.20,6.50,-0.75,1.95,1.95\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sm, "FD_CACHE_DIR", str(fd_dir))
    fd_idx = sm.load_fd_2627_closing_index()

    tr = tmp_path / "tracking.csv"
    tr.write_text(
        "Date,League,Match,Bet,Bookmaker_odds,Model_probability,Fair_odds,EV_Perc,Stake_euro,Result,Profit,Bankroll\n"
        "14/12/26,E0,Arsenal-Everton,AH Home -0.75,2.05,53.0%,1.89,8.65,20.00,,,\n"
        "14/12/26,E0,Arsenal-Everton,AH Home -0.5,1.72,62.0%,1.61,6.64,20.00,,,\n",
        encoding="utf-8",
    )
    bm = tmp_path / "benchmark.csv"
    bm.write_text(
        "Date,League,Match,Market,Bet,Lineup_Type,Model_Prob,Fair_Odds,ADM_Best_Odds,ADM_Book,BFE_IT_Net_Odds,Sharp_Odds,Exec_Odds,Match_Vig_Perc,EV_Perc,Buttafuori_Score,Stake_Euro,Result,Closing_Fair_Prob,Realized_CLV_IT,Realized_CLV_Sharp,Profit_IT,Bankroll_IT,Profit_Sharp,Bankroll_Sharp\n"
        "14/12/26,E0,Arsenal-Everton,AH,AH Home -0.75,confirmed,53.00%,1.887,2.05,bet365,,2.000,2.050,2.50,8.65,+0.0120,20.00,,,,,,,,\n"
        "14/12/26,E0,Arsenal-Everton,AH,AH Home -0.5,confirmed,62.00%,1.613,1.72,bet365,,1.700,1.720,2.50,6.64,+0.0110,20.00,,,,,,,,\n",
        encoding="utf-8",
    )

    updated = sm.settle_benchmark_v3(
        csv_path=str(bm),
        feed_ticks=[],
        fd_index=fd_idx,
        dry_run=False,
        tracking_csv_path=str(tr),
    )
    assert updated == 4  # 2 results settled + 2 AH CLV backfills (same-line + cross-line)
    lines = bm.read_text(encoding="utf-8").strip().splitlines()
    # Row 1: Arsenal 2-1 Everton on AH Home -0.75 -> AH HALF-WIN (+10.50 IT on stake 20 @ 2.05),
    # same-line close p_eff=50.00% with half-push discounting -> CLV_IT = (1 - p_push) * 2.50% ≈ +2.19%
    assert "AH HALF-WIN" in lines[1]
    assert ",50.00%," in lines[1]
    clv_it_r1 = float(lines[1].split(",")[19].replace("%", ""))
    assert 1.8 <= clv_it_r1 <= 2.55
    assert "+10.50" in lines[1]
    # Row 2: Arsenal 2-1 Everton on AH Home -0.5 -> AH WIN (+14.40 IT on stake 20 @ 1.72), cross-line Marco calibrated closing prob finite!
    assert "AH WIN" in lines[2]
    assert "+14.40" in lines[2]
    assert lines[2].split(",")[18] != ""  # Closing_Fair_Prob populated via cross-line Marco calibration


