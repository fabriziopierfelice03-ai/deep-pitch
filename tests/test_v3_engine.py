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
