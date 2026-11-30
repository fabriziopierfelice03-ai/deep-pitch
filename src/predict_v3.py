"""
src/predict_v3.py
CLI & programmatic wrapper for single-match DeepPitch v3 5-layer pricing.
Usage:
  python src/predict_v3.py --div I1 --home "Inter" --away "Juventus" --odds 1.85 3.60 4.40 --ou 1.92 1.90
"""

import argparse
import os
import sys
from typing import Any, Dict, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.v3_engine import DeepPitchV3Engine

_ENGINE_CACHE: Optional[DeepPitchV3Engine] = None


def get_v3_engine() -> DeepPitchV3Engine:
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None:
        _ENGINE_CACHE = DeepPitchV3Engine()
    return _ENGINE_CACHE


def predici_partita_v3(
    div: str,
    home_team: str,
    away_team: str,
    market_1x2_avg: Optional[Tuple[float, float, float]] = None,
    market_ou25_avg: Optional[Tuple[float, float]] = None,
    lineup: Optional[Dict[str, Any]] = None,
    standings_rows=None,
    total_games: int = 38,
    rel_pos_1idx: int = 18,
    rest_days_h: Optional[float] = None,
    rest_days_a: Optional[float] = None,
    matches_14d_h: Optional[float] = None,
    matches_14d_a: Optional[float] = None,
    matchday: float = 15.0,
    match_date_iso: Optional[str] = None,
    engine: Optional[DeepPitchV3Engine] = None,
) -> Dict[str, Any]:
    eng = engine if engine is not None else get_v3_engine()
    return eng.predict_match(
        div=div,
        home_team=home_team,
        away_team=away_team,
        match_date_iso=match_date_iso,
        lineup=lineup,
        standings_rows=standings_rows,
        total_games=total_games,
        rel_pos_1idx=rel_pos_1idx,
        rest_days_h=rest_days_h,
        rest_days_a=rest_days_a,
        matches_14d_h=matches_14d_h,
        matches_14d_a=matches_14d_a,
        matchday=matchday,
        market_1x2_avg=market_1x2_avg,
        market_ou25_avg=market_ou25_avg,
    )


def main():
    parser = argparse.ArgumentParser(description="DeepPitch v3 Single-Match 5-Layer Pricing CLI")
    parser.add_argument("--div", required=True, choices=["E0", "I1", "SP1", "D1", "F1"], help="League code")
    parser.add_argument("--home", required=True, help="Home team name")
    parser.add_argument("--away", required=True, help="Away team name")
    parser.add_argument("--odds", nargs=3, type=float, default=None, help="Executable 1X2 odds (H D A)")
    parser.add_argument("--ou", nargs=2, type=float, default=None, help="Executable O/U 2.5 odds (Over Under)")
    parser.add_argument("--matchday", type=float, default=15.0, help="Current matchday")
    args = parser.parse_args()

    eng = get_v3_engine()
    mkt_1x2 = tuple(args.odds) if args.odds else None
    mkt_ou = tuple(args.ou) if args.ou else None

    res = eng.predict_match(
        div=args.div,
        home_team=args.home,
        away_team=args.away,
        matchday=args.matchday,
        market_1x2_avg=mkt_1x2,
        market_ou25_avg=mkt_ou,
    )
    p1, px, p2 = res["p_v3_1x2"]
    po, pu = res["p_v3_ou25"]
    lh, la = res["lam_v3"]

    print("=" * 72)
    print(f"  DeepPitch v3 | {args.div}: {args.home} vs {args.away} (state through {eng.trained_through})")
    print("=" * 72)
    print(f"  Layer 1 Kalman K2  : lam=({res['lam_kal'][0]:.3f}, {res['lam_kal'][1]:.3f}) | HFA_eff={res['hfa_eff']:.3f}")
    print(f"  Layer 2 Players    : lam_v3=({lh:.3f}, {la:.3f}) | XI shift={res['xi_shift']}")
    print(f"  Layer 3+4 1X2      : 1={p1*100:.2f}% ({1/p1:.2f}) | X={px*100:.2f}% ({1/px:.2f}) | 2={p2*100:.2f}% ({1/p2:.2f})")
    print(f"  Layer 3   O/U 2.5  : Over={po*100:.2f}% ({1/po:.2f}) | Under={pu*100:.2f}% ({1/pu:.2f})")

    if mkt_1x2:
        print("\n  Layer 5 Buttafuori (1X2):")
        for idx, lbl in enumerate(("1", "X", "2")):
            b = eng.score_buttafuori_1x2(res, mkt_1x2, idx)
            tag = "PASS" if b["passed"] else "BLOCK"
            print(f"    {lbl} @ {mkt_1x2[idx]:.2f} | EV={b['ev']*100:+6.2f}% | Score={b['score']*100:+6.2f}% (thr={b['threshold']*100:+.1f}%) [{tag}]")

    if mkt_ou:
        print("\n  Layer 5 Buttafuori (O/U 2.5):")
        for is_o, lbl in ((True, "Over 2.5"), (False, "Under 2.5")):
            q = mkt_ou[0] if is_o else mkt_ou[1]
            b = eng.score_buttafuori_ou25(res, mkt_ou, is_o)
            tag = "PASS" if b["passed"] else "BLOCK"
            print(f"    {lbl:9s} @ {q:.2f} | EV={b['ev']*100:+6.2f}% | Score={b['score']*100:+6.2f}% (thr={b['threshold']*100:+.1f}%) [{tag}]")


if __name__ == "__main__":
    main()
