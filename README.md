<div align="center">

# DeepPitch v3.1

### 5-Layer Probabilistic Football Pricing (`1X2` + `Over/Under 2.5` + `Asian Handicap`), Non-Shot `xT`, Lineup Continuity, Zero-Live-Pinnacle Meta-Labeling & C++20 In-Play Bellman RL

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://deep-pitch.duckdns.org)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All%20Rights%20Reserved-555555.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Live Feed](https://img.shields.io/badge/Live%20Sharp%20Feed-None%20(%E2%82%AC0%20API)-2ea043?style=flat-square)](#2-deeppitch-v31-full-p5--3-market-walk-forward-portfolio)
[![Live Sentinel C++20](https://img.shields.io/badge/Live%20Sentinel-C%2B%2B20%20Marco%20M5%20(7%C2%B5s)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#in-play-execution-live-sentinel-c20--marco-live-m5)

*Causal probabilistic pricing and adverse-selection filtering across Europe's Top-5 football leagues (`E0`, `I1`, `SP1`, `D1`, `F1`), evaluated across 6 expanding-window seasons (`11,520` matches, **zero live sharp-bookmaker feed dependency**), paired with a native `C++20` in-play Model-Based RL daemon and exact Asian Handicap settlement engine.*

**[Live Forward Ledger & v3.1 Benchmarks Dashboard ->](https://deep-pitch.duckdns.org)**

</div>

---

## Executive Summary

**DeepPitch v3.1 (`P5`)** extends the 5-layer `v3` probabilistic architecture (`1.18 MB` NumPy/SciPy bundle; no neural networks or gradient-boosted trees) into a **3-market portfolio** with **zero live Pinnacle dependency** and **€0 data API cost**:

* **Three Markets from One Joint Scoreline Matrix (`Marco 9×9`):** Jointly prices **`1X2`**, **`Over/Under 2.5`**, and **`Asian Handicap`** (integer, half, and quarter split lines `±0.25, ±0.75`) from a single non-stationary `9×9` Markov scoreline distribution, bounded by a **`2.5%` per-match combined exposure cap**.
* **Zero Live/Current-Match Pinnacle Dependency (`Super-Buttafuori >= +0.5%`):** Removes all current-match sharp features (`sharp_gap`) and sharp price gates from live inference and Layer 5 meta-labeling. Historical past closing lines ($t' < t$) remain an input to the Layer 1 Kalman team-strength filter; live execution requires zero sharp feed, automatically skips stale `lastStarting11` lineups, and runs daily at `10:00 Europe/Rome` (`--today-only`).
* **Two €0 Signals Promoted from Multi-Provider Spatial Research (`900k` Impect Events + `1,482` Wyscout Matches + `9,928` FotMob Fixtures):**
  * **Non-Shot Expected Threat (`xT`) Proxy** (`passes_final_third`, `touches_opp_box`, `chances_created`, `xA`; EMA `α = 0.14`): partial correlation `+0.146` (`p = 3.2 × 10⁻⁴⁸`) with closing line movement beyond opening odds, `v3`, and shot `xG`; injected pre-Marco (`w_xt_lambda = +0.00518`) and inside all 3 Layer 5 Ridge models.
  * **Lineup Continuity / Turnover XI (`rot_sr`)** (causal starter-rate EMA `α = 0.12`): partial correlation `+0.190` (`p = 1.0 × 10⁻⁸¹`) with closing movement — the largest positive linear weight in both `1X2` (`+1.33%/σ`) and `AH` (`+1.13%/σ`) Layer 5 models.
  * Conversely, **2D `12×8` spatial heatmaps (`r = 0.000`)**, **1v1 wing duels (`r = -0.037`)**, and **bypassed-defender packing (`r = +0.017`)** failed partial-correlation tests and were rejected (full 19-experiment negative-results log in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md)).
* **Walk-Forward Out-of-Sample Portfolio Results (`v3.1 P5`, Italian ADM / B365 Execution):**
  * **6 Continuous Seasons (`2020/21 → 2025/26`, `n = 2,317` bets):** `+1.87%` mean Net CLV (`t = +14.34` bet-level unclustered; `6/6` positive CLV seasons), `+2.12%` stake-weighted CLV, Sharpe `1.49`, compounding `€1,000 → €7,404` (`1X2: +2.38%`, `AH: +1.91%`, `O/U 2.5: +0.67%`).
  * **Recent 2-Season Walk-Forward Window (`2024/25 + 2025/26`):** `+2.05%` CLV across `n = 942` bets (`490 + 452`) inside the continuous 6Y run; `+2.18%` CLV (`t = +11.24` bet-level unclustered), Sharpe `2.07`, MaxDD `13.7%` (vs `21.4%` in `v3.0`), compounding `€1,000 → €3,335` in the standalone `€1,000`-reset 2Y run (`n = 969` bets).
  * **Live Forward Holdout (`2026/27`):** Since multi-season diagnostics (`2019–2026`) informed feature selection (`P0 → P5`), `2026/27` live execution is the sole strictly virgin forward test (see [Known Risks & Failure Modes](#known-risks--failure-modes)).
* **Probabilistic Accuracy (`1X2` Brier Score):** `2024/25` `0.56999` (vs Pinnacle Close `0.56684`; beats Close in Premier League `0.55630 vs 0.56184`) and `2025/26` `0.58188` (vs Close `0.58113`; beats Close across Top-5 Core `MD 6–29`: `0.57771 vs 0.57877`).

> **Note on Binary Model Artifacts:** Trained bundle files (`models/*.pkl`) are `.gitignore`d to keep the repository lightweight. The full training script (`src/train_v3.py`) is included to regenerate the bundle locally from historical data.

---

## Architecture: 5-Layer Probabilistic Pipeline (`v3.1`)

```text
[ Past Closing Odds (t' < t only) ]            [ Opta npxG/xGOT + FotMob Non-Shot xT & XI (t' < t) ]
                 │                                                        │
                 └──────────────────────────┬─────────────────────────────┘
                                            ▼
  LAYER 1 ── Adaptive Kalman Riccati Dual-Gain + Promoted Reset (Fix 2) + Dynamic HFA (K2)
             • Tracks club (att, def, P_att, P_def) + Dynamic League HFA (alpha=0.015)
               + Team-Specific Stadium HFA (lr=0.06, decay=0.03)
             • Causal promoted-club reset (gap > 180d -> P_prom=3.0, Q_summer=0.75)
                                            │
                                            ▼  (lambda_H_kal, lambda_A_kal)
  LAYER 2 ── Player-Level Priors + Non-Shot xT & Turnover XI (11 vs 11 Starting XI)
             • Goalkeepers: Opta non-penalty xGOT Empirical Bayes (M0=80, HL=inf, b_gk=+0.25)
             • 10 Outfield: Delta XI vs Rolling Team XI (4 Poisson-GLM features | M0=900', HL=2y)
             • Layer 2B (v3.1): Non-Shot xT EMA (alpha=0.14, w_xt_lambda=+0.00518 pre-Marco)
               + Lineup Continuity / Turnover XI (starter-rate EMA alpha=0.12)
             • Lineup Guard: skips stale `lastStarting11` / `unknown` XIs
                                            │
                                            ▼  (lambda_H_v31, lambda_A_v31)
  LAYER 3 ── Marco 9×9 Non-Stationary Markov Chain (Joint Scoreline Matrix P[i, j])
             • 45-step evolution with time-band profile (1'-45': 0.89x, 46'-75': 1.03x, 76'-90'+: 1.28x)
             • Empirical score-state multipliers (<= -2: 1.010, -1: 1.098, 0 early: 0.978,
               0 late: 0.924, +1: 0.966, >= +2: 0.950, scale: 1.023)
                                            │
                   ┌────────────────────────┼────────────────────────┐
                   ▼                        ▼                        ▼
  LAYER 4 ── Grouped-Ridge Offset     O/U 2.5 Direct         Asian Handicap Exact
             (1X2 ONLY: 8 Mot +       (Marco 9×9 direct      (Integer, half &
              2 Rest on log-p)         alpha=0.995)           quarter split lines)
                   │                        │                        │
                   └────────────────────────┴────────────────────────┘
                                            ▼
  LAYER 5 ── 3-Market Causal Ridge Super-Buttafuori (alpha=500, Zero Live Sharp Feed)
             • Predicts closing CLV from (vig, ev, odds, player_shift, kalman_shift,
               rot_bet [Turnover XI], xt_bet [Non-Shot xT], market context)
             • 1X2:            Score >= +0.5%, EV [2.5%, 12%], Q-Kelly (0.25),    Cap 2.0%
             • O/U 2.5:        Score >= +0.5%, EV [2.5%, 12%], 1/8-Kelly (0.125), Cap 1.2%
             • Asian Handicap: Score >= +0.5%, EV [2.0%, 12%], 1/6-Kelly (0.167), Cap 1.5%
             • Per-Match Correlation Cap: max 2.5% bankroll combined across all 3 markets
                                            │
                                            ▼
  EXECUTION ─ Daily 10:00 CET `--today-only` Scanner + Dual Ledgers + C++20 Live Sentinel
             • tracking_2026_2027.csv (live bankroll) + benchmark_v3_2026_2027.csv (CLV audit)
             • C++20 Bellman RL Multi-Step Hedging (1X2, 7.0 µs/eval) + Exact AH FT Auto-Settlement
```

---

## Out-of-Sample Benchmarks

### 1. Probabilistic Accuracy — Expanding-Window Evaluation (`1X2` Brier Score)

All model state updates are strictly causal ($t' < t$) with zero current-match odds leakage:

| Model / Benchmark | OOF `2019–2024` (`n=8,141`) | Walk-Forward `2024/25` (`n=1,627`) | Walk-Forward `2025/26` (`n=1,752`) | `2025/26` Core `MD 6–29` (`n=1,149`) |
| :--- | :---: | :---: | :---: | :---: |
| **DeepPitch `v1`** *(Legacy 56-feat MLP)* | `0.59410` | `0.58463` | `0.59850` | — |
| **DeepPitch `v2.2`** *(5-Head ML Ensemble)* | `0.58580` | `0.57279` | `0.58720` | — |
| **DeepPitch `v3 / v3.1`** *(5-Layer Probabilistic)* | **`0.58220`** | **`0.56999`** | **`0.58188`** | **`0.57771`** |
| **Sharp Closing Line** *(Pinnacle / BFE Close)* | `0.57940` | `0.56684` | `0.58113` | `0.57877` |

**League-Level Walk-Forward Results vs Sharp Closing Line:**
* **Premier League (`E0`):** `2024/25`: `0.55630` vs `0.56184`; `2025/26`: `0.61410` vs `0.61447`.
* **Ligue 1 (`F1`, `2025/26`):** `0.57859` vs `0.58118` (`-0.00259` below Close).
* **Serie A (`I1`, `2025/26`):** `0.57812` vs `0.57783` (after `K2` tracked Serie A's structural HFA drop from `0.28` to `0.165`, 2Y `p = 0.0082`).
* **Calibration (`2019–2026`, `n = 11,520`):** `1X2` achieves `ECE = 0.66%` across `34,560` outcomes (`0.87%` on `2024–2026`); `Over 2.5` achieves `ECE = 1.39%` directly from Marco `9×9`.

<p align="center">
  <img src="docs/charts/v3_01_brier_benchmark.png" alt="DeepPitch Multi-Season Brier Benchmark" width="96%" />
</p>

<p align="center">
  <img src="docs/charts/v3_05_calibration_deciles.png" alt="DeepPitch Calibration Deciles (1X2 & Over 2.5)" width="96%" />
</p>

---

### 2. DeepPitch v3.1 Full (`P5`) — 3-Market Walk-Forward Portfolio

Continuous expanding-window evaluation across **6 full seasons (`2020/21 → 2025/26`)** and the **recent 2-season walk-forward window (`2024/25 + 2025/26`)**, combining `1X2` + `O/U 2.5` + `Asian Handicap` (`Super-Buttafuori >= +0.5%`, `2.5%` per-match cap, zero live sharp feed):

| Configuration (Zero Live Pinnacle Feed) | 6Y Bets (`1X2/OU/AH`) | 6Y Net CLV (`t`-stat*) | 6Y Seasons CLV+ | 6Y Sharpe | 6Y `€1k →` | 2Y Reset CLV (`n`†) | 2Y MaxDD | 2Y Sharpe | 2Y `€1k →` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3.0` Baseline** *(2-Mkt, no AH)* | `2,078` (`1528/550/0`) | `+0.79%` | `5/6` | `0.49` | `€1,890` | `+1.21%` (`954`) | `21.4%` | `0.75` | `€1,573` |
| **`v3.1 P0`** *(+AH, `Butt >= +0.5%`)* | `1,689` (`592/386/711`) | `+1.54%` (`+10.00`) | `6/6` | `1.45` | `€5,089` | `+2.12%` (`757`) | `12.4%` | `1.66` | `€2,452` |
| **`v3.1 Full (P5)` — PRODUCTION** *(+AH + `xT` + Turnover XI)* | **`2,317`** (`939/430/948`) | **`+1.87%` (`+14.34`)** | **`6/6`** | **`1.49`** | **`€7,404`** | **`+2.18%` (`969`)** | **`13.7%`** | **`2.07`** | **`€3,335`** |

*\*`t`-statistics are computed at the individual-bet level (unclustered); match-clustered SEs are slightly wider when `1X2` and `AH` co-bet on the same fixture.*  
*†The standalone 2Y `€1,000`-reset run (`n = 969`, `+2.18%`) differs by 27 bets from the `2024/25 + 2025/26` slice of the 6Y continuous compounding run (`490 + 452 = 942`, `+2.05%`) due to bankroll-dependent minimum-stake and per-match cap rounding.*

**`v3.1 Full (P5)` Season-by-Season & Per-Market Audit (`n = 2,317` exact):**
* **By Season (`188 + 523 + 312 + 352 + 490 + 452 = 2,317`):** `20/21 +1.97%` (`n=188`), `21/22 +0.89%` (`n=523`), `22/23 +1.77%` (`n=312`), `23/24 +2.87%` (`n=352`), `24/25 +2.34%` (`n=490`, ROI `+15.81%`), `25/26 +1.74%` (`n=452`, ROI `+7.79%`).
* **By Market (`939 + 948 + 430 = 2,317`):** `1X2: +2.38%` (`n=939`), `Asian Handicap: +1.91%` (`n=948`), `Over/Under 2.5: +0.67%` (`n=430`). Weighted mean = `+1.87%`.

> **Live Expectation Note:** Historical walk-forward ROI (`+8.1%` 6Y / `+10.2%` 2Y) reflects favorable variance, historical `T-60m` confirmed lineups, and iterative feature selection. Forward execution should be judged primarily on **Net Realized CLV** on the virgin `2026/27` ledger.

<p align="center">
  <img src="docs/charts/v31_01_portfolio_3mkt_evolution.png" alt="DeepPitch v3.1 Full P5 3-Market Walk-Forward Performance" width="96%" />
</p>

---

### 3. Spatial & Tactical Discovery Audit: Heatmaps vs Non-Shot `xT` & Turnover XI

Before deploying `v3.1`, we evaluated candidate spatial and lineup features across **`900,000` Impect Bundesliga 2023/24 event rows**, **`1,482` Wyscout Top-5 matches**, and **`9,928` multi-season FotMob Top-5 fixtures**:

| Hypothesis Tested | Dataset (`N`) | Partial `r` on Pinnacle `CLM` *(given Open + v3 + Shot xG)* | Verdict | Statistical / Economic Finding |
| :--- | :---: | :---: | :---: | :--- |
| **2D `12×8` Spatial Heatmap Overlap** | Impect `23/24` (`213`) | `+0.000` (`p = 0.996`) | **REJECTED** | Players adapt spatial zones opponent-by-opponent; 96-cell grids drown weak goal-rate shifts in noise. |
| **1v1 Wing vs Fullback Duels** *(Team & XI)* | Wyscout + Impect (`1,482`) | `-0.037` (`p = 0.155`) | **REJECTED** | Degraded CLV by `-0.81%`; positional 1v1 matchups are non-stationary across tactical setups. |
| **Impect `Bypassed Defenders` (Packing)** | Impect `23/24` (`213`) | `+0.017` (`p = 0.807`) | **REJECTED** | Significant raw (`+0.179`), but subsumed once shot `xG` is controlled for. |
| **Event-Level Non-Shot `xT / pxT`** | Wyscout + Impect (`1,482`) | `+0.111 / +0.125` (`p = 10⁻⁶`) | **VALIDATED** | Non-shot progression threat has lower match-to-match variance than shot counts alone. |
| **FotMob Non-Shot `xT` Proxy (€0)** | 6Y Top-5 (`9,928`) | `+0.146` (`p = 3.2 × 10⁻⁴⁸`) | **PROMOTED (`v3.1`)** | Improves `2024–2026` 1X2 Brier (`-2.26 bps`, `p = 0.0016`) + positive Layer 5 CLV weight. |
| **Turnover / XI Continuity (`rot_sr`, €0)** | 6Y Top-5 (`9,928`) | `+0.190` (`p = 1.0 × 10⁻⁸¹`) | **PROMOTED (`v3.1`)** | Largest positive linear weight in `1X2` (`+1.33%/σ`) and `AH` (`+1.13%/σ`) Layer 5 models. |

<p align="center">
  <img src="docs/charts/v31_02_xt_turnover_and_superbuttafuori.png" alt="Spatial Heatmap Rejection vs Non-Shot xT, Turnover XI & Layer 5 Weights" width="96%" />
</p>

*(See [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) for all 19 rejected hypotheses and the `Top-5` vs `Tier-2` execution microstructure audit across `9,153` secondary-league matches.)*

---

## Known Risks & Failure Modes

1. **Predicted (`10:00 CET`) vs Confirmed (`T-60m`) Lineup Latency:** `rot_sr` (Turnover XI) carries the largest positive weight in Layer 5 (`+1.33%/σ` `1X2`, `+1.13%/σ` `AH`). Historical walk-forward tests compute `rot_sr` on confirmed `T-60m` lineups, whereas daily morning execution (`10:00 CET`) relies on FotMob `predicted` lineups. Unexpected late rotation introduces errors-in-variables attenuation on `rot_sr`; the optional `--t45m` shadow track exists specifically to measure this live gap.
2. **Iterative Hypothesis Selection (Researcher Data Snooping):** While every single prediction is strictly causal ($t' < t$), promoting `P5` (`xT`, `rot_sr`, thresholds) after testing 19+ hypotheses on `2019–2026` introduces multiple-testing selection bias. Live `2026/27` CLV is therefore expected to experience shrinkage relative to walk-forward OOS and serves as the only strictly virgin holdout.
3. **Cross-Market Correlation & Cross-Line AH CLV:** Simultaneous `1X2` and `AH` positions on the same match (e.g., `Home Win` + `AH Home -1.5`) have positively correlated returns, making unclustered bet-level $t$-statistics optimistic relative to match-clustered standard errors (partially mitigated by the `2.5%` combined per-match cap). Additionally, when the Pinnacle closing AH line shifts by `±0.25/±0.5` before kickoff, `settle_matches.py` uses `Marco 9×9` cross-line calibration to estimate closing fair probability, introducing mild model dependence on shifted lines (exact devig is used whenever lines match).
4. **Linearity of Layer 5 Super-Buttafuori:** The Layer 5 `Ridge(alpha=500)` filter captures additive effects (`vig`, `ev`, `kalman_shift`, `rot_bet`, `xt_bet`) but not nonlinear interactions (e.g., low-odds favorites vs draws).
5. **Retail Execution & Account Limitation Risk:** Executing on soft Italian ADM retail books introduces line-decay and account-limiting risk for consistently positive-CLV bettors; the dual-track `benchmark_v3_2026_2027.csv` ledger tracks both IT retail/exchange (`ADM + BFE NET`) and sharp reference tracks separately.

---

## In-Play Execution: `Live Sentinel` C++20 & `Marco LIVE (M5)`

DeepPitch couples with **`Live Sentinel`** (native `C++20` daemon polling live Kambi/ESPN feeds at `1 Hz`):

* **Marco LIVE FULL (`M5`) World Model:** Non-stationary `9×9` Markov chain evaluated on `57,290` live Opta snapshots (`15', 30', 45', 60', 75'`) across `11,458` matches (`2019–2026`).
  * **Red-Card Multipliers:** `11v10 = 1.575x`, `10v11 = 0.562x`, `10v10 = 0.814x` (`-0.0506` `1X2` Brier and `-0.0785` `NextGoal` Brier on active red cards, `p < 1e-5`).
  * **Bayesian Live `npxG` Update:** Cumulative `npxG` surplus posterior (`kappa = 0.1241`, clamped `[-0.35, +0.35]`, attenuated `0.5x` on red cards) + `+9.04%` trailing-favorite urgency term.
  * **Latency:** `7.0 µs` per full `9×9` evaluation (`-O3`, zero heap allocation).
* **CRRA Multi-Step Bellman Backward Induction (`1X2`):** Maximizes CRRA utility (`gamma = 4.0`, Quarter-Kelly) over `{HOLD, FREEBET, PARTIAL_HEDGE_50, FULL_GREENBOOK, FREEZE}` inside `62'–88'` with `180s` post-goal cooldown, `min_ce_gain = €0.50`, and `10v11` red-card protection.
* **Exact Asian Handicap FT Auto-Settlement (`v3.1`):** Monitors AH bets in FT-only mode and settles all 5 exact outcomes (`AH WIN`, `AH HALF-WIN`, `AH PUSH`, `AH HALF-LOSS`, `AH LOSS`) across integer, half, and quarter split lines with bankroll chaining and `benchmark_v3_2026_2027.csv` sync.

<p align="center">
  <img src="docs/charts/v3_04_marco_live_m5.png" alt="Marco LIVE FULL M5 In-Play Accuracy" width="96%" />
</p>

---

## Live `2026/27` Forward Tracking & Transparency

All live selections are committed to GitHub **before kickoff** across two synchronized ledgers (exact schemas in [`docs/RESEARCH_LOG.md#3-production-csv-data-schemas`](docs/RESEARCH_LOG.md#3-production-csv-data-schemas)):

* **[`tracking_2026_2027.csv`](tracking_2026_2027.csv):** Continuous unmodified live bankroll ledger (`€1,000.00` start), compatible with `Live Sentinel` across `1X2`, `O/U 2.5`, and `Asian Handicap`.
* **[`benchmark_v3_2026_2027.csv`](benchmark_v3_2026_2027.csv):** 25-column audit ledger recording `Market` (`1X2`, `OU2.5`, `AH`), `Lineup_Type`, `ADM_Best_Odds`, `BFE_IT_Net_Odds`, `Sharp_Odds` (post-hoc audit only), `Match_Vig_Perc`, `Buttafuori_Score`, and post-match `Closing_Fair_Prob` & `Realized_CLV`.

---

## Quickstart & CLI Usage

### 1. Install Dependencies & Build Local Bundle
```bash
pip install -r requirements.txt
# Generates models/deep_pitch_v3_bundle.pkl locally (gitignored)
python src/train_v3.py
```

### 2. Daily Matchday Scanner (`scanner.py`)
```bash
# Dry-run smoke test (no CSV writes, no Git push, no Telegram)
python src/scanner.py --engine v3 --dry-run

# Production Daily 10:00 CET Scan (--today-only: skips lastStarting11, evaluates 1X2 + O/U 2.5 + AH)
python src/scanner.py --engine v3 --publish --today-only

# Full round lookahead scan (manual run)
python src/scanner.py --engine v3 --publish

# Optional T-45m Shadow Scan (confirmed official lineups 15-80 min before kickoff -> tracking_t45m_2026_2027.csv)
python src/scanner.py --engine v3 --t45m --publish
```

### 3. Automated Post-Match Settlement & Closing CLV Audit (`settle_matches.py`)
```bash
# Settles 1X2, O/U 2.5, and exact quarter/half/integer AH + backfills official Pinnacle Closing CLV
python src/settle_matches.py --dry-run
python src/settle_matches.py
```

### 4. Run Unit Test Suite
```bash
pytest -v
```

---

## Repository Structure

```text
deep-pitch/
├── models/                        # Local weights directory (*.pkl gitignored)
├── src/
│   ├── v3_engine.py               # v3.1 5-layer engine (Kalman K2, GK/Delta XI, Non-Shot xT, Turnover XI, Marco 9x9, 3-Mkt Super-Buttafuori)
│   ├── train_v3.py                # Causal historical training & bundle exporter
│   ├── predict_v3.py              # Single-match 5-layer CLI pricing tool
│   ├── scanner.py                 # Unified 3-market scanner (1X2 + O/U 2.5 + AH, --today-only, skips lastStarting11)
│   ├── settle_matches.py          # Exact 1X2/OU/AH settlement + bankroll chaining + same/cross-line Closing CLV auditor
│   ├── v2_state_engine.py         # Canonical team normalization, Shin de-vig & legacy v2 state
│   └── decision_engine.py         # Fractional Kelly sizing & caps
├── dashboard.py                   # Self-hosted live Streamlit tracking & benchmark dashboard (1X2 / O/U / AH)
├── tests/                         # Regression test suite
├── docs/
│   ├── RESEARCH_LOG.md            # Ablation audit, 19 rejected hypotheses & CSV schemas
│   └── charts/                    # v3 & v3.1 benchmark & discovery figures
├── tracking_2026_2027.csv         # Live continuous 2026/27 bankroll ledger
├── benchmark_v3_2026_2027.csv     # 25-column v3/v3.1 CLV & dual-track audit ledger
└── LICENSE                        # All Rights Reserved (Source-Available / Non-Commercial)
```

---

## Disclaimer & License

This repository is an independent quantitative modeling and statistical research project published for educational study and portfolio review. See [LICENSE](LICENSE) (All Rights Reserved — non-commercial portfolio use only).
