<div align="center">

# DeepPitch v3.1

### 5-Layer Probabilistic Football Pricing (`1X2` + `Over/Under 2.5` + `Asian Handicap`), FREE Non-Shot `xT`, Lineup Continuity, Zero-Pinnacle Meta-Labeling & C++20 In-Play Bellman RL

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://deep-pitch.duckdns.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Zero Pinnacle](https://img.shields.io/badge/Sharp%20Dependency-Zero%20Pinnacle%20(%E2%82%AC0%20API)-2ea043?style=flat-square)](#2-deeppitch-v31-full-p5--3-market-causal-portfolio-zero-pinnacle)
[![6Y CLV](https://img.shields.io/badge/6Y%20Causal%20CLV-%2B1.87%25%20(6%2F6%20Seasons)-2ea043?style=flat-square)](#2-deeppitch-v31-full-p5--3-market-causal-portfolio-zero-pinnacle)
[![2Y Blind Sharpe](https://img.shields.io/badge/2Y%20Blind%20Sharpe-2.07%20(MaxDD%2013.7%25)-2ea043?style=flat-square)](#2-deeppitch-v31-full-p5--3-market-causal-portfolio-zero-pinnacle)
[![Live Sentinel C++20](https://img.shields.io/badge/Live%20Sentinel-C%2B%2B20%20Marco%20M5%20(7%C2%B5s)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#in-play-execution-live-sentinel-c20--marco-live-m5)

*Strictly zero-leakage probabilistic pricing & adverse-selection filtering across Europe's Top-5 football leagues (`E0`, `I1`, `SP1`, `D1`, `F1`), validated across 6 causal seasons (`11,520` OOS/Blind matches) with **zero dependency on sharp bookmaker feeds**, coupled with a native `C++20` in-play Model-Based RL & exact Asian Handicap auto-settlement engine.*

**[Open Live Tracking & v3.1 Benchmarks Dashboard ->](https://deep-pitch.duckdns.org)**

</div>

---

## Executive Summary

**DeepPitch v3.1 Full (`P5 Independent`)** upgrades the pure probabilistic 5-layer `v3` architecture (`1.18 MB` NumPy/SciPy bundle, zero deep learning, zero gradient-boosted trees) into a **3-market, fully Pinnacle-independent portfolio** operating at **€0 data API cost**:

* **3 Markets from One Coherent Scoreline Matrix (`Marco 9×9`):** Simultaneously prices **`1X2`**, **`Over/Under 2.5`**, and **`Asian Handicap`** (integer, half, and quarter split lines `±0.25, ±0.75`) from a single non-stationary `9×9` Markov transition distribution, governed by a hard **`2.5%` per-match combined correlation cap**.
* **100% Zero Pinnacle Dependency (`Super-Buttafuori >= +0.5%`):** Eliminates all sharp-price features (`sharp_gap`) and sharp hard gates from live production decisions. All 3 markets run purely on internal causal signals, skipping stale `lastStarting11` lineups automatically and executing daily morning `--today-only` scans (`10:00 Europe/Rome`) when `predicted` / `confirmed` lineups are live.
* **Two Breakthrough €0 Signals Promoted from Multi-Provider Spatial Lab (`900k` Impect Events + `1,482` Wyscout Matches + `9,928` FotMob Fixtures):**
  * **FREE Non-Shot Expected Threat (`xT`) Proxy** (`passes_final_third`, `touches_opp_box`, `chances_created`, `xA` | EMA `α = 0.14`): partial correlation **`+0.146` (`p = 3.2 × 10⁻⁴⁸`)** with Pinnacle closing movement beyond opening odds, `v3`, and shot `xG`; injected both pre-Marco (`w_xt_lambda = +0.00518`) and inside all 3 Super-Buttafuori models.
  * **FREE Lineup Continuity / Turnover XI (`rot_sr`)** (causal starter-rate EMA `α = 0.12`): partial correlation **`+0.190` (`p = 1.0 × 10⁻⁸¹`)** with Pinnacle closing movement — the **#1 positive CLV driver** in both `1X2` (`+1.33%/σ`) and `Asian Handicap` (`+1.13%/σ`) Super-Buttafuori models.
  * Meanwhile, **2D `12×8` spatial heatmaps (`r = 0.000`)**, **1v1 wing duels (`r = -0.037`)**, and **bypassed-defender packing (`r = +0.017`)** were rigorously falsified and rejected (documented with all 19 rejected hypotheses in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md)).
* **Certified `v3.1 Full (P5)` Causal Portfolio Performance (Zero Pinnacle, Italian ADM / B365 Execution):**
  * **6 Consecutive Seasons (`2020/21 → 2025/26`, `n = 2,317` bets):** **`+1.87%` Net CLV (`t = +14.34`, `p = 9.2 × 10⁻⁴⁵`, `6/6` positive CLV seasons)**, **`+2.12%` stake-weighted CLV**, `Sharpe +1.49`, compounding **`€1,000 → €7,404`** (`1X2: +2.38%`, `AH: +1.91%`, `O/U 2.5: +0.67%`).
  * **2-Year Strictly Blind Holdout (`Aug 2024 → May 2026`, `n = 969` bets):** **`+2.18%` Net CLV (`t = +11.24`, `p = 1.3 × 10⁻²⁷`)**, **`Sharpe +2.07`**, **`MaxDD 13.7%`** (down from `21.4%` in `v3.0`), compounding **`€1,000 → €3,335`**.
* **Two Consecutive Blind Brier Records (`1X2`):** `2024/25` **`0.56999`** (beats Pinnacle Close in Premier League `0.55630 vs 0.56184`) and `2025/26` **`0.58188`** (beats Sharp Close across **ALL Top-5 leagues during Core MD 6–29: `0.57771 vs 0.57877`**).

> **Note on Model Weights Privacy:** The full codebase, training pipeline (`src/train_v3.py`), unit tests, and live ledgers are open-source, while trained inference weights (`models/*.pkl`, `models/*.pt`) are intentionally `.gitignore`d and kept private in production.

---

## Architecture: 5-Layer Probabilistic Pipeline (`v3.1 Full`)

```text
[ Past Sharp Closing Odds (t' < t) ]           [ Opta npxG/xGOT + FotMob Non-Shot xT & XI (t' < t) ]
                 │                                                        │
                 └──────────────────────────┬─────────────────────────────┘
                                            ▼
  LAYER 1 ── Adaptive Kalman Riccati Dual-Gain + Fix 2 (Promoted Reset) + K2 (Dynamic HFA)
             • Tracks club (att, def, P_att, P_def) + Dynamic League HFA (alpha=0.015)
               + Team-Specific Stadium HFA (lr=0.06, decay=0.03)
             • Causal promoted-club reset (gap > 180d -> P_prom=3.0, Q_summer=0.75)
                                            │
                                            ▼  (lambda_H_kal, lambda_A_kal)
  LAYER 2 ── Player-Level Priors + FREE Non-Shot xT & Turnover XI (11 vs 11 Starting XI)
             • Goalkeepers: Opta non-penalty xGOT Empirical Bayes (M0=80, HL=inf, b_gk=+0.25)
             • 10 Outfield: Delta XI vs Rolling Team XI (4 Poisson-GLM features | M0=900', HL=2y)
             • Layer 2B (v3.1): FREE Non-Shot xT EMA (alpha=0.14, w_xt_lambda=+0.00518 pre-Marco)
               + FREE Lineup Continuity / Turnover XI (starter-rate EMA alpha=0.12)
             • Strict Lineup Guard: automatically skips stale `lastStarting11` / `unknown` XIs
                                            │
                                            ▼  (lambda_H_v31, lambda_A_v31)
  LAYER 3 ── Marco 9×9 Non-Stationary Markov Chain (Full Joint Scoreline Matrix P[i, j])
             • 45-step evolution with time-band profile (1'-45': 0.89x, 46'-75': 1.03x, 76'-90'+: 1.28x)
             • Empirical score-state multipliers (<= -2: 1.010, -1: 1.098, 0 early: 0.978,
               0 late: 0.924, +1: 0.966, >= +2: 0.950, scale: 1.023)
                                            │
                   ┌────────────────────────┼────────────────────────┐
                   ▼                        ▼                        ▼
  LAYER 4 ── Grouped-Ridge Offset     O/U 2.5 Direct         Asian Handicap Exact
             (1X2 ONLY: 8 Mot +       (Marco 9×9 direct      (Exact integer, half &
              2 Rest on log-p)         alpha=0.995)           quarter split lines)
                   │                        │                        │
                   └────────────────────────┼────────────────────────┘
                                            ▼
  LAYER 5 ── 3-Market Causal Ridge Super-Buttafuori (alpha=500, ZERO Pinnacle / sharp_gap)
             • Predicts realized CLV from (vig, ev, odds, player_shift, kalman_shift,
               rot_bet [Turnover XI], xt_bet [FREE Non-Shot xT], market context)
             • 1X2:            Score >= +0.5%, EV [2.5%, 12%], Q-Kelly (0.25),   Cap 2.0%
             • O/U 2.5:        Score >= +0.5%, EV [2.5%, 12%], 1/8-Kelly (0.125), Cap 1.2%
             • Asian Handicap: Score >= +0.5%, EV [2.0%, 12%], 1/6-Kelly (0.167), Cap 1.5%
             • Hard Per-Match Correlation Cap: max 2.5% bankroll combined across all 3 markets
                                            │
                                            ▼
  EXECUTION ─ Daily 10:00 CET `--today-only` Scanner + Dual Ledgers + C++20 Live Sentinel
             • tracking_2026_2027.csv (live bankroll) + benchmark_v3_2026_2027.csv (CLV audit)
             • C++20 Bellman RL Multi-Step Hedging (1X2, 7.0 µs/eval) + Exact AH FT Auto-Settlement
```

---

## Certified Out-of-Sample Benchmarks

### 1. Probabilistic Accuracy — Two Consecutive Blind Seasons

Every hyperparameter and model weight was validated under a strict causal expanding-window protocol with **zero current-match odds leakage**:

| Model / Benchmark | OOF `2019–2024` (`n=8,141`) | Blind #1 `2024/25` (`n=1,627`) | Blind #2 `2025/26` (`n=1,752`) | `2025/26` Core `MD 6–29` (`n=1,149`) |
| :--- | :---: | :---: | :---: | :---: |
| **DeepPitch `v1`** *(Legacy 56-feat MLP)* | `0.59410` | `0.58463` | `0.59850` | — |
| **DeepPitch `v2.2`** *(5-Head ML Ensemble)* | `0.58580` | `0.57279` | `0.58720` | — |
| **DeepPitch `v3 / v3.1`** *(5-Layer Probabilistic)* | **`0.58220`** | **`0.56999`** | **`0.58188`** | **`0.57771`** *(beats Close!)* |
| **Sharp Closing Line** *(Pinnacle / BFE Close)* | `0.57940` | `0.56684` | `0.58113` | `0.57877` |

**Notable League-Level Blind Results vs Sharp Closing Line:**
* **Premier League (`E0`):** Beat Sharp Close in **2 consecutive blind seasons** — `2024/25`: **`0.55630`** vs `0.56184`; `2025/26`: **`0.61410`** vs `0.61447`.
* **Ligue 1 (`F1`, `2025/26`):** **`0.57859`** vs `0.58118` (`-0.00259` below Close).
* **Serie A (`I1`, `2025/26`):** `0.57812` vs `0.57783` (after `K2` detected Serie A's structural HFA drop from `0.28` to `0.165`, 2Y Blind `p = 0.0082`).
* **Calibration (`2019–2026`, `n = 11,520`):** `1X2` achieves **`ECE = 0.66%`** across `34,560` outcomes (`0.87%` 2Y Blind); `Over 2.5` achieves **`ECE = 1.39%`** directly from Marco `9×9`.

<p align="center">
  <img src="docs/charts/v3_01_brier_benchmark.png" alt="DeepPitch Multi-Season Brier Benchmark" width="96%" />
</p>

<p align="center">
  <img src="docs/charts/v3_05_calibration_deciles.png" alt="DeepPitch Calibration Deciles (1X2 & Over 2.5)" width="96%" />
</p>

---

### 2. DeepPitch v3.1 Full (`P5`) — 3-Market Causal Portfolio (Zero Pinnacle)

Continuous expanding-window evaluation across **6 full seasons (`2020/21 → 2025/26`)** and the **2-year strictly blind holdout (`2024/25 + 2025/26`)**, combining `1X2` + `O/U 2.5` + `Asian Handicap` (`Super-Buttafuori >= +0.5%`, `2.5%` per-match correlation cap, **zero sharp-bookmaker inputs**):

| Configuration (Zero Pinnacle Dependency) | 6Y Bets (`1X2/OU/AH`) | 6Y Net CLV (`t`-stat) | 6Y Seasons CLV+ | 6Y Sharpe | 6Y `€1k →` | 2Y Blind CLV (`n`) | 2Y Blind MaxDD | 2Y Blind Sharpe | 2Y `€1k →` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3.0` Production Baseline** *(2-Mkt, no AH)* | `2,078` (`1528/550/0`) | `+0.79%` | `5/6` | `0.49` | `€1,890` | `+1.21%` (`954`) | `21.4%` | `0.75` | `€1,573` |
| **`v3.1 P0` Independent** *(+AH, `Butt >= +0.5%`)* | `1,689` (`592/386/711`) | `+1.54%` (`+10.00`) | **`6/6`** | `1.45` | `€5,089` | `+2.12%` (`757`) | **`12.4%`** | `1.66` | `€2,452` |
| **`v3.1 Full (P5)` — LIVE PRODUCTION** *(+AH + Free `xT` + Turnover XI)* | **`2,317`** (`939/430/948`) | **`+1.87%` (`+14.34`)** | **`6/6`** | **`1.49`** | **`€7,404`** | **`+2.18%` (`969`)** | **`13.7%`** | **`2.07`** | **`€3,335`** |

**`v3.1 Full (P5)` Season-by-Season & Per-Market Audit:**
* **All 6 Seasons Positive CLV:** `20/21 +1.97%` (`n=188`), `21/22 +0.89%` (`n=523`, previously negative in `v3.0`), `22/23 +1.77%` (`n=312`), `23/24 +2.87%` (`n=352`), **`24/25 Blind #1 +2.34%`** (`n=490`, ROI `+15.81%`), **`25/26 Blind #2 +1.74%`** (`n=452`, ROI `+7.79%`).
* **All 3 Markets Positive CLV (6Y):** **`1X2: +2.38%`** (`n=944`), **`Asian Handicap: +1.91%`** (`n=949`), **`Over/Under 2.5: +0.67%`** (`n=435`).

> **Note on Live Expectations:** Historical backtest ROI (`+8.1%` 6Y / `+10.2%` 2Y Blind) reflects both favorable variance and confirmed `T-60m` historical lineups. The realistic sustainable live expectation to judge forward execution on is **Net Realized CLV (`+1.5%` to `+2.2%`)** across ~350–450 bets/season.

<p align="center">
  <img src="docs/charts/v31_01_portfolio_3mkt_evolution.png" alt="DeepPitch v3.1 Full P5 3-Market Causal Performance & 2Y Blind Upgrade" width="96%" />
</p>

---

### 3. Spatial & Tactical Discovery Audit: Why Heatmaps Failed & FREE `xT` + Turnover XI Won

Before deploying `v3.1`, we ran a comprehensive zero-leakage research program across **`900,000` Impect Bundesliga 2023/24 tracking/event rows**, **`1,482` Wyscout Top-5 matches**, and **`9,928` multi-season FotMob Top-5 fixtures**:

| Hypothesis Tested | Dataset (`N`) | Partial `r` on Pinnacle `CLM` *(given Open + v3 + Shot xG)* | Verdict | Economic / Statistical Finding |
| :--- | :---: | :---: | :---: | :--- |
| **2D `12×8` Spatial Heatmap Overlap** | Impect `23/24` (`213`) | `+0.000` (`p = 0.996`) | **REJECTED** | Players adapt zones opponent-by-opponent; 96-cell grids drown tiny goal-rate shifts in noise. Saved `€600/yr` in paid heatmap APIs. |
| **1v1 Wing vs Fullback Duels** *(Team & XI)* | Wyscout + Impect (`1,482`) | `-0.037` (`p = 0.155`) | **REJECTED** | Degraded CLV by `-0.81%`; positional 1v1 matchups are non-stationary across tactical setups. |
| **Impect `Bypassed Defenders` (Packing)** | Impect `23/24` (`213`) | `+0.017` (`p = 0.807`) | **REJECTED** | Significant raw (`+0.179`), but completely subsumed once shot `xG` is controlled for. |
| **Event-Level Non-Shot `xT / pxT`** | Wyscout + Impect (`1,482`) | **`+0.111 / +0.125`** (`p = 10⁻⁶`) | **VALIDATED** | True non-shot progression threat reduces variance ~5× vs shots alone. |
| **FREE FotMob `xT` Proxy (€0)** | **6Y Top-5 (`9,928`)** | **`+0.146` (`p = 3.2 × 10⁻⁴⁸`)** | **PROMOTED (`v3.1`)** | Beats `v3` Brier on **both** Blind seasons (`-2.26 bps`, `p = 0.0016`) + strong Super-Buttafuori CLV signal. |
| **FREE Turnover / XI Continuity (`rot_sr`, €0)** | **6Y Top-5 (`9,928`)** | **`+0.190` (`p = 1.0 × 10⁻⁸¹`)** | **PROMOTED (`v3.1`)** | **#1 positive CLV driver** in `1X2` (`+1.33%/σ`) and `AH` (`+1.13%/σ`) Super-Buttafuori models. |

<p align="center">
  <img src="docs/charts/v31_02_xt_turnover_and_superbuttafuori.png" alt="Spatial Heatmap Rejection vs FREE Non-Shot xT, Turnover XI & Production Super-Buttafuori Weights" width="96%" />
</p>

*(See [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) for the full 19-experiment negative-results audit, including `Top-5` vs `Tier-2` execution microstructure across `9,153` secondary-league matches.)*

---

## In-Play Execution: `Live Sentinel` C++20 & `Marco LIVE (M5)`

DeepPitch couples directly with **`Live Sentinel`** (native `C++20` daemon running at `1 Hz` on live Kambi/ESPN feeds):

* **Marco LIVE FULL (`M5`) World Model:** Non-stationary `9×9` Markov chain validated on **`57,290` live Opta snapshots** (`15', 30', 45', 60', 75'`) across `11,458` matches (`2019–2026`).
  * **Exact Red-Card Multipliers:** `11v10 = 1.575x`, `10v11 = 0.562x`, `10v10 = 0.814x` (`-0.0506` `1X2` Brier and `-0.0785` `NextGoal` Brier on active red cards, `p = 0.00000`).
  * **Bayesian Live `npxG` Update:** Cumulative `npxG` surplus posterior (`kappa = 0.1241`, clamped `[-0.35, +0.35]`, attenuated `0.5x` on red cards) + `+9.04%` trailing-favorite urgency boost.
  * **Latency:** **`7.0 µs`** per full `9×9` evaluation (`-O3`, zero heap allocation).
* **CRRA Multi-Step Bellman Backward Induction (`1X2`):** Maximizes CRRA utility (`gamma = 4.0`, Quarter-Kelly) across `{HOLD, FREEBET, PARTIAL_HEDGE_50, FULL_GREENBOOK, FREEZE}` inside `62'–88'` with `180s` post-goal cooldown, `min_ce_gain = €0.50`, and automatic `10v11` red-card protection.
* **Exact Asian Handicap FT Auto-Settlement (`v3.1`):** Automatically monitors AH bets in **FT-only mode** (zero live hedging friction) and settles all 5 exact outcomes (`AH WIN`, `AH HALF-WIN`, `AH PUSH`, `AH HALF-LOSS`, `AH LOSS`) across integer, half, and quarter split lines with instant bankroll chaining, Telegram alerts, and `benchmark_v3_2026_2027.csv` synchronization.

<p align="center">
  <img src="docs/charts/v3_04_marco_live_m5.png" alt="Marco LIVE FULL M5 In-Play Accuracy" width="96%" />
</p>

---

## Live `2026/27` Forward Tracking & Transparency

All live selections are committed to GitHub **before kickoff** across two synchronized ledgers (see [`docs/RESEARCH_LOG.md#3-production-csv-data-schemas`](docs/RESEARCH_LOG.md#3-production-csv-data-schemas) for exact schemas):

* **[`tracking_2026_2027.csv`](tracking_2026_2027.csv):** Unmodified continuous live bankroll ledger (`€1,000.00` start), 100% compatible with `Live Sentinel` across `1X2`, `O/U 2.5`, and `Asian Handicap`.
* **[`benchmark_v3_2026_2027.csv`](benchmark_v3_2026_2027.csv):** Rich 25-column institutional audit ledger recording `Market` (`1X2`, `OU2.5`, `AH`), `Lineup_Type`, `ADM_Best_Odds`, `BFE_IT_Net_Odds`, `Sharp_Odds` (audit only), `Match_Vig_Perc`, `Buttafuori_Score`, and post-match `Closing_Fair_Prob` & `Realized_CLV` (including cross-line Marco calibration for AH closing odds).

---

## Quickstart & CLI Usage

### 1. Install Dependencies & Train Private Bundle
```bash
pip install -r requirements.txt
# Generates private models/deep_pitch_v3_bundle.pkl locally (gitignored)
python src/train_v3.py
```

### 2. Official Daily Matchday Scanner (`scanner.py`)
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

### 4. Run Unit Test Suite (`26/26` tests)
```bash
pytest -v
```

---

## Repository Structure

```text
deep-pitch/
├── models/                        # Local private weights directory (*.pkl, *.pt gitignored)
├── src/
│   ├── v3_engine.py               # v3.1 5-layer engine (Kalman K2, GK/Delta XI, Free xT, Turnover XI, Marco 9x9, 3-Mkt Super-Buttafuori)
│   ├── train_v3.py                # Full zero-leakage historical training & private bundle exporter
│   ├── predict_v3.py              # Single-match 5-layer CLI pricing tool
│   ├── scanner.py                 # Unified 3-market scanner (1X2 + O/U 2.5 + AH, --today-only, skips lastStarting11)
│   ├── settle_matches.py          # Exact 1X2/OU/AH settlement + bankroll chaining + same/cross-line Closing CLV auditor
│   ├── v2_state_engine.py         # Canonical team normalization, Shin de-vig & legacy v2 state
│   └── decision_engine.py         # Fractional Kelly sizing & caps
├── dashboard.py                   # Self-hosted live Streamlit tracking & benchmark dashboard (1X2 / O/U / AH)
├── tests/                         # Full regression test suite (pytest: 26/26 passing)
├── docs/
│   ├── RESEARCH_LOG.md            # Full ablation audit, 19 rejected hypotheses & CSV schemas
│   └── charts/                    # Publication-grade v3 & v3.1 benchmark & discovery figures
├── tracking_2026_2027.csv         # Live continuous 2026/27 bankroll ledger
├── benchmark_v3_2026_2027.csv     # Institutional 25-column v3/v3.1 CLV & dual-track audit ledger
└── LICENSE                        # MIT License (Copyright (c) 2026 Fabrizio Pierfelice)
```

---

## Disclaimer & License

This repository is an independent quantitative modeling and statistical research project published for educational and portfolio demonstration purposes. Released under the [MIT License](LICENSE).
