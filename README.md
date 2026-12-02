<div align="center">

# DeepPitch v3

### 5-Layer Probabilistic Football Pricing (`1X2` + `Over/Under 2.5`), Player-Level Priors, Causal Meta-Labeling & C++20 In-Play Bellman RL

[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://deep-pitch-v3.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pure NumPy/SciPy](https://img.shields.io/badge/Inference-Zero%20PyTorch%2FLGBM%20(1.09%20MB)-2ea043?style=flat-square)](#architecture-5-layer-probabilistic-pipeline)
[![Blind 24/25 Brier](https://img.shields.io/badge/Blind%2024%2F25%20Brier-0.56999-2ea043?style=flat-square)](#1-probabilistic-accuracy--two-consecutive-blind-seasons)
[![Core MD 6-29](https://img.shields.io/badge/25%2F26%20Core%20MD%206--29-Beats%20Sharp%20Close-2ea043?style=flat-square)](#1-probabilistic-accuracy--two-consecutive-blind-seasons)
[![Live Sentinel C++20](https://img.shields.io/badge/Live%20Sentinel-C%2B%2B20%20Marco%20M5%20(7%C2%B5s)-00599C?style=flat-square&logo=cplusplus&logoColor=white)](#in-play-execution-live-sentinel-c20--marco-live-m5)

*Strictly zero-leakage probabilistic pricing & adverse-selection filtering across Europe's Top-5 football leagues (`E0`, `I1`, `SP1`, `D1`, `F1`), validated across 7 consecutive seasons (`11,520` OOS/Blind matches) and coupled with a private `C++20` in-play Model-Based Reinforcement Learning execution engine.*

**[Open Live Tracking & v3 Benchmarks Dashboard ->](https://deep-pitch-v3.streamlit.app/)**

</div>

---

## Executive Summary

**DeepPitch v3** marks a fundamental architectural shift away from heavy black-box ensembles (`v1` MLP / `v2.2` LightGBM+XGBoost+PyTorch) toward a **purely probabilistic 5-layer statistical architecture** (`1.09 MB` NumPy/SciPy bundle, zero deep learning, zero gradient-boosted trees).

In low signal-to-noise markets (`SNR < 1%`), replacing black-box learners with domain-grounded state-space filtering, player-level Empirical Bayes, a non-stationary `9×9` Markov chain, and causal meta-labeling delivered record accuracy across **two consecutive strictly blind seasons**:

* **Blind #1 (`2024/25`, `n = 1,627`):** `1X2` Brier **`0.56999`** (vs `v2.2` `0.57279`, `v1` `0.58463`, Pinnacle Close `0.56684`), beating Pinnacle Close in the **Premier League (`0.55630` vs `0.56184`)**.
* **Blind #2 (`2025/26`, `n = 1,752`, 100% virgin holdout):** `1X2` Brier **`0.58188`** (vs Sharp Close `0.58113`), beating Sharp Close in **Premier League (`0.61410` vs `0.61447`)** for a second consecutive season, beating Sharp Close in **Ligue 1 (`0.57859` vs `0.58118`)**, and **beating the global closing line across ALL Top-5 leagues during Core Matchdays `6–29` (`0.57771` vs `0.57877`, `n = 1,149`)**.
* **2-Year Strictly Blind Portfolio (`Aug 2024 → May 2026`, `1X2` + `O/U 2.5`, match cap `2.5%`):**
  * **Track A — Real Italian Execution (`ADM Books + Betfair Exchange IT NET -4.5%`):** `1,111` bets, **`+1.27%` Net CLV (`p < 0.0001`)**, `+3.93%` ROI, `Sharpe +0.99`, compounding **`€1,000 → €1,573`** (`24/25: €1,388`, `25/26: €1,133`).
  * **Track B — Institutional / Exchange Gross:** `2,950` bets, **`+1.72%` CLV (`p < 0.0001`)**, `+5.53%` ROI, **`Sharpe +1.63`**, compounding **`€1,000 → €3,490`** (`24/25: €1,566`, `25/26: €2,228`).
* **Full Negative-Results Transparency:** All 14 rejected hypotheses (PyTorch/LGBM, `Gen_Base`, Tier-2 minor leagues, pre-match red-card cleaning, European cup fatigue, etc.) are documented with exact OOS metrics in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md).

---

## Architecture: 5-Layer Probabilistic Pipeline

```text
[ Past Sharp Closing Odds (t' < t) ]           [ Opta Shot-Level npxG & npxGOT (t' < t) ]
                 │                                                  │
                 └────────────────────────┬─────────────────────────┘
                                          ▼
  LAYER 1 ── Adaptive Kalman Riccati Dual-Gain + Fix 2 (Promoted Reset) + K2 (Dynamic HFA)
             • Tracks club (att, def, P_att, P_def) + Dynamic League HFA (alpha=0.015)
               + Team-Specific Stadium HFA (lr=0.06, decay=0.03)
             • Causal promoted-club reset (gap > 180d -> P_prom=3.0, Q_summer=0.75)
                                          │
                                          ▼  (lambda_H_kal, lambda_A_kal)
  LAYER 2 ── Player-Level Priors Inside Scoring Intensities (11 vs 11 Starting XI)
             • Goalkeepers: Opta non-penalty xGOT Empirical Bayes (M0=80, HL=inf, b_gk=+0.25)
             • 10 Outfield: Delta XI vs Rolling Team XI (4 Poisson-GLM features:
               own_d_off, own_d_rat, own_d_exp, opp_d_def | M0=900', HL=2y)
                                          │
                                          ▼  (lambda_H_v3, lambda_A_v3)
  LAYER 3 ── Marco 9×9 Non-Stationary Markov Chain (Coherent 1X2 & Over/Under 2.5)
             • 45-step evolution with time-band profile (1'-45': 0.89x, 46'-75': 1.03x, 76'-90'+: 1.28x)
             • Empirical score-state multipliers (<= -2: 1.010, -1: 1.098, 0 early: 0.978,
               0 late: 0.924, +1: 0.966, >= +2: 0.950, scale: 1.023)
                                          │
                       ┌──────────────────┴──────────────────┐
                       ▼                                     ▼
  LAYER 4 ── Grouped-Ridge Logit Offset (1X2 ONLY)      O/U 2.5 Direct
             • 8 Exact Table Motivation features        • Marco SOLO is already
               (lam_mot=100) + 2 Rest/Congestion          calibrated (alpha=0.995)
               features (lam_rest=2000)                      │
                       │                                     │
                       └──────────────────┬──────────────────┘
                                          ▼
  LAYER 5 ── Causal Ridge Meta-Labeler ("Il Buttafuori", alpha=500) + Portfolio Sizing
             • Predicts realized CLV from (vig, ev, odds, player_shift, kalman_shift, context)
             • Eliminates "Kalman-only" adverse-selection traps (-3.41% CLV) & high-vig lines
             • 1X2: Score >= -0.5%, EV in [2.5%, 12%], Quarter-Kelly (0.25), Cap 2.0%
             • O/U 2.5: Score >= 0.0%, EV in [2.5%, 12%], 1/8-Kelly (0.125), Cap 1.2%
             • Match-Level Correlation Cap: max 2.5% bankroll per fixture (1X2 + O/U combined)
                                          │
                                          ▼
  EXECUTION ─ Dual Live Ledgers + Autonomous C++20 Live Sentinel (Marco LIVE FULL M5)
             • tracking_2026_2027.csv (live bankroll) + benchmark_v3_2026_2027.csv (CLV audit)
             • C++20 Bellman RL Multi-Step Dynamic Hedging (7.0 us/eval, Red Cards + Live npxG)
```

---

## Certified Out-of-Sample Benchmarks

### 1. Probabilistic Accuracy — Two Consecutive Blind Seasons

Every hyperparameter and model weight was validated under a strict causal expanding-window protocol with **zero current-match odds leakage**:

| Model / Benchmark | OOF `2019–2024` (`n=8,141`) | Blind #1 `2024/25` (`n=1,627`) | Blind #2 `2025/26` (`n=1,752`) | `2025/26` Core `MD 6–29` (`n=1,149`) |
| :--- | :---: | :---: | :---: | :---: |
| **DeepPitch `v1`** *(Legacy 56-feat MLP)* | `0.59410` | `0.58463` | `0.59850` | — |
| **DeepPitch `v2.2`** *(5-Head ML Ensemble)* | `0.58580` | `0.57279` | `0.58720` | — |
| **DeepPitch `v3`** *(5-Layer Probabilistic)* | **`0.58220`** | **`0.56999`** | **`0.58188`** | **`0.57771`** *(beats Close!)* |
| **Sharp Closing Line** *(Pinnacle / BFE Close)* | `0.57940` | `0.56684` | `0.58113` | `0.57877` |

**Notable League-Level Blind Results (`DeepPitch v3` vs Sharp Closing Line):**
* **Premier League (`E0`):** Beat Sharp Close in **2 consecutive blind seasons** — `2024/25`: **`0.55630`** vs `0.56184`; `2025/26`: **`0.61410`** vs `0.61447`.
* **Ligue 1 (`F1`, `2025/26`):** **`0.57859`** vs `0.58118` (`-0.00259` below Close).
* **Serie A (`I1`, `2025/26`):** `0.57812` vs `0.57783` (after `K2` detected Serie A's structural HFA drop from `0.28` to `0.165`).
* **Statistical significance of `K2` Dynamic HFA upgrade alone on 2-Year Blind:** `p = 0.0082`.

<p align="center">
  <img src="docs/charts/v3_01_brier_benchmark.png" alt="DeepPitch v3 Multi-Season Brier Benchmark" width="96%" />
</p>

**Out-of-Sample Calibration (`2019–2026`, `n = 11,520` matches):** `1X2` achieves **`ECE = 0.66%`** across `34,560` outcomes (`0.87%` on the 2-year strictly blind holdout), staying within `±1.1%` across every operational probability decile (`10%–80%`). `Over 2.5` achieves **`ECE = 1.39%`** directly from Layer 3 Marco `9×9` without post-hoc calibration.

<p align="center">
  <img src="docs/charts/v3_05_calibration_deciles.png" alt="DeepPitch v3 Calibration Deciles (1X2 & Over 2.5)" width="96%" />
</p>

---

### 2. Two-Year Strictly Blind Portfolio Simulation (`Aug 2024 → May 2026`)

Evaluated continuously over two full out-of-sample seasons with **Layer 5 Buttafuori trained strictly on `2019–2024`**, combining `1X2` (`Q-Kelly`, cap `2.0%`) + `O/U 2.5` (`1/8-Kelly`, cap `1.2%`) with a hard `2.5%` per-match correlation cap:

| Execution Track & Period | Bets (`1X2` + `O/U`) | Net CLV | CLV `p`-val | Flat Yield | Kelly ROI | Sharpe | `€1,000 →` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A — Italia Reale** *(ADM + BFE IT Net `-4.5%`)* | | | | | | | |
| ↳ Blind #1 (`2024/25`) | `551` (`376 + 175`) | `+1.41%` | `< 0.0001` | `+3.89%` | `+5.12%` | `+1.24` | `€1,388` |
| ↳ Blind #2 (`2025/26`) | `560` (`368 + 192`) | `+1.13%` | `< 0.0001` | `+2.07%` | `+2.75%` | `+0.74` | `€1,133` |
| ↳ **Combined 2Y Blind (`24/25 → 25/26`)** | **`1,111`** (`744 + 367`) | **`+1.27%`** | **`0.0000`** | **`+2.97%`** | **`+3.93%`** | **`+0.99`** | **`€1,573`** |
| ↳ *Component: Solo `1X2` (`pred >= -0.5%`)* | `744` | `+1.45%` | `0.0000` | `+3.42%` | `+4.31%` | `+0.94` | `€1,459` |
| ↳ *Component: Solo `O/U 2.5` (`pred >= 0.0%`)* | `367` | `+0.90%` | `0.0030` | `+2.05%` | `+2.48%` | `+0.56` | `€1,098` |
| **Track B — Institutional / Exchange Gross** | | | | | | | |
| ↳ **Combined 2Y Blind (`24/25 → 25/26`)** | **`2,950`** | **`+1.72%`** | **`0.0000`** | **`+4.13%`** | **`+5.53%`** | **`+1.63`** | **`€3,490`** |

<p align="center">
  <img src="docs/charts/v3_02_portfolio_equity_2426.png" alt="DeepPitch v3 2-Year Blind Portfolio Equity Curve" width="96%" />
</p>

---

### 3. Adverse Selection Meta-Labeling & Execution Microstructure

Raw expected value (`p_model * odds - 1 > 2.5%`) is not sufficient for profitable execution when retail margins and adverse selection are present:
1. **Separating Signal from Stale-Price Traps:** When `p_v3` disagrees with opening odds *solely* via Layer 1 Kalman (`player_shift ≈ 0`), realized IT CLV is **`-3.41%`** (the sharp market knows an unmodeled team shock). When the edge is driven by **Layer 2 Player Priors (`GK + Delta XI`)** on low-vig lines, realized IT CLV jumps to **`+1.45%`** (`1X2`) and **`+0.90%`** (`O/U 2.5`, up from `-0.86%` raw).
2. **Gross Alpha vs Execution Cost (`Top-5` vs `Tier-2`):** Across `9,153` OOS matches in 8 Tier-2 European leagues, DeepPitch's gross closing-line movement is actually *stronger* (`+1.76%` vs `+1.15%` in Top-5, `p < 1e-6`), yet double retail vig (`4.45%` vs `2.12%`) turns it into **`-3.47%` net CLV**. Consequently, Tier-2 leagues are strictly excluded from Italian retail execution.

<p align="center">
  <img src="docs/charts/v3_03_buttafuori_microstructure.png" alt="Layer 5 Meta-Labeling & Execution Microstructure" width="96%" />
</p>

---

## In-Play Execution: `Live Sentinel` C++20 & `Marco LIVE (M5)`

To manage late-game variance on open directional positions, DeepPitch integrates directly with **`Live Sentinel`** (private `C++20` daemon running at `1 Hz` on live Kambi/ESPN feeds):

* **Marco LIVE FULL (`M5`) World Model:** Non-stationary `9×9` Markov chain validated on **`57,290` live Opta snapshots** (`15', 30', 45', 60', 75'`) across `11,458` matches (`2019–2026`).
  * **Exact Red-Card Multipliers:** `11v10 = 1.575x`, `10v11 = 0.562x`, `10v10 = 0.814x` (`-0.0506` `1X2` Brier and `-0.0785` `NextGoal` Brier on active red cards, `p = 0.00000`).
  * **Bayesian Live `npxG` Update:** Cumulative `npxG` surplus posterior (`kappa = 0.1241`, clamped `[-0.35, +0.35]`, attenuated `0.5x` on red cards).
  * **Favorite-Trailing Boost:** `+9.04%` urgency multiplier when a strong pre-match favorite trails by 1 goal.
  * **Latency:** **`7.0 µs`** per full `9×9` evaluation (`-O3`, zero heap allocation).
* **CRRA Multi-Step Bellman Backward Induction:** Maximizes Constant Relative Risk Aversion utility (`gamma = 4.0`, Quarter-Kelly) across `{HOLD, FREEBET, PARTIAL_HEDGE_50, FULL_GREENBOOK, FREEZE}` inside the `62'–88'` operational window with `180s` post-goal cooldown, `min_ce_gain = €0.50`, and automatic red-card protection when our leading team goes `10v11`.

<p align="center">
  <img src="docs/charts/v3_04_marco_live_m5.png" alt="Marco LIVE FULL M5 In-Play Accuracy" width="96%" />
</p>

---

## Live `2026/27` Forward Tracking & Transparency

All live selections are committed to GitHub **before kickoff** across two synchronized ledgers (see [`docs/RESEARCH_LOG.md#3-production-csv-data-schemas`](docs/RESEARCH_LOG.md#3-production-csv-data-schemas) for exact column specifications):

* **[`tracking_2026_2027.csv`](tracking_2026_2027.csv):** Unmodified continuous live bankroll ledger (`€1,000.00` start → **`€1,144.93`** closed balance at the `v2 → v3` cutover on `2026-11-30`), 100% compatible with `Live Sentinel`.
* **[`benchmark_v3_2026_2027.csv`](benchmark_v3_2026_2027.csv):** Rich 25-column institutional audit ledger recording `Lineup_Type`, `ADM_Best_Odds`, `BFE_IT_Net_Odds`, `Sharp_Odds`, `Match_Vig_Perc`, `Buttafuori_Score`, and post-match `Closing_Fair_Prob`, `Realized_CLV_IT`, and `Realized_CLV_Sharp`.

---

## Quickstart & CLI Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Single-Match 5-Layer Pricing (`predict_v3.py`)
```bash
python src/predict_v3.py --div I1 --home "Inter" --away "Juventus" --odds 1.85 3.60 4.40 --ou 1.92 1.90
```

### 3. Official Matchday Scanner (`scanner.py`)
```bash
# Dry-run smoke test (no CSV writes, no Git push, no Telegram)
python src/scanner.py --engine v3 --dry-run

# Production Friday / Midweek Scan (auto-syncs 2026/27 Kalman + FotMob state, publishes picks)
python src/scanner.py --engine v3 --publish

# Optional T-45m Shadow Scan (confirmed official lineups 15-80 min before kickoff -> tracking_t45m_2026_2027.csv)
python src/scanner.py --engine v3 --t45m --publish
```

### 4. Automated Post-Match Settlement & Closing CLV Audit (`settle_matches.py`)
```bash
# Settles tracking_2026_2027.csv & benchmark_v3_2026_2027.csv and backfills Realized CLV from closing sharp odds
python src/settle_matches.py --dry-run
python src/settle_matches.py
```

---

## Repository Structure

```text
deep-pitch/
├── models/
│   └── deep_pitch_v3_bundle.pkl   # Compact 1.09 MB pure NumPy/SciPy v3 state & weights bundle
├── src/
│   ├── v3_engine.py               # 5-layer probabilistic engine + live 2026/27 incremental sync
│   ├── train_v3.py                # Full zero-leakage historical training & bundle exporter
│   ├── predict_v3.py              # Single-match 5-layer CLI pricing tool
│   ├── scanner.py                 # Unified matchday scanner (v3 default, --t45m, --dry-run, ADM+BFE IT)
│   ├── settle_matches.py          # Natural settlement + bankroll chaining + Closing CLV auditor
│   ├── v2_state_engine.py         # Canonical team normalization, Shin de-vig & legacy v2 state
│   └── decision_engine.py         # Fractional Kelly sizing & caps
├── docs/
│   ├── RESEARCH_LOG.md            # Full ablation audit, 14 rejected hypotheses & CSV schemas
│   └── charts/                    # Publication-grade v3 benchmark & microstructure figures
├── tracking_2026_2027.csv         # Live continuous 2026/27 bankroll ledger
├── benchmark_v3_2026_2027.csv     # Institutional 25-column v3 CLV & dual-track audit ledger
└── LICENSE                        # MIT License (Copyright (c) 2026 Fabrizio Pierfelice)
```

---

## Disclaimer & License

This repository is an independent quantitative modeling and statistical research project published for educational and portfolio demonstration purposes. Released under the [MIT License](LICENSE).
