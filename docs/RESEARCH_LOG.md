# DeepPitch v3 — Quantitative Research Log, Ablation Audit & Data Schemas

> **Scientific Discipline Principle:** In efficient sports betting markets (Signal-to-Noise Ratio < 1%), preventing overfitting and rejecting false positives out-of-sample is more valuable than adding model complexity. Every hypothesis below was evaluated under a **strict zero-leakage expanding-window protocol** (`t' < t`) across:
> - **OOF Training/Validation (`2019/20 – 2023/24`):** `8,141` Top-5 European matches
> - **Blind Holdout #1 (`2024/25`):** `1,627` Top-5 matches
> - **Blind Holdout #2 (`2025/26`, 100% virgin):** `1,752` Top-5 matches
> - **Tier-2 Cross-Market Audit (`2022 – 2026`):** `9,153` matches across 8 secondary European leagues
> - **In-Play Snapshot Benchmark (`2019 – 2026`):** `57,290` live Opta minute snapshots (`15', 30', 45', 60', 75'`)

---

## 1. Certified Promotions (What Made It Into DeepPitch v3)

| Layer | Component | Blind `2024/25` Impact | Blind `2025/26` Impact | Key Quantitative Proof |
| :---: | :--- | :---: | :---: | :--- |
| **L1** | **Kalman Riccati Dual-Gain + Fix 2 (`Promoted Reset`)** | Resolves multi-year stale ratings for returning clubs (`gap > 180d`) | Adapts promoted clubs in 2–3 matches (`P_prom = 3.0`, `Q_summer = 0.75`) | Eliminated Cremonese/Sunderland/Hamburg multi-year bias |
| **L1** | **Kalman `K2` Dynamic League & Team Stadium HFA** | `0.57133 → 0.56999` (`-0.00134`) | `0.58515 → 0.58188` (`-0.00327`) | `p = 0.0082` (2Y Blind); detects Serie A HFA collapse (`0.28 → 0.165`) & beats Sharp Close across **Core MD 6–29 (`0.57771 vs 0.57877`)** |
| **L2** | **Goalkeeper Opta `npxGOT` Empirical Bayes** | `M0 = 80`, `HL = ∞`, `b_gk = +0.25` | Pure non-penalty, non-own-goal shot-stopping skill | Outperformed binary `is_backup` heuristic cleanly across all splits |
| **L2** | **10-Outfield `Delta XI` Poisson GLM (4 features)** | Orthogonal lineup-rotation alpha (`own_d_off`, `own_d_rat`, `own_d_exp`, `opp_d_def`) | `beta = [+0.0204, +0.0195, +0.0035, -0.0281]` | Captures unpriced rotation/injury shocks without double-counting team strength |
| **L3** | **Marco `9×9` Non-Stationary Markov Chain** | Beats Dixon-Coles on identical `(lam_H, lam_A)` for both `1X2` and `O/U 2.5` | Exact coherent `1X2` + `O/U 2.5` distribution (`scale = 1.023`) | Captures late-game score-state urgency (`-1: 1.098x`, `0 late: 0.924x`) |
| **L4** | **Grouped-Ridge Motivation (8) + Rest (2) on `1X2`** | `lam_mot = 100`, `lam_rest = 2000` directly on `log(p_marco)` | Improves late-season & congested-schedule calibration (`MD 30–38`) | Zero black-box variance; strictly linear in log-probability space |
| **L5** | **Causal Ridge Meta-Labeler ("Il Buttafuori", `alpha = 500`)** | Filters adverse-selection traps (`Solo Kalman -3.41% CLV`) | `1X2` IT CLV **`+1.45%`**, `O/U 2.5` IT CLV **`-0.86% → +0.90%` (`p = 0.0030`)** | Combined 2Y Blind IT portfolio (`ADM + Betfair IT NET -4.5%`): **`+1.27% CLV` (`p < 1e-4`), `Sharpe +0.99`, `€1,000 → €1,573`** |
| **LIVE** | **Marco LIVE FULL (`M5`, C++20 `Live Sentinel`)** | `1X2 Brier: 0.46682 → 0.45323` | `1X2 Brier: 0.49135 → 0.46198` (`p = 0.00000`) | Active red cards (`11v10 = 1.575x`, `10v11 = 0.562x`): **`-0.0506` 1X2 Brier**, **`-0.0785` NextGoal Brier** |

---

## 2. Rejected Hypotheses & Negative Results Log (14 Experiments)

Every item below was implemented, backtested strictly zero-leakage, and **deliberately excluded from production**:

| # | Hypothesis Tested | Out-of-Sample / Blind Result | Verdict | Quantitative / Economic Lesson |
| :-: | :--- | :--- | :-: | :--- |
| **1** | **Black-Box ML (`PyTorch MLP`, `LightGBM`, `XGBoost` + 29 `RES_COLS`)** | Worse Blind Brier & calibration than linear Grouped-Ridge on `log(p_marco)` | **REJECTED** | At `SNR < 1%`, flexible learners memorize noise. Strong structural inductive bias + linear L2 regularization dominates. |
| **2** | **Ensemble Blending with `Gen_Base` (4 legacy Dixon-Coles models)** | Diluted player-level alpha; removing it improved BOTH Blind seasons immediately | **REJECTED** | Never blend blindly with structurally inferior models; always audit marginal OOS Brier contribution. |
| **3** | **Seasonal Reset of `Delta XI` Team Baseline (`Fix 1`)** | Hurt OOF (`+0.00031` Brier) and Blind `24/25` (`+0.00022`) | **REJECTED** | *Entity persistence:* player talent carries across summers (`HL = 2y`), unlike clubs returning from multi-year relegation (`Fix 2` promoted). |
| **4** | **Binary Backup-Goalkeeper Flag (`is_backup`)** | Clearly beaten by continuous Empirical Bayes `npxGOT` (`M0 = 80, HL = ∞`) | **REJECTED** | Binary heuristics discard magnitude; continuous Bayesian shrinkage over clean non-penalty `xGOT` is strictly better calibrated. |
| **5** | **3-Role Outfield Split (ATT/MID/DEF) & Understat `xGChain`** | Higher estimation variance; outperformed by compact 4-feature `Delta XI` | **REJECTED** | Partitioning shrinks per-player sample size; few orthogonal regularized signals outperform redundant positional splits. |
| **6** | **Pre-Match 11v11 Red-Card `npxG` Cleaning (`2,163` red-card matches)** | OOF `+0.00006`, Blind `24/25` `+0.00036` (`p = 0.36`); also failed on Pure-Field `0%` market | **REJECTED** *(pre-match)* | **Endogeneity:** red cards are not exogenous noise — dominated defenses concede more last-man fouls. Cleaning them erases real defensive-fragility signal. *(In-play, active red cards are the #1 signal: `-0.0506` Brier!)* |
| **7** | **Bench Depth / 5-Sub Era Feature (FotMob subs rating)** | Blind `25/26` `+0.00013` (`p = 0.63`) | **REJECTED** | Kalman team ratings already price average squad depth; only unexpected starting-XI deviations (`Delta XI`) carry orthogonal alpha. |
| **8** | **League-Profiled & Favorite-Trailing Pre-Match Marco** | Pre-match delta `+0.00000` (`p = 0.74`) | **REJECTED** *(pre-match)* | Integrating over all pre-match trajectories averages out asymmetries. **In-play**, conditioning on the observed score state makes `fav_trailing (+9.04%)` strongly significant (`p < 1e-4`). |
| **9** | **European & Domestic Cup Fatigue (`UCL, UEL, Conference, Cups`)** | Blind `24/25` `+0.00067`, Blind `25/26` `+0.00016` | **REJECTED** | **Double-counting:** post-European drop-off operates primarily through lineup rotation, which is already measured directly in `Delta XI`. |
| **10** | **Tier-2 Minor Leagues (`8 leagues, 9,153 OOS matches`) on Italian ADM** | Stronger gross alpha (`CLM +1.76%` 1X2, `+2.04%` O/U; Portugal `+3.11%`, Belgium `+2.69%`, `p = 0.000000`), but **Net IT CLV = `-3.47%`** (`€1,000 → €318`) | **REJECTED** *(on IT retail)* | **Execution Microstructure:** illiquid Tier-2 retail/exchange vig doubles (`4.45%` vs `2.12%` Top-5), destroying real gross alpha. Portfolio selection must optimize `Alpha - Execution Cost`. |
| **11** | **Layer 4 Motivation/Rest Offset on `O/U 2.5`** | No OOS gain (`p = 0.55–0.78`); Marco SOLO `O/U 2.5` is already calibrated (`alpha = 0.995`) | **REJECTED** | Motivation affects directional urgency (`1X2`), not consistently total-goals symmetry once `lambda_H + lambda_A` is known. |
| **12** | **Kalman `K1` (`xGOT` Field Blend in Kalman Update)** | Marginally noisier than pure `npxG` (`field_k_ratio = 0.12`) | **REJECTED** | `xGOT` adds goalkeeper/finishing variance into outfield team-strength filtering; `npxG` is the cleaner process metric, while `npxGOT` belongs exclusively in Layer 2 GK skill. |
| **13** | **Kalman `K3` (Discrete Jump-Shock Variance Inflation)** | Over-reacted to single-match outliers on Blind `24/25` & `25/26` | **REJECTED** | Smooth Riccati variance propagation (`Q_match = 0.075`, `Q_break = 0.10`, `Q_summer = 0.75`) already adapts optimally without jump overfitting. |
| **14** | **Kalman `K4` (Gauss–Hermite Posterior Quadrature over `P_att, P_def`)** | Negligible Brier change (`< 0.00005`) at 9× compute cost | **REJECTED** | Posterior variance on established Top-5 clubs is small enough that point-estimate propagation through Marco `9×9` is indistinguishable from quadrature. |

---

## 3. Production CSV Data Schemas (Dashboard & Audit Specification)

DeepPitch v3 maintains two synchronized CSV ledgers on `main` for full transparency, live `Live Sentinel` execution compatibility, and external analytics/dashboard integration:

### A. `tracking_2026_2027.csv` (Primary Live Trading & `Live Sentinel` Ledger — 12 Columns)
Continuous unmodified ledger for the `2026/27` season (`€1,000.00` initial bankroll, closed at **`€1,144.93`** at the v2 → v3 cutover on `2026-11-30`):
```text
Date,League,Match,Bet,Bookmaker_odds,Model_probability,Fair_odds,EV_Perc,Stake_euro,Result,Profit,Bankroll
```
- `Date`: `DD/MM/YY`
- `League`: `E0` (Premier League), `I1` (Serie A), `SP1` (La Liga), `D1` (Bundesliga), `F1` (Ligue 1)
- `Bet`: `"1"`, `"X"`, `"2"`, `"Over 2.5"`, `"Under 2.5"`
- `Result`: `"1"`, `"X"`, `"2"`, `"GREENBOOK"`, `"REDBOOK"`, or empty (`""`) while open

### B. `benchmark_v3_2026_2027.csv` (Institutional v3 Audit & Dual-Track CLV Ledger — 25 Columns)
Appended in lockstep with `tracking_2026_2027.csv` starting from DeepPitch v3 launch, capturing line-shopping microstructure, Layer 5 Buttafuori scores, and realized Closing Line Value (both IT retail/exchange and Sharp institutional):
```text
Date,League,Match,Market,Bet,Lineup_Type,Model_Prob,Fair_Odds,ADM_Best_Odds,ADM_Book,BFE_IT_Net_Odds,Sharp_Odds,Exec_Odds,Match_Vig_Perc,EV_Perc,Buttafuori_Score,Stake_Euro,Result,Closing_Fair_Prob,Realized_CLV_IT,Realized_CLV_Sharp,Profit_IT,Bankroll_IT,Profit_Sharp,Bankroll_Sharp
```
- `Market`: `"1X2"` or `"OU2.5"`
- `Lineup_Type`: `"predicted"` (Friday/midweek scan) or `"confirmed"` (T-45m)
- `BFE_IT_Net_Odds`: Betfair Exchange Italian net odds `1 + (q_gross - 1) * 0.955` (`-4.5%` commission)
- `Sharp_Odds`: Pinnacle or Betfair Exchange gross reference odds at scan time
- `Buttafuori_Score`: Layer 5 Ridge predicted CLV (threshold `>= -0.005` for `1X2`, `>= 0.000` for `OU2.5`)
- `Closing_Fair_Prob`, `Realized_CLV_IT`, `Realized_CLV_Sharp`: auto-populated post-match by `src/settle_matches.py` from closing `PSCH/BFECH` odds
