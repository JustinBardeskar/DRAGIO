# DRAGIO XAUUSD Research Closure Summary (`research-closed-transformer-gate`)

**Date:** `2026-12-16` · **Status:** **PRICE-ONLY OHLC (`research-closed-stage32`) & STANDALONE TRANSFORMER (`research-closed-transformer-gate`) LINES CLOSED** · **Cumulative Candidate Variants Evaluated:** **`18`** (`0 / 12` passed `EDGE`; `0 / 6` passed Transformer Gate; `V19` not run)

---

## 1. Scope & Reproducibility
- **Line 1 (`research-closed-stage32`, `V1–V12`):** `XAUUSD`, OHLC-derived causal features, **`M1` (Stage 3.1) & `M5 / M15 / H1` (Stage 3.2)**, pinned **`1.30x / 2.40x` ATR** fixed SL/TP + time exit + scheduled-break flat (`BASELINE_EXIT_CONFIG`), next-bar open entry, DST-aware cost floor (`$0.24` normal / `$0.32` 60m pre-close & post-reopen `America/New_York`) + `0.02 × M5_ATR` slippage, sequential 1-position concurrency, **`A / B0 / B / B_SHALLOW`** models.
- **Line 2 (`research-closed-transformer-gate`, `V13–V18`):** Standalone PyTorch `DragonflyTransformer` tested on **`M15` `XAUUSD`**, **`10` frozen `htf_features.py` features (`V13–V17`) + `5` frozen raw OHLC+tick-volume channels (`V18`)**, **`6` pre-registered configs**, **`3` deterministic seeds `[42, 137, 2026]`**, Option B unweighted BCE loss (`pred_loss_weight=0.15`, `abort_loss_weight=0.0`), **`4` pre-fixed Stage Gate folds** (`2025-09, 2025-12, 2026-03, 2026-06`; `6,504` eligible bars, `105` calendar days).
- **Frozen Data & Feature Hashes:**
  - Research Parquet (`808,837` M1 bars, `2024-05-01 → 2026-08-13`): `21fe8cdd217f7d25888ce2efff32de325a17b00abd1064c524b9c780ed7e0bde`
  - `ml_dragonfly/htf_features.py`: `dad1e67397b4129302e2d08efc1c4c048bcab82a00822ebbf45a830f28add18a`
  - `ml_dragonfly/raw_ohlc_features.py`: `b8a7228bd51c897797d8a741e49fe1ef07c1cce1a01c353b281df3c57ade523e`
  - `ml_dragonfly/transformer_runner.py`: `b7d54cebb41dc5410e92d819d7d6ec0ae0da8a3827d5ee0f588c4a1b202c1741`
  - **Locked 3-Month Holdout (`data/holdout/XAUUSD_M1_holdout.parquet`, `89,397` bars):** **SEALED — never opened** (`6cfd7b8bec0f4defd440e23d11db92902955ea0b2922f77965817bfdaaf31183`; `holdout_access.log` does not exist).

## 2. All 18 Cumulative Candidate Variants Evaluated

### Line 1 — Price-Only OHLC Baselines (`V1–V12`, `1.0x` Fill Costs, Calendar-Day Block Bootstrap)
| # | Variant | TF | Model | Mos Traded | `N` (`A + B`) | `1.0x` Exp R (`CI`) | `1.5x` Exp R | Cost R | `MDE_80` | Verdict |
|---:|:---|:---|:---|:---:|---:|:---:|---:|---:|---:|:---|
| 1 | `V1-A` | `M1` | Heikin Ashi | `21/21` | `16,895` (`11468+5427`) | `-0.0877` (`[-0.105, -0.070]` 95%) | `-0.1337` | `0.0894` | — | `NO_EDGE` |
| 2 | `V2-B0` | `M1` | Logistic (6f) | `3/21` | `1,589` (`759+830`) | `-0.0457` (`[-0.097, +0.007]` 95%) | `-0.0748` | `0.0718` | — | `NO_EDGE` |
| 3 | `V3-B` | `M1` | LightGBM (32f) | `7/21` | `2,039` (`540+1499`) | `-0.1092` (`[-0.152, -0.064]` 95%) | `-0.1397` | `0.0685` | — | `NO_EDGE` |
| 4 | `V4-M5-A` | `M5` | Heikin Ashi | `21/21` | `7,777` (`5314+2463`) | `-0.0782` (`[-0.120, -0.040]` 99%) | `-0.1193` | `0.0864` | `0.0527R` | `NO_EDGE` |
| 5 | `V5-M5-B0` | `M5` | Logistic (6f) | `6/21` | `1,769` (`935+834`) | `-0.0509` (`[-0.128, +0.030]` 99%) | `-0.0882` | `0.0741` | `0.1055R` | `WEAK_SIGNAL_BELOW_COST` |
| 6 | `V6-M5-BS` | `M5` | Shallow LGBM (10f) | `5/21` | `1,361` (`555+806`) | `-0.0524` (`[-0.151, +0.046]` 99%) | `-0.0874` | `0.0667` | `0.1329R` | `NO_EDGE` |
| 7 | `V7-M15-A` | `M15` | Heikin Ashi | `13/13` | `1,767` (`847+920`) | `-0.0361` (`[-0.112, +0.040]` 99%) | `-0.0552` | `0.0425` | `0.1001R` | `NO_EDGE` |
| 8 | `V8-M15-B0` | `M15` | Logistic (6f) | `8/13` | `1,430` (`776+654`) | `-0.0137` (`[-0.094, +0.068]` 99%) | `-0.0243` | `0.0379` | `0.1068R` | `WEAK_SIGNAL_BELOW_COST` |
| 9 | `V9-M15-BS` | `M15` | Shallow LGBM (10f) | `4/13` | `548` (`388+160`) | `-0.0005` (`[-0.129, +0.138]` 99%) | `-0.0202` | `0.0398` | `0.1777R` | `NO_EDGE` |
| 10 | `V10-H1-A` | `H1` | Heikin Ashi | `13/13` | `659` (`312+347`) | `+0.0033` (`[-0.088, +0.099]` 99%) | `-0.0075` | `0.0208` | `0.1240R` | `NO_EDGE` |
| 11 | `V11-H1-B0` | `H1` | Logistic (6f) | `7/13` | `421` (`274+147`) | `+0.0022` (`[-0.109, +0.114]` 99%) | `-0.0054` | `0.0186` | `0.1473R` | `NO_EDGE` |
| 12 | `V12-H1-BS` | `H1` | Shallow LGBM (10f) | `9/13` | `456` (`270+186`) | `+0.0531` (`[-0.053, +0.163]` 99%) | `+0.0387` | `0.0190` | `0.1444R` | `NO_EDGE` |

### Line 2 — Standalone DragonflyTransformer M15 4-Fold Stage Gate (`V13–V18`; `0/36` AUC CIs Exclude `0.50`; `V19` Not Run)
| # | Variant | Config (`d,L,W,F`) | Val AUC | Comb BUY AUC `[99% CI]` (`MDE_80`) | Comb SELL AUC `[99% CI]` (`MDE_80`) | Era B BUY / SELL AUC | Verdict |
|---:|:---|:---|---:|:---|:---|:---|:---|
| 13 | `V13` | `TF-C1-Base (48,2,64,10)` | `0.5105` | `0.5079` `[0.458, 0.560]` (`0.568`) | `0.5294` `[0.473, 0.582]` (`0.571`) | `0.5116 / 0.4816` | `NO_SIGNAL_AT_GATE_POWER` |
| 14 | `V14` | `TF-C2-Reg (48,2,64,10)` | `0.5104` | `0.5116` `[0.461, 0.564]` (`0.568`) | `0.5322` `[0.475, 0.584]` (`0.571`) | `0.5128 / 0.4827` | `NO_SIGNAL_AT_GATE_POWER` |
| 15 | `V15` | `TF-C3-Win32 (48,2,32,10)` | `0.5126` | `0.4979` `[0.452, 0.542]` (`0.560`) | `0.5192` `[0.466, 0.571]` (`0.570`) | `0.4968 / 0.4957` | `NO_SIGNAL_AT_GATE_POWER` |
| 16 | `V16` | `TF-C4-Large (64,3,64,10)` | `0.5123` | `0.4988` `[0.450, 0.549]` (`0.566`) | `0.5176` `[0.463, 0.570]` (`0.571`) | `0.5096 / 0.4896` | `NO_SIGNAL_AT_GATE_POWER` |
| 17 | `V17` | `TF-C5-LargeW32 (64,3,32,10)` | `0.5135` | `0.5055` `[0.460, 0.551]` (`0.561`) | `0.5325` `[0.477, 0.585]` (`0.571`) | `0.4933 / 0.5055` | `NO_SIGNAL_AT_GATE_POWER` |
| 18 | `V18` | `TF-C6-RawOHLC (48,2,64,5)` | `0.5092` | `0.4734` `[0.435, 0.516]` (`0.553`) | `0.4980` `[0.451, 0.546]` (`0.563`) | `0.4708 / 0.4579` | `NO_SIGNAL_AT_GATE_POWER` |

- **Statistical Precision:** `NO_EDGE` (`V1–V12`) and `NO_SIGNAL_AT_GATE_POWER` (`V13–V18`, `MDE_AUC_80 ≈ 0.553–0.571`) mean **no detectable signal/edge at measured power, not proven zero**. `V13–V18` share data and folds (not independent evidence). Pre-audit `PF 1.13` was not reproducible under clean testing; explanations such as Simpson's paradox, bull/bear drift, or `SELL AUC ≈ 0.52–0.53` are **UNTESTED hypotheses**.

## 3. What Is Still NOT Tested
- **Untested DRAGIO layers:** `DragonflyTransformer` inside the **`0.15 / 0.85` Transformer+LightGBM blend (`V19`)**, `PatternMastery`, `SL Autopsy` lessons, LangGraph/Gemini advisory layer, and non-baseline exit switches (partial close, breakeven lock, ATR trailing stop, momentum exit, dynamic initial TP).
- **Untested domains:** Other instruments/markets, non-OHLC information sources (scheduled macro events, cross-asset yields/DXY/silver, order-book flow), slower multi-day trend-following, and the **sealed 3-month holdout** (`data/holdout/`).

## 4. MUST FIX BEFORE LOOP / AUTO-TRADE IS EVER RE-ENABLED
Nothing in the current live setup is validated. **Daemon, 24/7 loop, Auto-Trade, and online reinforcement remain OFF.** Before any future validated strategy is ever enabled on Demo (and before any live funding, obtain qualified legal advice on India's **RBI/FEMA** rules for offshore margin/CFD trading):
- [ ] **a. Price-based R calculation:** Compute realized `R` strictly from execution prices (`signed (exit - entry) / |entry - SL|`), never from account balance deltas.
- [ ] **b. Explicit `"unmeasured"` handling:** If entry/SL/exit prices are missing, mark `"unmeasured"` and exclude; never assign `±1.0R` or fall back to `paper_initial_balance`.
- [ ] **c. Balance/R guard unit tests:** Add unit tests for the `|R| <= 6.0` guard and missing `account_state` path (`backend/live_predictor.py`).
- [ ] **d. Restart FastAPI daemon cleanly** only right before an approved forward demo test so it loads all frozen code.
- [ ] **e. Live safety parity:** Unify live spread cap (absolute `$0.80` vs relative-to-ATR); verify Exness modify-position endpoint **only if** a future validated strategy requires broker-side breakeven.
- [x] **f. Live M1 fetch count (`N = 2000`):** Implemented & tested in `backend/live_predictor.py` and `backend/routes/dragonfly.py`.
