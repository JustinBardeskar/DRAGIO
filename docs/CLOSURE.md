# DRAGIO XAUUSD Research Closure Summary (`research-closed-stage32`)

**Date:** `2026-12-15` · **Status:** **PRICE-ONLY OHLC RESEARCH LINE CLOSED** · **Cumulative Candidate Variants:** `12` (`0 / 12` passed `EDGE`)

---

## 1. Scope & Reproducibility
- **Tested Scope:** `XAUUSD`, OHLC-derived causal features, **`M1` (Stage 3.1) and `M5 / M15 / H1` (Stage 3.2)**, pinned **`1.30x / 2.40x` ATR** fixed SL/TP + time exit + scheduled-break flat (`BASELINE_EXIT_CONFIG`), next-bar open entry, DST-aware cost floor (`$0.24` normal / `$0.32` 60m pre-close & post-reopen `America/New_York`) + `0.02 × M5_ATR` slippage, sequential 1-position concurrency, **`A / B0 / B / B_SHALLOW`** models only.
- **Research Split:** `data/research/XAUUSD_M1_research.parquet` (`808,837` M1 Bid/Ask bars, `2024-05-01 → 2026-08-13`, SHA-256 `21fe8cdd217f7d25888ce2efff32de325a17b00abd1064c524b9c780ed7e0bde`).
- **Frozen Stage 3.2 Features (`ml_dragonfly/htf_features.py`):** SHA-256 `dad1e67397b4129302e2d08efc1c4c048bcab82a00822ebbf45a830f28add18a`.
- **Locked 3-Month Holdout:** **SEALED — never opened** (`data/holdout/XAUUSD_M1_holdout.parquet`, `89,397` bars, SHA-256 `6cfd7b8bec0f4defd440e23d11db92902955ea0b2922f77965817bfdaaf31183`; `holdout_access.log` does not exist).
- **Simulator Sanity (50-seed `RAND` at `1.0x`, all passed `|Exp + Cost| <= 0.02R`):** M1 `-0.0790R` vs `0.0881R` cost; M5 `-0.0821R` vs `0.0859R`; M15 `-0.0435R` vs `0.0425R`; H1 `-0.0108R` vs `0.0209R`.

## 2. All 12 Cumulative Candidate Variants (`1.0x` Fill Costs, Calendar-Day Block Bootstrap)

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

- **Threshold-Free Screen (Stage 3.2):** `2 / 36` ROC-AUC 99% CIs excluded `0.50` (`0.36` expected by chance; per-era Era A & Era B CIs all included `0.50`) and `0 / 36` top-decile net-R lifts had a positive 99% lower bound.
- **Statistical Precision:** `NO_EDGE` means **no detectable edge at measured power** (`MDE_80 ≈ 0.05R` M5, `0.10–0.18R` M15, `0.12–0.15R` H1), **not proven zero**. The earlier pre-audit `PF 1.13` result was **not reproducible under clean testing**; contributions of leakage, threshold selection, and small-sample luck were not separately measured. Explanations such as Simpson's paradox or bull/bear drift remain **UNTESTED hypotheses**.

## 3. What Was NOT Tested
- **Untested DRAGIO layers:** PyTorch `DragonflyTransformer`, `PatternMastery`, `SL Autopsy` lessons, LangGraph/Gemini advisory layer, and non-baseline exit switches (partial close, breakeven lock, ATR trailing stop, momentum exit, dynamic initial TP).
- **Untested domains:** Other instruments/markets, non-OHLC information sources (scheduled macro events, cross-asset yields/DXY/silver, order-book flow), slower multi-day trend-following, and the **sealed 3-month holdout** (`data/holdout/`).

## 4. MUST FIX BEFORE LOOP / AUTO-TRADE IS EVER RE-ENABLED
Nothing in the current live setup is validated. **Daemon, 24/7 loop, Auto-Trade, and online reinforcement remain OFF.** Before any future validated strategy is ever enabled on Demo (and before any live funding, obtain qualified legal advice on India's **RBI/FEMA** rules for offshore margin/CFD trading):
- [ ] **a. Price-based R calculation:** Compute realized `R` strictly from execution prices (`signed (exit - entry) / |entry - SL|`), never from account balance deltas.
- [ ] **b. Explicit `"unmeasured"` handling:** If entry/SL/exit prices are missing, mark `"unmeasured"` and exclude; never assign `±1.0R` or fall back to `paper_initial_balance`.
- [ ] **c. Balance/R guard unit tests:** Add unit tests for the `|R| <= 6.0` guard and missing `account_state` path (`backend/live_predictor.py`).
- [ ] **d. Restart FastAPI daemon cleanly** only right before an approved forward demo test so it loads all frozen code.
- [ ] **e. Live safety parity:** Unify live spread cap (absolute `$0.80` vs relative-to-ATR); verify Exness modify-position endpoint **only if** a future validated strategy requires broker-side breakeven. *(Under baseline, SL/TP are broker-side; time-exit & flat-before-break are software.)*
- [x] **f. Live M1 fetch count (`N = 2000`):** Implemented & tested in `backend/live_predictor.py` and `backend/routes/dragonfly.py`.
