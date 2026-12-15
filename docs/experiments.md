# DRAGIO Quant-ML Experiment Log (`XAUUSD`)

This log records every research hygiene action, data decision, code change, bug audit, and walk-forward ablation variant with exact commands and raw metrics.

---

## Non-Negotiable Research Rules & Contracts

1. **No Live-DB Leakage in Backtests (Phase 3 Contract):** In Phase 3 ablations (`PatternMastery`, `SL Lessons`, `ExperienceMemory`), all stateful components MUST be replayed strictly chronologically from an **empty** in-memory state inside each walk-forward window. Backtests must NEVER load state from `data/dragio.db`.
2. **Locked Final Holdout:** To be defined in Phase 1 as a 2-month block ending BEFORE the last ~4 inspected weeks of the existing parquet, protected by `holdout.json` (SHA-256 hash) and an enforced code guard in trainer/backtester. Used ONCE in Phase 5.
3. **Excluded Non-Research Live DB Rows (Do Not Delete):**
   - `dragonfly_experiences.id = 23` (`BTCUSD`, `SELL`, `SL_HIT`, `realized_pnl = $0.00`, `pnl_r = -1.00`): R was assigned via candle fallback, not measured from Exness balance; different symbol (`BTCUSD`).
   - `dragonfly_experiences.id = 25` (`XAUUSD`, `BUY`, `SL_HIT`, `realized_pnl = $0.00`, `pnl_r = -1.00`): Manual feedback logged from React Cockpit, not an auto-reconciled Exness execution.
   - **Reliable measured XAUUSD live Demo trades (`N = 6`):** IDs `26, 28, 38, 40, 43, 47`. All future live statistics MUST exclude IDs `23` and `25`.

---

## MUST FIX BEFORE LOOP/AUTO-TRADE IS RE-ENABLED

- [ ] **a. Price-based R calculation:** Compute realized `R` from prices (`signed (exit_price - entry_price) / |entry_price - stop_loss|`), NOT from account balance deltas.
- [ ] **b. Explicit `"unmeasured"` handling:** If entry/SL/exit data needed for R is missing, mark the trade `"unmeasured"` and exclude it from statistics/learning. Never assign `±1.0R` and never fall back to `paper_initial_balance`.
- [ ] **c. Balance/R guard unit tests:** Add unit tests covering the `|R| <= 6.0` plausibility guard and the missing `account_state` path (`backend/live_predictor.py:438`).
- [ ] **d. Restart FastAPI daemon:** Restart the backend daemon only right before the forward demo test so it loads the strict `side`/`direction` parsing fix and all frozen Phase 2–4 changes.
- [ ] **e. Phase 2 live safety parity:** Verify Exness modify-position endpoint **ONLY IF** Phase 3 shows breakeven helps (deferred; do NOT touch `trading_engine/brokers/exness.py` or merge any guessed payload). Under `BASELINE_EXIT_CONFIG`, fixed SL (`1.30x M5 ATR`) and fixed TP (`2.40x M5 ATR`) sit broker-side on Exness servers; only `TIME_EXIT` (`48` bars) and `FLAT_BEFORE_BREAK` (`5m` pre-close safety net) are software-managed. Unify live spread cap before re-enable.
- [x] **f. Update live M1 bar fetch count:** Raised live fetch from `360` bars (`max diff = 0.345`) to **`N = 2000` bars** (2 paginated Exness `/candles` calls, `max diff = 5.25e-7`, matches holdout warmup 1-to-1) in `backend/live_predictor.py` (`_fetch_recent_m1_candles`) and `backend/routes/dragonfly.py:224`. *(Code complete & unit tested; daemon stays OFF until forward test.)*

---

## Incident Audit: `sl_lessons` Row `#9` (`pnl_r = -102.06`) Balance-Fallback Glitch

- **Date of Incident:** `2026-12-15T08:09:03Z` (XAUUSD `BUY` trade `#47`, entry `3709.263`, SL `3703.808`, actual loss `-$47.57`, actual `R = -0.96`).
- **Root Cause:** When trade `#47` opened, the Exness snapshot lacked `account_state` (or failed), causing `extract_balance_equity` to fall back to `settings.paper_initial_balance = $10,000.00` as `balance_at_open`. At close, real Exness Demo balance was `~$4,897`, producing a fake balance delta of `-$5,103` divided by `risk_amount ≈ $50.00` = **`-102.06R`**.
- **Before / After Values (Live DB rows — NOT edited during this research protocol):**

| Table / Record | Before Earlier Repair (at 08:09 UTC) | Current State in `data/dragio.db` (Untouched Now) | Impact on Logic / Rules |
| :--- | :--- | :--- | :--- |
| `dragonfly_experiences.id = 47` | `pnl_r = -102.06`, `realized_pnl ≈ -5103.0` | `pnl_r = -0.96`, `realized_pnl = -47.57` (repaired prior to protocol) | `ExperienceMemory` also clips `pnl_r` to `[-1.5, 2.0]` ([memory.py:214](../ml_dragonfly/memory.py#L214)). |
| `pattern_mastery` (`XAUUSD:M5_MOMENTUM:TRENDING_INTERCEPTION:BUY`) | `net_r = -101.05`, `score = 50.04` | `net_r = 0.05` (`+1.01 - 0.96`), `score = 50.04`, `wins = 1`, `losses = 1` (repaired prior to protocol) | `score` uses fixed `-14.0` SL penalty independent of `pnl_r` magnitude ([pattern_mastery.py:213](../ml_dragonfly/pattern_mastery.py#L213)); score was never corrupted. |
| `sl_lessons.id = 9` | `pnl_r = -102.06`, `root_cause = CHOP_WHIPSAW` | `pnl_r = -102.06` (**still present in DB; not silently edited**) | `run_sl_autopsy` builds `prevention_rule_json` (`min_efficiency: 0.44`, `min_confidence_bump: 0.05`) purely from `tsdn_features`, NOT `pnl_r` ([sl_autopsy.py:98-170](../ml_dragonfly/sl_autopsy.py#L98-L170)). Rule was NOT corrupted. |

- **Can It Still Happen?**
  - **Partially guarded, NOT 100% eliminated yet:**
    - `backend/live_predictor.py:353` (auto-trade open path) now stores `balance_at_open = 0.0` if `snap.get("account_state")` is missing, AND `backend/live_predictor.py:482` rejects balance-derived `cand_r` when `abs(cand_r) > 6.0`.
    - **Remaining gap #1 (`backend/live_predictor.py:438`):** In `_reconcile_closed_demo_trades` (auto-registration of manual/untracked positions), `live_bal` still falls back to `paper_initial_balance` (`10000.0`) if `snap.get("account_state")` is missing, AND `risk_amount` is unset (`0.0`).
    - **Remaining gap #2 (`backend/live_predictor.py:481-482`):** When `risk_amt == 0.0`, `cand_r` is set to `±1.0`, which ALWAYS passes `abs(cand_r) <= 6.0`, so a fallback `bal_open = 10000.0` vs real `$4897` could still force a false `SL_HIT` (`-1.0R`) on a manual/untracked position!
  - **Unit test coverage for `|R| <= 6.0` guard:** **NONE currently exists** (verified by grepping all `tests/*.py`). Recommended to fix the remaining gap and add unit tests in a dedicated small step if approved.

---

## Phase 1b — Dataset Splits, Integrity Audit, Locked Holdout & Cost Model Design

### Exact Data Splits (`data/holdout.json`, `XAUUSD` M1 Bid/Ask)

| Split | File | Boundaries (UTC) | Rows | SHA-256 (first 16 hex) | Policy |
|:---|:---|:---|---:|:---|:---|
| **Research** | `data/research/XAUUSD_M1_research.parquet` | `2024-05-01T00:00Z` → `2026-08-13T23:59Z` | `808,837` | `21fe8cdd217f7d25` | Walk-forward training, validation, and ablations (Phases 2b–4). |
| **1-Day Embargo** | Dropped from research (retained only in warmup) | `2026-08-14T00:00Z` → `2026-08-15T00:00Z` | `1,258` | — | Prevents 48-bar forward labels at end of research from overlapping holdout. |
| **Locked Holdout (3 mo)** | `data/holdout/XAUUSD_M1_holdout.parquet` | `2026-08-15T00:00Z` → `2026-11-15T00:00Z` (`first: 08-16 22:01Z`, `last: 11-13 21:57Z`) | `89,397` | `6cfd7b8bec0f4def` | **READ-ONLY.** Refused by normal loaders/trainer/backtester. Accessed ONCE in Phase 5 via `ml_dragonfly/final_holdout_test.py` (SHA-256 check + `data/holdout/holdout_access.log`). |
| **Holdout Warmup** | `data/holdout/XAUUSD_M1_holdout_warmup.parquet` | `2026-08-13T10:36Z` → `2026-08-14T20:57Z` (last 2,000 pre-holdout bars) | `2,000` | `47eba4cb3aae6f53` | Prepended strictly causally during Phase 5 feature computation only, then discarded before scoring holdout bars. Zero reverse leakage into training. |
| **Contaminated Zone** | `data/candles/XAUUSD_M1.parquet` (untouched) | `>= 2026-11-15T00:00Z` (existing: `2026-11-23` → `2026-12-14`) | `20,387` | — | Previously inspected; NEVER used for any training, validation, or holdout decision. |

- **Proposed Rolling Walk-Forward Windows (on Research `2024-05-01 → 2026-08-13`):**
  - 6-month training window → 1-day (`>= 48`-bar) purge → 2-month validation window → 1-day (`>= 48`-bar) purge → 2-month OOS evaluation fold, rolling forward every 2 months across `2024-05 → 2026-08` (~9 non-overlapping OOS folds spanning Gold `$2,291 → $5,255 → $4,300`).
- **Spread Regime Audit Highlight:**
  - `2024-09` through `2026-01` (17 consecutive months) have `median = p95 = rollover_median = $0.1600` (with only 2–5 unique spread values in most months — reconstructed/fixed floor).
  - `2026-02` through `2026-11` (including the holdout period) shift to real live-like spreads of **`$0.24–$0.36`** median and rollover median.
- **Cost Model Contract (Design locked — implementation in Phase 2):**
  - **ONE shared function `apply_cost_floor(...)`** will be used for **BOTH** feature computation (`spread_to_atr`, `spread_to_m5`, Open-Gate) **AND** the backtester so the model never trains on `$0.16` spreads it cannot get today.
  - Effective spread floor: **`max(recorded_spread, 0.24)`** normal hours, **`max(recorded_spread, 0.32)`** during rollover (`21:00–23:00 UTC`).
  - Entry slippage: `0.02 * M5_ATR_14` (and market/time exit slippage).
  - Sensitivity multipliers: `cost_multiplier in (1.0, 1.5, 2.0)` applied to effective spread + slippage.
- **Era Reporting Contract (from Phase 3 onward):**
  - Every walk-forward/ablation result MUST be reported separately for:
    - **Era A (cheap-spread historical era):** `2024-05-01` → `2026-01-31`
    - **Era B (current-cost era, primary decision driver):** `2026-02-01` → `2026-08-13`
    - **Combined:** `2024-05-01` → `2026-08-13`

---

## Change & Experiment History

| # | Date (UTC) | Phase / Step | What Changed & Why | Command & Raw Status | Decision |
|---:|:---|:---|:---|:---|:---|
| 0 | 2026-12-15 | Phase 0 (Audit) | Read-only audit of `ml_dragonfly/` and `backend/live_predictor.py`; identified 3-way exit divergence, stacking leakage, OOS promotion leakage, purge bug, Kalman skew, and `side`/`direction` bug. | `pytest -q` -> `39 passed in 14.06s` | Baseline audited |
| 1 | 2026-12-15 | Step 1 | Backed up `data/dragio.db` + 6 model files to `backups/2026-12-15/` (verified integrity & SHA-256). Paused Auto-Trade. Disabled online reinforcement via `Settings.online_reinforce_enabled=False` (`POST /dragonfly/reinforce` -> HTTP 409, every-5-trades trigger guarded). | `pytest -q` -> `39 passed in 14.50s` | Keep |
| 2 | 2026-12-15 | Step 2 | Turned OFF 24/7 loop; verified 0 open Demo positions; audited all `side`/`direction` reads & 6 measured live XAUUSD trades; added strict `_parse_position_direction` (never defaults to BUY) + `skipped_invalid_positions` visibility + 5 unit tests. | `pytest -q` -> `43 passed` (initial) | Keep |
| 3 | 2026-12-15 | Step 3 + Step 2 follow-ups | Added `Settings.allow_live_probe_entries=False` (research mode default) covering BOTH `0.34 LEARNING_PROBE` and `0.20` momentum probe in `DragonflyStrategy` (shadow-only `NO_TRADE` / `SHADOW_PROBE` when False); added `skipped_invalid_positions` status visibility & close eviction; 3m45s bit-for-bit DB hash check (`ALL_TABLES_BIT_FOR_BIT_IDENTICAL: True`); 5 new unit tests. | `.\.venv\Scripts\python.exe -m pytest -q` -> `48 passed in 22.42s` | Keep |
| 4 | 2026-12-15 | Phase 1b (Steps 1–4) | Added offline `tests/conftest.py` (strips `GEMINI_API_KEY`, blocks non-localhost sockets; `48 passed in 11.83s`). Extended `data_collector.py` (`1,000`/req, `0.60s` spacing, backoff, resumable atomic writes, unit-safe gap & spread audit). Downloaded `899,492` XAUUSD M1 bars (`2024-05-01`→`2026-11-13`), split into research (`808,837`), 1-day embargo (`1,258`), locked 3-month holdout (`89,397`) + warmup (`2,000`) with `data/holdout.json` SHA-256 hashes, `holdout_guard.py`, `final_holdout_test.py` (`holdout_access.log`), and 5 unit tests. | `.\.venv\Scripts\python.exe -m pytest -q` -> `53 passed in 11.90s` | Keep |
| 5 | 2026-12-15 | Phase 2b Fix 1 (Kalman) | Replaced non-causal `diffs[:50]` `base_var` in `ml_dragonfly/features.py:run_kalman_kinematics` with scale-invariant unit covariance (`Q/R/P0`); zero initial-window lookahead & slice-start invariant. Added 2 tests in `tests/test_feature_parity.py`. | `pytest -q` -> `55 passed in 21.75s` | Keep |
| 6 | 2026-12-15 | Phase 2b Fix 2 (Warmup Parity) | Measured 200-timestamp parity on `808,837` research bars: `N=360` max diff `3.45e-1` (FAIL), `N=1000` `1.68e-3`, `N=1500` `4.81e-5`, `N=2000` `5.25e-7`. Added `LIVE_PARITY_MIN_BARS=1000`, `STRICT_PARITY_BARS=1500`, parity unit test, and checklist item `f`. | `pytest -q` -> `56 passed in 22.60s` | Keep |
| 7 | 2026-12-15 | Phase 2b Fix 3 (Gaps + Purge>=48) | Added `compute_gap_block_mask` (`>5m` gaps, `15`-bar reopen cooldown; affects `37,710` / `4.66%` of research bars) to `labeling.py` & `backtester.py`. Enforced `purge >= 48` on every dataset size + Val/Test `window_len - 1` causal context bars in `trainer.py`. Added 3 tests in `tests/test_gap_and_purge.py`. | `pytest -q` -> `59 passed in 27.96s` | Keep |
| 8 | 2026-12-15 | Phase 2b Fix 4 (Stacking + Batched Windows) | Replaced full 3D sliding-window materialization (`6.6 GB` on 808k bars) with on-the-fly `_gather_window_batch` (`2.0 MB`/batch). Enforced time-ordered split inside `DragonflyEnsemble.fit`: Transformer trains on earlier 55%, `>=48`-bar purge, LightGBM trains on unseen later chunk. Added 2 tests in `tests/test_leakage_fixes.py`. | `pytest -q` -> `61 passed in 25.01s` | Keep |
| 9 | 2026-12-15 | Phase 2b Fix 5 (Validation-Only Promotion) | Removed OOS-based model promotion in `ml_dragonfly/trainer.py`; `promotion_score` now uses strictly `validation_metrics` (`promotion_basis="validation_only"`). Added OOS-perturbation invariance test. | `pytest -q` -> `62` tests (tolerance fix applied) | Keep |
| 10 | 2026-12-15 | Phase 2b Fix 6 (`online_learner` Slots) | Fixed `ml_dragonfly/online_learner.py` `build_live_replay_meta_row` so `raw_norm[6]` is never placed in the Transformer `nn_surprise` slot and `cstmd1_gate` is not hardcoded to `0.65`; enforced `purge >= 48` and non-degrading validation gate; kept disabled (`online_reinforce_enabled=False`). Added unit test + 4k-bar smoke check (`peak_py_ram_mb=94.5`). | `.\.venv\Scripts\python.exe -m pytest -q` -> `63 passed in 27.15s` | Keep |
| 11 | 2026-12-15 | Phase 2 (Unified Exit Simulator, Shared Cost Floor, Calendar Schedule, Feature Versioning, `N=2000` Live Fetch, Fair LGBM-Only Switch) | Created `ml_dragonfly/cost_model.py` (`apply_cost_floor`: `$0.24` normal / `$0.32` 21-23 UTC rollover, `1.0/1.5/2.0x`, `0.02*M5_ATR` slippage), `ml_dragonfly/market_schedule.py` (deterministic US-Eastern daily/weekend/holiday calendar catching `28,250/28,755` = `98.24%` of 48-bar crossings with zero lookahead), and `ml_dragonfly/exit_simulator.py` (`BASELINE_EXIT_CONFIG` = fixed SL + fixed TP + time exit + flat-before-break ONLY; honest gap-through open fills; conservative SL-before-TP). Rewired `backtester.py`, `profit_manager.py`, `live_predictor.py`, `features.py`, `model.py`, `strategy.py`, `trainer.py`, and `routes/dragonfly.py`. Stamped `FEATURES_VERSION="v6_causal_kalman_costfloor"` (refuses legacy models); added `use_transformer=False` full-window LightGBM switch; verified Open-Gate (`72.17%` raw -> `65.87%` @1.0x -> `50.84%` @1.5x -> `39.63%` @2.0x; Kalman surprise percentiles unchanged to 6dp) and gap-stop probe (`9/6,397` trades = `0.141%`, worst `-1.0522R`). Left `labeling.py`, `exness.py`, `risk.py`, `data/models/*`, `data/holdout/*` untouched pending Item 7 & Item 9 approvals. | `.\.venv\Scripts\pytest.exe -q` -> `77 passed` (14 new Phase 2 unit/parity tests) | Keep |

---

## Pre-Registered Phase 3 Evaluation Protocol (LOCKED BEFORE RUNNING ANY MODEL)

> **Commitment:** Written and locked on `2026-12-15` BEFORE executing Stage 3.0 or Stage 3.1. None of the rules below may be modified after seeing Phase 3 results.

### 1. Pinned Baseline Execution & Label Contract
- **Exit Config (`BASELINE_EXIT_CONFIG`):**
  - `sl_atr_mult = 1.30` (× causal `m5_atr_14` at signal bar `i`), `tp_atr_mult = 2.40`, `max_bars = 48`.
  - `use_time_exit = True`, `use_flat_before_break = True` (`flat_buffer_minutes = 5`, `reopen_cooldown_minutes = 15`), `apply_stop_slippage = True`.
  - `use_partial_close = False`, `use_breakeven_lock = False`, `use_atr_trail = False`, `use_momentum_exit = False`, `use_dynamic_initial_tp = False`.
  - **Broker vs Software:** Fixed SL & TP live broker-side on Exness; only `TIME_EXIT` and `FLAT_BEFORE_BREAK` are software-managed.
- **Unified Fill Convention:** Signal at closed bar `i` fills at **next bar's open** (`ask_open[i+1] + slip` for BUY, `bid_open[i+1] - slip` for SELL). SL, `TIME_EXIT`, and `FLAT_BEFORE_BREAK` pay `0.02 × m5_atr_14[i]` slippage; `TAKE_PROFIT` limit fills strictly at `take_profit` with zero price improvement.
- **Unified Labels (`ml_dragonfly/labeling.py`):** `r_min = +0.50R` **FIXED** (not tuned), independent BUY & SELL simulations calling the exact `step_trade_exit` logic, `1.0x` costs ONLY, calendar-masked bars excluded via `valid_mask = False` (weight `0`, never labeled `PERCH`).
- **Cost Isolation:** Features, Open-Gate (`compute_meta_candidates`), and labels ALWAYS use `1.0x` cost floor (`$0.24` normal, `$0.32` UTC 21–23 rollover). Stress multipliers (`1.5x`, `2.0x`) apply **strictly to evaluation fills** in `backtester.py` and never alter model inputs, gate membership, or candidate bars.

### 2. Walk-Forward Split Schedule (Research Split Only — Holdout Locked)
- Dataset: `data/research/XAUUSD_M1_research.parquet` (`2024-05-01` → `2026-08-13`, `808,837` bars).
- Rolling **6-month Train** → **`>= 60`-bar Purge** → **1-month Validation** → **`>= 60`-bar Purge** → **1-month Test**, stepping 1 calendar month forward.
- **21 Monthly Test Folds (`2024-12` → `2026-08-13`):**
  - **Era A (14 folds):** `2024-12`, `2025-01`, `2025-02`, `2025-03`, `2025-04`, `2025-05`, `2025-06`, `2025-07`, `2025-08`, `2025-09`, `2025-10`, `2025-11`, `2025-12`, `2026-01`.
  - **Era B (7 folds, primary decision era):** `2026-02`, `2026-03`, `2026-04`, `2026-05`, `2026-06`, `2026-07`, `2026-08` (`2026-08-01` → `2026-08-13`).

### 3. Fixed Validation Threshold Selection Protocol
- Preset probability threshold grid: `G = (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70)`.
- Signal rule at threshold `thr` on Open-Gate valid bars: fire `BUY` if `p_buy >= thr` and `p_buy >= p_sell + 0.02`; fire `SELL` if `p_sell >= thr` and `p_sell >= p_buy + 0.02`; else `PERCH`.
- On each validation month (`1.0x` fill costs): pick the **LOWEST `thr ∈ G`** with `validation expectancy_r > 0` AND `trades_taken >= 20`. If no `thr ∈ G` qualifies, take **ZERO trades (`PERCH` all month)** on that test fold. No other threshold hunting is permitted.

### 4. Metrics, Bootstrap CIs, Keep-Rule & Edge Definition
- **Metrics reported per model, per era (`Era A`, `Era B`, `Combined`) at `1.0x / 1.5x / 2.0x`:** trades, win rate, expectancy (R/trade) with **95% calendar-day BLOCK bootstrap CI (`10,000` resamples)**, average cost per trade in R, profit factor, max drawdown (R), long vs short split, monthly fold table, plus per-side **ROC-AUC** and **top-decile vs average realized net-R** on test-fold Open-Gate valid bars.
- **Paired Ablation Comparison:** Paired calendar-day block bootstrap (`10,000` resamples) on identical test months.
- **Component Keep-Rule:** Keep a component ONLY if paired expectancy improvement is positive in **BOTH** Era A and Era B at `1.0x` **AND** positive in **`>= 60%`** (`>= 13 / 21`) of monthly test folds. Otherwise remove it.
- **Edge Definition:** Pooled research expectancy with **95% block-bootstrap lower bound `> 0` at `1.0x`** **AND** **point estimate `> 0` at `1.5x`**. If not met, report **"no edge found"** and STOP.

### 5. Variant Counter Registry (Every Variant Tried Must Be Logged)

| Variant ID | Stage | Model | Exit Config | `r_min` | Threshold Protocol | Status / 1.0x Combined Exp (95% CI) |
|---:|:---|:---|:---|---:|:---|:---|
| `V0-RAND` | 3.0 | Random Entry (50 seeds, Open-Gate + Calendar) | `BASELINE` (`1.3x/2.4x/48`) | — | Fixed `p=0.05` | **PASS SANITY:** `-0.0790R` (std `0.0127R`, avg cost `0.0881R`) |
| `V0-LONG` | 3.0 | Always-Long (Open-Gate + Calendar) | `BASELINE` (`1.3x/2.4x/48`) | — | Unconditional | `-0.0835R` (`[-0.1006, -0.0659]`, `20,527` trades) |
| `V0-SHORT` | 3.0 | Always-Short (Open-Gate + Calendar) | `BASELINE` (`1.3x/2.4x/48`) | — | Unconditional | `-0.1026R` (`[-0.1201, -0.0851]`, `20,493` trades) |
| `V1-A` | 3.1 | Baseline A: Existing Heikin Ashi Color-Flip | `BASELINE` (`1.3x/2.4x/48`) | — | Deterministic flip | **NO EDGE:** `-0.0877R` (`[-0.1050, -0.0701]`, `16,895` trades) |
| `V2-B0` | 3.1 | Baseline B0: L2 Logistic Regression (6 core features) | `BASELINE` (`1.3x/2.4x/48`) | `+0.50R` | Fixed Grid `G`, min 20 val trades | **NO EDGE:** `-0.0457R` (`[-0.0967, +0.0068]`, `1,589` trades, `3/21` mos, AUC `0.498/0.515`) |
| `V3-B` | 3.1 | Baseline B: Full-Window LightGBM-Only (32 features) | `BASELINE` (`1.3x/2.4x/48`) | `+0.50R` | Fixed Grid `G`, min 20 val trades | **NO EDGE:** `-0.1092R` (`[-0.1521, -0.0644]`, `2,039` trades, `7/21` mos, AUC `0.504/0.517`) |

### 6. Stage 3.0 & Stage 3.1 Logged Runs (2026-12-15)
- **Item 7 Labeler & Entry Unification:** `ml_dragonfly/labeling.py` rewritten to match `step_trade_exit` bit-exact (`1e-12` parity verified across `1,000` random entries vs `backtester.py`), next-bar open entry (`ask_open[i+1]+slip` / `bid_open[i+1]-slip`), `r_min=+0.50R` fixed, `1.0x` cost floor only, independent BUY/SELL labels, calendar-masked bars (`41,241 / 808,837 = 5.10%`) excluded with weight 0. Runtime for `1.62M` simulated trades = `8.67s` (vectorized exact baseline).
- **Item 4 Rollover Spread Audit (Era B only, `189,381` bars, spreads only):** `EST_Winter` jumps from `$0.24` to `$0.36` 0–60m before close and `$0.50` (p95 `$0.60`) 0–15m after reopen (staying `$0.36` through 120m after reopen — fixed UTC 21–23 misses `23:00–00:59 UTC`); `EDT_Summer` spikes to `$0.36` (p95 `$0.60`) 0–5m after reopen and `$0.308` (p95 `$0.50`) 5–15m after reopen (`21:00–21:59 UTC` has 0 bars in EDT). `cost_model.py` left untouched pending approval of DST-aware calendar rollover window.
- **Stage 3.0 Sanity (`docs/phase3_stage30_results.json`):** `sanity_passed = True`. `V0-RAND` (50 seeds) expectancy tracks `-avg_cost_r` across all eras and multipliers (`1.0x`: `-0.0790R` vs `0.0881R` cost; `1.5x`: `-0.1233R` vs `0.1326R`; `2.0x`: `-0.1675R` vs `0.1774R`).
- **Stage 3.1 Baselines (`docs/phase3_stage31_results.json`):** **NO EDGE FOUND** across `V1-A`, `V2-B0`, and `V3-B` under the pre-registered edge rule. Full-window 32-feature LightGBM (`V3-B`) underperformed 6-feature Logistic (`V2-B0`) by `-0.0635R` (`[-0.1280, -0.0010]`, Era B `-0.1001R`), and threshold-independent ROC-AUC on `407,339` test-fold Open-Gate bars is `0.5036` (BUY) / `0.5165` (SELL) — gross signal (`~0.00–0.03R` top-decile lift) cannot overcome `0.068–0.098R` M1 round-trip execution costs. **STOPPED after Stage 3.1 as instructed.**
