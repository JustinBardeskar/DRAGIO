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
| 11 | 2026-12-15 | Phase 2 (Unified Exit Simulator, Shared Cost Floor, Calendar Schedule, Feature Versioning, `N=2000` Live Fetch, Fair LGBM-Only Switch) | Created `ml_dragonfly/cost_model.py`, `ml_dragonfly/market_schedule.py`, `ml_dragonfly/exit_simulator.py`, and rewired `backtester.py`, `profit_manager.py`, `live_predictor.py`, `features.py`, `model.py`, `strategy.py`, `trainer.py`, `routes/dragonfly.py`. | `.\.venv\Scripts\pytest.exe -q` -> `77 passed` | Keep |
| 12 | 2026-12-15 | Git Init + Stage 3.1 Closure + DST-Aware Rollover Cost Fix | Initialized git repo (excluding `.env`, `data/`, `backups/`, `models/`, `*.pt`, `*.pkl`, `*.db`, `*.parquet`) and committed Phases 0–3.1 snapshot at commit `c52e6c01e036e093c57a33493f12c640682484ce`. **Stage 3.1 accepted: "No edge at M1 XAUUSD (baselines A, B0, B). AUC 0.50–0.52." M1 research is CLOSED.** Implemented approved DST-aware rollover window (`mins_before_close < 60 OR mins_since_reopen < 60`, `America/New_York` calendar) in `ml_dragonfly/cost_model.py` + `ml_dragonfly/market_schedule.py` with Summer EDT & Winter EST unit tests (**cost-only fix; no trade outcomes used; M1 not re-run**). | `.\.venv\Scripts\pytest.exe -q` -> `85 passed in 29.53s` | Keep |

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

---

## Pre-Registered Stage 3.2 Protocol — Higher Timeframes (`M5`, `M15`, `H1`) [LOCKED & COMMITTED BEFORE ANY RUN]

> **Commitment:** Written, frozen, and `git commit`ted BEFORE building the Stage 3.2 runner or running any Stage 3.2 sanity check or model. No feature, threshold, cost, or decision rule may be modified after this commit.

### 1. Reproducibility, Frozen Code SHA-256 & Cumulative Variant Count
- **Research Dataset (Read-Only):** `data/research/XAUUSD_M1_research.parquet` (`808,837` M1 Bid/Ask bars, `2024-05-01T00:00Z` → `2026-08-13T23:59Z`).
  - **Research Parquet SHA-256:** `21fe8cdd217f7d25888ce2efff32de325a17b00abd1064c524b9c780ed7e0bde`
- **Frozen Feature & Cost Code SHA-256 (NO feature changes allowed after this commit):**
  - `ml_dragonfly/htf_features.py`: `dad1e67397b4129302e2d08efc1c4c048bcab82a00822ebbf45a830f28add18a`
  - `ml_dragonfly/cost_model.py`: `ccb4f85fc78962d0c9e5a2ac116ea5895db26b149a176f7084252f8a71dedf5a`
  - `ml_dragonfly/exit_simulator.py`: `a8dc5b1da4ff8d47bdb3a03f0bade45a91367de5592fceb03274f02f88a13b35`
  - `ml_dragonfly/market_schedule.py`: `7ded7c0726b15a7a572109c27f58c6171e8e0307dc0f353afcb0e8fe150671f8`
- **Cumulative Candidate Variant Count:** `3` closed M1 candidates (`V1-A`, `V2-B0`, `V3-B`) + `9` Stage 3.2 candidates (`3 timeframes × 3 models`) = **`12` total cumulative variants**. (`9` Stage 3.2 sanity baselines logged separately.)

### 2. Timeframes, Resampling, Masking & Walk-Forward Folds
- Causally resampled (`label='left', closed='left'`, UTC): bar stamped `t` aggregates M1 bars in `[t, t + bar_min)`, closing at `close_time = t + bar_min`.
- **Partial-bar masking:** any bar with `m1_count < bar_min` is masked (`valid_mask = False`, weight `0`, blocked from entry).
- **Calendar masking:** `in_reopen_cooldown` (`15m` after `18:00 ET`), `force_flat` (`<= 5m` before close), or `mins_until_break <= (max_bars * bar_min + 5)` evaluated causally at `close_time`.

| Timeframe | Total Bars | Partial Bars (`%`) | Calendar Masked (`%`) | Combined Masked (`%`) | `max_bars` (Horizon) | Purge (`>= max_bars`) | Train / Val / Test | Test Folds (`Total = Era A + Era B`, Span) | `min_val_trades` |
|:---|---:|---:|---:|---:|:---:|:---:|:---:|:---|:---:|
| **`M5`** | `162,123` | `1,007` (`0.62%`) | `24,142` (`14.89%`) | `24,168` (`14.91%`) | `36` (`3.0h`) | `40` bars | `6m / 1m / 1m` | `21` (`14` Era A + `7` Era B, `2024-12..2026-08`) | `20` |
| **`M15`** | `54,080` | `1,092` (`2.02%`) | `10,059` (`18.60%`) | `10,574` (`19.55%`) | `16` (`4.0h`) | `20` bars | `12m / 3m / 1m` | `13` (`6` Era A + `7` Era B, `2025-08..2026-08`) | `30` |
| **`H1`** | `13,534` | `1,101` (`8.14%`) | `2,955` (`21.83%`) | `3,462` (`25.58%`) | `4` (`4.0h`) | `6` bars | `12m / 3m / 1m` | `13` (`6` Era A + `7` Era B, `2025-08..2026-08`) | `20` |

### 3. Frozen Feature Formulas (`ml_dragonfly/htf_features.py`) & M5-ATR Slippage Alignment
- **`tf_atr_14`:** Strictly causal 14-bar Wilder EMA (`ewm(alpha=1/14, adjust=False)`) of Bid True Range on TF bars. Used for SL (`1.30 × tf_atr_14`), TP (`2.40 × tf_atr_14`), and feature normalization.
- **`m5_atr_14` (Slippage Basis Alignment):** Strictly causal 14-bar Wilder EMA of Bid True Range computed on `M5` bars (`m5_close_time = m5_open_time + 5min`), aligned to each TF bar via backward `merge_asof` strictly requiring `m5_close_time <= tf_close_time` (completed M5 bars only; for M5 equals `tf_atr_14`). Primary slippage = `0.02 × m5_atr_14 × cost_multiplier` on entries, SL, `TIME_EXIT`, and `FLAT_BEFORE_BREAK`; `TAKE_PROFIT` limit fills get zero slippage and zero price improvement. (`0.02 × tf_atr_14` logged strictly as an extra stress column.)
- **6 Core Features (`B0` Logistic Regression & `B_SHALLOW` LightGBM):**
  1. `tf_ha_body_ratio`: Recursive causal Heikin Ashi on TF Bid OHLC (`ha_c=(O+H+L+C)/4`, `ha_o[0]=(O[0]+C[0])/2`, `ha_o[t]=(ha_o[t-1]+ha_c[t-1])/2`, `ha_h=max(H,ha_o,ha_c)`, `ha_l=min(L,ha_o,ha_c)`): `clip((ha_c - ha_o) / max(ha_h - ha_l, 1e-6), -1, 1)`.
  2. `tf_ema9_21_spread`: `clip((EMA(close, span=9) - EMA(close, span=21)) / max(tf_atr_14, 1e-6), -6, 6)`.
  3. `tf_rsi14_norm`: Wilder RSI-14 (`ewm(alpha=1/14, adjust=False)` of positive/negative close diffs): `clip((rsi_14 - 50) / 50, -1, 1)`.
  4. `tf_vwap_dist_atr`: Intraday session VWAP resetting daily at **`18:00 America/New_York`** (DST-aware CME Gold reopen, implemented by shifting NY timestamps `+6h` to date boundary), accumulating `cumsum(((H+L+C)/3) * max(volume, 1.0)) / cumsum(max(volume, 1.0))`: `clip((close - vwap) / max(tf_atr_14, 1e-6), -6, 6)`.
  5. `tf_efficiency`: Causal Kaufman Efficiency Ratio over **`10` TF bars**: `clip(|close[t] - close[t-10]| / sum_{k=t-9..t} |close[k] - close[k-1]|, 0, 1)` (`0.0` for leading 10 bars).
  6. `htf_ema_trend`: Exact higher-TF mapping **`M5 → H1` (`60m`), `M15 → H1` (`60m`), `H1 → H4` (`240m`)** using **COMPLETED higher-TF bars ONLY** (`htf_close_time <= tf_close_time` via backward `merge_asof`): `clip((EMA(htf_close, span=9) - EMA(htf_close, span=21)) / max(htf_atr_14, 1e-6), -6, 6)`.
- **4 Additional Context Features (`B_SHALLOW` LightGBM only, 10 features total):**
  7. `tf_ha_wick_conviction`: On TF Heikin Ashi: `1 - (ha_o - ha_l)/ha_rng` if `ha_c >= ha_o` else `-(1 - (ha_h - ha_o)/ha_rng)`, clipped to `[-1, 1]`.
  8. `tf_atr_ratio`: `clip(tf_atr_14 / max(EMA(tf_atr_14, span=50), 1e-6), 0.2, 4.0)`.
  9. `tf_range_pos`: Rolling `20`-bar TF high-low position: `clip(2 * (close - min_20(L)) / max(max_20(H) - min_20(L), 1e-6) - 1, -1, 1)`.
  10. `session_sin`: `sin(2 * pi * (utc_hour + utc_minute / 60) / 24)` evaluated at `close_time` UTC.
- **Spread Gate (`1.0x` DST-aware cost floor ONLY):** `effective_spread_1x / tf_atr_14 <= 0.22` (never altered under `1.5x`/`2.0x` fill stress).

### 4. Models, Concurrency, Labels & Threshold Protocol
- **Labels:** Option 1 unified simulator labels (`r_min = +0.50R` fixed, `1.0x` DST-aware cost floor + `0.02 × m5_atr_14` slippage, next-bar open entry, independent BUY/SELL, `bar_masked` excluded via weight `0`).
- **Concurrency:** Strictly **one open position at a time per timeframe** (sequential non-overlapping: after exit on `exit_bar`, earliest next signal is `exit_bar + 1`, filling at `exit_bar + 2`'s open). Simultaneous BUY/SELL resolution: `BUY` iff `p_buy >= thr` & `p_buy >= p_sell + 0.02`; `SELL` iff `p_sell >= thr` & `p_sell >= p_buy + 0.02`; ties within `0.02` → `PERCH`.
- **9 Candidate Variants (`V4..V12`, 3 timeframes × 3 models):**
  - **`A`:** Deterministic Heikin Ashi direction flip (`ha_dir[t] > 0 & ha_dir[t-1] <= 0` → BUY; mirrored for SELL).
  - **`B0`:** Regularized L2 Logistic Regression (`6` core features, `alpha = 10.0` [equivalent to `C = 0.1`], standardized strictly on fold train split).
  - **`B_SHALLOW`:** Shallow Regularized LightGBM (`10` features, `max_depth = 3`, `num_leaves = 7`, `min_child_samples = max(100, N_train // 40)`, `lambda_l2 = 15.0`, `learning_rate = 0.03`, `feature_fraction = 0.8`, early stopping with chronological purge `>= spec.purge_bars`).
- **Threshold Protocol:** Preset grid `G = (0.30, 0.34, ..., 0.70)`. On each validation window (`1.0x` M5-ATR fills), select lowest `thr ∈ G` with `val expectancy_r > 0` AND `val_trades >= spec.min_val_trades`; else **ZERO trades (`PERCH` all month)**.

### 5. Sanity Tolerance, Multiple-Testing Edge Rule, AUC Stop Rule & Holdout Rule
- **Stage 3.2 Sanity Gate (Run FIRST):** `RAND` (50 seeds, `p_fire = 0.15` on unmasked gated bars, 50/50 BUY/SELL, single-position sequential concurrency), `ALWAYS_LONG`, `ALWAYS_SHORT` per timeframe.
  - **Pass Criterion:** `|RAND_50seed_mean_expectancy_1x + RAND_avg_cost_r_1x| <= 0.02R` for **EACH** timeframe (combined sample) at `1.0x`. If ANY timeframe fails, **STOP immediately** and do not run candidate variants.
- **Multiple-Testing Statistical Level (Bonferroni-adjusted for 9 variants at ~5% FWER):**
  - Lower bound = **0.5th percentile (`np.percentile(boot, 0.5)`)** of `10,000`-resample calendar-day block bootstrap (`upper bound = 99.5th percentile`).
  - Per-variant measured MDE at 80% power (`alpha = 0.005` one-sided → `z_{0.995} + z_{0.80} = 2.5758 + 0.8416 = 3.4174`): **`MDE_80 = 3.4174 * se_boot`**, where `se_boot = std(boot_exp)` from that variant's own block-bootstrap distribution.
- **Variant Verdicts:**
  - **`EDGE`:** Pooled `1.0x` 0.5th-percentile lower bound `> 0`, AND pooled `1.5x` point estimate `> 0`, AND `Era B` `1.0x` point estimate `> 0`, AND `N >= 300` combined (`N_B >= 75` Era B).
  - **`WEAK_SIGNAL_BELOW_COST`:** Fails `EDGE`, yet at least one test-fold BUY/SELL ROC-AUC **99% calendar-day block-bootstrap CI** (`[0.5th, 99.5th]` percentile) excludes `0.50` above `0.50` — stop this line, NO tuning unless a new pre-registration is written.
  - **`INCONCLUSIVE`:** Fails `EDGE`, AUC 99% CIs include `0.50`, `N < 300` (or `N_B < 75`), and the `[0.5th, 99.5th]` expectancy CI includes `0`.
  - **`NO_EDGE`:** Fails `EDGE`, AUC 99% CIs include `0.50`, and (`N >= 300` & `N_B >= 75`, OR 99.5th expectancy upper bound `<= 0`).
- **Pre-Registered AUC Stop Rule:** Report BUY & SELL ROC-AUC and top-decile net-R lift with **99% calendar-day block-bootstrap CIs** across all unmasked gated test bars, per era, for every ML variant (`6` ML variants × `2` sides × `3` eras = `36` AUC intervals; expected false positives at 99% CI = `0.36` intervals by chance). If **every** variant's 99% AUC CI includes `0.50` AND none passes `EDGE`, conclude **price-only OHLC features carry no detectable signal at M5/M15/H1 horizons** and stop this research line.
- **Locked Holdout Access Rule (`data/holdout/XAUUSD_M1_holdout.parquet`):**
  - Remains **SEALED** unless a variant passes the full `EDGE` rule above, and opens **ONCE** strictly for that single winning variant.
  - **Holdout Pass Criterion:** Holdout point estimate `> 0` at **both `1.0x` AND `1.5x`**, AND holdout **ROC-AUC `> 0.50`** (for ML variants). Before opening, compute and commit the holdout's expected `MDE_80` from its expected trade count, and report the holdout block-bootstrap CI anyway. **Explicit caveat:** 3 months of holdout M15/H1 data cannot statistically prove an edge on its own; the **200+ trade forward demo shadow test** is the decisive confirmation.

### 6. Stage 3.2 Variant Counter Registry (Cumulative Variants `V4`–`V12`)

| Variant ID | Cum. # | Timeframe | Model | Exit (`SL/TP/MaxB`) | Slippage Basis | Status / 1.0x Combined Exp (`[p0.5, p99.5]`, `MDE_80`, `N`, Mos) |
|:---|---:|:---|:---|:---|:---|:---|
| `V4-M5-A` | 4 | `M5` | Heikin Ashi Flip | `1.3x / 2.4x / 36` | `0.02 × M5_ATR` | **NO_EDGE:** `-0.0782R` (`[-0.1197, -0.0395]`, `MDE 0.0527`, `N=7777`, `21/21`) |
| `V5-M5-B0` | 5 | `M5` | L2 Logistic (6 feat) | `1.3x / 2.4x / 36` | `0.02 × M5_ATR` | **WEAK_SIGNAL_BELOW_COST:** `-0.0509R` (`[-0.1277, +0.0295]`, `MDE 0.1055`, `N=1769`, `6/21`, Comb SELL AUC `0.5185*` [Era A/B both include 0.50]) |
| `V6-M5-BS` | 6 | `M5` | Shallow LGBM (10 feat, depth≤3) | `1.3x / 2.4x / 36` | `0.02 × M5_ATR` | **NO_EDGE:** `-0.0524R` (`[-0.1509, +0.0464]`, `MDE 0.1329`, `N=1361`, `5/21`) |
| `V7-M15-A` | 7 | `M15` | Heikin Ashi Flip | `1.3x / 2.4x / 16` | `0.02 × M5_ATR` | **NO_EDGE:** `-0.0361R` (`[-0.1118, +0.0397]`, `MDE 0.1001`, `N=1767`, `13/13`) |
| `V8-M15-B0` | 8 | `M15` | L2 Logistic (6 feat) | `1.3x / 2.4x / 16` | `0.02 × M5_ATR` | **WEAK_SIGNAL_BELOW_COST:** `-0.0137R` (`[-0.0936, +0.0684]`, `MDE 0.1068`, `N=1430`, `8/13`, Comb SELL AUC `0.5300*` [Era A/B both include 0.50]) |
| `V9-M15-BS` | 9 | `M15` | Shallow LGBM (10 feat, depth≤3) | `1.3x / 2.4x / 16` | `0.02 × M5_ATR` | **NO_EDGE:** `-0.0005R` (`[-0.1291, +0.1380]`, `MDE 0.1777`, `N=548`, `4/13`) |
| `V10-H1-A` | 10 | `H1` | Heikin Ashi Flip | `1.3x / 2.4x / 4` | `0.02 × M5_ATR` | **NO_EDGE:** `+0.0033R` (`[-0.0879, +0.0992]`, `MDE 0.1240`, `N=659`, `13/13`) |
| `V11-H1-B0` | 11 | `H1` | L2 Logistic (6 feat) | `1.3x / 2.4x / 4` | `0.02 × M5_ATR` | **NO_EDGE:** `+0.0022R` (`[-0.1092, +0.1141]`, `MDE 0.1473`, `N=421`, `7/13`) |
| `V12-H1-BS` | 12 | `H1` | Shallow LGBM (10 feat, depth≤3) | `1.3x / 2.4x / 4` | `0.02 × M5_ATR` | **NO_EDGE:** `+0.0531R` (`[-0.0534, +0.1625]`, `MDE 0.1444`, `N=456`, `9/13`; `93%` long trades, negative top-decile lift `-0.031/-0.057R`, all AUC CIs include 0.50) |

### 7. Stage 3.2 Logged Runs & Formal Closure (2026-12-15)
- **Git Commits:** Pre-registration + frozen `htf_features.py` committed at `ac01567` (`sha256:dad1e673...`); runner + 8 causality/parity tests committed separately at `e6271bd` (`93 passed`); 1-bar warmup NaN guard in runner committed at `919067c` (`htf_features.py` untouched, exact same SHA-256); raw results logged at `72f2c27`.
- **Stage 3.2 Sanity (`docs/phase3_stage32_sanity.json`):** ALL 3 timeframes passed `|RAND_50seed_exp + avg_cost| <= 0.02R` at `1.0x`:
  - `M5`: `-0.0821R` vs `0.0859R` cost (`|diff| = 0.0038R`, `N = 6,707.7`)
  - `M15`: `-0.0435R` vs `0.0425R` cost (`|diff| = 0.0009R`, `N = 1,879.6`)
  - `H1`: `-0.0108R` vs `0.0209R` cost (`|diff| = 0.0101R`, `N = 849.6`)
- **Stage 3.2 Variants (`docs/phase3_stage32_variants.json`):** **0 / 9 passed `EDGE`** (`7` `NO_EDGE`, `2` `WEAK_SIGNAL_BELOW_COST`). Across all `36` threshold-free ROC-AUC 99% block-bootstrap intervals (`0.36` expected by chance), only `2` excluded `0.50` (`V5-M5-B0` and `V8-M15-B0` Combined SELL only, while both Era A and Era B individually included `0.50`; `0/36` top-decile net-R lifts had a positive 99% lower bound).
- **Wording & Statistical Precision Clarifications (Permanent Record):**
  - **Earlier PF 1.13 result:** Not reproducible under clean testing; contributions of leakage, threshold selection, and small-sample luck were not separately measured.
  - **Meaning of `NO_EDGE`:** `NO_EDGE` means **no detectable edge at the measured statistical power** (`MDE_80 ≈ 0.05R` on M5, `0.10–0.18R` on M15, `0.12–0.15R` on H1), **not proven zero**.
  - **Untested hypotheses (not verified claims):** Potential explanations such as Simpson's paradox across Era A/Era B base-rate shifts or bull/bear drift effects on long-heavy models (`V12-H1-BS`) are **UNTESTED hypotheses**, not measured findings.
  - **Exact Scope of Conclusion:** Applies strictly to **`XAUUSD`**, **OHLC-derived features**, **`M1 / M5 / M15 / H1`** timeframes, **fixed `1.30x / 2.40x` ATR exit** (`BASELINE_EXIT_CONFIG`), and **`A / B0 / B / B_SHALLOW`** models only. Does NOT speak to other markets, other information sources, or slower multi-day trend-following.
- **Closure Archive Metadata (Tagged `research-closed-stage32`):**
  - **Cumulative Candidate Variants Evaluated:** `12` (`3` M1 + `9` M5/M15/H1).
  - **Locked Holdout Status:** **SEALED — never opened** (`data/holdout/XAUUSD_M1_holdout.parquet`, SHA-256 `6cfd7b8bec0f4defd440e23d11db92902955ea0b2922f77965817bfdaaf31183`, `holdout_access.log` does not exist).
  - **Research Parquet SHA-256:** `21fe8cdd217f7d25888ce2efff32de325a17b00abd1064c524b9c780ed7e0bde` (`data/research/XAUUSD_M1_research.parquet`).
  - **Frozen `ml_dragonfly/htf_features.py` SHA-256:** `dad1e67397b4129302e2d08efc1c4c048bcab82a00822ebbf45a830f28add18a`.
  - **Status:** Price-only OHLC research line **CLOSED**. No further variants run. See `docs/CLOSURE.md`.

---

### 8. Pre-Registration: Dragonfly Transformer Optimization + Standalone Test (`V13–V19`, 2026-12-15)
*Separate experiment line from the archived `research-closed-stage32` price-only OHLC line. Committed BEFORE any trainer code or model run.*

#### 8.1 Frozen Scope, Inputs, Hardware & Reproducibility
- **Timeframe:** **`M15`** ONLY (`54,080` resampled M15 bars from `data/research/XAUUSD_M1_research.parquet`, SHA-256 `21fe8cdd217f7d25888ce2efff32de325a17b00abd1064c524b9c780ed7e0bde`).
  - Walk-forward splits: `13` rolling folds (`6` Era A `2025-08..2026-01`, `7` Era B `2026-02..2026-08`), `12m train` (`med 23,577` bars) → `20`-bar purge (`5h >= 4h` horizon) → `3m val` (`med 5,916` bars) → `20`-bar purge → `1m test` (`med 1,932` bars).
  - Exit & cost model (identical to Stage 3.2 `M15`): `SL = 1.30x M15_ATR`, `TP = 2.40x M15_ATR`, `max_bars = 16`, DST-aware `$0.24 / $0.32` cost floor, `0.02 × M5_ATR` slippage (SL/TIME/FLAT pay slip; TP none), next-bar open entry, 1 position at a time.
- **Frozen Feature Modules & Input Shapes:**
  - **`V13–V17` (`F = 10`):** Frozen `ml_dragonfly/htf_features.py` (`B_SHALLOW_HTF_FEATURES`, SHA-256 `dad1e67397b4129302e2d08efc1c4c048bcab82a00822ebbf45a830f28add18a`). Input tensor shape: `(Batch, T, 10)` (`T = 64` or `32`). *(The M1 32-feature `features.py` does NOT apply on M15 because its rolling spans are M1-specific.)*
  - **`V18` (`F = 5`):** Frozen `ml_dragonfly/raw_ohlc_features.py` (`RAW_OHLC_FEATURES = [r_gap, r_ho, r_lo, r_co, log_vol_z]`, SHA-256 `b8a7228bd51c897797d8a741e49fe1ef07c1cce1a01c353b281df3c57ade523e`). Input tensor shape: `(Batch, 64, 5)`.
  - **Volume Confirmation:** Verified integer-valued (`min=1, p10=64, med=142, p90=408, max=15368, zeros=0`); Exness `XAUUSD` `/candles` `volume` is **broker tick volume** (quote counts per M1 bar, summed causally into M15 bars).
- **Compute Environment:** Local CPU — 11th Gen Intel Core `i5-1135G7 @ 2.40 GHz` (`4` cores / `8` threads), `15.70 GB` RAM, `CUDA = False`, Python `3.14.4`, PyTorch `2.15.0+cpu` (`float32`, deterministic seeding, resumable per fold/config/seed).
- **Additive Code Rule:** New standalone trainer/evaluator file (`ml_dragonfly/transformer_runner.py`); `DragonflyEnsemble` behavior, `ml_dragonfly/model.py`, `ml_dragonfly/htf_features.py`, `ml_dragonfly/raw_ohlc_features.py`, and existing M1 tests/checkpoints remain UNTOUCHED. All new files hashed and recorded.

#### 8.2 Pinned Loss, Auxiliary Weights & Training Protocol
- **Primary Loss (Option B):** Unweighted `BCEWithLogitsLoss` on `logits[:, 1]` vs independent `buy_labels` and `logits[:, 2]` vs independent `sell_labels` (`r_min = +0.5R`, calendar/partial-masked bars excluded):
  - `loss_cls = 0.5 * (bce_with_logits(logits[:, 1], y_buy) + bce_with_logits(logits[:, 2], y_sell))`
  - Probabilities scored as `p_buy = sigmoid(logits[:, 1])`, `p_sell = sigmoid(logits[:, 2])` (exact 1:1 target parity with `B0` and `B_SHALLOW`, zero layer changes to `DragonflyTransformer`).
- **Pinned Auxiliary Loss Weights:**
  - `pred_loss_weight = 0.15` (`0.15 * F.mse_loss(out["pred_next"], xb[:, 1:, :])`)
  - `abort_loss_weight = 0.0` (disabled instead of re-parameterizing `fast_abort_head`, since baseline exits never use `expected_bars`)
  - Total training loss: `loss = loss_cls + 0.15 * pred_loss`
- **Optimizer & Early Stopping:** `AdamW`, `lr = 1e-3` with `CosineAnnealingLR(T_max=20, eta_min=1e-5)`, `batch_size = 256`, `grad_clip = 1.0`, `max_epochs = 20`, **early stopping on validation `loss_cls` (`patience = 4`)** restoring best-validation weights. Scaler (`mean/std`) fit strictly on finite, unmasked `train` rows only.
- **Seeds:** Every configuration averaged across **`3` fixed recorded seeds `[42, 137, 2026]`** (per-seed and 3-seed-averaged metrics logged).

#### 8.3 Fixed Variant Budget (`12 + 7 = 19` Cumulative Variants)
- Prior archived cumulative variants: **`12`** (`V1–V12`).
- New line variants: **`6`** standalone Transformer configs (`V13–V18`) + **`1`** extra blend variant (`V19`) = **`7`** → **Cumulative family size `M_cum = 19`**.
- **Confounding Disclosure:** `V14–V17` intentionally vary multiple settings at once (model size, dropout, weight decay, window length) within the 6-config budget, so any difference between `V14–V17` **cannot be attributed to a single hyperparameter**.

| Variant | Name | Size (`d, L, ff`) | Params | Dropout | Weight Decay | Window `T` | Input (`F`) |
|---:|:---|:---|---:|---:|---:|---:|:---|
| `V13` | `TF-C1-Base` | Current (`48, 2, 96`) | `50,528` | `0.15` | `1e-3` | `64` (`16h`) | `htf_features` (`10`) |
| `V14` | `TF-C2-Reg` | Current (`48, 2, 96`) | `50,528` | `0.30` | `1e-2` | `64` (`16h`) | `htf_features` (`10`) |
| `V15` | `TF-C3-Win32` | Current (`48, 2, 96`) | `50,528` | `0.25` | `1e-2` | `32` (`8h`) | `htf_features` (`10`) |
| `V16` | `TF-C4-Large` | Larger (`64, 3, 128`) | `121,280` | `0.25` | `1e-2` | `64` (`16h`) | `htf_features` (`10`) |
| `V17` | `TF-C5-LargeW32` | Larger (`64, 3, 128`) | `121,280` | `0.30` | `1e-2` | `32` (`8h`) | `htf_features` (`10`) |
| `V18` | `TF-C6-RawOHLC` | Current (`48, 2, 96`) | `49,563` | `0.25` | `1e-2` | `64` (`16h`) | `raw_ohlc_features` (`5`) |
| `V19` | `TF-Blend-15-85` | Val-selected (`V13–V18`) + `B_SHALLOW` | — | — | — | Same as winner | `0.15 * p_TF + 0.85 * p_LGB` (55%/purge/45% leak-free split; runs ONLY if Gate passes) |

#### 8.4 Cheap 4-Fold Stage Gate, Power & Stop Rule
- **Pre-fixed 4 Gate Folds:** Era A (`2025-09`, `2025-12`) + Era B (`2026-03`, `2026-06`) — **`6,504`** eligible M15 bars across **`105`** distinct UTC calendar days (`buy_pos_rate = 0.321`, `sell_pos_rate = 0.335`).
- **Pre-Measured Gate Power (`MDE_AUC_80`, `α = 0.005` one-sided, `80%` power, `z = 3.4175`):**
  - Uncorrelated score lower bound: `boot_SE ≈ 0.0076–0.0077` → **`MDE_AUC_80 ≈ 0.526`** (`+0.026`).
  - Autocorrelated M15 score (`AR(1) φ = 0.85`): `boot_SE ≈ 0.0157–0.0161` → **`MDE_AUC_80 ≈ 0.554`** (`+0.054`).
  - Each config's actual measured `boot_SE` and `MDE_AUC_80` will also be reported from its own `10,000`-resample calendar-day block bootstrap.
- **Single-Sentence Gate Pass Rule:** **The 4-fold Stage Gate passes if at least one configuration (`V13–V18`) has a Combined AUC 99% lower bound (`0.5`th percentile) `> 0.50` on BUY or SELL, Era B point AUC `> 0.50` on that side, and a positive Combined top-decile net-R lift on that side; otherwise STOP and label `"no signal detectable at gate power"`.**
- **Winner Selection:** If multiple configs pass the Gate, select the single advancing config strictly by highest **validation-only** mean ROC-AUC across the 4 gate folds (never test-fold AUC).

#### 8.5 Full 13-Fold Test (ONLY If Gate Passes) & Paired Comparisons
- **Adjusted Multiple-Testing Percentile (`M_cum = 19`):** One-sided FWER `0.05 / 19 = 0.00263` → **`0.263`th percentile** (`np.percentile(boot, 0.263)`) over **`20,000`** calendar-day block-bootstrap resamples (`Z_MDE = 3.6321`).
- **EDGE Pooling (Combined ONLY):** Passes `EDGE` iff:
  1. `N_combined >= 300` AND `N_EraB >= 75`;
  2. **Combined** `0.263`th percentile lower bound `> 0.0` at `1.0x` fill costs;
  3. **Combined** point estimate `> 0.0` at `1.5x` fill costs;
  4. **Era B** point estimate `> 0.0` at `1.0x` fill costs (Era A and Era B both reported separately); AND
  5. **Optional-Stopping Guard (9 Non-Gate Folds Alone):** Point estimate `> 0.0` at BOTH `1.0x` and `1.5x` fill costs on the **9 non-gate folds alone**.
- **Paired Comparison vs `V8-M15-B0` and `V9-M15-BS`:** Deterministically reuse the exact Stage 3.2 `V8`/`V9` M15 definitions on verified-identical 13 folds (cross-checked bit-for-bit against `docs/phase3_stage32_variants.json`). Compute calendar-day matched paired differences (`Δ Exp R`, `Δ AUC`) via `20,000` paired block-bootstrap resamples. Keep the Transformer (standalone or `V19` blend) **ONLY if** it improves results over both `B0` and `B_SHALLOW` in **both Era A and Era B**.

#### 8.6 Circuit Breaker & Execution Order
- **Runtime Circuit Breaker:** Before launching the 4-fold Gate, time **ONE** full M15 fold (`2025-09`, `V13 / TF-C1-Base`, seed `42`). Estimate = `6.2 min/fold` (`1.5x` ceiling = **`9.3 min`**). If measured wall time exceeds `9.3 min`, **STOP immediately and report**.
- **Locked Holdout:** `data/holdout/` remains **SEALED** (`holdout_access.log` does not exist). Forbidden files (`trading_engine/risk.py`, `trading_engine/brokers/exness.py`, `.env`) remain untouched.
- **Additive Code & Test Hashes (Commit 2, separate from pre-registration commit `a4cde38`):**
  - `ml_dragonfly/transformer_runner.py`: SHA-256 `b7d54cebb41dc5410e92d819d7d6ec0ae0da8a3827d5ee0f588c4a1b202c1741`
  - `tests/test_transformer_line.py`: SHA-256 `f0ccd31f605cf4a8bd34c89164ecff46ac4ee0bebac5dbaf9c7c1075606a5c85`
  - `pytest -q`: `98 passed in 32.70s` (all 93 existing + 5 new Transformer causality/parity/determinism tests); `--mode smoke`: `PASS` (`2.93s`).

#### 8.7 Logged Runs & Stage Gate Stop Decision (`docs/phase4_transformer_gate.json`, 2026-12-16)
- **One-Fold Circuit Breaker (`--mode time-one-fold`, `V13`, `2025-09`, `seed=42`):** **PASS** — `222.5s` (`3.71 min`, `6` epochs, `best_epoch=2`, `37.08 s/epoch`), well under `372s` estimate and `558s` (`1.5x`) ceiling.
- **4-Fold Stage Gate (`2025-09, 2025-12, 2026-03, 2026-06`; `6,504` eligible M15 bars, `105` calendar days; `3` seeds `[42, 137, 2026]` averaged; `10,000`-resample calendar-day block bootstrap):**
  - **AUC intervals excluding `0.50` at 99% CI:** **`0 / 36`** (`0.36` expected by chance).
  - **Top-decile net-R lift intervals with 99% lower bound `> 0.0`:** **`0 / 36`**.
  - **Configs passing Gate:** **`0 / 6`** (`[]`).
  - **Measured Combined Gate Power (`MDE_AUC_80`, `z=3.4175`):** `0.553–0.571` (`boot_SE = 0.0155–0.0209`).
  - **Overall Decision:** **`STOP_NO_SIGNAL_DETECTABLE_AT_GATE_POWER`** — Full 13-fold test and `V19` (`0.15/0.85` blend) **NOT RUN** per pre-registered stop rule.
  - **Statistical & Interpretation Clarifications (Permanent Record):**
    - **Gate conclusion:** **"No signal detectable at gate power (`MDE_AUC_80 ≈ 0.553–0.571`), not proven zero."**
    - **Cumulative candidate variants evaluated across all lines:** **`18`** (`12` archived Stage 3.1/3.2 + `6` standalone Transformer `V13–V18`; `V19` not run).
    - **Non-independence note:** The six standalone Transformer configurations (`V13–V18`) share the same M15 research data, labels, and 4 gate folds, so their results are **not independent evidence**.
    - **Untested hypotheses:** Any post-hoc explanation of the observed Combined `SELL AUC ≈ 0.52–0.53` across `V13–V17` (while Era B SELL AUC was `0.48–0.51` and all 99% CIs included `0.50`) is **UNTESTED**, not a verified finding.

| Variant | Name | Val AUC (4f×3s) | Comb BUY AUC `[99% CI]` (`MDE_80`) | Comb SELL AUC `[99% CI]` (`MDE_80`) | Era B BUY / SELL AUC | Comb BUY / SELL Lift R `[99% CI]` | Verdict |
|:---|:---|---:|:---|:---|:---|:---|:---|
| `V13` | `TF-C1-Base` | `0.5105` | `0.5079` `[0.458, 0.560]` (`0.568`) | `0.5294` `[0.473, 0.582]` (`0.571`) | `0.5116 / 0.4816` | `+0.156 [-0.147,+0.437]` / `-0.021 [-0.309,+0.294]` | `NO_SIGNAL_AT_GATE_POWER` |
| `V14` | `TF-C2-Reg` | `0.5104` | `0.5116` `[0.461, 0.564]` (`0.568`) | `0.5322` `[0.475, 0.584]` (`0.571`) | `0.5128 / 0.4827` | `+0.161 [-0.153,+0.455]` / `-0.043 [-0.324,+0.262]` | `NO_SIGNAL_AT_GATE_POWER` |
| `V15` | `TF-C3-Win32` | `0.5126` | `0.4979` `[0.452, 0.542]` (`0.560`) | `0.5192` `[0.466, 0.571]` (`0.570`) | `0.4968 / 0.4957` | `+0.059 [-0.150,+0.273]` / `-0.015 [-0.333,+0.282]` | `NO_SIGNAL_AT_GATE_POWER` |
| `V16` | `TF-C4-Large` | `0.5123` | `0.4988` `[0.450, 0.549]` (`0.566`) | `0.5176` `[0.463, 0.570]` (`0.571`) | `0.5096 / 0.4896` | `+0.146 [-0.198,+0.483]` / `+0.053 [-0.229,+0.364]` | `NO_SIGNAL_AT_GATE_POWER` |
| `V17` | `TF-C5-LargeW32` | `0.5135` | `0.5055` `[0.460, 0.551]` (`0.561`) | `0.5325` `[0.477, 0.585]` (`0.571`) | `0.4933 / 0.5055` | `+0.114 [-0.142,+0.404]` / `-0.025 [-0.342,+0.286]` | `NO_SIGNAL_AT_GATE_POWER` |
| `V18` | `TF-C6-RawOHLC` | `0.5092` | `0.4734` `[0.435, 0.516]` (`0.553`) | `0.4980` `[0.451, 0.546]` (`0.563`) | `0.4708 / 0.4579` | `-0.036 [-0.238,+0.191]` / `-0.141 [-0.418,+0.152]` | `NO_SIGNAL_AT_GATE_POWER` |

- **Status (Tagged `research-closed-transformer-gate`):** **Transformer optimization + standalone line CLOSED at Stage Gate** (`"No signal detectable at gate power (MDE_AUC_80 ~0.553-0.571), not proven zero."`). Cumulative variants = `18` (`V19` not run). `data/holdout/` remains **SEALED** (`holdout_access.log` does not exist). See `docs/CLOSURE.md`.
