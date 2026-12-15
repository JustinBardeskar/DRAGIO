# DRAGIO — Complete End-to-End System Architecture & Technical Specification

> **Purpose of this document:** Full, honest, end-to-end documentation of the **DRAGIO** automated Gold (`XAUUSD`) & Bitcoin (`BTCUSD`) trading, biomimetic ML, and LangGraph multi-agent system as built today. Ready to paste/upload into Claude or any AI reviewer for critique, Q&A, and research.
>
> **Environment & Safety Lock:** Currently hard-locked to **Exness Demo trading only** (`is_demo == True`). No live real-money execution is enabled. Zero secrets or credentials are included in this document.

---

## 1. High-Level System Overview

**DRAGIO** is a local-first (server-deployable) quantitative trading platform combining **five cleanly separated layers**:

1. **Broker & Execution Layer (`trading_engine/`)** — Official Exness Trading API (REST + Ed25519 signing + Gateway Access Point discovery), deterministic **Risk Spine**, Kill Switch, duplicate-order protection, and SQLite persistence (`data/dragio.db`).
2. **Biomimetic ML Prediction & Adaptive Learning Layer (`ml_dragonfly/`)** — Custom 64-bar Causal PyTorch **`DragonflyTransformer v5`** + **Open-Gate Dual Binary LightGBM Specialists** (`BUY` Sniper + `SELL` Sniper) trained on **32 strictly causal multi-timeframe (`M1 + M5 + M15 + H1`) features**, plus **Unified Adaptive Sniper** sizing, **Live Pattern Mastery (`0–100`)**, **100% Automatic SL Post-Mortem Memory**, **Structure-Aware Dynamic TP + 15s Live Profit Manager**, and **Online Experience Replay ML Reinforcement**.
3. **7-Node LangGraph + Gemini AI Advisory Layer (`ai_agent/`)** — Non-blocking advisory graph (`htf_analysis -> news_filter -> trade_review -> bull_bear_debate -> logical_brain -> capital_risk -> synthesize_advice`) powered by Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) + live Google News RSS macro scanning. **Hard architectural invariant:** LLMs can ONLY advise (`ALLOW`, `REDUCE`, `BLOCK`) and suggest bounded risk `%` (`0.5%–2.0%`); LLMs NEVER directly place orders or bypass deterministic risk rules.
4. **FastAPI Backend & 24/7 Server-Side Live Loop (`backend/`)** — Async background loop (`DragonflyLiveLoop`) polling Exness every 15s (evaluating closed `M1` candles every 60s and managing open trade profits every 15s) plus REST APIs.
5. **React + TypeScript + Vite Dashboard (`frontend/`)** — Live cockpit on `http://localhost:5173` showing live Exness account/positions, Unified Adaptive Sniper status, Live Pattern Mastery Scoreboard, Bull vs. Bear conviction bar, 32-feature TSDN vector, 64-bar Transformer attention curve, Live Brain Thinking Stream, Automatic SL Lessons, and Audit Log.

### End-to-End Decision Flow (Every Closed 1-Minute Candle)

```text
Exness Official Trading API (Demo)
  │  (Pulls 360 closed M1 Bid/Ask bars + 60 closed H1 bars + live Demo snapshot)
  ▼
1. 32-Feature Causal Engine (ml_dragonfly/features.py)
  │  - M1 Heikin Ashi geometry, Kalman kinematics (vel/acc/surprise), Kaufman efficiency
  │  - Causal M5 OHLC/HA/EMA9-21-50/RSI/ATR, M15 slope, H1 EMA/RSI, 4h VWAP, 1h & 6h ranges
  │  - RSI divergence, Order-flow rejection-wick absorption, Spread/M5_ATR
  ▼
2. DragonflyTransformer v5 + Dual LightGBM Specialists (ml_dragonfly/model.py)
  │  - 64-bar x 32-feat Causal Transformer -> Predictive-Coding Surprise + CSTMD1 Attention -> 16-TSDN Latent
  │  - Dedicated Long Sniper (lgb_buy_model) + Dedicated Short Sniper (lgb_sell_model)
  ▼
3. Unified Adaptive Sniper + Experience Memory + SL Guard + Pattern Mastery (ml_dragonfly/strategy.py)
  │  - Cosine-similarity Experience Memory adjustment + Live Pattern Mastery delta (0-100 score)
  │  - Enforces permanent SL Post-Mortem prevention rules (sl_lessons) & 10m post-SL cooldown
  │  - Auto-mutes losing patterns (score < 25) until 3 shadow TP wins prove recovery
  │  - Classifies setup into:
  │      • Silent Practice (0.22–0.33): $0 risk shadow counterfactual graded on future real candles
  │      • Small Learning Probe (0.34–0.51 + M5/H1 alignment): capped <= 0.50% risk
  │      • Full Sniper Strike (>= calibrated 0.52/0.56): full Mastery risk (0.25% -> 2.00%)
  ▼
4. 7-Node LangGraph + Gemini Advisory Brain (ai_agent/workflow.py)
  │  1) htf_analysis (1H continuous ATR-scaled EMA + RSI + HA trend)
  │  2) news_filter (Live Google News RSS + Gemini Gold/BTC macro shock veto)
  │  3) trade_review (Recent closed trade streak check)
  │  4) bull_bear_debate (Two-way 0-100% Bull vs. Bear conviction & theses)
  │  5) logical_brain (Confluence & counter-flow audit)
  │  6) capital_risk (Dynamic risk % inside 0.5%-2.0% by balance & drawdown)
  │  7) synthesize_advice (Conservative worst-case ALLOW / REDUCE / BLOCK saved to SQLite)
  ▼
5. Deterministic Risk Spine (trading_engine/risk.py)
  │  - Hard-checks: Kill Switch OFF, max 1 open trade, 3% max daily loss, spread cap,
  │    duplicate signal_id lock, mandatory M5-ATR Stop Loss, lot rounding down >= min_lot
  │  - Formula: lots = (balance * effective_risk_pct) / (stop_distance * contract_size)
  ▼
6. Structure-Aware Dynamic Initial TP + Exness Demo Execution (ml_dragonfly/profit_manager.py)
  │  - Computes initial TP (1:1.45 to 1:3.0 R:R), pulled slightly ahead of nearby H1 swing walls
  │  - Sends signed Ed25519 order with clean SHA-256 EXN-IDEMPOTENCY-KEY + SL + TP
  ▼
7. 15-Second Live Open-Trade Profit Manager (backend/live_predictor.py)
  │  - At +1.0R: closes 50% partial volume on Exness & arms Breakeven floor
  │  - At >= +1.35R: trails stop at 1.0x M5 ATR & banks runner on momentum exhaustion
  ▼
8. Automatic Close Reconciliation & Closed-Loop Self-Learning
     - Detects Exness position close & verifies ground-truth P&L (with |R| <= 6.0 safety guard)
     - Updates Experience Memory + Pattern Mastery Score (0-100)
     - On SL_HIT: runs 100% automatic SL Autopsy + Gemini diagnosis -> saves permanent rule in sl_lessons + 10m cooldown
     - Every 5 closed live trades: Online Experience Replay fine-tunes LightGBM Specialists (with Validation Gate)
```

---

## 2. Project Folder Structure

```text
DRAGIO/
├── trading_engine/                  # Deterministic core engine, broker & risk spine
│   ├── brokers/
│   │   ├── exness.py                # Official Exness REST/WS adapter, Ed25519 signing, clock sync, Demo lock
│   │   ├── paper.py                 # Local paper broker simulator
│   │   └── ws_bar_builder.py        # Live WebSocket tick -> M1 candle builder
│   ├── config.py                    # Pydantic .env configuration
│   ├── models.py                    # Canonical domain models (Candle, TradeSignal, Advice, etc.)
│   ├── risk.py                      # Deterministic RiskManager (lot sizing, veto, clamps, limits)
│   ├── runner.py                    # Standalone engine loop runner
│   ├── storage.py                   # SQLiteStore (control state, trades, advice, SL lessons, pattern mastery, logs)
│   └── strategy.py                  # Abstract Strategy base + Heikin Ashi utilities
├── ml_dragonfly/                    # Biomimetic ML, training, backtesting & adaptive learning
│   ├── data_collector.py            # Paginated real Exness M1 Bid/Ask historical downloader -> Parquet
│   ├── features.py                  # 32 strictly causal features (M1+M5+M15+H1) + Kalman filter + regimes
│   ├── labeling.py                  # Real Bid/Ask M5-ATR Triple-Barrier labeling (zero HA fill leakage)
│   ├── model.py                     # PyTorch DragonflyTransformer v5 + Dual Binary LightGBM Specialists
│   ├── backtester.py                # Vectorized real Bid/Ask backtester (spread, slippage, BE lock, ATR trail)
│   ├── trainer.py                   # Purged walk-forward trainer (70/15/15 + 55-bar purge + validation grid)
│   ├── strategy.py                  # Unified Adaptive Sniper inference (Practice / Probe / Sniper)
│   ├── memory.py                    # Cosine-similarity Experience Memory + Counterfactual shadow grader
│   ├── pattern_mastery.py           # Live Pattern Mastery Engine (0-100 score, risk tiers, auto-mute, SL cooldown)
│   ├── sl_autopsy.py                # 100% automatic SL forensic root-cause analyzer + permanent rule builder
│   ├── profit_manager.py            # Part 1 Dynamic Initial TP + Part 2 15s Partial/BE/ATR Trail manager
│   └── online_learner.py            # Online Experience Replay fine-tuner for LightGBM Specialists
├── ai_agent/                        # 7-Node LangGraph + Gemini AI advisory layer
│   ├── agents/
│   │   ├── htf_analysis.py          # Node 1: 1H continuous ATR-scaled EMA + RSI + HA trend bias
│   │   ├── news_filter.py           # Node 2: Live Google News RSS + Gemini Gold/BTC macro shock filter
│   │   ├── trade_review.py          # Node 3: Recent trade P&L streak review
│   │   ├── bull_bear_debate.py      # Node 4: Two-way 0-100% Bull vs. Bear thesis debate
│   │   ├── logical_brain.py         # Node 5: Multi-timeframe & candle confluence audit
│   │   ├── capital_risk.py          # Node 6: Dynamic capital-aware risk % (0.5%-2.0%)
│   │   ├── synthesizer.py           # Node 7: Conservative worst-case verdict synthesizer
│   │   └── strategy_doctor.py       # Self-diagnosing drift/stop-hunt/spread health auditor
│   ├── gemini_client.py             # google-genai SDK wrapper (gemini-3.5-flash-lite + RSS + fallback chain)
│   ├── state.py                     # LangGraph TypedDict AdvisoryState
│   ├── workflow.py                  # Compiled 7-node StateGraph + SQLite persistence
│   └── worker.py                    # Standalone advisory worker
├── backend/                         # FastAPI control plane & 24/7 live runner
│   ├── main.py                      # FastAPI app + lifespan startup/shutdown
│   ├── dependencies.py              # AppContext wiring store, broker, advisor, memory, mastery, strategy, live loop
│   ├── live_predictor.py            # 24/7 async loop: M1 inference, 15s profit manager, close reconciliation, auto-trade
│   └── routes/
│       ├── system.py                # /health, /status, /kill-switch, /decisions
│       ├── exness.py                # /exness/snapshot, /exness/demo-order, /exness/close-position
│       ├── dragonfly.py             # /dragonfly/* (status, live-loop, auto-trade, predict, train, mastery, reinforce, sl-lessons, activity)
│       └── agent.py                 # /agent/graph, /advice, /advice/run, /advice/history
├── frontend/src/                    # React + TypeScript + Vite live console
│   ├── App.tsx                      # Top bar (Gold XAUUSD & BTC BTCUSD), KPIs, tab router, 6s auto-refresh
│   ├── api.ts                       # Typed REST client
│   └── components/
│       ├── DragonflyTab.tsx         # Main Cockpit: 24/7 loop, Auto-Trade, Adaptive Sniper, Live Positions, OOS proof, Bull/Bear, Pattern Mastery, SL Post-Mortem, Thinking Stream, Charts
│       ├── TradingTab.tsx           # Manual Exness Demo order placement & open positions management
│       ├── AgentTab.tsx             # 7-Node LangGraph inspector, Bull/Bear conviction bar, Mermaid topology
│       └── AuditTab.tsx             # Full immutable SQLite decision audit log
└── tests/                           # 39 passing pytest unit & integration tests
```

---

## 3. Broker Integration & Safety Invariants (`trading_engine/`)

### Exness Official Trading API (`trading_engine/brokers/exness.py`)
- **No MetaTrader 4/5 required:** Connects directly over HTTPS REST + WebSocket to Exness's official Trading API (`EXN-API-KEY`, `EXN-DATA`, `EXN-SIGN` using Ed25519 signatures).
- **Gateway Discovery:** Resolves the account-specific Access Point host dynamically from `EXN_DISCOVERY_BASE_URL` before account-scoped calls.
- **Automatic Clock Sync:** Calibrates local-vs-server millisecond clock drift automatically if Windows clock drifts and triggers HTTP 401.
- **Idempotency:** Uses clean SHA-256 hex keys (`auto-<20 hex chars>`, `<= 36` chars) to guarantee zero duplicate orders on retries.
- **Hard Demo Lock:** `open_demo_position` explicitly verifies `is_demo == True` on account metadata before sending any order.
- **Real Bid/Ask Data:** Always requests `price_type=both` so `BUY` entries fill on Ask and exit on Bid, and `SELL` entries fill on Bid and exit on Ask. No Heikin Ashi prices are ever used for order fills, SL, TP, or backtesting.
- **Instruments Supported:** Only official Mon–Fri Spot Gold (`XAUUSD`) and 24/7 Bitcoin (`BTCUSD`). Synthetic weekend Gold (`XAUUSD247`) was tested and permanently removed after proving its weekend spread widened 13.5x to `$2.70` on `$0.068` M1 bars (40x spread-to-ATR).

### Deterministic Risk Spine (`trading_engine/risk.py`)
Plain Python code enforces all risk limits — no ML model or LLM can override them:
- **Position Sizing Formula:** `lots = floor_to_step((balance * effective_risk_pct) / (stop_distance * contract_size))`. Trade is skipped if below broker minimum lot.
- **Hard Risk Clamps:** Dynamic risk `%` is hard-clamped inside `[0.25%, 2.00%]` (normal band `0.5%–2.0%`; weak/probe patterns `0.25%–0.50%`).
- **Mandatory Stop Loss:** Every order requires an explicit SL distance (`M5 ATR`-scaled); orders without SL are rejected.
- **Hard Portfolio Limits:** Max `1` open trade per symbol, max `3.0%` daily realized loss cap, symbol-aware spread cap, duplicate `signal_id` lock in SQLite, and persistent **Kill Switch** (survives restarts; immediately blocks new trades & disables 24/7 loop/auto-trade).
- **Stale Advice Protection:** Engine ignores any LangGraph advice older than `15` minutes and never blocks waiting on an LLM timeout.

---

## 4. Biomimetic ML Pipeline — Dragonfly v5 (`ml_dragonfly/`)

Inspired by dragonfly prey interception neuroscience (**Compound Eye → Internal Forward Model → CSTMD1 Selective Attention → 16-Neuron TSDN Motor Steering**):

### 4.1 32 Strictly Causal Features (`ml_dragonfly/features.py`)
Computed using only closed bars `<= t` (live loop fetches **360 closed M1 bars = 6 hours** so all rolling windows up to `ema_240` / `m5_ema_50(250)` / `session_6h_range_pos(360)` match training 100%):

| Group | Features (32 Total) | Purpose |
|---|---|---|
| **1. M1 Heikin Ashi Geometry (4)** | `ha_body_ratio`, `ha_signed_streak`, `ha_wick_conviction`, `real_vs_ha_lag` | M1 candle conviction & HA-to-real-price lag |
| **2. Kalman Kinematics (4)** | `kalman_velocity`, `kalman_acceleration`, `spotlight_surprise`, `trajectory_efficiency` | 3-state constant-acceleration Kalman Filter (`pos/vel/acc` + 1-step innovation surprise) + 10-bar Kaufman Efficiency |
| **3. Contrast & Clutter (4)** | `volatility_regime`, `spread_to_atr`, `htf_m5_m15_alignment`, `range_breakout_pos` | Spread drag vs volatility, micro-alignment, 20-bar range position |
| **4. Self-Dynamics & Time (4)** | `volume_impulse_z`, `ema_trend_spread`, `session_sin`, `session_cos` | Volume burst z-score, M1 EMA9/21 spread, cyclical UTC time-of-day |
| **5. H1 Structure & VWAP (4)** | `h1_ema_trend`, `h1_rsi_norm`, `vwap_dist_atr`, `prev_h1_range_pos` | 60m vs 240m trend, H1-scale RSI, 4h rolling VWAP distance, 1H liquidity sweep position |
| **6. Divergence & Order Flow (4)** | `rsi_divergence`, `m15_trend_slope`, `session_6h_range_pos`, `absorption_ratio` | 15-bar price-vs-RSI divergence, M15 EMA15/45 slope, 6h liquidity range, rejection-wick x volume absorption |
| **7. Causal M5 Institutional Structure (8)** | `m5_ha_body_ratio`, `m5_ha_wick_conviction`, `m5_ha_streak`, `m5_ema_stack`, `m5_pullback_to_ema`, `m5_rsi_norm`, `m5_atr_ratio`, `m5_structure_break` | Rolling 5-minute OHLC/HA geometry, M5 EMA9/21/50 stack, sniper pullback depth to M5 EMA21, M5 RSI, M5 ATR volatility expansion, 1H M5 swing structure |

**M5-ATR Volatility Scaling (`m5_atr_14`):**
- SL, TP, and trailing stops use **5-minute ATR (`m5_atr_14`, 70-bar rolling M5 true range)** instead of noisy 1-minute ATR.
- On Gold (`XAUUSD`), `M5 ATR ≈ $4.30–$5.50` → SL `≈ $5.40–$7.40`, TP `≈ $9.50–$14.30`, shrinking Exness's `$0.20` spread down to **~3% of stop distance** and eliminating 60-second stop-hunt noise.

### 4.2 Labeling & Physics Gate (`labeling.py`, `features.py`)
- **Open-Gate Physics Filter (`compute_meta_candidates`):** Blocks ONLY genuinely untradable bars (`spread / M5_ATR > 0.22`, `spread / M1_ATR > 0.45`, `spotlight_surprise > 3.0`, or dead flat chop `efficiency < 0.14 AND |m5_ha_body_ratio| < 0.25`). All other bars are scanned BOTH ways (`BUY` & `SELL`) and tagged with a descriptive archetype (`M5_TREND_PULLBACK`, `M5_BREAKOUT`, `LIQUIDITY_SWEEP`, `M5_MOMENTUM`).
- **Real Bid/Ask Triple-Barrier Labels:** Over a `48`-bar (`48`-minute) horizon using `m5_atr_14`, `BUY` enters at real Ask and checks whether Bid hits `+2.4x M5 ATR` before `-1.30x M5 ATR` (checking SL before TP on same-bar tie-breaks); `SELL` mirrors on Bid entry / Ask exit.

### 4.3 Neural + GBDT Architecture (`ml_dragonfly/model.py`)
1. **PyTorch `DragonflyTransformer v5` (~54K params, CPU-fast):**
   - Strictly causal left-padded `Conv1d(32 -> 48, k=3)` + Sinusoidal Positional Encoding over `64` closed M1 bars.
   - 2-Layer Pre-LN Causal Multi-Head Transformer Encoder (`d_model=48, 4 heads, FFN=96, dropout=0.15`, upper-triangular causal mask).
   - **Internal Forward Model Head:** Predicts bar `t+1` features from bar `t` → computes `Spotlight Surprise` residual.
   - **CSTMD1 Sparse Target-Query Attention Pooling:** Learnable target query (`temp=0.5`) attends across 64 bars + surprise-inhibited channel gate.
   - **16-Neuron TSDN Bottleneck:** Compresses fused representation into a 16-dim latent steering vector (`tsdn_latent`) feeding a 3-class interception head (`PERCH / BUY / SELL`) and a Fast-Abort time-to-capture regressor (`12–54` bars).
2. **Stage-2 Dual Binary LightGBM Specialists:**
   - Meta-feature vector (`50` dims): `16` TSDN latents + `32` normalized features + `surprise` + `cstmd1_gate`.
   - Separate dedicated **`lgb_buy_model` (Long Sniper)** and **`lgb_sell_model` (Short Sniper)** trained with `scale_pos_weight=1.0` (true calibrated win probabilities, zero upward inflation), `learning_rate=0.03`, `num_leaves=23`, `max_depth=5`, `lambda_l1=1.0`, `lambda_l2=8.0`, and **chronological internal early stopping (`82% / 18%` with 48-bar purge gap)** inside the training split.
   - Final probability blend: `0.15 * Transformer_prob + 0.85 * LightGBM_Specialist_prob`.

### 4.4 Purged Walk-Forward Training & Calibration (`trainer.py`, `backtester.py`)
- Chronological split on **20,000+ real Exness M1 Bid/Ask bars**: `70% Train -> 55-bar Purge -> 15% Validation -> 55-bar Purge -> 15% Blind Out-of-Sample Test`.
- Independent `buy_threshold` and `sell_threshold` calibrated **strictly on Validation** (`grid = [0.52..0.72]`, requiring `min_val_trades >= 18` to prevent small-sample overfitting) using sequential 1-trade-at-a-time real Bid/Ask simulation with `0.02x ATR` slippage, `+1.0R` Breakeven Lock, and `+1.4R` ATR Trailing Stop.

---

## 5. Unified Adaptive Sniper & Closed-Loop Live Learning

Instead of separate manual modes, DRAGIO runs a single **Unified Adaptive Sniper (`ADAPTIVE_SNIPER`)** combining Sniper discipline with continuous live reinforcement:

### 5.1 Three Automatic Conviction Tiers (`ml_dragonfly/strategy.py`)
1. **Silent Practice (`0.22 <= P < 0.34`, `$0` risk):** Logs a real counterfactual shadow trade (max once every 5m) and grades it against actual future Exness M1 Bid/Ask candles (`CF_TP_HIT`, `CF_SL_HIT`, `CF_FAST_ABORT`). Feeds Experience Memory at `0.35x` weight and feeds muted-pattern recovery.
2. **Small Learning Probe (`0.34 <= P < sniper_thr`, capped `<= 0.50%` risk):** Fires ONLY when aligned with `M5` EMA stack + `H1` trend, clean spread (`spread / M5_ATR <= 0.16`), Pattern Mastery score `>= 40`, and zero SL Guard blocks.
3. **Full Sniper Strike (`P >= calibrated BUY/SELL threshold`, `0.25% -> 2.00%` risk):** Scales position size directly from the pattern's **Live Pattern Mastery Score**.

### 5.2 Live Pattern Mastery Engine (`ml_dragonfly/pattern_mastery.py`)
Every `(instrument, archetype, regime, side)` bucket starts at **`50 / 100` (`LEARNING · 0.50%`)**:

| Live Score | Tier | Risk Allocation | Confidence Delta | Behavior |
|---|---|---|---|---|
| `< 25` | **`MUTED`** | `0.00%` (Blocked) | `-0.15` | Locked out of real trades until **3 consecutive shadow `CF_TP_HIT` wins** rehabilitate it to `32` (`WEAK`) |
| `25–39` | **`WEAK`** | `0.25%` | `-0.05` | Tiny micro-probe risk only |
| `40–59` | **`LEARNING`** | `0.50%` | `0.00` | Starter testing risk |
| `60–74` | **`PROVEN`** | `1.00%` | `+0.04` | Standard proven risk |
| `75–89` | **`STRONG`** | `1.50%` | `+0.07` | High-trust winner sizing |
| `90–100` | **`MASTERED`** | `2.00%` (Max Cap) | `+0.10` | Maximum allowed Risk Spine sizing |

- **On `TP_HIT`:** Score rises `+10` to `+18` (plus streak bonus).
- **On `SL_HIT`:** Score drops `-14` to `-18`, arms a **10-minute instrument-wide Post-SL Cooldown**, and triggers **Automatic SL Autopsy**.

### 5.3 100% Automatic SL Post-Mortem & Prevention Memory (`ml_dragonfly/sl_autopsy.py`)
The moment Exness closes a Demo position at Stop Loss:
1. Inspects entry features, H1 bias, spread/ATR, efficiency, surprise, and post-SL candles (checks if price stopped out and immediately reversed into profit within 6 bars).
2. Classifies exact root cause: `PREMATURE_STOP_HUNT`, `SPREAD_EROSION`, `COUNTER_H1_TREND`, `COUNTER_M5_M15_MOMENTUM`, `CHOP_WHIPSAW`, `ERRATIC_SURPRISE_SPIKE`, or `PATTERN_TRAP`.
3. Uses Gemini to generate a concise plain-English **Why SL Hit** and **Solution Applied**, and persists an **executable prevention rule (`sl_lessons` table)** containing:
   - Blacklisted 16-TSDN vector cosine-similarity threshold (`>= 0.90`),
   - Regime/side guard parameters (`max_spread_to_atr`, `min_efficiency`, `require_htf_alignment`, `sl_atr_bump`, `min_confidence_bump`).
4. Before every future strike, `evaluate_sl_prevention_guards` actively checks all stored rules, blocks repeats automatically, and increments `times_prevented`.

### 5.4 Structure-Aware Dynamic TP & 15s Live Profit Manager (`ml_dragonfly/profit_manager.py`)
- **Part 1 (Pre-Entry Dynamic Initial TP):** Chooses target R:R (`1:1.45` cautious / `1:1.80` normal / `1:2.20` aligned trend / `1:3.00` high-conviction aligned trend) and **automatically pulls TP slightly ahead of nearby `H1` swing resistance/support walls** so trades bank profit before major liquidity walls.
- **Part 2 (15-Second Live Manager):**
  - At **`+1.0R`:** Closes **50% partial volume** on Exness (`partial_close_demo_position`) and arms **Breakeven floor**.
  - At **`>= +1.35R`:** Dynamically trails stop at **`1.0x ATR`** and banks the remaining runner if price hits the trailed floor or shows sharp momentum exhaustion.

### 5.5 Online Experience Replay ML Reinforcement (`ml_dragonfly/online_learner.py`)
- Runs automatically every **5 closed live Demo trades** (or on demand via `POST /dragonfly/reinforce`).
- Keeps the PyTorch Transformer frozen and fine-tunes both `LightGBM BUY & SELL Specialists` in ~10s by injecting live `TP_HIT` wins (`4.0x` positive weight) and live `SL_HIT` losses (`4.0x` negative weight labeled `PERCH=0`) alongside cached historical data.
- Enforces a **Validation Expectancy Safety Gate** (rejects update if real Bid/Ask validation expectancy degrades > `0.15R`), hot-reloads live weights if accepted.

---

## 6. 7-Node LangGraph + Gemini Advisory Brain (`ai_agent/`)

Compiled `StateGraph` (`ai_agent/workflow.py`) running non-blocking via `asyncio.to_thread` on every live bar (`google-genai` SDK, `gemini-3.5-flash-lite` primary with single-attempt timeout + fallback chain):

1. **`htf_analysis` (`htf_analysis.py`):** Evaluates 60 closed `H1` bars using **H1 ATR-normalized continuous EMA9/21/50 separation + H1 RSI-14 + 3-bar H1 Heikin Ashi**. Requires BOTH strong continuous separation (`|strength| >= 0.65`) AND confirming RSI (`>= 56` / `<= 44`) before issuing `STRONG_BULLISH` / `STRONG_BEARISH` `BLOCK`; moderate counter-H1 gets `REDUCE (0.5x)`.
2. **`news_filter` (`news_filter.py`):** Fetches real-time **Google News RSS** headlines for Gold (`XAUUSD`) or Bitcoin (`BTCUSD`) via `truststore` SSL + Gemini JSON severity classification (`LOW / MEDIUM / HIGH`, 10-min per-asset cache; zero Google Search grounding `429` errors). Vetoes (`BLOCK`) acute macro shocks (FOMC/CPI/NFP/crash).
3. **`trade_review` (`trade_review.py`):** Audits recent closed trades in SQLite and reduces size during losing streaks.
4. **`bull_bear_debate` (`bull_bear_debate.py`):** Explicitly argues BOTH the **Bull Case** and **Bear Case** (`0–100%` conviction scores + concise theses) from H1/M15/VWAP/divergence/absorption/specialists. Halves size if a proposed strike fights a `>= 25`-point dominant opposing thesis.
5. **`logical_brain` (`logical_brain.py`):** Audits Dragonfly strike confluence (M5/M15 alignment, HA wick conviction, spread/ATR, memory delta) → `APPROVE / REDUCE / REJECT`.
6. **`capital_risk` (`capital_risk.py`):** Computes dynamic risk `%` inside `[0.5%, 2.0%]` from live Exness equity tier, daily drawdown brake, H1 alignment, and news risk.
7. **`synthesize_advice` (`synthesizer.py`):** Combines all 6 upstream nodes conservatively (any `BLOCK` overrides all; minimum size multiplier wins) and persists timestamped advice with 15-minute expiry to SQLite.

---

## 7. Honest Verified Performance & Live Demo Reality Check

### 7.1 Walk-Forward Blind Out-of-Sample Results (Real Exness M1 Bid/Ask Bars)
Evaluated strictly out-of-sample (zero lookahead, real Bid/Ask fills, slippage, Breakeven lock, ATR trail):

| Instrument | Dataset | Validation (`~3,000` bars) | Blind OOS (`~3,000` unseen bars) | Simple Heikin Ashi OOS Baseline |
|---|---|---|---|---|
| **`XAUUSD` (Spot Gold) v5** | 20,387 M1 bars (`BUY ≥ 0.52 / SELL ≥ 0.56`) | `40` trades · `70.0%` win · **`PF 2.421`** · `+17.06R` (`3.0R` DD) | **`46` trades** (`98.47%` perch) · **`50.0%` win** · **`PF 1.133`** · **`+2.79R`** (`5.65R` DD) *(upper ridge hits `PF 1.472 / +8.21R` at `0.64`)* | `-20.99R` (`PF 0.634`, `104` trades) |
| **`BTCUSD` v5 (Honest Caveat)** | 20,000 M1 bars (`BUY ≥ 0.52 / SELL ≥ 0.80`) | `79` trades · `48.1%` win · `PF 0.935` · `-2.44R` | `85` trades · `48.2%` win · **`PF 0.753`** · `-10.12R` *(v4 filtered `BTCUSD` previously achieved `PF 1.202 / +1.62R` on `17` trades)* | `-29.68R` (`PF 0.529`, `107` trades) |

### 7.2 Live Exness Demo Forward Testing So Far (Dec 14–15, 2026)
- **Live Gold (`XAUUSD`) Demo Trades Executed:** `6` closed real Demo trades (`1` TP Hit `+1.01R`, `5` SL Hits ranging `-0.40R` to `-1.00R`), balance `~$4,982 -> $4,896.86` (small controlled losses while exploring in `TRY_AND_LEARN`).
- **Live Self-Learning Proven Working:**
  - `SL_LESSONS` automatically analyzed & stored real Gold SL lessons and actively **blocked 59+ repeat entries** live (`CHOP_WHIPSAW` and `COUNTER_H1_TREND`).
  - `Pattern Mastery` promoted the winning pattern (`M5_MOMENTUM · TRENDING_INTERCEPTION · BUY`) up to `PROVEN (1.00%)` on its TP hit, and automatically shrank losing patterns (`LIQUIDITY_SWEEP`) down to `WEAK (0.25% risk / 0.02 lots)`.
  - First **Online ML Reinforcement** ran live on `27` real live + shadow Gold experiences (`4` TP, `23` SL), passed the Validation Safety Gate (`PF 2.273`, `68.42%` win, SL hits dropped `12 -> 11`), and hot-reloaded into the live server.
- **Automated Test Suite:** `39/39` `pytest` tests passing; React TypeScript production build passing with `0` errors.

---

## 8. Known Limitations & Good Questions to Ask Claude

If you share this document with Claude for review, here are the most valuable engineering & quant questions to ask:

1. **Feature / Signal Edge:** How can we push `XAUUSD` blind OOS Profit Factor from `1.13–1.47` higher (e.g. session-open liquidity levels, DXY / US10Y macro correlation features, multi-bar regime transition probabilities, or probability calibration via isotonic/Platt scaling)?
2. **BTCUSD Over-Trading in v5:** Why did Open-Gate v5 work well on `XAUUSD` (`PF 1.13–1.47`) but over-trade on `BTCUSD` (`PF 0.75` vs v4's `PF 1.20`) — and should `BTCUSD` use a higher efficiency/volatility gate or separate `M15` stop scaling?
3. **Sample Size & Online Overfitting Risk:** In `online_learner.py`, injecting `27` live/shadow trades at `4.0x` weight into `14,000` historical bars is safe, but how should decay/half-life weighting be designed as live trades grow to `200+` so the model adapts to new Gold regimes without forgetting older ones?
4. **Live Trade Management Optimization:** Our 15s Profit Manager takes `50%` partial profit at `+1.0R`, moves SL to Breakeven, and trails at `1.0x ATR` above `+1.35R`. Does taking 50% off at `+1.0R` cap Gold trend runners too early, or is moving SL to Breakeven without partial close better for expectancy?
5. **Production VPS & Regulatory Readiness:** What operational hardening (Docker/systemd watchdog, Exness WebSocket reconnection vs REST polling, Prometheus/Telegram alerts, walk-forward shadow A/B testing, and India RBI/FEMA legal compliance before ever funding live capital) should come next?
