# DRAGIO — Dragonfly Biomimetic ML, LangGraph Brain & Exness Demo

Clean, modular 5-layer trading system:

```text
DRAGIO/
├── ml_dragonfly/                 # 64-Bar Causal DragonflyTransformer + 16-TSDN + Experience Memory
│   ├── data_collector.py         # Paginated Exness M1 Bid/Ask downloader (BTCUSD, XAUUSD, XAUUSD247)
│   ├── features.py               # Online Kalman Filter, 16-TSDN Vector & Dynamic Regime Classifier
│   ├── labeling.py               # Real Bid/Ask Triple-Barrier labeling + Fast-Abort horizon
│   ├── model.py                  # PyTorch DragonflyTransformer (2L-4H Causal + CSTMD1 + 16-TSDN) + LightGBM
│   ├── memory.py                 # SQLite Experience Replay (TP boosts / SL dampens) + Counterfactuals
│   ├── trainer.py                # Purged Walk-Forward Trainer + Shadow Promotion Gate
│   ├── backtester.py             # Real Bid/Ask backtester with Fast-Abort exits
│   └── strategy.py               # Live M1 DragonflyStrategy
│
├── ai_agent/                     # Dedicated LangGraph Logical Brain & Self-Diagnosing Agents
│   ├── state.py, workflow.py, worker.py
│   └── agents/                   # market_bias, news_filter, trade_review, logical_brain, strategy_doctor, synthesizer
│
├── backend/                      # Dedicated FastAPI Backend (`python -m backend.main`)
│   ├── main.py, dependencies.py, live_predictor.py (24/7 server-side M1 prediction loop)
│   └── routes/                   # dragonfly.py, exness.py, agent.py, system.py
│
├── trading_engine/               # Deterministic Python Engine (no LLM in order path)
│   ├── config.py, models.py, storage.py, strategy.py, risk.py, runner.py
│   └── brokers/                  # exness.py (Ed25519 + clock sync + Demo-locked), paper.py, ws_bar_builder.py
│
├── frontend/                     # React + TypeScript + Vite Dashboard (`npm run dev` -> :5173)
│   └── src/                      # App.tsx, api.ts, components/{Dragonfly,Trading,Agent,Chart,Audit}Tab.tsx
│
└── tests/                        # Automated pytest suite (27 tests)
```

## Quick Run
```powershell
# 1. Start FastAPI Backend (http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m backend.main

# 2. Start React Frontend (http://localhost:5173)
cd frontend
npm run dev

# 3. Run Python Tests
.\.venv\Scripts\pytest.exe -v
```
