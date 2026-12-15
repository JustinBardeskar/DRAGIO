"""LangGraph AI Agent routes — exposes graph topology, execution traces, and advice runs."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from backend.dependencies import AppContext
from trading_engine.brokers import ExnessApiError


class RunAdviceRequest(BaseModel):
    instrument: str | None = None
    timeframe: str | None = None
    news_headlines: list[str] = Field(default_factory=list)


def build_agent_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(tags=["LangGraph AI Agent"])

    @router.get("/agent/graph")
    def get_agent_graph() -> dict[str, Any]:
        """Return live LangGraph 6-node topology, Gemini status, and Mermaid diagram."""
        topology = ctx.advisor.get_topology()
        return {
            "framework": "LangGraph",
            "provider": ctx.advisor.effective_provider,
            "gemini_configured": ctx.settings.gemini_configured,
            "gemini_model": ctx.settings.gemini_model,
            "htf_timeframe": ctx.settings.htf_timeframe,
            "risk_band_pct": {
                "min": ctx.settings.min_risk_per_trade_pct,
                "base": ctx.settings.risk_per_trade_pct,
                "max": ctx.settings.max_risk_per_trade_pct,
            },
            "advice_expiry_minutes": ctx.advisor.advice_expiry_minutes,
            "agents": [
                {
                    "id": "htf_analysis",
                    "name": f"1H Higher-Timeframe ({ctx.settings.htf_timeframe})",
                    "file": "ai_agent/agents/htf_analysis.py",
                    "role": "Analyzes 1-hour EMA 9/21/50, H1 Heikin Ashi & RSI to set macro trend direction.",
                },
                {
                    "id": "news_filter",
                    "name": "Live Gold/BTC Macro News",
                    "file": "ai_agent/agents/news_filter.py",
                    "role": "Scans live Gold & BTC macro catalysts via Gemini Search and vetoes high-impact shocks.",
                },
                {
                    "id": "trade_review",
                    "name": "Trade Review Agent",
                    "file": "ai_agent/agents/trade_review.py",
                    "role": "Reviews recent closed trade P&Ls and scales down on losing streaks.",
                },
                {
                    "id": "bull_bear_debate",
                    "name": "Bull vs. Bear Debate",
                    "file": "ai_agent/agents/bull_bear_debate.py",
                    "role": "Debates BOTH long & short theses (0–100% conviction) across H1, M15, VWAP, sweeps & divergence.",
                },
                {
                    "id": "logical_brain",
                    "name": "Logical Trade Brain",
                    "file": "ai_agent/agents/logical_brain.py",
                    "role": "Evaluates DragonflyNet strikes (HTF confluence, spread, memory) -> APPROVE/REDUCE/REJECT.",
                },
                {
                    "id": "capital_risk",
                    "name": "Dynamic Capital Risk",
                    "file": "ai_agent/agents/capital_risk.py",
                    "role": "Sizes dynamic risk % (0.5%–2.0%) from live capital tier, drawdown, H1 alignment & conviction.",
                },
                {
                    "id": "synthesize_advice",
                    "name": "Conservative Synthesizer",
                    "file": "ai_agent/agents/synthesizer.py",
                    "role": "Combines all nodes into bounded ALLOW, REDUCE, or BLOCK with final risk %.",
                },
            ],
            "topology": topology,
        }

    @router.get("/advice")
    def get_latest_advice(instrument: str | None = None) -> dict[str, Any]:
        sym = (instrument or ctx.settings.symbol).strip().upper()
        advice = ctx.store.get_latest_advice(sym)
        trace = ctx.advisor.get_last_trace(sym)
        if advice is None:
            return {"instrument": sym, "advice": None, "is_stale": True, "step_trace": trace}
        return {
            "instrument": sym,
            "advice": advice.model_dump(mode="json"),
            "is_stale": advice.is_stale(),
            "step_trace": trace,
        }

    @router.get("/advice/history")
    def list_advice_history(
        instrument: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=200),
    ) -> dict[str, Any]:
        sym = instrument.strip().upper() if instrument else None
        items = ctx.store.list_advice(instrument=sym, limit=limit)
        return {
            "count": len(items),
            "items": [
                {
                    **item.model_dump(mode="json"),
                    "is_stale": item.is_stale(),
                }
                for item in items
            ],
        }

    @router.post("/advice/run")
    async def run_advice(body: RunAdviceRequest | None = None) -> dict[str, Any]:
        """Run the 6-node LangGraph advisory workflow with live Exness M1 + H1 candles & capital."""
        req = body or RunAdviceRequest()
        sym = (req.instrument or ctx.settings.symbol).strip().upper()
        tf = (req.timeframe or ctx.settings.timeframe).strip().upper()

        recent_closes: list[float] = []
        h1_dicts: list[dict[str, Any]] = []
        acct_balance = ctx.settings.paper_initial_balance
        acct_equity = acct_balance

        if ctx.settings.exness_configured:
            try:
                adapter = ctx.get_exness_adapter()
                candles = await adapter.get_candles(sym, tf, count=20)
                recent_closes = [c.close for c in candles if c.is_closed]
            except (ExnessApiError, ValueError, FileNotFoundError):
                recent_closes = []

            try:
                adapter = ctx.get_exness_adapter()
                h1_candles = await adapter.get_candles(sym, ctx.settings.htf_timeframe, count=60)
                h1_dicts = [
                    {
                        "open_time": c.open_time.isoformat(),
                        "open": c.open,
                        "high": c.high,
                        "low": c.low,
                        "close": c.close,
                    }
                    for c in h1_candles
                    if c.is_closed
                ]
            except (ExnessApiError, ValueError, FileNotFoundError):
                h1_dicts = []

            try:
                adapter = ctx.get_exness_adapter()
                snap = await adapter.get_trading_snapshot()
                acct_balance, acct_equity = ctx.extract_balance_equity(snap, acct_balance)
            except (ExnessApiError, ValueError, FileNotFoundError):
                pass

        saved = await asyncio.to_thread(
            ctx.advisor.run_once,
            instrument=sym,
            timeframe=tf,
            recent_closes=recent_closes,
            h1_candles=h1_dicts,
            news_headlines=req.news_headlines,
            account_balance=acct_balance,
            account_equity=acct_equity,
            enable_gemini_summary=True,
        )
        return {
            "advice": saved.model_dump(mode="json"),
            "is_stale": saved.is_stale(),
            "candles_analyzed": len(recent_closes),
            "h1_candles_analyzed": len(h1_dicts),
            "account_balance": acct_balance,
            "step_trace": ctx.advisor.get_last_trace(sym),
        }

    return router
