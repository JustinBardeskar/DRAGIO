"""Compiled LangGraph StateGraph, topology export, and AdvisoryService."""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ai_agent.agents import (
    bull_bear_debate_agent,
    capital_risk_agent,
    htf_analysis_agent,
    logical_brain_agent,
    news_filter_agent,
    synthesize_advice_agent,
    trade_review_agent,
)
from ai_agent.gemini_client import is_gemini_configured, resolve_gemini_model
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction, AdviceRecord, DecisionRecord, utc_now
from trading_engine.storage import SQLiteStore


def build_advisory_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the 7-node checkpointed LangGraph multi-agent workflow."""
    builder = StateGraph(AdvisoryState)
    builder.add_node("htf_analysis", htf_analysis_agent)
    builder.add_node("news_filter", news_filter_agent)
    builder.add_node("trade_review", trade_review_agent)
    builder.add_node("bull_bear_debate", bull_bear_debate_agent)
    builder.add_node("logical_brain", logical_brain_agent)
    builder.add_node("capital_risk", capital_risk_agent)
    builder.add_node("synthesize_advice", synthesize_advice_agent)

    builder.add_edge(START, "htf_analysis")
    builder.add_edge("htf_analysis", "news_filter")
    builder.add_edge("news_filter", "trade_review")
    builder.add_edge("trade_review", "bull_bear_debate")
    builder.add_edge("bull_bear_debate", "logical_brain")
    builder.add_edge("logical_brain", "capital_risk")
    builder.add_edge("capital_risk", "synthesize_advice")
    builder.add_edge("synthesize_advice", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())


def get_graph_topology(compiled_graph) -> dict[str, Any]:
    """Export live LangGraph nodes, edges, and Mermaid diagram for UI/API visibility."""
    drawable = compiled_graph.get_graph()
    return {
        "nodes": [{"id": nid, "label": nid.replace("_", " ").title()} for nid in drawable.nodes],
        "edges": [{"source": e.source, "target": e.target} for e in drawable.edges],
        "mermaid": drawable.draw_mermaid(),
    }


class AdvisoryService:
    """Runs the 6-node checkpointed LangGraph workflow and persists advice to SQLite."""

    def __init__(
        self,
        store: SQLiteStore,
        *,
        advice_expiry_minutes: int = 15,
        provider: str = "auto",
        htf_timeframe: str = "H1",
        news_cache_minutes: int = 10,
        min_risk_pct: float = 0.5,
        base_risk_pct: float = 1.0,
        max_risk_pct: float = 2.0,
        max_daily_loss_pct: float = 3.0,
    ) -> None:
        self.store = store
        self.advice_expiry_minutes = advice_expiry_minutes
        self.provider = provider
        self.htf_timeframe = htf_timeframe.upper()
        self.news_cache_minutes = news_cache_minutes
        self.min_risk_pct = float(min_risk_pct)
        self.base_risk_pct = float(base_risk_pct)
        self.max_risk_pct = float(max_risk_pct)
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.checkpointer = MemorySaver()
        self.graph = build_advisory_graph(self.checkpointer)
        self._last_trace: dict[str, list[dict[str, Any]]] = {}

    @property
    def effective_provider(self) -> str:
        if self.provider == "stub":
            return "stub"
        return f"gemini ({resolve_gemini_model()})" if is_gemini_configured() else "offline_deterministic"

    def get_topology(self) -> dict[str, Any]:
        return get_graph_topology(self.graph)

    def get_last_trace(self, instrument: str) -> list[dict[str, Any]]:
        return self._last_trace.get(instrument.upper(), [])

    def run_once(
        self,
        *,
        instrument: str,
        timeframe: str = "M1",
        recent_closes: list[float] | None = None,
        h1_candles: list[dict[str, Any]] | None = None,
        news_headlines: list[str] | None = None,
        dragonfly_candidate: dict[str, Any] | None = None,
        account_balance: float | None = None,
        account_equity: float | None = None,
        daily_realized_pnl: float | None = None,
        enable_gemini_summary: bool = False,
        thread_id: str | None = None,
    ) -> AdviceRecord:
        sym = instrument.strip().upper()
        tid = thread_id or f"advice-{sym}-{uuid.uuid4().hex[:10]}"
        recent_pnls = [t.realized_pnl for t in self.store.list_trades(limit=10)]
        realized_today = (
            float(daily_realized_pnl)
            if daily_realized_pnl is not None
            else float(self.store.get_daily_realized_pnl())
        )

        result = self.graph.invoke(
            {
                "instrument": sym,
                "timeframe": timeframe,
                "htf_timeframe": self.htf_timeframe,
                "provider": self.provider,
                "recent_closes": recent_closes or [],
                "h1_candles": h1_candles or [],
                "recent_trade_pnls": recent_pnls,
                "news_headlines": news_headlines or [],
                "news_cache_minutes": self.news_cache_minutes,
                "dragonfly_candidate": dragonfly_candidate or {},
                "account_balance": float(account_balance or 0.0),
                "account_equity": float(account_equity if account_equity is not None else (account_balance or 0.0)),
                "daily_realized_pnl": realized_today,
                "min_risk_pct": self.min_risk_pct,
                "base_risk_pct": self.base_risk_pct,
                "max_risk_pct": self.max_risk_pct,
                "max_daily_loss_pct": self.max_daily_loss_pct,
                "enable_gemini_summary": enable_gemini_summary,
                "step_trace": [],
            },
            config={"configurable": {"thread_id": tid}},
        )

        trace = list(result.get("step_trace") or [])
        self._last_trace[sym] = trace

        now = utc_now()
        saved = self.store.save_advice(
            AdviceRecord(
                created_at=now,
                expires_at=now + timedelta(minutes=self.advice_expiry_minutes),
                instrument=sym,
                action=AdviceAction(result["final_action"]),
                size_multiplier=float(result["final_multiplier"]),
                market_bias=str(result.get("market_bias", "neutral")),
                h1_bias=str(result.get("h1_bias", "neutral")),
                news_risk=str(result.get("news_risk", "low")),
                trade_review=str(result.get("trade_review", "no_recent_trades")),
                recommended_risk_pct=result.get("recommended_risk_pct"),
                summary=str(result.get("summary", "")),
                provider=self.effective_provider,
                thread_id=tid,
            )
        )
        self.store.log_decision(
            DecisionRecord(
                stage="advisory",
                instrument=sym,
                outcome=f"ADVICE_{saved.action.value}",
                reason=saved.summary,
                metadata={
                    "advice_id": saved.id,
                    "size_multiplier": saved.size_multiplier,
                    "h1_bias": saved.h1_bias,
                    "recommended_risk_pct": saved.recommended_risk_pct,
                    "expires_at": saved.expires_at.isoformat(),
                    "thread_id": tid,
                    "step_trace": trace,
                },
            )
        )
        return saved
