"""Shared LangGraph state definition passed across all advisory & logical brain nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class AdvisoryState(TypedDict, total=False):
    # Inputs
    instrument: str
    timeframe: str
    htf_timeframe: str
    provider: str
    recent_closes: list[float]
    h1_candles: list[dict[str, Any]]
    recent_trade_pnls: list[float]
    news_headlines: list[str]
    news_cache_minutes: int
    dragonfly_candidate: dict[str, Any]
    account_balance: float
    account_equity: float
    daily_realized_pnl: float
    min_risk_pct: float
    base_risk_pct: float
    max_risk_pct: float
    max_daily_loss_pct: float
    enable_gemini_summary: bool

    # Agent 1: 1-Hour (H1) Higher-Timeframe Direction
    h1_bias: str
    h1_strength: float
    h1_metrics: dict[str, Any]
    market_bias: str
    htf_action: str
    bias_multiplier: float
    bias_notes: str

    # Agent 2: Live Gold/BTC Macro News Filter
    news_risk: str
    news_action: str
    news_multiplier: float
    live_news_events: list[str]
    news_notes: str

    # Agent 3: Trade Review
    trade_review: str
    review_action: str
    review_multiplier: float
    review_notes: str

    # Agent 4: Dual Bull vs. Bear Debate
    bull_score: int
    bear_score: int
    debate_winner: str
    bull_case: str
    bear_case: str
    debate_action: str
    debate_multiplier: float
    debate_notes: str

    # Agent 5: Logical Trade Brain
    logical_decision: str
    logical_action: str
    logical_multiplier: float
    logical_notes: str

    # Agent 5: Dynamic Capital-Aware Risk Manager
    capital_tier: str
    recommended_risk_pct: float
    dollar_risk_budget: float
    capital_risk_action: str
    capital_risk_multiplier: float
    capital_risk_notes: str

    # Agent 6: Final Conservative Synthesizer
    final_action: str
    final_multiplier: float
    summary: str

    # Step trace for observability in FastAPI & React
    step_trace: list[dict[str, Any]]
