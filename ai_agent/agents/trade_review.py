"""Agent 3: Post-Trade Review & Losing-Streak Agent (LangGraph node)."""

from __future__ import annotations

from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def trade_review_agent(state: AdvisoryState) -> AdvisoryState:
    """Reviews recent closed trade P&Ls to protect against losing streaks/drawdowns.

    Reduces position sizing to 0.5x after 3 consecutive losses.
    """
    pnls = state.get("recent_trade_pnls") or []
    trace = list(state.get("step_trace") or [])

    if not pnls:
        notes = "No closed trades yet to review."
        trace.append(
            {
                "agent": "trade_review",
                "verdict": "ALLOW (no_recent_trades)",
                "multiplier": 1.0,
                "notes": notes,
            }
        )
        return {
            "trade_review": "no_recent_trades",
            "review_action": AdviceAction.ALLOW.value,
            "review_multiplier": 1.0,
            "review_notes": notes,
            "step_trace": trace,
        }

    last_three = pnls[:3]
    if len(last_three) == 3 and all(p < 0 for p in last_three):
        notes = "3 consecutive losses detected; reducing trade size to 0.5x."
        trace.append(
            {
                "agent": "trade_review",
                "verdict": "REDUCE (losing_streak_3)",
                "multiplier": 0.5,
                "notes": notes,
            }
        )
        return {
            "trade_review": "losing_streak_3",
            "review_action": AdviceAction.REDUCE.value,
            "review_multiplier": 0.5,
            "review_notes": notes,
            "step_trace": trace,
        }

    notes = f"Reviewed {len(pnls)} recent trades; execution pacing healthy."
    trace.append(
        {
            "agent": "trade_review",
            "verdict": "ALLOW (healthy)",
            "multiplier": 1.0,
            "notes": notes,
        }
    )
    return {
        "trade_review": "healthy",
        "review_action": AdviceAction.ALLOW.value,
        "review_multiplier": 1.0,
        "review_notes": notes,
        "step_trace": trace,
    }
