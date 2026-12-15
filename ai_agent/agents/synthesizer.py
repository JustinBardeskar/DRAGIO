"""Final LangGraph node: Conservative Advisory Synthesizer.

Enforces the hard safety invariants:
- Advisory output can ONLY ALLOW (1.0x), REDUCE (0 < m < 1.0), or BLOCK (0.0x).
- Dynamic capital risk % stays strictly inside deterministic bounds enforced by RiskManager.
"""

from __future__ import annotations

from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def synthesize_advice_agent(state: AdvisoryState) -> AdvisoryState:
    actions = {
        state.get("htf_action", AdviceAction.ALLOW.value),
        state.get("news_action", AdviceAction.ALLOW.value),
        state.get("review_action", AdviceAction.ALLOW.value),
        state.get("debate_action", AdviceAction.ALLOW.value),
        state.get("logical_action", AdviceAction.ALLOW.value),
        state.get("capital_risk_action", AdviceAction.ALLOW.value),
    }

    if AdviceAction.BLOCK.value in actions:
        final_action = AdviceAction.BLOCK.value
        final_multiplier = 0.0
    else:
        raw_mult = min(
            float(state.get("bias_multiplier", 1.0)),
            float(state.get("news_multiplier", 1.0)),
            float(state.get("review_multiplier", 1.0)),
            float(state.get("debate_multiplier", 1.0)),
            float(state.get("logical_multiplier", 1.0)),
            float(state.get("capital_risk_multiplier", 1.0)),
            1.0,
        )
        final_multiplier = max(0.0, min(1.0, raw_mult))
        if final_multiplier == 0.0:
            final_action = AdviceAction.BLOCK.value
        elif final_multiplier < 1.0:
            final_action = AdviceAction.REDUCE.value
        else:
            final_action = AdviceAction.ALLOW.value

    rec_risk = state.get("recommended_risk_pct")
    if final_action == AdviceAction.BLOCK.value:
        rec_risk = 0.0

    summary_parts = [
        state.get("bias_notes", ""),
        state.get("news_notes", ""),
        state.get("review_notes", ""),
        state.get("debate_notes", ""),
        state.get("logical_notes", ""),
        state.get("capital_risk_notes", ""),
    ]
    summary = " | ".join(part for part in summary_parts if part)

    risk_tag = f" · risk={rec_risk:.2f}%" if rec_risk is not None else ""
    trace = list(state.get("step_trace") or [])
    trace.append(
        {
            "agent": "synthesize_advice",
            "verdict": f"{final_action} ({final_multiplier:.2f}x{risk_tag})",
            "multiplier": final_multiplier,
            "recommended_risk_pct": rec_risk,
            "notes": summary,
        }
    )

    return {
        "final_action": final_action,
        "final_multiplier": final_multiplier,
        "recommended_risk_pct": rec_risk,
        "summary": summary,
        "step_trace": trace,
    }
