"""Agent 4: Logical Trade Brain (LangGraph node).

Evaluates DragonflyNet's candidate strike with structured logical checks:
- Higher-timeframe (`M5`/`M15`) alignment vs proposed `M1` direction
- Spread-to-ATR efficiency and Spotlight Surprise stability
- Experience Memory track record (TP rate on similar past 16-TSDN patterns)
- News risk & losing-streak context

Produces a structured logical verdict: APPROVE (1.0x), REDUCE (0.5x), or REJECT (0.0x)
with explicit human-readable reasoning. Optionally enhances reasoning with Gemini LLM
when `GEMINI_API_KEY` is configured, while remaining 100% deterministic & fast offline.
"""

from __future__ import annotations

import json
from typing import Any

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def logical_brain_agent(state: AdvisoryState) -> AdvisoryState:
    candidate = state.get("dragonfly_candidate") or {}
    trace = list(state.get("step_trace") or [])

    if not candidate or candidate.get("direction") in (None, "NO_TRADE", "PERCH"):
        notes = "No active Dragonfly strike candidate; Logical Brain standing by."
        trace.append(
            {
                "agent": "logical_brain",
                "verdict": "STANDBY",
                "multiplier": 1.0,
                "notes": notes,
            }
        )
        return {
            "logical_decision": "STANDBY",
            "logical_action": AdviceAction.ALLOW.value,
            "logical_multiplier": 1.0,
            "logical_notes": notes,
            "step_trace": trace,
        }

    side = str(candidate.get("direction", "")).upper()
    tsdn = candidate.get("tsdn_features") or {}
    mem = candidate.get("experience_adjustment") or {}
    regime_name = str((candidate.get("regime") or {}).get("name", "UNKNOWN"))
    surprise = float(candidate.get("spotlight_surprise", 0.0))

    htf_align = float(tsdn.get("htf_m5_m15_alignment", 0.0))
    spread_to_atr = float(tsdn.get("spread_to_atr", 0.0))
    ha_conv = float(tsdn.get("ha_wick_conviction", 0.0))
    mem_delta = float(mem.get("delta", 0.0))
    mem_matched = int(mem.get("matched_count", 0))

    reasons: list[str] = []
    action = AdviceAction.ALLOW.value
    decision = "APPROVE"
    mult = 1.0

    # Hard logical rejections
    if state.get("news_action") == AdviceAction.BLOCK.value:
        action, decision, mult = AdviceAction.BLOCK.value, "REJECT", 0.0
        reasons.append("High-impact macro/news veto active.")
    elif regime_name == "CHOP_PERCH":
        action, decision, mult = AdviceAction.BLOCK.value, "REJECT", 0.0
        reasons.append("Market regime is CHOP_PERCH (low signal-to-clutter).")
    elif spread_to_atr > 0.55:
        action, decision, mult = AdviceAction.BLOCK.value, "REJECT", 0.0
        reasons.append(f"Spread consumes {spread_to_atr*100:.0f}% of 1-min ATR.")
    elif surprise > 2.4:
        action, decision, mult = AdviceAction.BLOCK.value, "REJECT", 0.0
        reasons.append(f"Internal model surprise spike ({surprise:.2f}) signals erratic reversal risk.")
    elif mem_matched >= 3 and mem_delta <= -0.08:
        action, decision, mult = AdviceAction.BLOCK.value, "REJECT", 0.0
        reasons.append("Experience memory shows similar patterns recently hit Stop Loss.")
    else:
        # Logical confluence / size calibration checks
        counter_htf = (side == "BUY" and htf_align < -0.4) or (side == "SELL" and htf_align > 0.4)
        weak_ha = (side == "BUY" and ha_conv < 0.15) or (side == "SELL" and ha_conv > -0.15)

        if counter_htf:
            action, decision, mult = AdviceAction.REDUCE.value, "REDUCE", 0.5
            reasons.append(f"M1 {side} runs counter to M5/M15 trend ({htf_align:+.2f}); halving risk.")
        if weak_ha:
            action, decision, mult = AdviceAction.REDUCE.value, "REDUCE", min(mult, 0.5)
            reasons.append(f"Heikin Ashi candle has opposing wick (conviction={ha_conv:+.2f}); reducing size.")
        if not reasons:
            mem_note = (
                f"reinforced by {mem_matched} similar TP experiences ({mem_delta:+.3f})"
                if mem_delta > 0
                else "clean momentum & cost geometry"
            )
            reasons.append(
                f"Logical APPROVE for {side} in {regime_name}: HTF={htf_align:+.2f}, "
                f"spread/ATR={spread_to_atr:.2f}, {mem_note}."
            )

    notes = " ".join(reasons)
    # Optional Gemini LLM explanation hook (never overrides hard safety blocks!)
    provider = str(state.get("provider", "auto"))
    if provider != "stub" and is_gemini_configured() and decision != "REJECT":
        llm_note = _optional_gemini_reason(candidate, decision, notes, str(state.get("h1_bias", "neutral")))
        if llm_note:
            notes = f"{notes} [Gemini: {llm_note}]"

    trace.append(
        {
            "agent": "logical_brain",
            "verdict": f"{decision} ({mult:.2f}x)",
            "multiplier": mult,
            "notes": notes,
        }
    )
    return {
        "logical_decision": decision,
        "logical_action": action,
        "logical_multiplier": mult,
        "logical_notes": notes,
        "step_trace": trace,
    }


def _optional_gemini_reason(
    candidate: dict[str, Any], decision: str, base_notes: str, h1_bias: str = "neutral"
) -> str:
    """Optional lightweight Gemini reasoning summary via official google-genai SDK."""
    prompt = (
        "You are a concise trading risk reviewer. In one short sentence (<=24 words), "
        f"summarize the logic for {decision} on this 1-minute setup with H1={h1_bias}: "
        f"{json.dumps({'side': candidate.get('direction'), 'regime': candidate.get('regime'), 'probs': candidate.get('adjusted_probs'), 'base': base_notes})}"
    )
    return generate_concise_text(
        prompt,
        system_instruction="Be concise, factual, and risk-first.",
        max_chars=200,
    )
