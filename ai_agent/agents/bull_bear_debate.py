"""Agent 4: Dual Bull vs. Bear Debate Agent (LangGraph node).

Actively evaluates BOTH sides of the market (Bullish thesis vs. Bearish thesis)
using H1 trend structure, M15 slope, VWAP/liquidity sweeps, RSI divergence,
absorption, Dragonfly Dual Specialist probabilities, and live macro news.

Outputs:
- bull_score (0–100) vs bear_score (0–100)
- bull_case & bear_case concise theses (enhanced by Gemini when configured)
- debate_winner ('BULL' | 'BEAR' | 'CONTESTED')
- If a proposed M1 strike fights a decisive opposite winner (margin >= 25),
  recommends REDUCE (0.5x) for strict capital protection.
"""

from __future__ import annotations

import json
from typing import Any

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def bull_bear_debate_agent(state: AdvisoryState) -> AdvisoryState:
    instrument = str(state.get("instrument", "BTCUSD")).upper()
    h1_bias = str(state.get("h1_bias", "neutral")).lower()
    h1_strength = float(state.get("h1_strength", 0.0) or 0.0)
    news_risk = str(state.get("news_risk", "low")).lower()
    candidate = state.get("dragonfly_candidate") or {}
    tsdn = candidate.get("tsdn_features") or {}
    adj_probs = candidate.get("adjusted_probs") or {}
    provider = str(state.get("provider", "auto"))

    htf_m5_m15 = float(tsdn.get("htf_m5_m15_alignment", 0.0) or 0.0)
    m15_slope = float(tsdn.get("m15_trend_slope", 0.0) or 0.0)
    ha_conv = float(tsdn.get("ha_wick_conviction", 0.0) or 0.0)
    k_vel = float(tsdn.get("kalman_velocity", 0.0) or 0.0)
    vwap_dist = float(tsdn.get("vwap_dist_atr", 0.0) or 0.0)
    prev_h1_pos = float(tsdn.get("prev_h1_range_pos", 0.0) or 0.0)
    rsi_div = float(tsdn.get("rsi_divergence", 0.0) or 0.0)
    absorb = float(tsdn.get("absorption_ratio", 0.0) or 0.0)
    p_buy = float(adj_probs.get("STRIKE_BUY", 0.0) or 0.0)
    p_sell = float(adj_probs.get("STRIKE_SELL", 0.0) or 0.0)

    # Quantitative two-way scoring (0..100 normalized Bull vs Bear conviction)
    bull_pts = 50.0
    bull_pts += h1_strength * 20.0
    bull_pts += htf_m5_m15 * 8.0
    bull_pts += max(-1.5, min(1.5, m15_slope)) * 5.0
    bull_pts += ha_conv * 6.0
    bull_pts += max(-1.5, min(1.5, k_vel)) * 4.0
    bull_pts += rsi_div * 6.0
    bull_pts += absorb * 4.0
    bull_pts += (p_buy - p_sell) * 20.0
    # Extreme overextension above VWAP slightly helps Bear mean-reversion case (& vice versa)
    if vwap_dist > 1.8:
        bull_pts -= min(10.0, (vwap_dist - 1.8) * 6.0)
    elif vwap_dist < -1.8:
        bull_pts += min(10.0, (-1.8 - vwap_dist) * 6.0)

    bull_score = int(round(max(5.0, min(95.0, bull_pts))))
    bear_score = 100 - bull_score

    if bull_score - bear_score >= 16:
        winner = "BULL"
    elif bear_score - bull_score >= 16:
        winner = "BEAR"
    else:
        winner = "CONTESTED"

    # Build deterministic Bull & Bear theses
    bull_reasons: list[str] = []
    bear_reasons: list[str] = []

    if h1_strength >= 0.2:
        bull_reasons.append(f"H1 trend is {h1_bias.upper()} ({h1_strength:+.2f})")
    elif h1_strength <= -0.2:
        bear_reasons.append(f"H1 trend is {h1_bias.upper()} ({h1_strength:+.2f})")
    if m15_slope > 0.2 or htf_m5_m15 > 0.2:
        bull_reasons.append(f"M15 momentum supportive ({m15_slope:+.2f})")
    elif m15_slope < -0.2 or htf_m5_m15 < -0.2:
        bear_reasons.append(f"M15 momentum bearish ({m15_slope:+.2f})")
    if vwap_dist <= -1.5 or prev_h1_pos <= -0.8:
        bull_reasons.append(f"oversold liquidity sweep (VWAP={vwap_dist:+.2f} ATR)")
    elif vwap_dist >= 1.5 or prev_h1_pos >= 0.8:
        bear_reasons.append(f"overextended above VWAP ({vwap_dist:+.2f} ATR) — snap-back risk")
    if rsi_div >= 0.15 or absorb >= 0.30:
        bull_reasons.append("bullish RSI divergence / lower-wick absorption")
    elif rsi_div <= -0.15 or absorb <= -0.30:
        bear_reasons.append("bearish RSI divergence / upper-wick rejection")
    if p_buy > p_sell + 0.08:
        bull_reasons.append(f"Long Specialist leads ({p_buy:.2f} vs {p_sell:.2f})")
    elif p_sell > p_buy + 0.08:
        bear_reasons.append(f"Short Specialist leads ({p_sell:.2f} vs {p_buy:.2f})")

    bull_case = "; ".join(bull_reasons) if bull_reasons else "Limited bullish edge; waiting for cleaner upside impulse."
    bear_case = "; ".join(bear_reasons) if bear_reasons else "Limited bearish pressure; sellers lack follow-through."

    # Optional fast Gemini dual-thesis enrichment
    side = str(candidate.get("direction", "")).upper()
    if provider != "stub" and is_gemini_configured() and (side in ("BUY", "SELL") or state.get("enable_gemini_summary", False)):
        prompt = (
            f"Instrument: {instrument}. Debate BOTH sides concisely.\n"
            f"Data: Bull={bull_score}/100 ({bull_case}), Bear={bear_score}/100 ({bear_case}), "
            f"H1={h1_bias}, News={news_risk}, Proposed M1={side or 'STANDBY'}.\n"
            'Respond ONLY with JSON: {"bull_case": "<=18 words", "bear_case": "<=18 words"}'
        )
        raw = generate_concise_text(
            prompt,
            system_instruction="You are a balanced institutional trading desk debating both long and short theses.",
            max_chars=320,
        )
        try:
            s_i = raw.find("{")
            e_i = raw.rfind("}")
            if s_i != -1 and e_i > s_i:
                parsed = json.loads(raw[s_i : e_i + 1])
                if isinstance(parsed, dict):
                    if str(parsed.get("bull_case", "")).strip():
                        bull_case = str(parsed["bull_case"]).strip()[:180]
                    if str(parsed.get("bear_case", "")).strip():
                        bear_case = str(parsed["bear_case"]).strip()[:180]
        except Exception:
            pass

    debate_action = AdviceAction.ALLOW.value
    debate_mult = 1.0
    conflict_note = ""
    if side == "BUY" and (bear_score - bull_score) >= 25:
        debate_action = AdviceAction.REDUCE.value
        debate_mult = 0.5
        conflict_note = f" Bear thesis dominates ({bear_score} vs {bull_score}) — halving BUY size."
    elif side == "SELL" and (bull_score - bear_score) >= 25:
        debate_action = AdviceAction.REDUCE.value
        debate_mult = 0.5
        conflict_note = f" Bull thesis dominates ({bull_score} vs {bear_score}) — halving SELL size."

    notes = (
        f"Bull {bull_score}% vs Bear {bear_score}% ({winner}) | "
        f"Bull: {bull_case} | Bear: {bear_case}{conflict_note}"
    )
    trace = list(state.get("step_trace") or [])
    trace.append(
        {
            "agent": "bull_bear_debate",
            "verdict": f"{winner} (Bull {bull_score}% / Bear {bear_score}%)",
            "multiplier": debate_mult,
            "bull_score": bull_score,
            "bear_score": bear_score,
            "winner": winner,
            "bull_case": bull_case,
            "bear_case": bear_case,
            "notes": notes,
        }
    )
    return {
        "bull_score": bull_score,
        "bear_score": bear_score,
        "debate_winner": winner,
        "bull_case": bull_case,
        "bear_case": bear_case,
        "debate_action": debate_action,
        "debate_multiplier": debate_mult,
        "debate_notes": notes,
        "step_trace": trace,
    }
