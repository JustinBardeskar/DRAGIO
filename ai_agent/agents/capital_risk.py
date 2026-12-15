"""Agent 5: Dynamic Capital-Aware Risk Agent (LangGraph node).

Determines safe dynamic risk % per trade according to live account capital,
equity health / drawdown, H1 directional alignment, macro news risk, and
Dragonfly conviction.

Safety invariants:
- Strictly bounded inside `[min_risk_pct, max_risk_pct]` (default 0.5% to 2.0%).
- High capital only unlocks higher % (up to max_risk_pct) when equity is healthy,
  drawdown is minimal, news is calm, and H1 + M1 signals align.
- Automatically cuts risk down to `min_risk_pct` (or 0% BLOCK) during drawdowns
  or losing streaks so losses never compound.
"""

from __future__ import annotations

from typing import Any

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def capital_risk_agent(state: AdvisoryState) -> AdvisoryState:
    instrument = str(state.get("instrument", "BTCUSD")).upper()
    balance = float(state.get("account_balance", 0.0) or 0.0)
    equity = float(state.get("account_equity", 0.0) or balance)
    daily_pnl = float(state.get("daily_realized_pnl", 0.0) or 0.0)
    max_daily_loss_pct = float(state.get("max_daily_loss_pct", 3.0) or 3.0)

    min_risk = float(state.get("min_risk_pct", 0.5) or 0.5)
    base_risk = float(state.get("base_risk_pct", 1.0) or 1.0)
    max_risk = max(base_risk, float(state.get("max_risk_pct", 2.0) or 2.0))

    h1_bias = str(state.get("h1_bias", "neutral")).lower()
    news_risk = str(state.get("news_risk", "low")).lower()
    recent_pnls = [float(p) for p in (state.get("recent_trade_pnls") or [])]
    candidate = state.get("dragonfly_candidate") or {}
    provider = str(state.get("provider", "auto"))

    # 1. Classify Capital Tier
    if balance <= 0:
        tier = "UNKNOWN_CAPITAL"
        tier_base = base_risk
        tier_cap = base_risk
    elif balance < 500.0:
        tier = "MICRO_CAPITAL"
        tier_base = min(base_risk, 0.75)
        tier_cap = min(max_risk, 1.0)
    elif balance < 2500.0:
        tier = "GROWTH_CAPITAL"
        tier_base = base_risk
        tier_cap = min(max_risk, 1.5)
    else:
        tier = "HIGH_CAPITAL"
        tier_base = base_risk
        tier_cap = max_risk  # e.g. up to 2.0% when all conditions are healthy & aligned

    # 2. Compute Equity & Daily Drawdown Health
    daily_loss_pct = (-daily_pnl / balance * 100.0) if (balance > 0 and daily_pnl < 0) else 0.0
    equity_dd_pct = ((balance - equity) / balance * 100.0) if (balance > 0 and equity < balance) else 0.0
    losing_streak = 0
    for pnl in recent_pnls:
        if pnl < 0:
            losing_streak += 1
        else:
            break

    # 3. Evaluate Setup Alignment & Quality
    side = str(candidate.get("direction", "")).upper()
    adj_probs = candidate.get("adjusted_probs") or {}
    tsdn = candidate.get("tsdn_features") or {}
    mem = candidate.get("experience_adjustment") or {}

    confidence = (
        float(adj_probs.get("STRIKE_BUY", 0.0))
        if side == "BUY"
        else float(adj_probs.get("STRIKE_SELL", 0.0))
        if side == "SELL"
        else 0.0
    )
    spread_to_atr = float(tsdn.get("spread_to_atr", 0.0) or 0.0)
    mem_delta = float(mem.get("delta", 0.0) or 0.0)

    h1_aligned = (side == "BUY" and h1_bias in ("bullish", "strong_bullish")) or (
        side == "SELL" and h1_bias in ("bearish", "strong_bearish")
    )
    h1_strong_aligned = (side == "BUY" and h1_bias == "strong_bullish") or (
        side == "SELL" and h1_bias == "strong_bearish"
    )
    h1_opposed = (side == "BUY" and h1_bias in ("bearish", "strong_bearish")) or (
        side == "SELL" and h1_bias in ("bullish", "strong_bullish")
    )

    risk_action = AdviceAction.ALLOW.value
    risk_multiplier = 1.0
    reasons: list[str] = []

    # Hard capital-protection brake near daily loss cap
    if daily_loss_pct >= max_daily_loss_pct * 0.85:
        rec_risk = 0.0
        risk_action = AdviceAction.BLOCK.value
        risk_multiplier = 0.0
        reasons.append(
            f"Daily drawdown {daily_loss_pct:.2f}% near {max_daily_loss_pct:.1f}% limit — blocking risk."
        )
    elif daily_loss_pct >= 1.5 or equity_dd_pct >= 2.0 or losing_streak >= 2:
        rec_risk = min_risk
        risk_action = AdviceAction.REDUCE.value
        risk_multiplier = round(max(0.25, min(0.75, min_risk / max(base_risk, 0.1))), 2)
        reasons.append(
            f"Defensive throttle ({rec_risk:.2f}%): daily_dd={daily_loss_pct:.2f}%, "
            f"equity_dd={equity_dd_pct:.2f}%, streak=-{losing_streak}."
        )
    elif news_risk == "high":
        rec_risk = 0.0
        risk_action = AdviceAction.BLOCK.value
        risk_multiplier = 0.0
        reasons.append("High macro news risk — zero risk allocation.")
    elif news_risk == "medium" or h1_opposed:
        rec_risk = min_risk
        risk_action = AdviceAction.REDUCE.value
        risk_multiplier = 0.5
        reasons.append(
            f"Caution sizing ({rec_risk:.2f}%): news={news_risk}, H1={h1_bias}."
        )
    else:
        # Dynamic scaling within [tier_base, tier_cap]
        rec_risk = tier_base
        if tier == "HIGH_CAPITAL" and side in ("BUY", "SELL"):
            if h1_strong_aligned and confidence >= 0.68 and spread_to_atr < 0.30 and mem_delta >= 0.0:
                rec_risk = tier_cap  # A+ setup on healthy high capital -> up to 2.0%
                reasons.append(
                    f"A+ confluence on {tier} (${balance:,.0f}): H1 strong-aligned + conf={confidence:.2f} -> {rec_risk:.2f}%."
                )
            elif h1_aligned and confidence >= 0.58 and spread_to_atr < 0.40:
                rec_risk = min(tier_cap, round((tier_base + tier_cap) / 2.0, 2))  # ~1.5%
                reasons.append(
                    f"Aligned {tier} (${balance:,.0f}) setup -> scaled dynamically to {rec_risk:.2f}%."
                )
            else:
                reasons.append(
                    f"{tier} (${balance:,.0f}) healthy baseline -> {rec_risk:.2f}% (cap {tier_cap:.1f}%)."
                )
        elif tier == "GROWTH_CAPITAL" and side in ("BUY", "SELL") and h1_aligned and confidence >= 0.65:
            rec_risk = min(tier_cap, round(tier_base + 0.25, 2))
            reasons.append(f"Aligned {tier} (${balance:,.0f}) -> {rec_risk:.2f}%.")
        else:
            reasons.append(
                f"{tier} (${balance:,.0f} | equity ${equity:,.0f}) -> base {rec_risk:.2f}% "
                f"(band {min_risk:.1f}%–{tier_cap:.1f}%)."
            )

    if rec_risk > 0:
        rec_risk = round(max(min_risk, min(max_risk, rec_risk)), 2)
    dollar_risk = round(balance * (rec_risk / 100.0), 2) if balance > 0 else 0.0

    notes = " ".join(reasons)
    if balance > 0 and rec_risk > 0:
        notes = f"{notes} Max risk ~${dollar_risk:,.2f}/trade."

    if provider != "stub" and is_gemini_configured() and side in ("BUY", "SELL") and rec_risk > 0:
        llm_note = generate_concise_text(
            (
                f"Instrument: {instrument}, Capital: ${balance:,.0f} ({tier}), Equity: ${equity:,.0f}, "
                f"Recommended dynamic risk: {rec_risk:.2f}% (${dollar_risk:,.2f}), H1: {h1_bias}, News: {news_risk}. "
                "In one short sentence (<=20 words), confirm why this dynamic risk % fits the capital and context."
            ),
            system_instruction="You are a strict portfolio risk manager. Never recommend exceeding 2% risk.",
            max_chars=160,
        )
        if llm_note:
            notes = f"{notes} [Gemini: {llm_note}]"

    trace = list(state.get("step_trace") or [])
    trace.append(
        {
            "agent": "capital_risk",
            "verdict": f"{rec_risk:.2f}% ({tier.replace('_CAPITAL', '')})",
            "multiplier": risk_multiplier,
            "recommended_risk_pct": rec_risk,
            "dollar_risk": dollar_risk,
            "notes": notes,
        }
    )
    return {
        "capital_tier": tier,
        "recommended_risk_pct": rec_risk,
        "dollar_risk_budget": dollar_risk,
        "capital_risk_action": risk_action,
        "capital_risk_multiplier": risk_multiplier,
        "capital_risk_notes": notes,
        "step_trace": trace,
    }
