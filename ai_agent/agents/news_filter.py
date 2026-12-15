"""Agent 2: Live Gold & BTC Macro News Filter Agent (LangGraph node).

Combines:
1. Instant deterministic headline keyword veto (works offline & in tests).
2. Live Gold (XAUUSD) & Bitcoin (BTCUSD) macro news scanning via Gemini
   Google Search grounding (cached per asset group to preserve API quota).

Can return ALLOW (1.0x), REDUCE (0.5x), or BLOCK (0.0x) to protect 1-minute
scalping entries from FOMC, CPI, NFP, geopolitical shocks, and flash events.
"""

from __future__ import annotations

from ai_agent.gemini_client import fetch_live_macro_news, is_gemini_configured
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction

HIGH_IMPACT_KEYWORDS = (
    "fomc",
    "fed rate",
    "cpi",
    "ppi",
    "non-farm payroll",
    "nfp",
    "powell",
    "emergency rate",
    "war",
    "flash crash",
    "exchange halt",
    "sec lawsuit",
)

MEDIUM_IMPACT_KEYWORDS = (
    "inflation",
    "treasury yield",
    "jobless claims",
    "etf outflow",
    "etf inflow",
    "fed speaker",
    "tariff",
    "liquidation",
)


def news_filter_agent(state: AdvisoryState) -> AdvisoryState:
    """Check manual headlines + live Gemini Google Search macro news for Gold/BTC."""
    instrument = str(state.get("instrument", "BTCUSD")).upper()
    provider = str(state.get("provider", "auto"))
    cache_minutes = int(state.get("news_cache_minutes", 10) or 10)
    raw_headlines = list(state.get("news_headlines") or [])
    headlines_lower = [h.lower() for h in raw_headlines]

    trace = list(state.get("step_trace") or [])

    # 1. Deterministic manual/injected headline check (always runs first)
    matched_high = [
        kw for kw in HIGH_IMPACT_KEYWORDS if any(kw in headline for headline in headlines_lower)
    ]
    if matched_high:
        notes = f"High-impact headline keyword detected ({', '.join(matched_high)}); recommending BLOCK."
        trace.append(
            {
                "agent": "news_filter",
                "verdict": "BLOCK (high risk)",
                "multiplier": 0.0,
                "notes": notes,
            }
        )
        return {
            "news_risk": "high",
            "news_action": AdviceAction.BLOCK.value,
            "news_multiplier": 0.0,
            "live_news_events": raw_headlines[:4],
            "news_notes": notes,
            "step_trace": trace,
        }

    matched_med = [
        kw for kw in MEDIUM_IMPACT_KEYWORDS if any(kw in headline for headline in headlines_lower)
    ]

    # 2. Live Gold / BTC Macro News scan via Gemini Google Search grounding
    live_scan = None
    if provider != "stub" and is_gemini_configured():
        live_scan = fetch_live_macro_news(instrument, cache_minutes=cache_minutes)

    if live_scan is not None:
        risk_level = str(live_scan["risk_level"]).lower()
        action = str(live_scan["action"]).upper()
        events = list(live_scan.get("events") or [])
        summary = str(live_scan.get("summary") or "")
        cached_tag = "cached" if live_scan.get("cached") else "live"

        # Merge medium keyword match if live scan was low
        if matched_med and risk_level == "low":
            risk_level = "medium"
            action = AdviceAction.REDUCE.value

        if action == AdviceAction.BLOCK.value or risk_level == "high":
            action = AdviceAction.BLOCK.value
            mult = 0.0
            risk_level = "high"
        elif action == AdviceAction.REDUCE.value or risk_level == "medium":
            action = AdviceAction.REDUCE.value
            mult = 0.5
            risk_level = "medium"
        else:
            action = AdviceAction.ALLOW.value
            mult = 1.0
            risk_level = "low"

        events_str = f" Headlines: {'; '.join(events[:2])}." if events else ""
        notes = f"[Gemini {cached_tag} {live_scan['asset_group']} news] {summary}{events_str}"
        trace.append(
            {
                "agent": "news_filter",
                "verdict": f"{action} ({risk_level} · Gemini)",
                "multiplier": mult,
                "events": events,
                "notes": notes,
            }
        )
        return {
            "news_risk": risk_level,
            "news_action": action,
            "news_multiplier": mult,
            "live_news_events": events,
            "news_notes": notes,
            "step_trace": trace,
        }

    # 3. Safe offline fallback when GEMINI_API_KEY is not yet configured
    if matched_med:
        notes = f"Medium-impact keyword detected ({', '.join(matched_med)}); recommending REDUCE."
        trace.append(
            {
                "agent": "news_filter",
                "verdict": "REDUCE (medium risk)",
                "multiplier": 0.5,
                "notes": notes,
            }
        )
        return {
            "news_risk": "medium",
            "news_action": AdviceAction.REDUCE.value,
            "news_multiplier": 0.5,
            "live_news_events": raw_headlines[:4],
            "news_notes": notes,
            "step_trace": trace,
        }

    notes = (
        "No high-impact macro/news alerts detected (Gemini news temporarily throttled; safe fallback)."
        if is_gemini_configured()
        else "No high-impact macro/news alerts detected (paste GEMINI_API_KEY in .env to enable live Gold/BTC news scanning)."
    )
    trace.append(
        {
            "agent": "news_filter",
            "verdict": "ALLOW (low · offline)",
            "multiplier": 1.0,
            "notes": notes,
        }
    )
    return {
        "news_risk": "low",
        "news_action": AdviceAction.ALLOW.value,
        "news_multiplier": 1.0,
        "live_news_events": [],
        "news_notes": notes,
        "step_trace": trace,
    }
