"""Agent 1: 1-Hour (H1) Higher-Timeframe Direction Agent (LangGraph node).

Evaluates 1-hour closed candles (EMA 9/21/50 stack, H1 Heikin Ashi conviction,
RSI-14, and 24h range location) to establish the macro directional bias before
any 1-minute (`M1`) Dragonfly entry is approved.

- Aligned with H1 direction -> ALLOW (1.0x)
- Counter to moderate H1 trend -> REDUCE (0.5x)
- Directly fighting STRONG H1 trend -> BLOCK (0.0x)
"""

from __future__ import annotations

import math
from typing import Any

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from ai_agent.state import AdvisoryState
from trading_engine.models import AdviceAction


def _ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [float(values[0])]
    for v in values[1:]:
        out.append(alpha * float(v) + (1.0 - alpha) * out[-1])
    return out


def _rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(-period, 0):
        diff = closes[i] - closes[i - 1]
        if diff > 0:
            gains += diff
        else:
            losses -= diff
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_h1_ha_score(bars: list[dict[str, float]]) -> float:
    """Compute signed conviction of the last 3 closed H1 Heikin Ashi bars in [-1, +1]."""
    if len(bars) < 3:
        return 0.0
    ha_open = (bars[0]["open"] + bars[0]["close"]) / 2.0
    ha_scores: list[float] = []
    for bar in bars:
        ha_close = (bar["open"] + bar["high"] + bar["low"] + bar["close"]) / 4.0
        ha_high = max(bar["high"], ha_open, ha_close)
        ha_low = min(bar["low"], ha_open, ha_close)
        rng = max(ha_high - ha_low, 1e-9)
        body = ha_close - ha_open
        ha_scores.append(max(-1.0, min(1.0, body / rng)))
        ha_open = (ha_open + ha_close) / 2.0
    recent = ha_scores[-3:]
    return float(sum(recent) / len(recent))


def htf_analysis_agent(state: AdvisoryState) -> AdvisoryState:
    """Analyze 1-hour (H1) market direction and check confluence with M1 candidate."""
    instrument = str(state.get("instrument", "BTCUSD")).upper()
    htf_tf = str(state.get("htf_timeframe", "H1")).upper()
    h1_bars = state.get("h1_candles") or []
    recent_closes = state.get("recent_closes") or []
    candidate = state.get("dragonfly_candidate") or {}
    provider = str(state.get("provider", "auto"))

    bias = "neutral"
    strength = 0.0
    metrics: dict[str, Any] = {"timeframe": htf_tf, "bars": len(h1_bars)}

    if len(h1_bars) >= 10:
        closes = [float(b["close"]) for b in h1_bars]
        highs = [float(b["high"]) for b in h1_bars]
        lows = [float(b["low"]) for b in h1_bars]

        ema9 = _ema(closes, 9)
        ema21 = _ema(closes, 21)
        ema50 = _ema(closes, min(50, len(closes)))

        last_c = closes[-1]
        e9, e21, e50 = ema9[-1], ema21[-1], ema50[-1]
        slope21 = (ema21[-1] - ema21[max(0, len(ema21) - 5)]) / max(last_c, 1e-9)
        rsi14 = _rsi(closes, 14)
        ha_score = _compute_h1_ha_score(h1_bars)

        hi24 = max(highs[-24:])
        lo24 = min(lows[-24:])
        range_pos = (last_c - lo24) / max(hi24 - lo24, 1e-9)

        # Combine H1 structural factors continuously (scaled by H1 ATR so tiny $1 EMA touches never trigger false STRONG bias!)
        h1_trs = [max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])) for i in range(1, len(closes))]
        h1_atr = max(sum(h1_trs[-14:]) / max(1, min(14, len(h1_trs))), last_c * 0.0005, 1e-6)

        sep_9_21 = math.tanh(((e9 - e21) / h1_atr) * 1.1)
        sep_21_50 = math.tanh(((e21 - e50) / (h1_atr * 1.6)) * 1.1)
        slope_norm = math.tanh(slope21 * 220.0)
        rsi_norm = max(-1.0, min(1.0, (rsi14 - 50.0) / 25.0))

        score = 0.30 * sep_9_21 + 0.25 * sep_21_50 + 0.15 * slope_norm + 0.15 * ha_score + 0.15 * rsi_norm
        strength = round(max(-1.0, min(1.0, score)), 3)

        # Require BOTH strong continuous trend strength AND confirming RSI before declaring STRONG_BULLISH / STRONG_BEARISH
        if strength >= 0.65 and rsi14 >= 56.0:
            bias = "strong_bullish"
        elif strength >= 0.22:
            bias = "bullish"
        elif strength <= -0.65 and rsi14 <= 44.0:
            bias = "strong_bearish"
        elif strength <= -0.22:
            bias = "bearish"
        else:
            bias = "neutral"

        metrics.update(
            {
                "last_close": round(last_c, 4),
                "ema9": round(e9, 4),
                "ema21": round(e21, 4),
                "ema50": round(e50, 4),
                "rsi14": round(rsi14, 1),
                "ha_conviction": round(ha_score, 3),
                "range_24h_pos": round(range_pos, 3),
            }
        )
        base_notes = (
            f"{htf_tf} ({len(h1_bars)} bars) -> {bias.upper()} (strength={strength:+.2f}, "
            f"EMA9/21={e9:.2f}/{e21:.2f}, RSI14={rsi14:.1f}, HA={ha_score:+.2f})."
        )
    elif len(recent_closes) >= 5:
        delta = float(recent_closes[-1]) - float(recent_closes[-5])
        if delta > 0:
            bias, strength = "bullish", 0.35
        elif delta < 0:
            bias, strength = "bearish", -0.35
        else:
            bias, strength = "neutral", 0.0
        base_notes = f"No {htf_tf} bars supplied; fallback on {len(recent_closes)} M1 bars -> {bias.upper()}."
    else:
        base_notes = f"Insufficient {htf_tf} bars ({len(h1_bars)}) -> NEUTRAL."

    # Check alignment with active M1 Dragonfly candidate
    side = str(candidate.get("direction", "")).upper()
    htf_action = AdviceAction.ALLOW.value
    bias_mult = 1.0

    if side == "BUY":
        if bias == "strong_bearish":
            htf_action, bias_mult = AdviceAction.BLOCK.value, 0.0
            base_notes += f" BLOCKING M1 BUY against {htf_tf} STRONG_BEARISH trend."
        elif bias == "bearish":
            htf_action, bias_mult = AdviceAction.REDUCE.value, 0.5
            base_notes += f" Counter-{htf_tf} BUY (bearish H1); halving size."
    elif side == "SELL":
        if bias == "strong_bullish":
            htf_action, bias_mult = AdviceAction.BLOCK.value, 0.0
            base_notes += f" BLOCKING M1 SELL against {htf_tf} STRONG_BULLISH trend."
        elif bias == "bullish":
            htf_action, bias_mult = AdviceAction.REDUCE.value, 0.5
            base_notes += f" Counter-{htf_tf} SELL (bullish H1); halving size."

    # Optional Gemini H1 narrative when configured & active strike or manual check
    if provider != "stub" and is_gemini_configured() and len(h1_bars) >= 10:
        if side in ("BUY", "SELL") or state.get("enable_gemini_summary", False):
            llm_note = generate_concise_text(
                (
                    f"Instrument: {instrument}, Timeframe: {htf_tf}, Bias: {bias}, Strength: {strength:+.2f}, "
                    f"Metrics: {metrics}, Proposed M1 side: {side or 'STANDBY'}. "
                    "In one sentence (<=22 words), state the higher-timeframe directional guidance for a 1-minute trader."
                ),
                system_instruction="You are a disciplined higher-timeframe market structure analyst.",
                max_chars=180,
            )
            if llm_note:
                base_notes = f"{base_notes} [Gemini: {llm_note}]"

    trace = list(state.get("step_trace") or [])
    trace.append(
        {
            "agent": "htf_analysis",
            "verdict": f"{htf_tf} {bias.upper()} ({bias_mult:.2f}x)",
            "multiplier": bias_mult,
            "notes": base_notes,
        }
    )
    return {
        "h1_bias": bias,
        "h1_strength": strength,
        "h1_metrics": metrics,
        "market_bias": bias,
        "htf_action": htf_action,
        "bias_multiplier": bias_mult,
        "bias_notes": base_notes,
        "step_trace": trace,
    }
