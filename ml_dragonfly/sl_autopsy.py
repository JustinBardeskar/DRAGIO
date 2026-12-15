"""Automated Stop-Loss Post-Mortem & Permanent Mistake-Prevention Engine (`sl_autopsy`).

Whenever a trade hits Stop Loss (live Exness Demo SL, logged SL feedback, or SL autopsy run):
1. Studies the exact entry state (16-TSDN features, H1 bias, spread/ATR, trajectory efficiency,
   Heikin Ashi conviction, Kalman Spotlight Surprise) + post-SL market candles.
2. Identifies *why* SL was hit (`PREMATURE_STOP_HUNT`, `SPREAD_EROSION`, `COUNTER_H1_TREND`,
   `CHOP_WHIPSAW`, `ERRATIC_SURPRISE_SPIKE`, or `PATTERN_TRAP`).
3. Generates a clear plain-English description of WHY it happened and HOW it is solved
   (enhanced by Gemini `gemini-3.5-flash-lite` when configured).
4. Saves a permanent, machine-executable `prevention_rule` + 16-TSDN fingerprint in SQLite
   (`sl_lessons` table) so `DragonflyStrategy` actively blocks repeating that mistake on all
   future candles.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from trading_engine.models import utc_now
from trading_engine.storage import SQLiteStore


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_sl_autopsy(
    store: SQLiteStore,
    *,
    instrument: str,
    regime: str,
    side: str,
    entry_price: float,
    sl_price: float,
    pnl_r: float = -1.0,
    tsdn_features: dict[str, float] | None = None,
    tsdn_vector: list[float] | None = None,
    h1_bias: str = "neutral",
    spotlight_surprise: float = 0.0,
    post_sl_candles: list[dict[str, float]] | None = None,
    use_gemini: bool = True,
) -> dict[str, Any]:
    """Forensically study a Stop-Loss hit, synthesize a concrete prevention rule, and persist it."""
    sym = instrument.strip().upper()
    side_u = side.strip().upper()
    feats = tsdn_features or {}
    vec = [float(x) for x in (tsdn_vector or [0.0] * 16)]
    if len(vec) != 16:
        vec = (vec + [0.0] * 16)[:16]

    spread_to_atr = float(feats.get("spread_to_atr", 0.0) or 0.0)
    eff = float(feats.get("trajectory_efficiency", 0.5) or 0.5)
    htf_align = float(feats.get("htf_m5_m15_alignment", 0.0) or 0.0)
    ha_conv = float(feats.get("ha_wick_conviction", 0.0) or 0.0)
    surprise = float(spotlight_surprise or feats.get("spotlight_surprise", 0.0) or 0.0)

    # Check if price clipped SL and then immediately reversed into the predicted direction
    stop_hunt_detected = False
    risk_dist = abs(float(entry_price) - float(sl_price))
    if post_sl_candles and risk_dist > 0:
        recent_after = post_sl_candles[:6]
        if side_u == "BUY":
            max_after = max(float(c.get("high", 0.0)) for c in recent_after)
            stop_hunt_detected = max_after >= float(entry_price) + risk_dist
        elif side_u == "SELL":
            min_after = min(float(c.get("low", 1e18)) for c in recent_after)
            stop_hunt_detected = min_after <= float(entry_price) - risk_dist

    h1_lower = h1_bias.strip().lower()
    counter_h1 = (side_u == "BUY" and "bearish" in h1_lower) or (
        side_u == "SELL" and "bullish" in h1_lower
    )
    counter_m5_m15 = (side_u == "BUY" and htf_align < -0.25) or (
        side_u == "SELL" and htf_align > 0.25
    )
    weak_ha = (side_u == "BUY" and ha_conv < 0.15) or (side_u == "SELL" and ha_conv > -0.15)

    # Determine primary root cause & build executable prevention rule
    rule: dict[str, Any] = {
        "match_regime": regime,
        "match_side": side_u,
        "block_vector_similarity": 0.90,
    }

    if stop_hunt_detected:
        root_cause = "PREMATURE_STOP_HUNT"
        why_det = (
            f"{sym} {side_u} clipped Stop Loss at {sl_price} and then reversed back into profit within 6 minutes — "
            f"the stop was placed inside normal 1-minute liquidity sweep noise."
        )
        rule["sl_atr_bump"] = 0.20
        rule["min_confidence_bump"] = 0.03
        fix_det = (
            f"Widened {regime} Stop-Loss buffer by +0.20x ATR (capped safely at <=1.5x ATR; lot size auto-shrinks "
            f"so $ risk stays identical) and blacklisted this exact 16-TSDN entry fingerprint."
        )
    elif spread_to_atr > 0.32:
        root_cause = "SPREAD_EROSION"
        tight_cap = round(max(0.22, spread_to_atr - 0.06), 2)
        why_det = (
            f"{sym} {side_u} entered when live spread consumed {spread_to_atr * 100:.0f}% of 1-minute ATR, "
            f"putting the trade deeply underwater at open and accelerating the SL hit."
        )
        rule["max_spread_to_atr"] = tight_cap
        fix_det = (
            f"Installed permanent guard blocking {sym} {regime} entries whenever spread/ATR exceeds {tight_cap:.2f}, "
            f"plus blacklisted this entry fingerprint."
        )
    elif counter_h1 or counter_m5_m15:
        root_cause = "COUNTER_H1_TREND" if counter_h1 else "COUNTER_M5_M15_MOMENTUM"
        trend_label = f"H1 trend ({h1_bias.upper()})" if counter_h1 else f"M5/M15 momentum ({htf_align:+.2f})"
        why_det = (
            f"{sym} M1 {side_u} fought against {trend_label} (H1={h1_bias.upper()}, "
            f"M5/M15 alignment={htf_align:+.2f}), getting run over by opposing order flow."
        )
        rule["require_htf_alignment"] = True
        fix_det = (
            f"Activated permanent {trend_label} guard for {sym} {regime} {side_u}: future entries fighting "
            f"that higher-timeframe momentum are automatically blocked."
        )
    elif eff < 0.34 or weak_ha:
        root_cause = "CHOP_WHIPSAW"
        eff_floor = round(min(0.45, max(0.35, eff + 0.08)), 2)
        why_det = (
            f"{sym} {side_u} triggered inside choppy, low-efficiency candles (efficiency={eff:.2f}, "
            f"Heikin Ashi conviction={ha_conv:+.2f}), causing an immediate whipsaw into SL."
        )
        rule["min_efficiency"] = eff_floor
        rule["min_confidence_bump"] = 0.05
        fix_det = (
            f"Raised {sym} {regime} minimum trajectory efficiency floor to {eff_floor:.2f} and strike confidence "
            f"threshold by +0.05 so choppy fakeouts are skipped automatically."
        )
    elif surprise > 1.35:
        root_cause = "ERRATIC_SURPRISE_SPIKE"
        surp_cap = round(max(1.10, surprise - 0.15), 2)
        why_det = (
            f"{sym} {side_u} fired during an erratic acceleration spike (Kalman Spotlight Surprise={surprise:.2f}), "
            f"indicating unstable price action rather than a smooth interception."
        )
        rule["max_surprise"] = surp_cap
        fix_det = (
            f"Installed Spotlight Surprise cap ({surp_cap:.2f}) for {sym} {regime}: erratic spikes are now "
            f"automatically blocked."
        )
    else:
        root_cause = "PATTERN_TRAP"
        why_det = (
            f"{sym} {side_u} in {regime} hit Stop Loss at {sl_price} (entry {entry_price}) despite normal spread "
            f"and efficiency — indicating a local liquidity trap / false breakout pattern."
        )
        rule["min_confidence_bump"] = 0.04
        fix_det = (
            f"Saved the 16-TSDN entry fingerprint to permanent SL Memory (blocking >=90% identical {side_u} setups "
            f"in {regime}) and tightened strike confidence by +0.04."
        )

    why_final = why_det
    fix_final = fix_det

    # Enhance explanation in crisp plain English with Gemini when configured
    if use_gemini and is_gemini_configured():
        prompt = (
            f"A 1-minute {sym} {side_u} trade in {regime} hit Stop Loss.\n"
            f"Facts: entry={entry_price}, sl={sl_price}, root_cause={root_cause}, "
            f"h1_bias={h1_bias}, spread_to_atr={spread_to_atr:.2f}, efficiency={eff:.2f}, "
            f"ha_conviction={ha_conv:+.2f}, surprise={surprise:.2f}, stop_hunt={stop_hunt_detected}.\n"
            f"Applied system fix: {fix_det}\n"
            "Respond ONLY with JSON: "
            '{"why": "clear 1-sentence explanation <= 28 words", '
            '"solution": "clear 1-sentence rule summary <= 28 words"}'
        )
        raw = generate_concise_text(
            prompt,
            system_instruction="You are a quantitative trading post-mortem engineer. Be factual and specific.",
            max_chars=360,
        )
        try:
            s_idx = raw.find("{")
            e_idx = raw.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                parsed = json.loads(raw[s_idx : e_idx + 1])
                if isinstance(parsed, dict):
                    if str(parsed.get("why", "")).strip():
                        why_final = f"{str(parsed['why']).strip()} ({why_det})"
                    if str(parsed.get("solution", "")).strip():
                        fix_final = f"{str(parsed['solution']).strip()} [{fix_det}]"
        except Exception:
            pass

    lesson_payload = {
        "created_at": utc_now().isoformat(),
        "instrument": sym,
        "regime": regime,
        "side": side_u,
        "entry_price": float(entry_price),
        "sl_price": float(sl_price),
        "pnl_r": float(pnl_r),
        "root_cause_code": root_cause,
        "why_sl_hit": why_final,
        "solution_applied": fix_final,
        "prevention_rule": rule,
        "tsdn_vector": vec,
        "times_prevented": 0,
        "active": True,
    }
    lesson_id = store.save_sl_lesson(lesson_payload)
    lesson_payload["id"] = lesson_id

    store.add_activity_event(
        instrument=sym,
        phase="SL_AUTOPSY",
        title=f"SL Post-Mortem #{lesson_id} Solved ({root_cause})",
        detail=f"Why: {why_final[:180]} | Fix: {fix_final[:180]}",
        status="warning",
        meta={"lesson_id": lesson_id, "root_cause": root_cause, "rule": rule},
    )
    return lesson_payload


def evaluate_sl_prevention_guards(
    *,
    lessons: list[dict[str, Any]],
    regime: str,
    side: str,
    tsdn_features: dict[str, float],
    tsdn_vector: list[float],
    confidence: float,
    base_threshold: float,
    spotlight_surprise: float,
) -> dict[str, Any]:
    """Actively enforce saved SL lessons before Dragonfly allows a new strike.

    Returns:
      - blocked: True if any saved SL lesson blocks repeating a past mistake
      - matched_lesson_id / root_cause / reason
      - sl_atr_bump: bounded SL ATR buffer addition (<= 0.35) learned from stop-hunt lessons
      - threshold_bump: bounded confidence threshold tightening (<= 0.12)
      - active_rules_count: number of active SL lessons inspected
    """
    side_u = side.strip().upper()
    spread_to_atr = float(tsdn_features.get("spread_to_atr", 0.0) or 0.0)
    eff = float(tsdn_features.get("trajectory_efficiency", 0.5) or 0.5)
    htf_align = float(tsdn_features.get("htf_m5_m15_alignment", 0.0) or 0.0)

    sl_atr_bump = 0.0
    threshold_bump = 0.0
    relevant = [
        les
        for les in lessons
        if les.get("active", True) and str(les.get("regime", "")) in (regime, "ALL")
    ]

    for les in relevant:
        rule = les.get("prevention_rule") or {}
        rule_side = str(rule.get("match_side") or les.get("side") or "").upper()
        if rule_side and rule_side != side_u:
            continue

        lid = int(les.get("id", 0))
        code = str(les.get("root_cause_code", "SL_LESSON"))

        # 1. Exact pattern fingerprint blacklist (never repeat the identical losing TSDN setup)
        sim_limit = float(rule.get("block_vector_similarity", 0.90) or 0.90)
        past_vec = les.get("tsdn_vector") or []
        sim = _cosine_similarity(tsdn_vector, past_vec)
        if sim >= sim_limit and any(abs(x) > 1e-6 for x in past_vec):
            return {
                "blocked": True,
                "matched_lesson_id": lid,
                "root_cause": code,
                "reason": (
                    f"Blocked by Learned SL Lesson #{lid} ({code}): setup matches past SL pattern "
                    f"({sim * 100:.1f}% similar) — refusing to repeat mistake."
                ),
                "sl_atr_bump": sl_atr_bump,
                "threshold_bump": threshold_bump,
                "active_rules_count": len(relevant),
            }

        # 2. Spread erosion guard
        max_sp = rule.get("max_spread_to_atr")
        if max_sp is not None and spread_to_atr > float(max_sp):
            return {
                "blocked": True,
                "matched_lesson_id": lid,
                "root_cause": code,
                "reason": (
                    f"Blocked by Learned SL Lesson #{lid} ({code}): spread/ATR {spread_to_atr:.2f} "
                    f"> learned ceiling {float(max_sp):.2f}."
                ),
                "sl_atr_bump": sl_atr_bump,
                "threshold_bump": threshold_bump,
                "active_rules_count": len(relevant),
            }

        # 3. Counter-HTF trend guard
        if rule.get("require_htf_alignment"):
            counter = (side_u == "BUY" and htf_align < -0.20) or (side_u == "SELL" and htf_align > 0.20)
            if counter:
                return {
                    "blocked": True,
                    "matched_lesson_id": lid,
                    "root_cause": code,
                    "reason": (
                        f"Blocked by Learned SL Lesson #{lid} ({code}): M1 {side_u} opposes higher-timeframe "
                        f"alignment ({htf_align:+.2f})."
                    ),
                    "sl_atr_bump": sl_atr_bump,
                    "threshold_bump": threshold_bump,
                    "active_rules_count": len(relevant),
                }

        # 4. Chop whipsaw efficiency floor
        min_eff = rule.get("min_efficiency")
        if min_eff is not None and eff < float(min_eff):
            return {
                "blocked": True,
                "matched_lesson_id": lid,
                "root_cause": code,
                "reason": (
                    f"Blocked by Learned SL Lesson #{lid} ({code}): trajectory efficiency {eff:.2f} "
                    f"< learned floor {float(min_eff):.2f}."
                ),
                "sl_atr_bump": sl_atr_bump,
                "threshold_bump": threshold_bump,
                "active_rules_count": len(relevant),
            }

        # 5. Surprise spike ceiling
        max_surp = rule.get("max_surprise")
        if max_surp is not None and spotlight_surprise > float(max_surp):
            return {
                "blocked": True,
                "matched_lesson_id": lid,
                "root_cause": code,
                "reason": (
                    f"Blocked by Learned SL Lesson #{lid} ({code}): Spotlight Surprise {spotlight_surprise:.2f} "
                    f"> learned cap {float(max_surp):.2f}."
                ),
                "sl_atr_bump": sl_atr_bump,
                "threshold_bump": threshold_bump,
                "active_rules_count": len(relevant),
            }

        # Accumulate bounded structural adjustments (strictly capped)
        sl_atr_bump = min(0.35, sl_atr_bump + float(rule.get("sl_atr_bump", 0.0) or 0.0))
        threshold_bump = min(0.12, threshold_bump + float(rule.get("min_confidence_bump", 0.0) or 0.0))

    # 6. Check learned confidence threshold tightening
    required_conf = min(0.85, base_threshold + threshold_bump)
    if threshold_bump > 0 and confidence < required_conf:
        return {
            "blocked": True,
            "matched_lesson_id": int(relevant[0].get("id", 0)) if relevant else None,
            "root_cause": "LEARNED_CONFIDENCE_FLOOR",
            "reason": (
                f"Blocked by Learned SL Rules ({len(relevant)} active): confidence {confidence:.2f} "
                f"< raised threshold {required_conf:.2f} (base {base_threshold:.2f} +{threshold_bump:.2f})."
            ),
            "sl_atr_bump": round(sl_atr_bump, 2),
            "threshold_bump": round(threshold_bump, 2),
            "active_rules_count": len(relevant),
        }

    return {
        "blocked": False,
        "matched_lesson_id": None,
        "root_cause": None,
        "reason": f"Passed {len(relevant)} active SL prevention rules.",
        "sl_atr_bump": round(sl_atr_bump, 2),
        "threshold_bump": round(threshold_bump, 2),
        "active_rules_count": len(relevant),
    }
