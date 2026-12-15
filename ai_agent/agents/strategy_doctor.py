"""Self-Diagnosing Brain (`strategy_doctor`) — Real-Time Drift Detection & Root-Cause Analysis.

Detects when a strategy stops working and diagnoses *why* using stored 16-TSDN features,
live Spotlight Surprise drift, spread costs, higher-timeframe alignment, and post-SL paths.

Root-cause classifications:
- SPREAD_DECAY: entry spread consumes too much of 1-min ATR on losing trades
- PREMATURE_STOP_HUNT: stop-loss clipped, then price reversed to TP within 5 minutes
- COUNTER_TREND_FIGHTING: losing trades fought M5/M15 higher-timeframe direction
- CHOP_WHIPSAW: losing trades occurred in low-efficiency choppy bars (< 0.30)
- CONCEPT_DRIFT: live Spotlight Surprise drifted far above training baseline -> trigger retrain

Safety invariant: Recommended adjustments are strictly bounded and NEVER remove stop-losses,
disable kill switches, or raise risk % above configured limits.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ai_agent.gemini_client import generate_concise_text, is_gemini_configured
from ml_dragonfly.features import TSDN_FEATURE_NAMES

_FEAT_IDX = {name: i for i, name in enumerate(TSDN_FEATURE_NAMES)}


def diagnose_strategy(
    *,
    symbol: str,
    experiences: list[dict[str, Any]],
    recent_predictions: list[dict[str, Any]],
    model_metadata: dict[str, Any] | None = None,
    recent_candles_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run Layer 1 (Drift/Pain Sensor) + Layer 2 (Root-Cause Diagnostician)."""
    sym = symbol.upper()
    train_stats = (model_metadata or {}).get("train_stats") or {}
    train_surprise_mean = float(train_stats.get("train_surprise_mean", 0.55))

    # --- Layer 1: Real-Time Drift & Performance Pain Sensor ---
    total_exp = len(experiences)
    losers = [e for e in experiences if float(e.get("pnl_r", 0.0)) < 0]
    winners = [e for e in experiences if float(e.get("pnl_r", 0.0)) > 0]

    win_rate = (len(winners) / total_exp * 100.0) if total_exp > 0 else None
    avg_r = float(np.mean([float(e.get("pnl_r", 0.0)) for e in experiences])) if total_exp > 0 else 0.0

    live_surprises = [
        float(p.get("spotlight_surprise", 0.0))
        for p in recent_predictions
        if float(p.get("spotlight_surprise", 0.0)) > 0
    ]
    live_surprise_mean = float(np.mean(live_surprises)) if live_surprises else 0.0
    surprise_ratio = (live_surprise_mean / max(train_surprise_mean, 0.1)) if live_surprises else 1.0

    alarms: list[str] = []
    if total_exp >= 5 and avg_r < -0.20:
        alarms.append(f"Negative rolling expectancy ({avg_r:+.2f}R across last {total_exp} outcomes).")
    if total_exp >= 5 and win_rate is not None and win_rate < 35.0:
        alarms.append(f"Low rolling win rate ({win_rate:.1f}% < 35%).")
    if live_surprises and surprise_ratio > 1.80:
        alarms.append(
            f"Spotlight Surprise drift detected ({live_surprise_mean:.2f} vs train {train_surprise_mean:.2f}, {surprise_ratio:.2f}x)."
        )

    # --- Layer 2: Root-Cause Feature & Post-SL Forensics ---
    root_causes: list[dict[str, Any]] = []
    safe_adjustments: dict[str, Any] = {
        "recommended_risk_multiplier": 1.0,
        "trigger_walk_forward_retrain": False,
        "suggested_spread_to_atr_max": 0.65,
        "suggested_min_efficiency": 0.22,
        "suggested_sl_atr_mult": 1.0,
        "require_htf_alignment": False,
    }

    loser_spreads: list[float] = []
    loser_effs: list[float] = []
    counter_htf_losses = 0
    stop_hunt_losses = 0

    for item in losers:
        raw_feats = item.get("raw_features") or []
        side = str(item.get("side", "")).upper()
        if len(raw_feats) == len(TSDN_FEATURE_NAMES):
            sp = float(raw_feats[_FEAT_IDX["spread_to_atr"]])
            eff = float(raw_feats[_FEAT_IDX["trajectory_efficiency"]])
            htf = float(raw_feats[_FEAT_IDX["htf_m5_m15_alignment"]])
            loser_spreads.append(sp)
            loser_effs.append(eff)
            if (side == "BUY" and htf < -0.3) or (side == "SELL" and htf > 0.3):
                counter_htf_losses += 1

        # Post-SL reversal check (Premature Stop-Hunt detection)
        if (
            recent_candles_df is not None
            and not recent_candles_df.empty
            and item.get("outcome") in ("SL_HIT", "CF_SL_HIT")
            and item.get("created_at")
        ):
            try:
                t_evt = pd.to_datetime(item["created_at"], utc=True)
                after = recent_candles_df[recent_candles_df["time"] >= t_evt].head(6)
                entry_px = float(item.get("entry_price", 0.0))
                exit_px = float(item.get("exit_price", 0.0))
                risk_d = abs(entry_px - exit_px)
                if not after.empty and risk_d > 0:
                    if side == "BUY" and float(after["high"].max()) >= entry_px + risk_d:
                        stop_hunt_losses += 1
                    elif side == "SELL" and float(after["low"].min()) <= entry_px - risk_d:
                        stop_hunt_losses += 1
            except Exception:
                pass

    if loser_spreads and float(np.mean(loser_spreads)) > 0.35:
        avg_sp = float(np.mean(loser_spreads))
        root_causes.append(
            {
                "code": "SPREAD_DECAY",
                "severity": "HIGH",
                "evidence": f"Average spread/ATR on losing trades was {avg_sp:.2f} (> 0.35), eroding 1-min edge.",
                "fix": "Tighten CSTMD1 spread_to_atr ceiling from 0.65 to 0.35.",
            }
        )
        safe_adjustments["suggested_spread_to_atr_max"] = 0.35

    if losers and (counter_htf_losses / len(losers)) >= 0.45 and counter_htf_losses >= 2:
        pct = (counter_htf_losses / len(losers)) * 100.0
        root_causes.append(
            {
                "code": "COUNTER_TREND_FIGHTING",
                "severity": "HIGH",
                "evidence": f"{counter_htf_losses}/{len(losers)} ({pct:.0f}%) losses fought M5/M15 trend direction.",
                "fix": "Require M5/M15 higher-timeframe alignment in Logical Brain before approving entries.",
            }
        )
        safe_adjustments["require_htf_alignment"] = True

    if loser_effs and float(np.mean(loser_effs)) < 0.32:
        avg_eff = float(np.mean(loser_effs))
        root_causes.append(
            {
                "code": "CHOP_WHIPSAW",
                "severity": "MEDIUM",
                "evidence": f"Losing trades clustered in choppy bars (avg trajectory efficiency={avg_eff:.2f} < 0.32).",
                "fix": "Raise CSTMD1 trajectory efficiency floor from 0.22 to 0.35.",
            }
        )
        safe_adjustments["suggested_min_efficiency"] = 0.35

    if stop_hunt_losses >= 2:
        root_causes.append(
            {
                "code": "PREMATURE_STOP_HUNT",
                "severity": "MEDIUM",
                "evidence": f"{stop_hunt_losses} SL_HIT trades reversed back into profit within 6 minutes after stopping out.",
                "fix": "Widen stop-loss ATR multiple cautiously from 1.0x to 1.25x (with smaller lot size to keep risk % identical).",
            }
        )
        safe_adjustments["suggested_sl_atr_mult"] = 1.25

    if live_surprises and surprise_ratio > 1.80:
        root_causes.append(
            {
                "code": "CONCEPT_DRIFT",
                "severity": "HIGH",
                "evidence": f"Live Transformer prediction surprise ({live_surprise_mean:.2f}) is {surprise_ratio:.2f}x training baseline ({train_surprise_mean:.2f}).",
                "fix": "Trigger Purged Walk-Forward Retraining on fresh Exness M1 candles (promoted only if unseen OOS improves).",
            }
        )
        safe_adjustments["trigger_walk_forward_retrain"] = True

    # Overall health status & safe risk multiplier
    if len(alarms) >= 2 or any(rc["code"] == "CONCEPT_DRIFT" for rc in root_causes):
        health_status = "DEGRADED"
        safe_adjustments["recommended_risk_multiplier"] = 0.0
    elif len(alarms) == 1 or len(root_causes) >= 1:
        health_status = "CAUTION"
        safe_adjustments["recommended_risk_multiplier"] = 0.5
    else:
        health_status = "HEALTHY"
        safe_adjustments["recommended_risk_multiplier"] = 1.0

    if not root_causes and not alarms:
        summary = (
            f"Strategy healthy for {sym}: no drift or failure clusters detected "
            f"(outcomes={total_exp}, surprise ratio={surprise_ratio:.2f}x)."
        )
    else:
        codes = ", ".join(rc["code"] for rc in root_causes) or "PERFORMANCE_DIP"
        summary = (
            f"Health={health_status} for {sym} | Alarms={len(alarms)} | Root causes: {codes}. "
            f"Recommended risk multiplier: {safe_adjustments['recommended_risk_multiplier']}x."
        )

    llm_narrative = _optional_gemini_diagnosis(sym, health_status, alarms, root_causes, safe_adjustments)
    if llm_narrative:
        summary = f"{summary} [Gemini Doctor: {llm_narrative}]"

    return {
        "diagnosed_at": datetime.now(timezone.utc).isoformat(),
        "symbol": sym,
        "health_status": health_status,
        "summary": summary,
        "metrics": {
            "total_outcomes_analyzed": total_exp,
            "win_rate_pct": round(win_rate, 1) if win_rate is not None else None,
            "avg_r": round(avg_r, 3),
            "live_surprise_mean": round(live_surprise_mean, 4),
            "train_surprise_mean": round(train_surprise_mean, 4),
            "surprise_drift_ratio": round(surprise_ratio, 3),
        },
        "alarms": alarms,
        "root_causes": root_causes,
        "safe_adjustments": safe_adjustments,
    }


def _optional_gemini_diagnosis(
    symbol: str,
    health: str,
    alarms: list[str],
    root_causes: list[dict[str, Any]],
    adjustments: dict[str, Any],
) -> str:
    if not is_gemini_configured() or (not alarms and not root_causes):
        return ""
    prompt = (
        "You are a quantitative trading strategy doctor. In <=35 words, explain why this "
        f"1-minute {symbol} strategy is {health} and the #1 fix: "
        f"{json.dumps({'alarms': alarms, 'causes': root_causes, 'adjustments': adjustments})}"
    )
    return generate_concise_text(
        prompt,
        system_instruction="Be concise, quantitative, and strictly safety-oriented.",
        max_chars=260,
    )
