"""Live Pattern Mastery Engine — Dynamic Scoring (0–100), Auto-Muting, Strength Scaling & SL Cooldown.

Turns live Demo trade outcomes into measurable pattern skill:
  - TP_HIT / Profitable Trail: increases Pattern Mastery Score (+10 to +18), boosts confidence,
    and scales trade risk smoothly from 0.50% -> 1.00% -> 1.50% -> 2.00% as the pattern proves itself.
  - SL_HIT: drops Pattern Mastery Score (-14 to -18), enforces a 10-minute cooldown so the agent
    never revenge-trades, and auto-mutes weak patterns (< 25) until shadow-test recovery proves edge again.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from trading_engine.models import utc_now
from trading_engine.storage import SQLiteStore

DEFAULT_SCORE = 50.0
MUTE_THRESHOLD = 25.0
SL_COOLDOWN_MINUTES = 10


def make_pattern_key(instrument: str, archetype: str, regime: str, side: str) -> str:
    return f"{instrument.upper()}:{archetype.upper()}:{regime.upper()}:{side.upper()}"


def score_to_tier_and_risk(score: float, *, auto_muted: bool = False) -> tuple[str, float, float]:
    """Map Pattern Mastery Score (0-100) to (tier_label, recommended_risk_pct, confidence_delta)."""
    s = max(0.0, min(100.0, float(score)))
    if auto_muted or s < MUTE_THRESHOLD:
        return "MUTED", 0.0, -0.15
    if s < 40.0:
        return "WEAK", 0.25, -0.05
    if s < 60.0:
        return "LEARNING", 0.50, 0.0
    if s < 75.0:
        return "PROVEN", 1.00, 0.04
    if s < 90.0:
        return "STRONG", 1.50, 0.07
    return "MASTERED", 2.00, 0.10


@dataclass(frozen=True)
class PatternAssessment:
    pattern_key: str
    score: float
    tier: str
    risk_pct: float
    confidence_delta: float
    allowed: bool
    auto_muted: bool
    cooldown_remaining_sec: int
    reason: str
    wins: int = 0
    losses: int = 0
    net_r: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_key": self.pattern_key,
            "score": round(self.score, 1),
            "tier": self.tier,
            "risk_pct": self.risk_pct,
            "confidence_delta": round(self.confidence_delta, 4),
            "allowed": self.allowed,
            "auto_muted": self.auto_muted,
            "cooldown_remaining_sec": self.cooldown_remaining_sec,
            "reason": self.reason,
            "wins": self.wins,
            "losses": self.losses,
            "net_r": round(self.net_r, 3),
        }


class PatternMasteryEngine:
    """Persistent Pattern Mastery Scoreboard backed by SQLiteStore."""

    def __init__(self, store: SQLiteStore, *, sl_cooldown_minutes: int = SL_COOLDOWN_MINUTES) -> None:
        self.store = store
        self.sl_cooldown_minutes = sl_cooldown_minutes

    def evaluate_pattern(
        self,
        *,
        instrument: str,
        archetype: str,
        regime: str,
        side: str,
        now: datetime | None = None,
    ) -> PatternAssessment:
        sym = instrument.upper()
        key = make_pattern_key(sym, archetype, regime, side)
        row = self.store.get_pattern_mastery(key)
        score = float(row["score"]) if row else DEFAULT_SCORE
        auto_muted = bool(row["auto_muted"]) if row else False
        wins = int(row["wins"]) if row else 0
        losses = int(row["losses"]) if row else 0
        net_r = float(row["net_r"]) if row else 0.0

        tier, risk_pct, conf_delta = score_to_tier_and_risk(score, auto_muted=auto_muted)

        # Check instrument-level SL cooldown so we never revenge-trade right after an SL
        cur_time = now or utc_now()
        last_sl = self.store.get_last_sl_time(sym)
        cooldown_sec = 0
        if last_sl is not None and self.sl_cooldown_minutes > 0:
            elapsed = (cur_time - last_sl).total_seconds()
            rem = int(self.sl_cooldown_minutes * 60 - elapsed)
            if rem > 0:
                cooldown_sec = rem

        if auto_muted or tier == "MUTED":
            return PatternAssessment(
                pattern_key=key,
                score=score,
                tier="MUTED",
                risk_pct=0.0,
                confidence_delta=-0.15,
                allowed=False,
                auto_muted=True,
                cooldown_remaining_sec=cooldown_sec,
                reason=f"Pattern {archetype}/{side} AUTO-MUTED (score {score:.1f}/100 < {MUTE_THRESHOLD:.0f}) — awaiting shadow recovery or ML reinforcement.",
                wins=wins,
                losses=losses,
                net_r=net_r,
            )

        if cooldown_sec > 0:
            mins = max(1, (cooldown_sec + 59) // 60)
            return PatternAssessment(
                pattern_key=key,
                score=score,
                tier=tier,
                risk_pct=risk_pct,
                confidence_delta=conf_delta,
                allowed=False,
                auto_muted=False,
                cooldown_remaining_sec=cooldown_sec,
                reason=f"Post-SL Learning Cooldown active ({mins}m remaining) — digesting latest SL lesson before next entry.",
                wins=wins,
                losses=losses,
                net_r=net_r,
            )

        return PatternAssessment(
            pattern_key=key,
            score=score,
            tier=tier,
            risk_pct=risk_pct,
            confidence_delta=conf_delta,
            allowed=True,
            auto_muted=False,
            cooldown_remaining_sec=0,
            reason=f"Pattern {archetype}/{side} is {tier} (score {score:.1f}/100 -> risk {risk_pct:.2f}%, conf {conf_delta:+.2f}).",
            wins=wins,
            losses=losses,
            net_r=net_r,
        )

    def record_trade_outcome(
        self,
        *,
        instrument: str,
        archetype: str,
        regime: str,
        side: str,
        outcome: str,
        pnl_r: float,
        is_shadow: bool = False,
        when: datetime | None = None,
    ) -> dict[str, Any]:
        """Update Pattern Mastery Score after a live Demo trade (or shadow recovery win)."""
        sym = instrument.upper()
        key = make_pattern_key(sym, archetype, regime, side)
        existing = self.store.get_pattern_mastery(key)

        score = float(existing["score"]) if existing else DEFAULT_SCORE
        wins = int(existing["wins"]) if existing else 0
        losses = int(existing["losses"]) if existing else 0
        breakevens = int(existing["breakevens"]) if existing else 0
        shadow_win_streak = int(existing["shadow_win_streak"]) if existing else 0
        streak = int(existing["streak"]) if existing else 0
        net_r = float(existing["net_r"]) if existing else 0.0
        auto_muted = bool(existing["auto_muted"]) if existing else False

        out = outcome.upper()
        if is_shadow:
            # Shadow wins can rehabilitate an auto-muted pattern (3 consecutive CF_TP_HITs -> unmute at 32)
            if "TP" in out or pnl_r > 0.25:
                shadow_win_streak += 1
                score = min(100.0, score + 3.0)
                if auto_muted and shadow_win_streak >= 3:
                    auto_muted = False
                    score = max(score, 32.0)
            elif "SL" in out or pnl_r < -0.25:
                shadow_win_streak = 0
                score = max(0.0, score - 2.0)
        else:
            net_r += float(pnl_r)
            if out == "TP_HIT" or pnl_r >= 0.30:
                wins += 1
                streak = max(1, streak + 1)
                shadow_win_streak = 0
                gain = 10.0 + min(8.0, max(0.0, float(pnl_r)) * 4.0) + (2.0 if streak >= 2 else 0.0)
                score = min(100.0, score + gain)
                if score >= 30.0:
                    auto_muted = False
            elif out == "SL_HIT" or pnl_r <= -0.30:
                losses += 1
                streak = min(-1, streak - 1)
                shadow_win_streak = 0
                penalty = 14.0 + (4.0 if streak <= -2 else 0.0)
                score = max(0.0, score - penalty)
                if score < MUTE_THRESHOLD:
                    auto_muted = True
                self.store.record_last_sl_time(sym, when=when)
            else:
                breakevens += 1
                score = min(100.0, score + 1.5)

        saved = self.store.upsert_pattern_mastery(
            {
                "pattern_key": key,
                "instrument": sym,
                "archetype": archetype.upper(),
                "regime": regime.upper(),
                "side": side.upper(),
                "score": round(score, 2),
                "wins": wins,
                "losses": losses,
                "breakevens": breakevens,
                "shadow_win_streak": shadow_win_streak,
                "streak": streak,
                "net_r": round(net_r, 3),
                "auto_muted": auto_muted,
                "last_outcome": out,
            }
        )
        tier, risk_pct, conf_delta = score_to_tier_and_risk(saved["score"], auto_muted=bool(saved["auto_muted"]))
        return {**saved, "tier": tier, "risk_pct": risk_pct, "confidence_delta": conf_delta}

    def get_scoreboard(self, instrument: str | None = None) -> list[dict[str, Any]]:
        rows = self.store.list_pattern_mastery(instrument=instrument, limit=50)
        enriched = []
        for r in rows:
            tier, risk_pct, conf_delta = score_to_tier_and_risk(r["score"], auto_muted=bool(r["auto_muted"]))
            total = int(r["wins"]) + int(r["losses"]) + int(r["breakevens"])
            win_rate = round((int(r["wins"]) / max(1, total)) * 100.0, 1) if total > 0 else 0.0
            enriched.append(
                {
                    **r,
                    "auto_muted": bool(r["auto_muted"]),
                    "total_trades": total,
                    "win_rate_pct": win_rate,
                    "tier": tier,
                    "risk_pct": risk_pct,
                    "confidence_delta": conf_delta,
                }
            )
        return enriched
