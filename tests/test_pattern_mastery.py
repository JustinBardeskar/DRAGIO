"""Tests for Dual Trading Modes (SNIPER vs TRY_AND_LEARN), Live Pattern Mastery & Online Reinforcement."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from ml_dragonfly.pattern_mastery import PatternMasteryEngine
from trading_engine.config import Settings
from trading_engine.storage import SQLiteStore


def test_pattern_mastery_tp_scaling_and_sl_automute(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "dragio.db")
    engine = PatternMasteryEngine(store, sl_cooldown_minutes=10)
    t0 = datetime(2026, 12, 14, 7, 0, tzinfo=timezone.utc)

    # Neutral start -> LEARNING (score 50, risk 0.50%)
    init = engine.evaluate_pattern(
        instrument="XAUUSD", archetype="M5_TREND_PULLBACK", regime="TIGHT_SCALP", side="BUY", now=t0
    )
    assert init.allowed is True
    assert init.score == 50.0
    assert init.tier == "LEARNING"
    assert init.risk_pct == 0.50

    # 3 consecutive TP hits -> score climbs into STRONG / MASTERED (1.50% - 2.00%)
    for _ in range(3):
        engine.record_trade_outcome(
            instrument="XAUUSD",
            archetype="M5_TREND_PULLBACK",
            regime="TIGHT_SCALP",
            side="BUY",
            outcome="TP_HIT",
            pnl_r=1.8,
            when=t0,
        )
    strong = engine.evaluate_pattern(
        instrument="XAUUSD", archetype="M5_TREND_PULLBACK", regime="TIGHT_SCALP", side="BUY", now=t0
    )
    assert strong.score >= 90.0
    assert strong.tier == "MASTERED"
    assert strong.risk_pct == 2.00
    assert strong.confidence_delta > 0.0

    # Separate losing pattern hits 2 SLs -> triggers 10m cooldown AND auto-mutes (< 25)
    for idx in range(2):
        engine.record_trade_outcome(
            instrument="BTCUSD",
            archetype="LIQUIDITY_SWEEP",
            regime="TIGHT_SCALP",
            side="SELL",
            outcome="SL_HIT",
            pnl_r=-1.0,
            when=t0 + timedelta(minutes=idx),
        )
    muted = engine.evaluate_pattern(
        instrument="BTCUSD",
        archetype="LIQUIDITY_SWEEP",
        regime="TIGHT_SCALP",
        side="SELL",
        now=t0 + timedelta(minutes=20),
    )
    assert muted.auto_muted is True
    assert muted.allowed is False
    assert muted.risk_pct == 0.0

    # Post-SL cooldown blocks even other patterns on BTCUSD within 10 minutes
    cd = engine.evaluate_pattern(
        instrument="BTCUSD",
        archetype="M5_MOMENTUM",
        regime="TIGHT_SCALP",
        side="BUY",
        now=t0 + timedelta(minutes=3),
    )
    assert cd.allowed is False
    assert cd.cooldown_remaining_sec > 0

    # 3 consecutive shadow TP wins rehabilitate the auto-muted pattern cleanly!
    for _ in range(3):
        engine.record_trade_outcome(
            instrument="BTCUSD",
            archetype="LIQUIDITY_SWEEP",
            regime="TIGHT_SCALP",
            side="SELL",
            outcome="CF_TP_HIT",
            pnl_r=1.5,
            is_shadow=True,
        )
    recovered = engine.evaluate_pattern(
        instrument="BTCUSD",
        archetype="LIQUIDITY_SWEEP",
        regime="TIGHT_SCALP",
        side="SELL",
        now=t0 + timedelta(minutes=30),
    )
    assert recovered.auto_muted is False
    assert recovered.allowed is True
    assert recovered.risk_pct == 0.25  # starts back safely as a WEAK micro-probe!


def test_dual_trading_mode_and_pattern_mastery_api(tmp_path: Path) -> None:
    settings = Settings(
        sqlite_db_path=str(tmp_path / "api_mode.db"),
        symbol="XAUUSD",
        advisory_provider="stub",
        gemini_api_key="",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Unified Adaptive Sniper mode is always active (merged Sniper + Try & Learn)
        r0 = client.get("/dragonfly/trading-mode")
        assert r0.status_code == 200
        assert r0.json()["mode"] == "ADAPTIVE_SNIPER"

        r1 = client.post("/dragonfly/trading-mode", json={"mode": "ADAPTIVE_SNIPER", "reason": "unified"})
        assert r1.status_code == 200
        assert r1.json()["mode"] == "ADAPTIVE_SNIPER"

        # Pattern mastery scoreboard endpoint responds cleanly
        r3 = client.get("/dragonfly/pattern-mastery?symbol=XAUUSD")
        assert r3.status_code == 200
        body = r3.json()
        assert body["trading_mode"] == "ADAPTIVE_SNIPER"
        assert isinstance(body["items"], list)
