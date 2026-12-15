"""Tests for the 6-node LangGraph advisory layer (H1, Live News, Capital Risk) & SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from ai_agent.workflow import AdvisoryService
from trading_engine.models import (
    AdviceAction,
    AdviceRecord,
    InstrumentSpec,
    SignalDirection,
    Tick,
    TradeRecord,
    TradeSignal,
)
from trading_engine.risk import RiskManager
from trading_engine.storage import SQLiteStore


def _make_h1_trend(direction: str, bars: int = 55) -> list[dict[str, float]]:
    out = []
    px = 2600.0
    step = 4.0 if direction == "up" else -4.0
    for _ in range(bars):
        o = px
        c = px + step
        h = max(o, c) + 1.0
        l = min(o, c) - 1.0
        out.append({"open": o, "high": h, "low": l, "close": c})
        px = c
    return out


def test_langgraph_advisory_normal_allow_with_h1(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "adv.db")
    service = AdvisoryService(store, advice_expiry_minutes=15, provider="stub")

    advice = service.run_once(
        instrument="XAUUSD",
        timeframe="M1",
        recent_closes=[2640.0, 2641.0, 2642.0, 2643.0, 2644.0],
        h1_candles=_make_h1_trend("up"),
        account_balance=5000.0,
        account_equity=5000.0,
        news_headlines=["Gold trades steady in Asian session"],
    )
    assert advice.id is not None
    assert advice.action == AdviceAction.ALLOW
    assert advice.size_multiplier == 1.0
    assert advice.h1_bias in ("bullish", "strong_bullish")
    assert advice.market_bias == advice.h1_bias
    assert advice.news_risk == "low"
    assert advice.recommended_risk_pct == 1.0
    assert advice.is_stale() is False

    fetched = store.get_latest_advice("XAUUSD")
    assert fetched is not None
    assert fetched.id == advice.id
    assert fetched.h1_bias == advice.h1_bias
    assert fetched.recommended_risk_pct == 1.0


def test_langgraph_h1_blocks_counter_strong_trend(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "adv_h1_block.db")
    service = AdvisoryService(store, advice_expiry_minutes=15, provider="stub")

    advice = service.run_once(
        instrument="BTCUSD",
        h1_candles=_make_h1_trend("down"),
        account_balance=5000.0,
        dragonfly_candidate={
            "direction": "BUY",
            "regime": {"name": "TRENDING_INTERCEPTION"},
            "adjusted_probs": {"STRIKE_BUY": 0.72, "STRIKE_SELL": 0.05},
            "spotlight_surprise": 0.6,
            "tsdn_features": {"spread_to_atr": 0.15, "htf_m5_m15_alignment": 0.2, "ha_wick_conviction": 0.5},
            "experience_adjustment": {"delta": 0.02, "matched_count": 2},
        },
    )
    assert advice.h1_bias == "strong_bearish"
    assert advice.action == AdviceAction.BLOCK
    assert advice.size_multiplier == 0.0
    assert advice.recommended_risk_pct == 0.0


def test_langgraph_dynamic_capital_risk_scales_on_high_capital_aligned_setup(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "adv_dyn_risk.db")
    service = AdvisoryService(
        store,
        advice_expiry_minutes=15,
        provider="stub",
        min_risk_pct=0.5,
        base_risk_pct=1.0,
        max_risk_pct=2.0,
    )

    advice = service.run_once(
        instrument="BTCUSD",
        h1_candles=_make_h1_trend("up"),
        account_balance=10000.0,
        account_equity=10050.0,
        daily_realized_pnl=50.0,
        dragonfly_candidate={
            "direction": "BUY",
            "regime": {"name": "TRENDING_INTERCEPTION"},
            "adjusted_probs": {"STRIKE_BUY": 0.75, "STRIKE_SELL": 0.05},
            "spotlight_surprise": 0.5,
            "tsdn_features": {"spread_to_atr": 0.18, "htf_m5_m15_alignment": 0.8, "ha_wick_conviction": 0.7},
            "experience_adjustment": {"delta": 0.05, "matched_count": 3},
        },
    )
    assert advice.action == AdviceAction.ALLOW
    assert advice.h1_bias == "strong_bullish"
    assert advice.recommended_risk_pct == 2.0


def test_langgraph_advisory_blocks_on_high_impact_news(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "adv_news.db")
    service = AdvisoryService(store, advice_expiry_minutes=15, provider="stub")

    advice = service.run_once(
        instrument="XAUUSD",
        news_headlines=["FOMC rate decision expected within the hour"],
    )
    assert advice.action == AdviceAction.BLOCK
    assert advice.size_multiplier == 0.0
    assert advice.news_risk == "high"
    assert advice.recommended_risk_pct == 0.0


def test_langgraph_advisory_reduces_size_on_losing_streak(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "adv_streak.db")
    now = datetime.now(timezone.utc)
    for i in range(3):
        store.save_trade(
            TradeRecord(
                id=f"t-{i}",
                position_id=f"p-{i}",
                signal_id=f"s-{i}",
                instrument="XAUUSD",
                direction=SignalDirection.BUY,
                lots=0.05,
                entry_price=2650.0,
                exit_price=2645.0,
                stop_loss=2645.0,
                realized_pnl=-25.0,
                exit_reason="stop_loss",
                opened_at=now,
                closed_at=now,
            )
        )

    service = AdvisoryService(store, advice_expiry_minutes=15, provider="stub")
    advice = service.run_once(instrument="XAUUSD", account_balance=5000.0)
    assert advice.action == AdviceAction.REDUCE
    assert advice.size_multiplier == 0.5
    assert advice.trade_review == "losing_streak_3"
    assert advice.recommended_risk_pct == 0.5


def test_risk_manager_clamps_dynamic_risk_to_hard_max_ceiling() -> None:
    now = datetime.now(timezone.utc)
    rm = RiskManager(
        risk_per_trade_pct=1.0,
        min_risk_per_trade_pct=0.5,
        max_risk_per_trade_pct=2.0,
        max_spread_points=5.0,
    )
    spec = InstrumentSpec(
        instrument="XAUUSD",
        contract_size=Decimal("100"),
        volume_min=Decimal("0.01"),
        volume_max=Decimal("100.0"),
        volume_step=Decimal("0.01"),
    )
    sig = TradeSignal(
        signal_id="sig-clamp-1",
        instrument="XAUUSD",
        timeframe="M1",
        direction=SignalDirection.BUY,
        candle_time=now,
        entry_price=2650.0,
        stop_loss=2645.0,
    )
    # Even if an advisory record recommends 5.0%, RiskManager hard-clamps to 2.0%
    over_advice = AdviceRecord(
        id=99,
        created_at=now,
        expires_at=now + timedelta(minutes=15),
        instrument="XAUUSD",
        action=AdviceAction.ALLOW,
        size_multiplier=1.0,
        recommended_risk_pct=5.0,
    )
    ev = rm.evaluate_signal(
        sig,
        balance=10000.0,
        daily_realized_pnl=0.0,
        open_positions=[],
        current_tick=Tick(instrument="XAUUSD", bid=2649.8, ask=2650.0, timestamp=now),
        spec=spec,
        kill_switch_active=False,
        latest_advice=over_advice,
        signal_already_processed=False,
        now=now,
    )
    assert ev.approved is True
    assert ev.effective_risk_pct == 2.0
    assert ev.risk_amount == 200.0
    assert ev.lot_size == Decimal("0.40")
