"""Tests for deterministic lot sizing, risk limits, kill switch persistence, veto, and stale advice."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from trading_engine.models import (
    AdviceAction,
    AdviceRecord,
    InstrumentSpec,
    SignalDirection,
    Tick,
    TradeSignal,
)
from trading_engine.risk import RiskManager
from trading_engine.storage import SQLiteStore


def _make_signal(
    *,
    signal_id: str = "XAUUSD:M5:2026-12-13T10:00:00+00:00:BUY",
    direction: SignalDirection = SignalDirection.BUY,
    entry: float = 2650.0,
    sl: float = 2645.0,
) -> TradeSignal:
    return TradeSignal(
        signal_id=signal_id,
        instrument="XAUUSD",
        timeframe="M5",
        direction=direction,
        candle_time=datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc),
        entry_price=entry,
        stop_loss=sl,
        take_profit=2660.0 if direction == SignalDirection.BUY else 2640.0,
        reason="Test signal",
    )


def _make_tick(bid: float = 2649.8, ask: float = 2650.0) -> Tick:
    return Tick(
        instrument="XAUUSD",
        bid=bid,
        ask=ask,
        timestamp=datetime(2026, 12, 13, 10, 5, tzinfo=timezone.utc),
    )


def test_lot_sizing_exact_and_round_down() -> None:
    spec = InstrumentSpec(
        instrument="XAUUSD",
        contract_size=Decimal("100"),
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        volume_max=Decimal("100.00"),
    )
    # $1,000 * 1% = $10; stop distance $5 * 100 oz = $500/lot -> 0.02 lot
    lots, risk_amt = RiskManager.calculate_lot_size(
        balance=1000.0, risk_pct=1.0, entry_price=2650.0, stop_loss=2645.0, spec=spec
    )
    assert lots == Decimal("0.02")
    assert risk_amt == 10.0

    # Rounding down: $10 / ($3.5 * 100) = 0.02857 -> floors to 0.02 (never rounds up to 0.03)
    lots_floored, _ = RiskManager.calculate_lot_size(
        balance=1000.0, risk_pct=1.0, entry_price=2650.0, stop_loss=2646.5, spec=spec
    )
    assert lots_floored == Decimal("0.02")


def test_lot_sizing_skips_below_minimum_lot() -> None:
    spec = InstrumentSpec(
        instrument="XAUUSD",
        contract_size=Decimal("100"),
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
    )
    # $500 * 1% = $5; stop distance $10 * 100 = $1000/lot -> 0.005 < 0.01 -> skip (0)
    lots, _ = RiskManager.calculate_lot_size(
        balance=500.0, risk_pct=1.0, entry_price=2650.0, stop_loss=2640.0, spec=spec
    )
    assert lots == Decimal("0")


def test_advice_block_veto_and_reduce_multiplier() -> None:
    rm = RiskManager(risk_per_trade_pct=1.0, max_daily_loss_pct=3.0, max_open_trades=1)
    spec = InstrumentSpec(instrument="XAUUSD", contract_size=Decimal("100"))
    now = datetime(2026, 12, 13, 10, 5, tzinfo=timezone.utc)

    block_advice = AdviceRecord(
        id=1,
        created_at=now - timedelta(minutes=2),
        expires_at=now + timedelta(minutes=13),
        instrument="XAUUSD",
        action=AdviceAction.BLOCK,
        size_multiplier=0.0,
        news_risk="high",
        summary="FOMC rate decision in 10 minutes",
    )
    res_block = rm.evaluate_signal(
        _make_signal(),
        balance=2000.0,
        daily_realized_pnl=0.0,
        open_positions=[],
        current_tick=_make_tick(),
        spec=spec,
        kill_switch_active=False,
        latest_advice=block_advice,
        signal_already_processed=False,
        now=now,
    )
    assert res_block.approved is False
    assert res_block.advice_status == "blocked"
    assert "Vetoed" in res_block.reason

    reduce_advice = AdviceRecord(
        id=2,
        created_at=now - timedelta(minutes=2),
        expires_at=now + timedelta(minutes=13),
        instrument="XAUUSD",
        action=AdviceAction.REDUCE,
        size_multiplier=0.5,
        summary="Losing streak reduction",
    )
    res_reduce = rm.evaluate_signal(
        _make_signal(),
        balance=2000.0,
        daily_realized_pnl=0.0,
        open_positions=[],
        current_tick=_make_tick(),
        spec=spec,
        kill_switch_active=False,
        latest_advice=reduce_advice,
        signal_already_processed=False,
        now=now,
    )
    # Full size would be $20 / ($5*100) = 0.04; reduced 0.5x = 0.02
    assert res_reduce.approved is True
    assert res_reduce.lot_size == Decimal("0.02")
    assert res_reduce.advice_status == "reduced"


def test_stale_advice_is_ignored_even_if_it_was_block() -> None:
    rm = RiskManager(risk_per_trade_pct=1.0, max_daily_loss_pct=3.0, max_open_trades=1)
    spec = InstrumentSpec(instrument="XAUUSD", contract_size=Decimal("100"))
    now = datetime(2026, 12, 13, 10, 30, tzinfo=timezone.utc)

    stale_block = AdviceRecord(
        id=3,
        created_at=now - timedelta(minutes=25),
        expires_at=now - timedelta(minutes=10),
        instrument="XAUUSD",
        action=AdviceAction.BLOCK,
        size_multiplier=0.0,
        summary="Old FOMC block",
    )
    res = rm.evaluate_signal(
        _make_signal(),
        balance=2000.0,
        daily_realized_pnl=0.0,
        open_positions=[],
        current_tick=_make_tick(),
        spec=spec,
        kill_switch_active=False,
        latest_advice=stale_block,
        signal_already_processed=False,
        now=now,
    )
    assert res.approved is True
    assert res.advice_status == "stale_ignored"
    assert res.lot_size == Decimal("0.04")


def test_kill_switch_persists_across_store_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "dragio_test.db"
    store1 = SQLiteStore(db_file)
    assert store1.is_kill_switch_active() is False
    store1.set_kill_switch(True, reason="Emergency stop test")

    # Simulate process restart with a brand new SQLiteStore instance
    store2 = SQLiteStore(db_file)
    assert store2.is_kill_switch_active() is True
    assert store2.get_kill_switch_reason() == "Emergency stop test"

    rm = RiskManager()
    res = rm.evaluate_signal(
        _make_signal(),
        balance=5000.0,
        daily_realized_pnl=0.0,
        open_positions=[],
        current_tick=_make_tick(),
        spec=InstrumentSpec(instrument="XAUUSD"),
        kill_switch_active=store2.is_kill_switch_active(),
        latest_advice=None,
        signal_already_processed=False,
    )
    assert res.approved is False
    assert "Kill switch" in res.reason


def test_daily_loss_limit_blocks_new_trades() -> None:
    rm = RiskManager(risk_per_trade_pct=1.0, max_daily_loss_pct=3.0)
    res = rm.evaluate_signal(
        _make_signal(),
        balance=10000.0,
        daily_realized_pnl=-300.0,
        open_positions=[],
        current_tick=_make_tick(),
        spec=InstrumentSpec(instrument="XAUUSD"),
        kill_switch_active=False,
        latest_advice=None,
        signal_already_processed=False,
    )
    assert res.approved is False
    assert "Daily loss limit" in res.reason
