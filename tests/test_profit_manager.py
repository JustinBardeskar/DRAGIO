"""Tests for Dynamic Initial Take-Profit & Live Open-Trade Profit Manager."""

from __future__ import annotations

from decimal import Decimal

from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG, ExitConfig
from ml_dragonfly.profit_manager import (
    compute_dynamic_initial_tp,
    evaluate_open_trade_profit_action,
)

_ACTIVE_MGT_CFG = ExitConfig(
    use_partial_close=True,
    use_breakeven_lock=True,
    use_atr_trail=True,
    use_momentum_exit=True,
    use_time_exit=False,
    use_flat_before_break=False,
)


def test_dynamic_initial_tp_scales_from_cautious_to_impulse_runner() -> None:
    # Medium news -> cautious 1:1.45
    caut = compute_dynamic_initial_tp(
        direction="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        atr_14=35.0,
        regime_name="TIGHT_SCALP",
        confidence=0.60,
        h1_bias="bullish",
        news_risk="medium",
    )
    assert caut["target_rr"] == 1.45
    assert caut["take_profit"] == 48072.5

    # Strong H1 + TRENDING_INTERCEPTION + high confidence + low news -> 1:3.0 runner
    imp = compute_dynamic_initial_tp(
        direction="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        atr_14=35.0,
        regime_name="TRENDING_INTERCEPTION",
        confidence=0.72,
        h1_bias="strong_bullish",
        news_risk="low",
    )
    assert imp["target_rr"] == 3.0
    assert imp["take_profit"] == 48150.0


def test_dynamic_initial_tp_clamps_ahead_of_h1_resistance_wall() -> None:
    # Entry 48000, SL 47950 (50 risk). Raw 1:3 TP = 48150, but H1 resistance sits at 48100!
    h1_bars = [{"open": 47980.0, "high": 48100.0, "low": 47920.0, "close": 47990.0}] * 10
    res = compute_dynamic_initial_tp(
        direction="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        atr_14=35.0,
        regime_name="TRENDING_INTERCEPTION",
        confidence=0.72,
        h1_bias="strong_bullish",
        news_risk="low",
        h1_candles=h1_bars,
    )
    assert res["clamped_by"] is not None
    assert res["take_profit"] < 48100.0
    assert 1.15 <= res["target_rr"] < 2.1


def test_live_profit_manager_partial_close_at_1r_and_trailing_runner() -> None:
    # 0. Under default BASELINE_EXIT_CONFIG, partial close / BE / trail / momentum are ALL OFF!
    s_base = evaluate_open_trade_profit_action(
        side="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        open_lots=0.21,
        live_bid=48052.0,
        live_ask=48058.0,
        atr_14=35.0,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
    )
    assert s_base["action"] == "HOLD"
    assert s_base["partial_tp_taken"] is False
    assert s_base["breakeven_armed"] is False

    # 1. With active switches ON: at +1.0R on 0.21 lots -> close 0.10 lots & arm Breakeven!
    s1 = evaluate_open_trade_profit_action(
        side="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        open_lots=0.21,
        live_bid=48052.0,
        live_ask=48058.0,
        atr_14=35.0,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        exit_config=_ACTIVE_MGT_CFG,
    )
    assert s1["action"] == "PARTIAL_CLOSE"
    assert s1["close_volume"] == 0.10
    assert s1["breakeven_armed"] is True
    assert s1["partial_tp_taken"] is True
    assert s1["trailing_stop_price"] > 48000.0

    # 2. Price surges to +2.0R (48100) -> trailing stop tightens to 48100 - 35 = 48065
    s2 = evaluate_open_trade_profit_action(
        side="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        open_lots=0.11,
        live_bid=48100.0,
        live_ask=48106.0,
        atr_14=35.0,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        partial_tp_taken=True,
        breakeven_armed=True,
        trailing_stop_price=s1["trailing_stop_price"],
        peak_r=s1["peak_r"],
        exit_config=_ACTIVE_MGT_CFG,
    )
    assert s2["action"] == "HOLD"
    assert s2["trailing_stop_price"] == 48065.0

    # 3. Pullback crosses 48065 -> closes runner (TRAILING_PROFIT / GAP_TRAILING_PROFIT)!
    s3 = evaluate_open_trade_profit_action(
        side="BUY",
        entry_price=48000.0,
        stop_loss=47950.0,
        open_lots=0.11,
        live_bid=48064.0,
        live_ask=48070.0,
        atr_14=35.0,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        partial_tp_taken=True,
        breakeven_armed=True,
        trailing_active=s2["trailing_active"],
        trailing_stop_price=s2["trailing_stop_price"],
        peak_r=s2["peak_r"],
        exit_config=_ACTIVE_MGT_CFG,
    )
    assert s3["action"] == "CLOSE_FULL"
    assert "TRAILING_PROFIT" in str(s3["exit_tag"])


def test_live_profit_manager_momentum_exhaustion_lock_and_min_lot_breakeven() -> None:
    # Min lot 0.01 cannot split -> still arms Breakeven cleanly at +1.0R when enabled
    s_min = evaluate_open_trade_profit_action(
        side="SELL",
        entry_price=3700.0,
        stop_loss=3705.0,
        open_lots=0.01,
        live_bid=3694.5,
        live_ask=3694.9,
        atr_14=3.5,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        exit_config=_ACTIVE_MGT_CFG,
    )
    assert s_min["action"] == "HOLD"
    assert s_min["exit_tag"] == "BREAKEVEN_ARMED"
    assert s_min["breakeven_armed"] is True
    assert s_min["trailing_stop_price"] < 3700.0

    # Under BASELINE_EXIT_CONFIG (momentum exit OFF), momentum flip does NOT close the trade!
    s_mom_off = evaluate_open_trade_profit_action(
        side="SELL",
        entry_price=3700.0,
        stop_loss=3705.0,
        open_lots=0.05,
        live_bid=3692.0,
        live_ask=3692.4,
        atr_14=3.5,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        peak_r=1.52,
        kalman_velocity=0.60,
        ha_wick_conviction=0.70,
        exit_config=BASELINE_EXIT_CONFIG,
    )
    assert s_mom_off["action"] == "HOLD"

    # With momentum exit switch ON -> locks profit immediately!
    s_mom = evaluate_open_trade_profit_action(
        side="SELL",
        entry_price=3700.0,
        stop_loss=3705.0,
        open_lots=0.05,
        live_bid=3692.0,
        live_ask=3692.4,
        atr_14=3.5,
        volume_min=Decimal("0.01"),
        volume_step=Decimal("0.01"),
        partial_tp_taken=True,
        breakeven_armed=True,
        trailing_stop_price=3699.6,
        peak_r=1.52,
        kalman_velocity=0.60,
        ha_wick_conviction=0.70,
        exit_config=_ACTIVE_MGT_CFG,
    )
    assert s_mom["action"] == "CLOSE_FULL"
    assert s_mom["exit_tag"] == "MOMENTUM_PROFIT_LOCK"
