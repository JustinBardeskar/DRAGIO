"""Dynamic Take-Profit & Live Open-Trade Profit Manager (`profit_manager`).

Part 1 — Pre-Entry Dynamic Initial TP (`compute_dynamic_initial_tp`):
  Selects realistic initial R:R (1:1.4, 1:2.0, or 1:3.0) from live regime, H1 alignment,
  macro news risk, and Dragonfly confidence, then clamps TP just in front of nearby
  H1 swing support/resistance walls so fills happen *before* structural reversals.

Part 2 — Live Open-Trade Profit Manager (`evaluate_open_trade_profit_action`):
  Monitors open Exness Demo positions on real Bid/Ask prices:
  - At +1.0R (1:1): triggers 50% partial close (when splittable >= min lot) & arms Breakeven.
  - At >= +1.35R: trails live stop dynamically at 1.0x ATR (never loosens!).
  - On momentum exhaustion while in profit (>= +1.35R) or trailing/breakeven hit: closes runner
    to lock real gains without ever letting a strong winner turn into a full SL loss.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, ROUND_FLOOR
from typing import Any

from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG
from ml_dragonfly.exit_simulator import (
    BASELINE_EXIT_CONFIG,
    BarSnapshot,
    ExitConfig,
    TradeExitState,
    step_trade_exit,
)


def _floor_to_step(value: float, step: Decimal) -> Decimal:
    if value <= 0 or step <= 0:
        return Decimal("0")
    raw = Decimal(str(value))
    steps = (raw / step).to_integral_value(rounding=ROUND_FLOOR)
    return steps * step


def compute_dynamic_initial_tp(
    *,
    direction: str,
    entry_price: float,
    stop_loss: float,
    atr_14: float,
    regime_name: str,
    confidence: float,
    h1_bias: str = "neutral",
    news_risk: str = "low",
    h1_candles: list[dict[str, Any]] | None = None,
    point_digits: int = 2,
) -> dict[str, Any]:
    """Compute structure-aware dynamic initial Take Profit BEFORE placing the Exness order."""
    side = direction.strip().upper()
    risk_dist = abs(float(entry_price) - float(stop_loss))
    if risk_dist <= 1e-9 or side not in ("BUY", "SELL"):
        return {
            "take_profit": None,
            "target_rr": 0.0,
            "base_rr": 0.0,
            "clamped_by": None,
            "reason": "Invalid entry/SL distance.",
        }

    h1_l = h1_bias.strip().lower()
    news_l = news_risk.strip().lower()

    h1_aligned = (side == "BUY" and h1_l in ("bullish", "strong_bullish")) or (
        side == "SELL" and h1_l in ("bearish", "strong_bearish")
    )
    h1_strong = (side == "BUY" and h1_l == "strong_bullish") or (
        side == "SELL" and h1_l == "strong_bearish"
    )

    # 1. Dynamic R:R selection from live regime + H1 alignment + news + conviction
    if news_l == "medium" or not h1_aligned:
        base_rr = 1.45
        rr_reason = f"cautious 1:{base_rr:.2f} (news={news_l}, H1={h1_l})"
    elif regime_name == "TRENDING_INTERCEPTION" and h1_strong and confidence >= 0.65 and news_l == "low":
        base_rr = 3.0
        rr_reason = f"impulse runner 1:3.0 (strong H1 + conf={confidence:.2f})"
    elif h1_aligned and (regime_name == "TRENDING_INTERCEPTION" or confidence >= 0.60):
        base_rr = 2.2
        rr_reason = f"H1-aligned trend 1:{base_rr:.1f} (conf={confidence:.2f})"
    else:
        base_rr = 1.8
        rr_reason = f"standard aligned 1:{base_rr:.1f}"

    raw_tp = entry_price + base_rr * risk_dist if side == "BUY" else entry_price - base_rr * risk_dist
    final_tp = raw_tp
    clamped_by: str | None = None

    # 2. Structure-aware clamping: never place TP right behind a major 24h H1 swing wall
    if h1_candles and len(h1_candles) >= 6:
        recent_h1 = h1_candles[-24:]
        buffer = max(0.15 * float(atr_14), 0.08 * risk_dist)
        min_tp_dist = 1.15 * risk_dist

        if side == "BUY":
            # Nearest H1 swing highs strictly above entry + min_tp_dist and below raw_tp
            walls = [
                float(b["high"])
                for b in recent_h1
                if (entry_price + min_tp_dist) < (float(b["high"]) - buffer) < raw_tp
            ]
            if walls:
                nearest_wall = min(walls)
                final_tp = nearest_wall - buffer
                clamped_by = f"H1 resistance ({nearest_wall:.{point_digits}f})"
        else:
            walls = [
                float(b["low"])
                for b in recent_h1
                if raw_tp < (float(b["low"]) + buffer) < (entry_price - min_tp_dist)
            ]
            if walls:
                nearest_wall = max(walls)
                final_tp = nearest_wall + buffer
                clamped_by = f"H1 support ({nearest_wall:.{point_digits}f})"

    final_tp = round(final_tp, point_digits)
    final_rr = round(abs(final_tp - entry_price) / risk_dist, 2)
    clamp_note = f", pulled ahead of {clamped_by}" if clamped_by else ""
    reason = f"Dynamic initial TP={final_tp} (1:{final_rr:.2f} R:R — {rr_reason}{clamp_note})."

    return {
        "take_profit": final_tp,
        "target_rr": final_rr,
        "base_rr": base_rr,
        "clamped_by": clamped_by,
        "reason": reason,
    }


def evaluate_open_trade_profit_action(
    *,
    side: str,
    entry_price: float,
    stop_loss: float,
    open_lots: float,
    live_bid: float,
    live_ask: float,
    atr_14: float,
    volume_min: Decimal,
    volume_step: Decimal,
    partial_tp_taken: bool = False,
    breakeven_armed: bool = False,
    trailing_stop_price: float | None = None,
    peak_r: float = 0.0,
    kalman_velocity: float = 0.0,
    ha_wick_conviction: float = 0.0,
    take_profit: float = 0.0,
    bars_held: int = 0,
    max_bars: int = 45,
    bar_time: datetime | None = None,
    bid_open: float | None = None,
    bid_high: float | None = None,
    bid_low: float | None = None,
    ask_open: float | None = None,
    ask_high: float | None = None,
    ask_low: float | None = None,
    trailing_active: bool = False,
    realized_r: float = 0.0,
    remaining_weight: float = 1.0,
    advance_bar: bool = False,
    exit_config: ExitConfig = BASELINE_EXIT_CONFIG,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
) -> dict[str, Any]:
    """Evaluate an open trade using the ONE unified `step_trade_exit` simulator and `ExitConfig`.

    Default `exit_config = BASELINE_EXIT_CONFIG`: fixed SL + fixed TP + time exit + flat-before-break ONLY.
    Partial close, breakeven lock, ATR trail, and momentum-exhaustion exit are OFF unless explicitly enabled
    on `exit_config` — guaranteeing 100% behavioral parity between backtester and live profit manager.
    """
    side_u = side.strip().upper()
    risk_dist = abs(float(entry_price) - float(stop_loss))
    if risk_dist <= 1e-9 or open_lots <= 0 or side_u not in ("BUY", "SELL"):
        return {
            "action": "HOLD",
            "exit_tag": None,
            "close_volume": 0.0,
            "current_r": 0.0,
            "total_r": realized_r,
            "peak_r": peak_r,
            "partial_tp_taken": partial_tp_taken,
            "breakeven_armed": breakeven_armed,
            "trailing_active": trailing_active,
            "trailing_stop_price": trailing_stop_price,
            "remaining_weight": remaining_weight,
            "realized_r": realized_r,
            "gap_stop_filled": False,
            "reason": "Insufficient entry/SL geometry for trade exit evaluation.",
        }

    # Active stop loss is trailing_stop_price if already armed/tightened, else initial stop_loss
    active_sl = float(stop_loss)
    if trailing_stop_price is not None:
        t_sl = float(trailing_stop_price)
        active_sl = max(active_sl, t_sl) if side_u == "BUY" else min(active_sl, t_sl)

    state = TradeExitState(
        side=side_u,
        entry_price=float(entry_price),
        initial_stop_loss=float(stop_loss),
        stop_loss=active_sl,
        take_profit=float(take_profit),
        entry_atr=max(float(atr_14), risk_dist * 0.5),
        max_bars=int(max_bars),
        bars_held=int(bars_held),
        remaining_weight=float(remaining_weight),
        realized_r=float(realized_r),
        partial_taken=bool(partial_tp_taken),
        breakeven_armed=bool(breakeven_armed),
        trailing_active=bool(trailing_active or (breakeven_armed and trailing_stop_price is not None and peak_r >= exit_config.trail_trigger_r)),
        peak_r=float(peak_r),
    )

    bar = BarSnapshot(
        bid_open=float(live_bid if bid_open is None else bid_open),
        bid_high=float(live_bid if bid_high is None else bid_high),
        bid_low=float(live_bid if bid_low is None else bid_low),
        bid_close=float(live_bid),
        ask_open=float(live_ask if ask_open is None else ask_open),
        ask_high=float(live_ask if ask_high is None else ask_high),
        ask_low=float(live_ask if ask_low is None else ask_low),
        ask_close=float(live_ask),
        atr=float(atr_14),
        time=bar_time,
        kalman_velocity=float(kalman_velocity),
        ha_wick_conviction=float(ha_wick_conviction),
    )

    dec = step_trade_exit(
        state,
        bar,
        exit_config=exit_config,
        cost_config=cost_config,
        advance_bar=advance_bar,
    )
    st = dec.state
    out_trail = (
        round(st.stop_loss, 5)
        if (st.breakeven_armed or st.trailing_active or trailing_stop_price is not None)
        else None
    )

    if dec.action == "CLOSE_FULL":
        return {
            "action": "CLOSE_FULL",
            "exit_tag": dec.exit_tag,
            "close_volume": round(open_lots, 4),
            "fill_price": dec.fill_price,
            "current_r": round(dec.current_r, 4),
            "total_r": round(dec.total_r, 4),
            "peak_r": round(st.peak_r, 4),
            "partial_tp_taken": st.partial_taken,
            "breakeven_armed": st.breakeven_armed,
            "trailing_active": st.trailing_active,
            "trailing_stop_price": out_trail,
            "remaining_weight": st.remaining_weight,
            "realized_r": round(st.realized_r, 4),
            "gap_stop_filled": dec.gap_stop_filled,
            "reason": dec.reason,
        }

    if dec.action == "PARTIAL_CLOSE":
        half_vol = _floor_to_step(open_lots * float(exit_config.partial_fraction), volume_step)
        rem_vol = Decimal(str(open_lots)) - half_vol
        if half_vol >= volume_min and rem_vol >= volume_min:
            return {
                "action": "PARTIAL_CLOSE",
                "exit_tag": dec.exit_tag,
                "close_volume": float(half_vol),
                "fill_price": dec.fill_price,
                "current_r": round(dec.current_r, 4),
                "total_r": round(dec.total_r, 4),
                "peak_r": round(st.peak_r, 4),
                "partial_tp_taken": st.partial_taken,
                "breakeven_armed": st.breakeven_armed,
                "trailing_active": st.trailing_active,
                "trailing_stop_price": out_trail,
                "remaining_weight": st.remaining_weight,
                "realized_r": round(st.realized_r, 4),
                "gap_stop_filled": False,
                "reason": dec.reason,
            }
        # Lot too small to split (e.g., 0.01) -> hold full position with Breakeven armed if enabled
        return {
            "action": "HOLD",
            "exit_tag": "BREAKEVEN_ARMED" if st.breakeven_armed else None,
            "close_volume": 0.0,
            "fill_price": None,
            "current_r": round(dec.current_r, 4),
            "total_r": round(dec.total_r, 4),
            "peak_r": round(st.peak_r, 4),
            "partial_tp_taken": True,
            "breakeven_armed": st.breakeven_armed,
            "trailing_active": st.trailing_active,
            "trailing_stop_price": out_trail,
            "remaining_weight": float(remaining_weight),
            "realized_r": round(float(realized_r), 4),
            "gap_stop_filled": False,
            "reason": (
                f"Lot {open_lots} cannot split below {volume_min}; holding full position "
                f"(breakeven_armed={st.breakeven_armed}, sl={out_trail})."
            ),
        }

    return {
        "action": "HOLD",
        "exit_tag": dec.exit_tag,
        "close_volume": 0.0,
        "fill_price": None,
        "current_r": round(dec.current_r, 4),
        "total_r": round(dec.total_r, 4),
        "peak_r": round(st.peak_r, 4),
        "partial_tp_taken": st.partial_taken,
        "breakeven_armed": st.breakeven_armed,
        "trailing_active": st.trailing_active,
        "trailing_stop_price": out_trail,
        "remaining_weight": st.remaining_weight,
        "realized_r": round(st.realized_r, 4),
        "gap_stop_filled": False,
        "reason": dec.reason,
    }
