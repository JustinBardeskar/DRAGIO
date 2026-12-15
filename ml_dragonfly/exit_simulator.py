"""ONE Unified Exit Simulator (`ml_dragonfly/exit_simulator.py`) shared by Backtester and Live Profit Manager.

Design principles:
  - Every advanced exit feature is an explicit boolean switch on `ExitConfig`.
  - `BASELINE_EXIT_CONFIG` has ONLY: fixed SL + fixed TP + time exit + flat-before-scheduled-break.
    Partial close (+1R), breakeven lock, ATR trail, momentum exhaustion, and dynamic initial TP are
    ALL OFF by default and will be tested one-by-one in Phase 3 on research data only.
  - Honest gap-through stop fills: if a bar opens beyond SL (or trailing/BE stop), the fill occurs at
    the bar's open (worse than stop price), NEVER at the stop price.
  - Strictly conservative intrabar tie-break: SL is always checked BEFORE TP; breakeven & trailing stop
    updates take effect only on subsequent bars/steps (zero intrabar lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from ml_dragonfly.cost_model import DEFAULT_COST_CONFIG, CostConfig, compute_slippage
from ml_dragonfly.market_schedule import should_force_flat_before_break


@dataclass(frozen=True)
class ExitConfig:
    """Explicit switchboard for every exit mechanism. Defaults = lean BASELINE config."""

    use_partial_close: bool = False
    use_breakeven_lock: bool = False
    use_atr_trail: bool = False
    use_momentum_exit: bool = False
    use_time_exit: bool = True
    use_flat_before_break: bool = True
    use_dynamic_initial_tp: bool = False

    # Pinned baseline SL/TP/horizon parameters (Phase 2 Item 3: SL=1.30x, TP=2.40x M5 ATR, max_bars=48)
    sl_atr_mult: float = 1.30
    tp_atr_mult: float = 2.40
    max_bars: int = 48

    # Parameters (active only when the corresponding switch above is True)
    partial_trigger_r: float = 1.0
    partial_fraction: float = 0.50
    breakeven_trigger_r: float = 1.0
    breakeven_offset_r: float = 0.08
    trail_trigger_r: float = 1.35
    trail_atr_mult: float = 1.0
    momentum_vel_threshold: float = 0.35
    momentum_ha_threshold: float = 0.45
    flat_buffer_minutes: int = 5
    min_entry_minutes_before_break: int | None = None
    reopen_cooldown_minutes: int = 15
    apply_stop_slippage: bool = True


BASELINE_EXIT_CONFIG = ExitConfig()


@dataclass
class TradeExitState:
    """Mutable per-trade state stepped identically in backtest bars and live profit management."""

    side: str  # "BUY" | "SELL"
    entry_price: float
    initial_stop_loss: float
    stop_loss: float
    take_profit: float
    entry_atr: float
    max_bars: int = 48
    bars_held: int = 0
    remaining_weight: float = 1.0
    realized_r: float = 0.0
    partial_taken: bool = False
    breakeven_armed: bool = False
    trailing_active: bool = False
    peak_r: float = 0.0
    closed: bool = False
    exit_tag: str | None = None
    exit_price: float | None = None
    gap_stop_filled: bool = False

    @property
    def risk_dist(self) -> float:
        return max(abs(float(self.entry_price) - float(self.initial_stop_loss)), 1e-6)


@dataclass(frozen=True)
class BarSnapshot:
    """Single M1 bar (or live quote snapshot with open=high=low=close) fed into `step_trade_exit`."""

    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    atr: float = 0.0
    time: datetime | None = None
    kalman_velocity: float = 0.0
    ha_wick_conviction: float = 0.0


@dataclass(frozen=True)
class StepDecision:
    """Action returned by `step_trade_exit` for one bar/tick."""

    action: str  # "HOLD" | "PARTIAL_CLOSE" | "CLOSE_FULL"
    exit_tag: str | None
    close_fraction: float  # fraction of INITIAL position closed on this step (0.0 .. 1.0)
    fill_price: float | None
    current_r: float
    total_r: float
    gap_stop_filled: bool
    reason: str
    state: TradeExitState


def _signed_r(side: str, entry: float, price: float, risk_dist: float) -> float:
    return ((price - entry) if side == "BUY" else (entry - price)) / risk_dist


def step_trade_exit(
    state: TradeExitState,
    bar: BarSnapshot,
    *,
    exit_config: ExitConfig = BASELINE_EXIT_CONFIG,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    force_flat_now: bool | None = None,
    advance_bar: bool = True,
) -> StepDecision:
    """Advance `state` by one bar/tick using the unified exit rules.

    Args:
      force_flat_now: Optional precomputed boolean from `compute_calendar_schedule_arrays`
                      for fast vectorized backtests; if None, computed causally from `bar.time`.
      advance_bar: True on each new closed M1 bar (increments `bars_held`); live 15s intra-bar
                   polls can pass `advance_bar=False` and set `bars_held` from elapsed minutes.
    """
    st = replace(state)
    side = st.side.strip().upper()
    if side not in ("BUY", "SELL"):
        raise ValueError(f"Invalid trade side: {state.side!r}")
    if st.closed or st.remaining_weight <= 1e-9:
        return StepDecision(
            action="HOLD",
            exit_tag=st.exit_tag,
            close_fraction=0.0,
            fill_price=st.exit_price,
            current_r=0.0,
            total_r=st.realized_r,
            gap_stop_filled=st.gap_stop_filled,
            reason="Position already closed.",
            state=st,
        )

    if advance_bar:
        st.bars_held += 1

    risk_dist = st.risk_dist
    slip = compute_slippage(st.entry_atr, cost_config) if exit_config.apply_stop_slippage else 0.0
    mkt_slip = compute_slippage(st.entry_atr, cost_config)

    # Current close-based R (for telemetry & momentum exit)
    close_exit_px = bar.bid_close if side == "BUY" else bar.ask_close
    current_r = _signed_r(side, st.entry_price, close_exit_px, risk_dist)

    # 1. Conservative Stop-Loss / Trailing Stop check FIRST (WITH HONEST GAP-THROUGH OPEN FILLS!)
    if st.stop_loss > 0.0:
        if side == "BUY":
            gap_hit = bar.bid_open <= st.stop_loss
            low_hit = bar.bid_low <= st.stop_loss
            if gap_hit:
                fill_px = bar.bid_open - slip
            elif low_hit:
                fill_px = st.stop_loss - slip
            else:
                fill_px = None
        else:
            gap_hit = bar.ask_open >= st.stop_loss
            low_hit = bar.ask_high >= st.stop_loss
            if gap_hit:
                fill_px = bar.ask_open + slip
            elif low_hit:
                fill_px = st.stop_loss + slip
            else:
                fill_px = None

        if fill_px is not None:
            leg_r = _signed_r(side, st.entry_price, fill_px, risk_dist)
            closed_frac = st.remaining_weight
            st.realized_r += closed_frac * leg_r
            st.remaining_weight = 0.0
            st.closed = True
            st.exit_price = fill_px
            st.gap_stop_filled = bool(gap_hit)
            if st.trailing_active:
                tag = "GAP_TRAILING_PROFIT" if gap_hit else "TRAILING_PROFIT"
            elif st.breakeven_armed:
                tag = "GAP_BREAKEVEN_PROTECT" if gap_hit else "BREAKEVEN_PROTECT"
            else:
                tag = "GAP_STOP_LOSS" if gap_hit else "STOP_LOSS"
            st.exit_tag = tag
            return StepDecision(
                action="CLOSE_FULL",
                exit_tag=tag,
                close_fraction=closed_frac,
                fill_price=fill_px,
                current_r=leg_r,
                total_r=st.realized_r,
                gap_stop_filled=bool(gap_hit),
                reason=(
                    f"{tag}: {side} filled at {fill_px:.4f} (stop={st.stop_loss:.4f}, "
                    f"gap_through={gap_hit}, total_r={st.realized_r:+.3f}R)."
                ),
                state=st,
            )

    # 2. Take-Profit check (Limit order: no stop-market slippage)
    if st.take_profit > 0.0:
        tp_hit = (side == "BUY" and bar.bid_high >= st.take_profit) or (
            side == "SELL" and bar.ask_low <= st.take_profit
        )
        if tp_hit:
            fill_px = st.take_profit
            leg_r = _signed_r(side, st.entry_price, fill_px, risk_dist)
            closed_frac = st.remaining_weight
            st.realized_r += closed_frac * leg_r
            st.remaining_weight = 0.0
            st.closed = True
            st.exit_price = fill_px
            st.exit_tag = "TAKE_PROFIT"
            return StepDecision(
                action="CLOSE_FULL",
                exit_tag="TAKE_PROFIT",
                close_fraction=closed_frac,
                fill_price=fill_px,
                current_r=leg_r,
                total_r=st.realized_r,
                gap_stop_filled=False,
                reason=f"TAKE_PROFIT: {side} hit TP {fill_px:.4f} (total_r={st.realized_r:+.3f}R).",
                state=st,
            )

    # 3. Deterministic Scheduled-Break Force-Flat (calendar rule: zero future knowledge)
    if exit_config.use_flat_before_break:
        do_flat = (
            bool(force_flat_now)
            if force_flat_now is not None
            else (
                bar.time is not None
                and should_force_flat_before_break(bar.time, buffer_minutes=exit_config.flat_buffer_minutes)
            )
        )
        if do_flat:
            fill_px = (bar.bid_close - mkt_slip) if side == "BUY" else (bar.ask_close + mkt_slip)
            leg_r = _signed_r(side, st.entry_price, fill_px, risk_dist)
            closed_frac = st.remaining_weight
            st.realized_r += closed_frac * leg_r
            st.remaining_weight = 0.0
            st.closed = True
            st.exit_price = fill_px
            st.exit_tag = "FLAT_BEFORE_BREAK"
            return StepDecision(
                action="CLOSE_FULL",
                exit_tag="FLAT_BEFORE_BREAK",
                close_fraction=closed_frac,
                fill_price=fill_px,
                current_r=leg_r,
                total_r=st.realized_r,
                gap_stop_filled=False,
                reason=f"FLAT_BEFORE_BREAK: force-flattening {side} at {fill_px:.4f} before scheduled market break ({st.realized_r:+.3f}R).",
                state=st,
            )

    # 4. Fast-Abort Time Exit (enforced identically in backtest AND live)
    if exit_config.use_time_exit and st.max_bars > 0 and st.bars_held >= st.max_bars:
        fill_px = (bar.bid_close - mkt_slip) if side == "BUY" else (bar.ask_close + mkt_slip)
        leg_r = _signed_r(side, st.entry_price, fill_px, risk_dist)
        closed_frac = st.remaining_weight
        st.realized_r += closed_frac * leg_r
        st.remaining_weight = 0.0
        st.closed = True
        st.exit_price = fill_px
        st.exit_tag = "TIME_EXIT"
        return StepDecision(
            action="CLOSE_FULL",
            exit_tag="TIME_EXIT",
            close_fraction=closed_frac,
            fill_price=fill_px,
            current_r=leg_r,
            total_r=st.realized_r,
            gap_stop_filled=False,
            reason=f"TIME_EXIT: {side} reached {st.bars_held}/{st.max_bars} bars; closing at {fill_px:.4f} ({st.realized_r:+.3f}R).",
            state=st,
        )

    # 5. Causal MFE / Peak-R tracking & Optional Active Profit Management (ALL OFF in BASELINE_EXIT_CONFIG!)
    mfe_px = bar.bid_high if side == "BUY" else bar.ask_low
    mfe_r = _signed_r(side, st.entry_price, mfe_px, risk_dist)
    st.peak_r = max(st.peak_r, mfe_r, current_r)

    partial_triggered = False
    partial_fill_px: float | None = None
    partial_closed_frac = 0.0

    # 5a. Optional Partial Close at +1.0R
    if exit_config.use_partial_close and not st.partial_taken and mfe_r >= exit_config.partial_trigger_r:
        trig_px = (
            st.entry_price + exit_config.partial_trigger_r * risk_dist
            if side == "BUY"
            else st.entry_price - exit_config.partial_trigger_r * risk_dist
        )
        # In close-only live mode (mfe_px == close_exit_px), fill at actual close; in intrabar mode at trigger level
        is_close_only = abs(mfe_px - close_exit_px) < 1e-12
        partial_fill_px = close_exit_px if is_close_only else trig_px
        partial_closed_frac = st.remaining_weight * float(exit_config.partial_fraction)
        leg_r = _signed_r(side, st.entry_price, partial_fill_px, risk_dist)
        st.realized_r += partial_closed_frac * leg_r
        st.remaining_weight = max(0.0, st.remaining_weight - partial_closed_frac)
        st.partial_taken = True
        partial_triggered = True

    # 5b. Optional Breakeven Lock at +1.0R (takes effect NEXT bar onward!)
    be_newly_armed = False
    if exit_config.use_breakeven_lock and not st.breakeven_armed and mfe_r >= exit_config.breakeven_trigger_r:
        be_floor = (
            st.entry_price + exit_config.breakeven_offset_r * risk_dist
            if side == "BUY"
            else st.entry_price - exit_config.breakeven_offset_r * risk_dist
        )
        st.stop_loss = max(st.stop_loss, be_floor) if side == "BUY" else min(st.stop_loss, be_floor)
        st.breakeven_armed = True
        be_newly_armed = True

    # 5c. Optional ATR Trailing Stop at >= +1.35R (takes effect NEXT bar onward!)
    if exit_config.use_atr_trail and st.peak_r >= exit_config.trail_trigger_r:
        bar_atr = max(float(bar.atr) if bar.atr > 0.0 else st.entry_atr, risk_dist * 0.5)
        cand_sl = (
            mfe_px - exit_config.trail_atr_mult * bar_atr
            if side == "BUY"
            else mfe_px + exit_config.trail_atr_mult * bar_atr
        )
        st.stop_loss = max(st.stop_loss, cand_sl) if side == "BUY" else min(st.stop_loss, cand_sl)
        st.trailing_active = True

    # 5d. Optional Momentum Exhaustion Profit Lock (OFF in baseline!)
    if exit_config.use_momentum_exit and current_r >= exit_config.trail_trigger_r:
        flipped = (
            side == "BUY"
            and bar.kalman_velocity < -exit_config.momentum_vel_threshold
            and bar.ha_wick_conviction < -exit_config.momentum_ha_threshold
        ) or (
            side == "SELL"
            and bar.kalman_velocity > exit_config.momentum_vel_threshold
            and bar.ha_wick_conviction > exit_config.momentum_ha_threshold
        )
        if flipped:
            fill_px = (bar.bid_close - mkt_slip) if side == "BUY" else (bar.ask_close + mkt_slip)
            leg_r = _signed_r(side, st.entry_price, fill_px, risk_dist)
            closed_frac = st.remaining_weight
            st.realized_r += closed_frac * leg_r
            st.remaining_weight = 0.0
            st.closed = True
            st.exit_price = fill_px
            st.exit_tag = "MOMENTUM_PROFIT_LOCK"
            return StepDecision(
                action="CLOSE_FULL",
                exit_tag="MOMENTUM_PROFIT_LOCK",
                close_fraction=closed_frac,
                fill_price=fill_px,
                current_r=leg_r,
                total_r=st.realized_r,
                gap_stop_filled=False,
                reason=(
                    f"MOMENTUM_PROFIT_LOCK (+{current_r:.2f}R): Kalman velocity ({bar.kalman_velocity:+.2f}) "
                    f"& HA ({bar.ha_wick_conviction:+.2f}) reversed."
                ),
                state=st,
            )

    est_total_r = st.realized_r + st.remaining_weight * current_r
    if partial_triggered:
        return StepDecision(
            action="PARTIAL_CLOSE",
            exit_tag="PARTIAL_TP_1R",
            close_fraction=partial_closed_frac,
            fill_price=partial_fill_px,
            current_r=current_r,
            total_r=est_total_r,
            gap_stop_filled=False,
            reason=f"PARTIAL_TP_1R: banked {partial_closed_frac*100:.0f}% at {partial_fill_px:.4f}; SL={st.stop_loss:.4f}.",
            state=st,
        )

    return StepDecision(
        action="HOLD",
        exit_tag="BREAKEVEN_ARMED" if be_newly_armed else None,
        close_fraction=0.0,
        fill_price=None,
        current_r=current_r,
        total_r=est_total_r,
        gap_stop_filled=False,
        reason=f"Holding {side} ({current_r:+.2f}R, peak +{st.peak_r:.2f}R, bar {st.bars_held}/{st.max_bars}).",
        state=st,
    )
