"""Real Bid/Ask Backtester powered by the ONE Unified Exit Simulator, Shared Cost Floor & Calendar Schedule.

Guarantees:
  - Uses `apply_cost_floor` (`$0.24` normal, `$0.32` 21-23 UTC rollover, `cost_multiplier`, `0.02 * M5 ATR` slippage).
  - Uses deterministic US-Eastern calendar schedule (`market_schedule.py`, ZERO future knowledge of unscheduled gaps).
  - Uses `step_trade_exit` from `exit_simulator.py` with `BASELINE_EXIT_CONFIG` by default
    (fixed SL + fixed TP + time exit + flat-before-scheduled-break; fancy exits OFF by default).
  - Honest gap-through stop fills: if a bar opens beyond SL (or trailing stop), fills at bar open (worse than SL).
  - Refuses locked holdout rows unless `allow_holdout=True` (exclusively for Phase 5 `final_holdout_test.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from ml_dragonfly.cost_model import (
    DEFAULT_COST_CONFIG,
    CostConfig,
    PricingVersion,
    apply_cost_floor,
    compute_slippage,
    compute_trade_diagnostic_cost_r_v2,
    extract_v2_coverage_bundle,
    prepare_v2_incomplete_bar_step,
    raise_v2_incomplete_bar_continuity_error,
    resolve_v2_require_observed,
    validate_v2_bar_quotes_for_step,
    validate_v2_fill_bar_continuity,
    validate_v2_holding_bar_continuity,
)
from ml_dragonfly.exit_simulator import (
    BASELINE_EXIT_CONFIG,
    BarSnapshot,
    ExitConfig,
    TradeExitState,
    step_trade_exit,
)
from ml_dragonfly.holdout_guard import assert_no_holdout_rows
from ml_dragonfly.labeling import LABEL_STRIKE_BUY, LABEL_STRIKE_SELL
from ml_dragonfly.market_schedule import compute_calendar_schedule_arrays


@dataclass
class BacktestMetrics:
    total_bars: int
    trades_taken: int
    perch_rate_pct: float
    win_rate_pct: float
    tp_hits: int
    sl_hits: int
    fast_aborts: int
    profit_factor: float
    expectancy_r: float
    net_r: float
    max_drawdown_r: float
    breakeven_saves: int = 0
    gap_stop_fills: int = 0
    flat_before_break_exits: int = 0
    avg_cost_r: float = 0.0
    trade_records: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_bars": self.total_bars,
            "trades_taken": self.trades_taken,
            "perch_rate_pct": round(self.perch_rate_pct, 2),
            "win_rate_pct": round(self.win_rate_pct, 2),
            "tp_hits": self.tp_hits,
            "sl_hits": self.sl_hits,
            "fast_aborts": self.fast_aborts,
            "breakeven_saves": self.breakeven_saves,
            "gap_stop_fills": self.gap_stop_fills,
            "flat_before_break_exits": self.flat_before_break_exits,
            "profit_factor": round(self.profit_factor, 3),
            "expectancy_r": round(self.expectancy_r, 4),
            "avg_cost_r": round(self.avg_cost_r, 4),
            "net_r": round(self.net_r, 3),
            "max_drawdown_r": round(self.max_drawdown_r, 3),
        }


def run_real_price_backtest(
    candles_df: pd.DataFrame,
    features_df: pd.DataFrame,
    actions: np.ndarray,
    abort_horizons: np.ndarray | None = None,
    *,
    slippage_atr_frac: float | None = None,
    enable_breakeven_trail: bool | None = None,
    exit_config: ExitConfig | None = None,
    cost_config: CostConfig | None = None,
    allow_holdout: bool = False,
    reopen_cooldown_bars: int | None = None,
    pricing_version: PricingVersion = "v1",
    require_observed_quotes: bool | None = None,
) -> BacktestMetrics:
    """Simulate sequential 1-position-at-a-time trades using the unified exit simulator & shared cost floor."""
    assert_no_holdout_rows(candles_df, allow_holdout=allow_holdout)
    n = len(candles_df)
    if n == 0:
        return BacktestMetrics(0, 0, 100.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)

    # Resolve shared CostConfig
    ccfg = cost_config or DEFAULT_COST_CONFIG
    if slippage_atr_frac is not None:
        ccfg = replace(ccfg, slippage_atr_frac=float(slippage_atr_frac))

    # Resolve unified ExitConfig (default = lean BASELINE_EXIT_CONFIG)
    ecfg = exit_config or BASELINE_EXIT_CONFIG
    if exit_config is None and enable_breakeven_trail is True:
        ecfg = replace(ecfg, use_breakeven_lock=True, use_atr_trail=True)
    if reopen_cooldown_bars is not None:
        ecfg = replace(ecfg, reopen_cooldown_minutes=int(reopen_cooldown_bars))

    # Apply ONE shared cost floor ($0.24 normal, $0.32 rollover, cost_multiplier) to FILLS ONLY
    is_v2 = pricing_version == "v2"
    req_obs = resolve_v2_require_observed(pricing_version, require_observed_quotes)
    priced = apply_cost_floor(
        candles_df,
        ccfg,
        pricing_version=pricing_version,
        bar_minutes=1 if is_v2 else None,
        require_observed_quotes=req_obs,
    )
    bid_open = priced["open"].to_numpy(dtype=np.float64)
    bid_high = priced["high"].to_numpy(dtype=np.float64)
    bid_low = priced["low"].to_numpy(dtype=np.float64)
    bid_close = priced["close"].to_numpy(dtype=np.float64)
    ask_open = priced["ask_open"].to_numpy(dtype=np.float64)
    ask_high = priced["ask_high"].to_numpy(dtype=np.float64)
    ask_low = priced["ask_low"].to_numpy(dtype=np.float64)
    ask_close = priced["ask_close"].to_numpy(dtype=np.float64)
    ask_low_lower = priced["ask_low_lower"].to_numpy(dtype=np.float64) if is_v2 else None
    ask_low_upper = priced["ask_low_upper"].to_numpy(dtype=np.float64) if is_v2 else None
    eff_spread = priced["effective_spread"].to_numpy(dtype=np.float64)
    eff_open_spread = priced["effective_open_spread"].to_numpy(dtype=np.float64) if is_v2 else eff_spread
    eff_close_spread = priced["effective_close_spread"].to_numpy(dtype=np.float64) if is_v2 else eff_spread
    intrabar_status = priced["intrabar_ask_status"].to_numpy(dtype=object) if is_v2 else None
    open_prov = priced["open_quote_provenance"].to_numpy(dtype=object) if is_v2 else None
    close_prov = priced["close_quote_provenance"].to_numpy(dtype=object) if is_v2 else None
    bar_times = pd.to_datetime(priced["time"], utc=True) if (is_v2 and "time" in priced.columns) else None
    bar_close_times = pd.to_datetime(priced["close_time"], utc=True) if (is_v2 and "close_time" in priced.columns) else None
    open_quote_times = pd.to_datetime(priced["open_quote_time"], utc=True) if (is_v2 and "open_quote_time" in priced.columns) else None
    close_quote_times = pd.to_datetime(priced["close_quote_time"], utc=True) if (is_v2 and "close_quote_time" in priced.columns) else None
    cov_bundle = (
        extract_v2_coverage_bundle(priced, bar_close_times=bar_close_times, close_quote_times=close_quote_times)
        if is_v2
        else None
    )
    prefix_ecfg = (
        replace(ecfg, use_flat_before_break=False, use_time_exit=False, use_momentum_exit=False)
        if is_v2
        else ecfg
    )

    atr = (
        features_df["m5_atr_14"].to_numpy(dtype=np.float64)
        if "m5_atr_14" in features_df.columns
        else features_df["atr_14"].to_numpy(dtype=np.float64)
    )
    k_vel = (
        features_df["kalman_velocity"].to_numpy(dtype=np.float64)
        if "kalman_velocity" in features_df.columns
        else np.zeros(n, dtype=np.float64)
    )
    ha_conv = (
        features_df["ha_wick_conviction"].to_numpy(dtype=np.float64)
        if "ha_wick_conviction" in features_df.columns
        else np.zeros(n, dtype=np.float64)
    )

    # Deterministic calendar schedule (ZERO future knowledge of unscheduled gaps!)
    has_time = "time" in priced.columns
    if has_time:
        sched = compute_calendar_schedule_arrays(
            priced["time"],
            reopen_cooldown_minutes=ecfg.reopen_cooldown_minutes,
            flat_buffer_minutes=ecfg.flat_buffer_minutes,
        )
        mins_until_break = sched["mins_until_break"]
        in_reopen_cooldown = sched["in_reopen_cooldown"]
        force_flat_arr = sched["force_flat"]
    else:
        mins_until_break = np.full(n, 9999.0, dtype=np.float64)
        in_reopen_cooldown = np.zeros(n, dtype=bool)
        force_flat_arr = np.zeros(n, dtype=bool)

    # Pinned baseline SL/TP/horizon from unified ExitConfig (SL=1.30x, TP=2.40x M5 ATR, max_bars=48)
    sl_mult_fixed = float(ecfg.sl_atr_mult)
    tp_mult_fixed = float(ecfg.tp_atr_mult)
    max_bars_fixed = int(ecfg.max_bars)
    day_strs = (
        pd.to_datetime(priced["time"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        if has_time
        else None
    )

    r_results: list[float] = []
    cost_r_results: list[float] = []
    trade_records: list[dict[str, Any]] = []
    tp_hits = 0
    sl_hits = 0
    fast_aborts = 0
    breakeven_saves = 0
    gap_stop_fills = 0
    flat_before_break_exits = 0

    i = 0
    while i < n - 1:
        act = int(actions[i])
        if act not in (LABEL_STRIKE_BUY, LABEL_STRIKE_SELL):
            i += 1
            continue

        a = max(float(atr[i]), 1e-6)
        tp_mult = tp_mult_fixed
        sl_mult = sl_mult_fixed
        max_bars = (
            int(np.clip(round(0.35 * float(abort_horizons[i]) + 0.65 * max_bars_fixed), 18, 60))
            if abort_horizons is not None
            else max_bars_fixed
        )

        # Deterministic calendar entry gate (causal: live loop uses the exact same calendar rule!)
        entry_break_cutoff = (
            float(max(ecfg.flat_buffer_minutes, ecfg.min_entry_minutes_before_break))
            if ecfg.min_entry_minutes_before_break is not None
            else float(max_bars + ecfg.flat_buffer_minutes)
        )
        if in_reopen_cooldown[i] or (
            ecfg.use_flat_before_break
            and (force_flat_arr[i] or mins_until_break[i] <= entry_break_cutoff)
        ):
            i += 1
            continue

        slip = compute_slippage(a, ccfg)
        risk_dist = sl_mult * a
        fill_bar = i + 1

        # Unified realistic fill convention: NEXT BAR'S OPEN +/- effective spread and slippage
        if is_v2:
            validate_v2_fill_bar_continuity(
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                signal_idx=i,
                fill_idx=fill_bar,
                bar_minutes=1,
                path="m1_backtest",
                open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
            )
        if act == LABEL_STRIKE_BUY:
            side = "BUY"
            if is_v2:
                ao_f = float(ask_open[fill_bar])
                op_f = str(open_prov[fill_bar]) if open_prov is not None else "unknown"
                if not np.isfinite(ao_f) or (req_obs and op_f != "observed"):
                    raise ValueError(
                        f"pricing_v2[m1_backtest]: invalid or unverified BUY entry ask_open at bar {fill_bar} "
                        f"(ask_open={ao_f!r}, provenance={op_f!r})."
                    )
            entry = ask_open[fill_bar] + slip
            tp = entry + tp_mult * a
            sl = entry - risk_dist
        else:
            side = "SELL"
            if is_v2 and not np.isfinite(float(bid_open[fill_bar])):
                raise ValueError(f"pricing_v2[m1_backtest]: non-finite SELL entry bid_open at bar {fill_bar}.")
            entry = bid_open[fill_bar] - slip
            tp = entry - tp_mult * a
            sl = entry + risk_dist

        state = TradeExitState(
            side=side,
            entry_price=float(entry),
            initial_stop_loss=float(sl),
            stop_loss=float(sl),
            take_profit=float(tp),
            entry_atr=float(a),
            max_bars=max_bars,
        )

        dec_time = bar_times.iloc[i] if bar_times is not None else None
        fill_time = bar_times.iloc[fill_bar] if bar_times is not None else None
        exit_bar = n - 1
        final_dec = None
        for j in range(fill_bar, n):
            if is_v2 and j > fill_bar:
                validate_v2_holding_bar_continuity(
                    bar_times=bar_times,
                    bar_close_times=bar_close_times,
                    open_quote_times=open_quote_times,
                    prev_bar_idx=j - 1,
                    curr_bar_idx=j,
                    bar_minutes=1,
                    path="m1_backtest",
                    decision_time=dec_time,
                    fill_time=fill_time,
                    open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
                )

            if is_v2 and cov_bundle is not None and bool(cov_bundle.bar_incomplete[j]):
                ff_now = bool(ecfg.use_flat_before_break and force_flat_arr[j])
                tx_now = bool(ecfg.use_time_exit and state.max_bars > 0 and (state.bars_held + 1) >= state.max_bars)
                b_t = bar_times.iloc[j] if bar_times is not None else None
                bc_t = bar_close_times.iloc[j] if bar_close_times is not None else None
                cq_t = close_quote_times.iloc[j] if close_quote_times is not None else None
                _, s_bo, s_bh, s_bl, s_bc, s_ao, s_ah, s_al, s_ac = prepare_v2_incomplete_bar_step(
                    bundle=cov_bundle,
                    side=side,
                    bar_idx=j,
                    bid_open=float(bid_open[j]),
                    ask_open=float(ask_open[j]),
                    open_provenance=str(open_prov[j]) if open_prov is not None else "unknown",
                    stop_loss=float(state.stop_loss),
                    take_profit=float(state.take_profit),
                    require_observed_quotes=req_obs,
                    path="m1_backtest",
                    decision_time=dec_time,
                    fill_time=fill_time,
                    bar_time=b_t,
                    bar_close_time=bc_t,
                    close_quote_time=cq_t,
                    force_flat_now=ff_now,
                    is_time_exit_bar=tx_now,
                )
                bar = BarSnapshot(
                    bid_open=s_bo,
                    bid_high=s_bh,
                    bid_low=s_bl,
                    bid_close=s_bc,
                    ask_open=s_ao,
                    ask_high=s_ah,
                    ask_low=s_al,
                    ask_close=s_ac,
                    atr=float(max(atr[j], 1e-6)),
                    time=None,
                    kalman_velocity=float(k_vel[j]),
                    ha_wick_conviction=float(ha_conv[j]),
                )
                dec = step_trade_exit(
                    state,
                    bar,
                    exit_config=prefix_ecfg,
                    cost_config=ccfg,
                    force_flat_now=False,
                    advance_bar=True,
                )
                state = dec.state
                if state.closed:
                    exit_bar = j
                    final_dec = dec
                    break
                raise_v2_incomplete_bar_continuity_error(
                    bundle=cov_bundle,
                    bar_idx=j,
                    path="m1_backtest",
                    decision_time=dec_time,
                    fill_time=fill_time,
                    bar_time=b_t,
                    bar_close_time=bc_t,
                    close_quote_time=cq_t,
                    force_flat_now=ff_now,
                    is_time_exit_bar=tx_now,
                    missing_prefix_evidence=(cov_bundle.prefix_open is None),
                )

            eff_ask_low = float(ask_low[j])
            if is_v2:
                eff_ask_low = validate_v2_bar_quotes_for_step(
                    side=side,
                    bar_idx=j,
                    bid_open=float(bid_open[j]),
                    bid_high=float(bid_high[j]),
                    bid_low=float(bid_low[j]),
                    bid_close=float(bid_close[j]),
                    ask_open=float(ask_open[j]),
                    ask_high=float(ask_high[j]),
                    ask_low=float(ask_low[j]),
                    ask_close=float(ask_close[j]),
                    stop_loss=float(state.stop_loss),
                    take_profit=float(state.take_profit),
                    force_flat_now=bool(ecfg.use_flat_before_break and force_flat_arr[j]),
                    is_time_exit_bar=bool(ecfg.use_time_exit and state.max_bars > 0 and (state.bars_held + 1) >= state.max_bars),
                    intrabar_status=str(intrabar_status[j]) if intrabar_status is not None else "missing_or_invalid",
                    open_provenance=str(open_prov[j]) if open_prov is not None else "unknown",
                    close_provenance=str(close_prov[j]) if close_prov is not None else "unknown",
                    require_observed_quotes=req_obs,
                    ask_low_lower=float(ask_low_lower[j]) if ask_low_lower is not None else None,
                    ask_low_upper=float(ask_low_upper[j]) if ask_low_upper is not None else None,
                    path="m1_backtest",
                    decision_time=dec_time,
                    fill_time=fill_time,
                    bar_time=bar_times.iloc[j] if bar_times is not None else None,
                    bar_close_time=bar_close_times.iloc[j] if bar_close_times is not None else None,
                    close_quote_time=close_quote_times.iloc[j] if close_quote_times is not None else None,
                )
            bar = BarSnapshot(
                bid_open=float(bid_open[j]),
                bid_high=float(bid_high[j]),
                bid_low=float(bid_low[j]),
                bid_close=float(bid_close[j]),
                ask_open=float(ask_open[j]),
                ask_high=float(ask_high[j]),
                ask_low=eff_ask_low,
                ask_close=float(ask_close[j]),
                atr=float(max(atr[j], 1e-6)),
                time=None,  # force_flat_now is precomputed from calendar schedule for speed
                kalman_velocity=float(k_vel[j]),
                ha_wick_conviction=float(ha_conv[j]),
            )
            dec = step_trade_exit(
                state,
                bar,
                exit_config=ecfg,
                cost_config=ccfg,
                force_flat_now=bool(force_flat_arr[j]),
                advance_bar=True,
            )
            state = dec.state
            if state.closed:
                exit_bar = j
                final_dec = dec
                break

        if not state.closed:
            # End of dataset slice: mark-to-market close on final bar
            if is_v2 and side == "SELL":
                ac_e = float(ask_close[exit_bar])
                cp_e = str(close_prov[exit_bar]) if close_prov is not None else "unknown"
                if not np.isfinite(ac_e) or (req_obs and cp_e != "observed"):
                    raise ValueError(
                        f"pricing_v2[m1_backtest]: invalid or unverified SELL END_OF_DATA ask_close at bar {exit_bar} "
                        f"(ask_close={ac_e!r}, provenance={cp_e!r})."
                    )
            end_px = (bid_close[exit_bar] - slip) if side == "BUY" else (ask_close[exit_bar] + slip)
            rem_r = ((end_px - entry) if side == "BUY" else (entry - end_px)) / risk_dist
            pnl_r = state.realized_r + state.remaining_weight * rem_r
            exit_tag_rec = "END_OF_DATA"
            fast_aborts += 1
        else:
            pnl_r = float(state.realized_r)
            tag = str(state.exit_tag or "")
            exit_tag_rec = tag
            if state.gap_stop_filled:
                gap_stop_fills += 1
            if tag == "TAKE_PROFIT":
                tp_hits += 1
            elif tag == "FLAT_BEFORE_BREAK":
                flat_before_break_exits += 1
            elif tag == "TIME_EXIT":
                fast_aborts += 1
            elif "BREAKEVEN" in tag or "TRAILING" in tag or tag == "MOMENTUM_PROFIT_LOCK":
                if pnl_r >= -0.05:
                    breakeven_saves += 1
                else:
                    sl_hits += 1
            else:
                sl_hits += 1

        # Diagnostic round-trip execution cost in R (STRICTLY separate from pnl_r/net_r; never deducted twice)
        exit_slip = 0.0 if exit_tag_rec == "TAKE_PROFIT" else (
            slip if (ecfg.apply_stop_slippage or exit_tag_rec in ("TIME_EXIT", "FLAT_BEFORE_BREAK", "END_OF_DATA")) else 0.0
        )
        if is_v2:
            cost_r, exit_spread_status = compute_trade_diagnostic_cost_r_v2(
                exit_tag=exit_tag_rec,
                entry_open_spread=float(eff_open_spread[fill_bar]),
                exit_open_spread=float(eff_open_spread[exit_bar]),
                exit_close_spread=float(eff_close_spread[exit_bar]),
                entry_slip=float(slip),
                exit_slip=float(exit_slip),
                risk_dist=float(risk_dist),
            )
        else:
            cost_r = (0.5 * eff_spread[fill_bar] + 0.5 * eff_spread[exit_bar] + slip + exit_slip) / risk_dist
            exit_spread_status = "v1_close_proxy"

        r_results.append(float(pnl_r))
        cost_r_results.append(float(cost_r))
        rec: dict[str, Any] = {
            "signal_bar": i,
            "entry_bar": fill_bar,
            "exit_bar": exit_bar,
            "day_utc": str(day_strs[i]) if day_strs is not None else "",
            "side": side,
            "entry_price": float(entry),
            "initial_stop_loss": float(sl),
            "take_profit": float(tp),
            "exit_tag": exit_tag_rec,
            "pnl_r": float(pnl_r),
            "cost_r": float(cost_r),
            "gap_stop_filled": bool(state.gap_stop_filled),
        }
        if is_v2:
            rec["exit_spread_status"] = exit_spread_status
            rec["pricing_version"] = "v2"
        trade_records.append(rec)
        i = exit_bar + 1

    trades_taken = len(r_results)
    perch_rate = (1.0 - (trades_taken / max(1, n))) * 100.0
    if trades_taken == 0:
        return BacktestMetrics(n, 0, perch_rate, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0)

    wins = [r for r in r_results if r > 0]
    losses = [abs(r) for r in r_results if r < 0]
    gross_win = sum(wins)
    gross_loss = sum(losses)
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    win_rate = (len(wins) / trades_taken) * 100.0
    net_r = sum(r_results)
    expectancy_r = net_r / trades_taken
    if is_v2:
        finite_costs = [c for c in cost_r_results if np.isfinite(c)]
        avg_cost_r = float(np.mean(finite_costs)) if finite_costs else float("nan")
    else:
        avg_cost_r = float(np.mean(cost_r_results))

    eq = np.cumsum(r_results)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))
    drawdowns = peak[1:] - eq
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    return BacktestMetrics(
        total_bars=n,
        trades_taken=trades_taken,
        perch_rate_pct=perch_rate,
        win_rate_pct=win_rate,
        tp_hits=tp_hits,
        sl_hits=sl_hits,
        fast_aborts=fast_aborts,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        net_r=net_r,
        max_drawdown_r=max_dd,
        breakeven_saves=breakeven_saves,
        gap_stop_fills=gap_stop_fills,
        flat_before_break_exits=flat_before_break_exits,
        avg_cost_r=avg_cost_r,
        trade_records=trade_records,
    )
