"""Unified Exit-Simulator Labeler (`ml_dragonfly/labeling.py`) — Phase 2 Item 7.

Generates independent BUY and SELL labels directly from the ONE unified exit simulator
(`step_trade_exit`) under `BASELINE_EXIT_CONFIG` and `1.0x` shared cost floor:
  - Entry convention: NEXT BAR'S OPEN +/- effective spread and slippage (`ask_open[i+1] + slip`
    for BUY, `bid_open[i+1] - slip` for SELL), identical to `backtester.py` and live execution.
  - Independent sides: `buy_labels[i] = (buy_net_r[i] >= r_min)` and
    `sell_labels[i] = (sell_net_r[i] >= r_min)` (default `r_min = +0.50R`, fixed).
  - 3-class head target: picks higher `net_r` when both sides qualify (tie-break earlier exit bar).
  - Calendar-masked bars (`in_reopen_cooldown`, `force_flat`, or insufficient time before scheduled
    break) get `valid_mask[i] = False` so trainers EXCLUDE them (sample weight 0) rather than
    labeling them `PERCH`.
  - Labels ALWAYS use 1.0x costs (`cost_multiplier == 1.0`). Higher cost multipliers (1.5x/2.0x)
    belong exclusively to evaluation fills in `backtester.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from ml_dragonfly.cost_model import (
    CostConfig,
    DEFAULT_COST_CONFIG,
    PricingVersion,
    UNSUPPORTED_INTRABAR_STATUSES,
    V2CoverageBundle,
    apply_cost_floor,
    compute_slippage,
    evaluate_v2_sell_tp_bounds_vectorized,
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
from ml_dragonfly.market_schedule import compute_calendar_schedule_arrays

LABEL_PERCH = 0
LABEL_STRIKE_BUY = 1
LABEL_STRIKE_SELL = 2

DEFAULT_R_MIN = 0.50


@dataclass
class SimulatorLabelDataset:
    """Complete per-bar unified simulator outcomes and independent BUY/SELL targets."""

    labels: np.ndarray          # (N,) int64: 0=PERCH, 1=STRIKE_BUY, 2=STRIKE_SELL
    buy_labels: np.ndarray      # (N,) int64: 1 iff valid_mask & buy_net_r >= r_min
    sell_labels: np.ndarray     # (N,) int64: 1 iff valid_mask & sell_net_r >= r_min
    buy_net_r: np.ndarray       # (N,) float64: simulated BUY net R after 1.0x spread & slippage
    sell_net_r: np.ndarray      # (N,) float64: simulated SELL net R after 1.0x spread & slippage
    buy_exit_bars: np.ndarray   # (N,) int64: absolute bar index where BUY exited (-1 if invalid)
    sell_exit_bars: np.ndarray  # (N,) int64: absolute bar index where SELL exited (-1 if invalid)
    buy_exit_tags: np.ndarray   # (N,) object/str: exit_tag from step_trade_exit
    sell_exit_tags: np.ndarray  # (N,) object/str: exit_tag from step_trade_exit
    valid_mask: np.ndarray      # (N,) bool: True iff bar is trainable (False = masked, weight 0)
    time_targets: np.ndarray    # (N,) float32: bars held to exit for 3-class target


def _is_pure_baseline_config(ecfg: ExitConfig) -> bool:
    return (
        not ecfg.use_partial_close
        and not ecfg.use_breakeven_lock
        and not ecfg.use_atr_trail
        and not ecfg.use_momentum_exit
    )


def _simulate_single_trade_exact(
    *,
    signal_idx: int,
    side: str,
    bid_open: np.ndarray,
    bid_high: np.ndarray,
    bid_low: np.ndarray,
    bid_close: np.ndarray,
    ask_open: np.ndarray,
    ask_high: np.ndarray,
    ask_low: np.ndarray,
    ask_close: np.ndarray,
    atr: np.ndarray,
    k_vel: np.ndarray,
    ha_conv: np.ndarray,
    force_flat_arr: np.ndarray,
    ecfg: ExitConfig,
    ccfg: CostConfig,
    validate_v2: bool = False,
    ask_low_lower: np.ndarray | None = None,
    ask_low_upper: np.ndarray | None = None,
    intrabar_status: np.ndarray | None = None,
    open_provenance: np.ndarray | None = None,
    close_provenance: np.ndarray | None = None,
    require_observed_quotes: bool = False,
    bar_times: pd.Series | None = None,
    bar_close_times: pd.Series | None = None,
    open_quote_times: pd.Series | None = None,
    close_quote_times: pd.Series | None = None,
    cov_bundle: V2CoverageBundle | None = None,
    v2_path: str = "m1_scalar_labels",
) -> tuple[float, int, str]:
    """Direct per-trade simulation calling `step_trade_exit` (canonical reference implementation)."""
    n = len(bid_open)
    fill_bar = signal_idx + 1
    a = max(float(atr[signal_idx]), 1e-6)
    slip = compute_slippage(a, ccfg)
    risk_dist = float(ecfg.sl_atr_mult) * a

    if validate_v2:
        validate_v2_fill_bar_continuity(
            bar_times=bar_times,
            bar_close_times=bar_close_times,
            open_quote_times=open_quote_times,
            signal_idx=signal_idx,
            fill_idx=fill_bar,
            bar_minutes=1,
            path=v2_path,
            open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
        )
        if side == "BUY":
            ao_f = float(ask_open[fill_bar])
            op_f = str(open_provenance[fill_bar]) if open_provenance is not None else "unknown"
            if not np.isfinite(ao_f) or (require_observed_quotes and op_f != "observed"):
                raise ValueError(
                    f"pricing_v2[{v2_path}]: invalid or unverified BUY entry ask_open at bar {fill_bar} "
                    f"(ask_open={ao_f!r}, provenance={op_f!r})."
                )
        else:
            if not np.isfinite(float(bid_open[fill_bar])):
                raise ValueError(f"pricing_v2[{v2_path}]: non-finite SELL entry bid_open at bar {fill_bar}.")

    if side == "BUY":
        entry = float(ask_open[fill_bar]) + slip
        sl = entry - risk_dist
        tp = entry + float(ecfg.tp_atr_mult) * a
    else:
        entry = float(bid_open[fill_bar]) - slip
        sl = entry + risk_dist
        tp = entry - float(ecfg.tp_atr_mult) * a

    state = TradeExitState(
        side=side,
        entry_price=entry,
        initial_stop_loss=sl,
        stop_loss=sl,
        take_profit=tp,
        entry_atr=a,
        max_bars=int(ecfg.max_bars),
    )

    dec_time = bar_times.iloc[signal_idx] if bar_times is not None else None
    fill_time = bar_times.iloc[fill_bar] if bar_times is not None else None

    end_j = min(n, fill_bar + int(ecfg.max_bars))
    exit_bar = end_j - 1
    prefix_ecfg = (
        replace(ecfg, use_flat_before_break=False, use_time_exit=False, use_momentum_exit=False)
        if validate_v2
        else ecfg
    )
    for j in range(fill_bar, end_j):
        if validate_v2 and j > fill_bar:
            validate_v2_holding_bar_continuity(
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                prev_bar_idx=j - 1,
                curr_bar_idx=j,
                bar_minutes=1,
                path=v2_path,
                decision_time=dec_time,
                fill_time=fill_time,
                open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
            )

        if validate_v2 and cov_bundle is not None and bool(cov_bundle.bar_incomplete[j]):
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
                open_provenance=str(open_provenance[j]) if open_provenance is not None else "unknown",
                stop_loss=float(state.stop_loss),
                take_profit=float(state.take_profit),
                require_observed_quotes=require_observed_quotes,
                path=v2_path,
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
                return float(state.realized_r), exit_bar, str(state.exit_tag or "")
            raise_v2_incomplete_bar_continuity_error(
                bundle=cov_bundle,
                bar_idx=j,
                path=v2_path,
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
        if validate_v2:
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
                open_provenance=str(open_provenance[j]) if open_provenance is not None else "unknown",
                close_provenance=str(close_provenance[j]) if close_provenance is not None else "unknown",
                require_observed_quotes=require_observed_quotes,
                ask_low_lower=float(ask_low_lower[j]) if ask_low_lower is not None else None,
                ask_low_upper=float(ask_low_upper[j]) if ask_low_upper is not None else None,
                path=v2_path,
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
            time=None,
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
            return float(state.realized_r), exit_bar, str(state.exit_tag or "")

    # End of data before max_bars
    if validate_v2 and side == "SELL":
        ac_e = float(ask_close[exit_bar])
        cp_e = str(close_provenance[exit_bar]) if close_provenance is not None else "unknown"
        if not np.isfinite(ac_e) or (require_observed_quotes and cp_e != "observed"):
            raise ValueError(
                f"pricing_v2: invalid or unverified SELL END_OF_DATA ask_close at bar {exit_bar} "
                f"(ask_close={ac_e!r}, provenance={cp_e!r})."
            )
    end_px = (float(bid_close[exit_bar]) - slip) if side == "BUY" else (float(ask_close[exit_bar]) + slip)
    rem_r = ((end_px - entry) if side == "BUY" else (entry - end_px)) / risk_dist
    return float(state.realized_r + state.remaining_weight * rem_r), exit_bar, "END_OF_DATA"


def _simulate_side_vectorized_baseline(
    *,
    side: str,
    valid_indices: np.ndarray,
    bid_open: np.ndarray,
    bid_high: np.ndarray,
    bid_low: np.ndarray,
    bid_close: np.ndarray,
    ask_open: np.ndarray,
    ask_high: np.ndarray,
    ask_low: np.ndarray,
    ask_close: np.ndarray,
    atr: np.ndarray,
    force_flat_arr: np.ndarray,
    ecfg: ExitConfig,
    ccfg: CostConfig,
    validate_v2: bool = False,
    ask_low_lower: np.ndarray | None = None,
    ask_low_upper: np.ndarray | None = None,
    intrabar_status: np.ndarray | None = None,
    open_provenance: np.ndarray | None = None,
    close_provenance: np.ndarray | None = None,
    require_observed_quotes: bool = False,
    bar_times: pd.Series | None = None,
    bar_close_times: pd.Series | None = None,
    open_quote_times: pd.Series | None = None,
    close_quote_times: pd.Series | None = None,
    cov_bundle: V2CoverageBundle | None = None,
    v2_path: str = "m1_vectorized_labels",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 48-step NumPy vectorized equivalent of `step_trade_exit` for `BASELINE_EXIT_CONFIG`.

    Verified bit-exact (`max_abs_diff < 1e-12`, 100% tag & exit_bar parity) against direct
    `step_trade_exit` and `run_real_price_backtest` in `tests/test_phase2_exit_and_cost.py`.
    """
    m = len(valid_indices)
    net_r = np.zeros(m, dtype=np.float64)
    exit_bars = np.full(m, -1, dtype=np.int64)
    exit_tags = np.full(m, "", dtype=object)
    if m == 0:
        return net_r, exit_bars, exit_tags

    fill_idx = valid_indices + 1
    a = np.maximum(atr[valid_indices], 1e-6)
    mkt_slip = float(ccfg.slippage_atr_frac) * a * float(ccfg.cost_multiplier)
    stop_slip = mkt_slip if ecfg.apply_stop_slippage else np.zeros(m, dtype=np.float64)
    risk_dist = float(ecfg.sl_atr_mult) * a

    is_buy = side == "BUY"
    if validate_v2:
        for s_i, f_i in zip(valid_indices, fill_idx):
            validate_v2_fill_bar_continuity(
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                signal_idx=int(s_i),
                fill_idx=int(f_i),
                bar_minutes=1,
                path=v2_path,
                open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
            )
        if is_buy:
            bad = ~np.isfinite(ask_open[fill_idx])
            if require_observed_quotes and open_provenance is not None:
                bad = bad | (open_provenance[fill_idx] != "observed")
            if np.any(bad):
                bi = int(fill_idx[np.flatnonzero(bad)[0]])
                raise ValueError(
                    f"pricing_v2[{v2_path}]: invalid or unverified BUY entry ask_open at bar {bi} "
                    f"(ask_open={ask_open[bi]!r}, provenance={open_provenance[bi] if open_provenance is not None else 'unknown'!r})."
                )
        else:
            bad = ~np.isfinite(bid_open[fill_idx])
            if np.any(bad):
                bi = int(fill_idx[np.flatnonzero(bad)[0]])
                raise ValueError(f"pricing_v2[{v2_path}]: non-finite SELL entry bid_open at bar {bi}.")

    if is_buy:
        entry = ask_open[fill_idx] + mkt_slip
        sl = entry - risk_dist
        tp = entry + float(ecfg.tp_atr_mult) * a
    else:
        entry = bid_open[fill_idx] - mkt_slip
        sl = entry + risk_dist
        tp = entry - float(ecfg.tp_atr_mult) * a

    active = np.ones(m, dtype=bool)
    max_bars = int(ecfg.max_bars)

    # Precompute nanosecond timestamps for fast O(active) holding-bar continuity checks
    bt_ns = bar_times.astype("int64").to_numpy() if (validate_v2 and bar_times is not None) else None
    bct_ns = bar_close_times.astype("int64").to_numpy() if (validate_v2 and bar_close_times is not None) else None
    oqt_ns = open_quote_times.astype("int64").to_numpy() if (validate_v2 and open_quote_times is not None) else None
    bar_step_ns = int(pd.Timedelta(minutes=1).value)

    for step in range(1, max_bars + 1):
        act_pos = np.flatnonzero(active)
        if len(act_pos) == 0:
            break
        j = valid_indices[act_pos] + step

        if validate_v2 and step >= 2 and bt_ns is not None:
            exp_ns = bct_ns[j - 1] if bct_ns is not None else (bt_ns[j - 1] + bar_step_ns)
            bad_cont = bt_ns[j] != exp_ns
            if oqt_ns is not None:
                bad_cont = bad_cont | (oqt_ns[j] != exp_ns)
            if cov_bundle is not None and cov_bundle.open_quote_duplicates is not None:
                bad_cont = bad_cont | cov_bundle.open_quote_duplicates[j]
            if np.any(bad_cont):
                bad_loc = int(np.flatnonzero(bad_cont)[0])
                bad_pos = int(act_pos[bad_loc])
                bad_j = int(j[bad_loc])
                si_bad = int(valid_indices[bad_pos])
                validate_v2_holding_bar_continuity(
                    bar_times=bar_times,
                    bar_close_times=bar_close_times,
                    open_quote_times=open_quote_times,
                    prev_bar_idx=bad_j - 1,
                    curr_bar_idx=bad_j,
                    bar_minutes=1,
                    path=v2_path,
                    decision_time=bar_times.iloc[si_bad] if bar_times is not None else None,
                    fill_time=bar_times.iloc[si_bad + 1] if bar_times is not None else None,
                    open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
                )

        if validate_v2 and cov_bundle is not None and np.any(cov_bundle.bar_incomplete[j]):
            inc_locs = np.flatnonzero(cov_bundle.bar_incomplete[j])
            for il in inc_locs:
                pos_i = int(act_pos[il])
                ji = int(j[il])
                si_i = int(valid_indices[pos_i])
                dec_t = bar_times.iloc[si_i] if bar_times is not None else None
                fill_t = bar_times.iloc[si_i + 1] if bar_times is not None else None
                b_t = bar_times.iloc[ji] if bar_times is not None else None
                bc_t = bar_close_times.iloc[ji] if bar_close_times is not None else None
                cq_t = close_quote_times.iloc[ji] if close_quote_times is not None else None
                ff_now = bool(ecfg.use_flat_before_break and force_flat_arr[ji])
                tx_now = bool(ecfg.use_time_exit and step >= max_bars)
                _, s_bo, s_bh, s_bl, _, s_ao, s_ah, s_al, _ = prepare_v2_incomplete_bar_step(
                    bundle=cov_bundle,
                    side=side,
                    bar_idx=ji,
                    bid_open=float(bid_open[ji]),
                    ask_open=float(ask_open[ji]),
                    open_provenance=str(open_provenance[ji]) if open_provenance is not None else "unknown",
                    stop_loss=float(sl[pos_i]),
                    take_profit=float(tp[pos_i]),
                    require_observed_quotes=require_observed_quotes,
                    path=v2_path,
                    decision_time=dec_t,
                    fill_time=fill_t,
                    bar_time=b_t,
                    bar_close_time=bc_t,
                    close_quote_time=cq_t,
                    force_flat_now=ff_now,
                    is_time_exit_bar=tx_now,
                )
                if is_buy:
                    if s_bo <= sl[pos_i]:
                        net_r[pos_i] = ((s_bo - stop_slip[pos_i]) - entry[pos_i]) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "GAP_STOP_LOSS"
                        active[pos_i] = False
                        continue
                    if s_bl <= sl[pos_i]:
                        net_r[pos_i] = ((sl[pos_i] - stop_slip[pos_i]) - entry[pos_i]) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "STOP_LOSS"
                        active[pos_i] = False
                        continue
                    if s_bh >= tp[pos_i]:
                        net_r[pos_i] = (tp[pos_i] - entry[pos_i]) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "TAKE_PROFIT"
                        active[pos_i] = False
                        continue
                else:
                    if s_ao >= sl[pos_i]:
                        net_r[pos_i] = (entry[pos_i] - (s_ao + stop_slip[pos_i])) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "GAP_STOP_LOSS"
                        active[pos_i] = False
                        continue
                    if s_ah >= sl[pos_i]:
                        net_r[pos_i] = (entry[pos_i] - (sl[pos_i] + stop_slip[pos_i])) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "STOP_LOSS"
                        active[pos_i] = False
                        continue
                    if s_al <= tp[pos_i]:
                        net_r[pos_i] = (entry[pos_i] - tp[pos_i]) / risk_dist[pos_i]
                        exit_bars[pos_i] = ji
                        exit_tags[pos_i] = "TAKE_PROFIT"
                        active[pos_i] = False
                        continue
                raise_v2_incomplete_bar_continuity_error(
                    bundle=cov_bundle,
                    bar_idx=ji,
                    path=v2_path,
                    decision_time=dec_t,
                    fill_time=fill_t,
                    bar_time=b_t,
                    bar_close_time=bc_t,
                    close_quote_time=cq_t,
                    force_flat_now=ff_now,
                    is_time_exit_bar=tx_now,
                    missing_prefix_evidence=(cov_bundle.prefix_open is None),
                )
            act_pos = np.flatnonzero(active)
            if len(act_pos) == 0:
                break
            j = valid_indices[act_pos] + step

        if validate_v2:
            bad_bid = ~(
                np.isfinite(bid_open[j]) & np.isfinite(bid_high[j]) & np.isfinite(bid_low[j]) & np.isfinite(bid_close[j])
            )
            if np.any(bad_bid):
                bi = int(j[np.flatnonzero(bad_bid)[0]])
                raise ValueError(f"pricing_v2: non-finite bid OHLC at bar {bi}.")

        e_a = entry[act_pos]
        sl_a = sl[act_pos]
        tp_a = tp[act_pos]
        rd_a = risk_dist[act_pos]
        sslip_a = stop_slip[act_pos]
        mslip_a = mkt_slip[act_pos]

        # 1. Conservative Stop-Loss FIRST (honest gap-through open fills)
        if is_buy:
            gap_hit = bid_open[j] <= sl_a
            low_hit = (~gap_hit) & (bid_low[j] <= sl_a)
            sl_hit = gap_hit | low_hit
            sl_fill = np.where(gap_hit, bid_open[j] - sslip_a, sl_a - sslip_a)
            sl_r = (sl_fill - e_a) / rd_a
        else:
            if validate_v2:
                bad_ao = ~np.isfinite(ask_open[j])
                if require_observed_quotes and open_provenance is not None:
                    bad_ao = bad_ao | (open_provenance[j] != "observed")
                if np.any(bad_ao):
                    bi = int(j[np.flatnonzero(bad_ao)[0]])
                    raise ValueError(
                        f"pricing_v2: invalid or unverified SELL ask_open at bar {bi} "
                        f"(ask_open={ask_open[bi]!r})."
                    )
            gap_hit = ask_open[j] >= sl_a
            if validate_v2:
                need_ah = ~gap_hit
                if np.any(need_ah):
                    j_ah = j[need_ah]
                    bad_ah = ~np.isfinite(ask_high[j_ah])
                    if np.any(bad_ah):
                        bi = int(j_ah[np.flatnonzero(bad_ah)[0]])
                        st = str(intrabar_status[bi]) if intrabar_status is not None else "missing_or_invalid"
                        if st in UNSUPPORTED_INTRABAR_STATUSES:
                            raise NotImplementedError(
                                f"pricing_v2: SELL intrabar stop check at bar {bi} is unsupported "
                                f"(intrabar_ask_status={st!r})."
                            )
                        raise ValueError(f"pricing_v2: missing/invalid ask_high at bar {bi} (status={st!r}).")
            low_hit = (~gap_hit) & (ask_high[j] >= sl_a)
            sl_hit = gap_hit | low_hit
            sl_fill = np.where(gap_hit, ask_open[j] + sslip_a, sl_a + sslip_a)
            sl_r = (e_a - sl_fill) / rd_a

        if np.any(sl_hit):
            hit_local = np.flatnonzero(sl_hit)
            hit_pos = act_pos[hit_local]
            net_r[hit_pos] = sl_r[hit_local]
            exit_bars[hit_pos] = j[hit_local]
            exit_tags[hit_pos] = np.where(gap_hit[hit_local], "GAP_STOP_LOSS", "STOP_LOSS")
            active[hit_pos] = False

        rem_local = np.flatnonzero(~sl_hit)
        if len(rem_local) == 0:
            continue

        # 2. Take-Profit (limit fill: exact TP, zero price improvement, zero stop slippage)
        rem_pos = act_pos[rem_local]
        j_r = j[rem_local]
        if is_buy:
            tp_hit = bid_high[j_r] >= tp[rem_pos]
            tp_r = (tp[rem_pos] - entry[rem_pos]) / risk_dist[rem_pos]
        else:
            if validate_v2:
                lo_arr = ask_low_lower[j_r] if ask_low_lower is not None else ask_low[j_r]
                hi_arr = ask_low_upper[j_r] if ask_low_upper is not None else ask_low[j_r]
                st_arr = (
                    intrabar_status[j_r]
                    if intrabar_status is not None
                    else np.full(len(j_r), "missing_or_invalid", dtype=object)
                )
                tp_hit = evaluate_v2_sell_tp_bounds_vectorized(
                    tp=tp[rem_pos],
                    lower_bound=lo_arr,
                    upper_bound=hi_arr,
                    intrabar_status=st_arr,
                    bar_indices=j_r,
                    signal_indices=valid_indices[rem_pos],
                    bar_times=bar_times,
                    path=v2_path,
                )
            else:
                tp_hit = ask_low[j_r] <= tp[rem_pos]
            tp_r = (entry[rem_pos] - tp[rem_pos]) / risk_dist[rem_pos]

        if np.any(tp_hit):
            t_loc = np.flatnonzero(tp_hit)
            t_pos = rem_pos[t_loc]
            net_r[t_pos] = tp_r[t_loc]
            exit_bars[t_pos] = j_r[t_loc]
            exit_tags[t_pos] = "TAKE_PROFIT"
            active[t_pos] = False

        rem2_local = np.flatnonzero(~tp_hit)
        if len(rem2_local) == 0:
            continue
        rem2_pos = rem_pos[rem2_local]
        j_r2 = j_r[rem2_local]

        # 3. Deterministic Scheduled-Break Force-Flat
        if ecfg.use_flat_before_break:
            ff_hit = force_flat_arr[j_r2]
            if np.any(ff_hit):
                f_loc = np.flatnonzero(ff_hit)
                f_pos = rem2_pos[f_loc]
                jf = j_r2[f_loc]
                if is_buy:
                    ff_px = bid_close[jf] - mkt_slip[f_pos]
                    ff_r = (ff_px - entry[f_pos]) / risk_dist[f_pos]
                else:
                    if validate_v2:
                        bad_ac = ~np.isfinite(ask_close[jf])
                        if require_observed_quotes and close_provenance is not None:
                            bad_ac = bad_ac | (close_provenance[jf] != "observed")
                        if np.any(bad_ac):
                            bi = int(jf[np.flatnonzero(bad_ac)[0]])
                            raise ValueError(f"pricing_v2: invalid or unverified SELL FLAT_BEFORE_BREAK ask_close at bar {bi}.")
                    ff_px = ask_close[jf] + mkt_slip[f_pos]
                    ff_r = (entry[f_pos] - ff_px) / risk_dist[f_pos]
                net_r[f_pos] = ff_r
                exit_bars[f_pos] = jf
                exit_tags[f_pos] = "FLAT_BEFORE_BREAK"
                active[f_pos] = False
                rem3_local = np.flatnonzero(~ff_hit)
                rem2_pos = rem2_pos[rem3_local]
                j_r2 = j_r2[rem3_local]

        # 4. Time Exit (max_bars reached)
        if ecfg.use_time_exit and step >= max_bars and len(rem2_pos) > 0:
            if is_buy:
                tx_px = bid_close[j_r2] - mkt_slip[rem2_pos]
                tx_r = (tx_px - entry[rem2_pos]) / risk_dist[rem2_pos]
            else:
                if validate_v2:
                    bad_ac = ~np.isfinite(ask_close[j_r2])
                    if require_observed_quotes and close_provenance is not None:
                        bad_ac = bad_ac | (close_provenance[j_r2] != "observed")
                    if np.any(bad_ac):
                        bi = int(j_r2[np.flatnonzero(bad_ac)[0]])
                        raise ValueError(f"pricing_v2: invalid or unverified SELL TIME_EXIT ask_close at bar {bi}.")
                tx_px = ask_close[j_r2] + mkt_slip[rem2_pos]
                tx_r = (entry[rem2_pos] - tx_px) / risk_dist[rem2_pos]
            net_r[rem2_pos] = tx_r
            exit_bars[rem2_pos] = j_r2
            exit_tags[rem2_pos] = "TIME_EXIT"
            active[rem2_pos] = False

    return net_r, exit_bars, exit_tags


def build_simulator_labels(
    candles_df: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    r_min: float = DEFAULT_R_MIN,
    exit_config: ExitConfig = BASELINE_EXIT_CONFIG,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    meta_candidates: np.ndarray | None = None,
    use_vectorized: bool = True,
    pricing_version: PricingVersion = "v1",
    require_observed_quotes: bool | None = None,
) -> SimulatorLabelDataset:
    """Compute unified exit-simulator labels & net-R targets using 1.0x costs ONLY.

    - Enforces `cost_config.cost_multiplier == 1.0` so stress multipliers (1.5x/2.0x) never alter
      labels or training inputs (Item 2e).
    - Excludes calendar-masked bars via `valid_mask = False` (sample weight 0, Item 2f).
    - Simulates BUY and SELL independently at next bar's open +/- spread & slippage (Items 2a, 2b).
    - Default `pricing_version="v1"` preserves historical behavior; pass `pricing_version="v2"`
      explicitly for offline causal pricing.
    """
    if abs(float(cost_config.cost_multiplier) - 1.0) > 1e-9:
        raise ValueError(
            f"Labels must use 1.0x costs ONLY (got cost_multiplier={cost_config.cost_multiplier}). "
            "Apply 1.5x/2.0x cost multipliers strictly during backtester evaluation."
        )

    n = len(candles_df)
    ecfg = exit_config
    max_bars = int(ecfg.max_bars)

    labels = np.full(n, LABEL_PERCH, dtype=np.int64)
    buy_labels = np.zeros(n, dtype=np.int64)
    sell_labels = np.zeros(n, dtype=np.int64)
    buy_net_r = np.zeros(n, dtype=np.float64)
    sell_net_r = np.zeros(n, dtype=np.float64)
    buy_exit_bars = np.full(n, -1, dtype=np.int64)
    sell_exit_bars = np.full(n, -1, dtype=np.int64)
    buy_exit_tags = np.full(n, "MASKED", dtype=object)
    sell_exit_tags = np.full(n, "MASKED", dtype=object)
    time_targets = np.full(n, float(max_bars), dtype=np.float32)

    if n <= max_bars:
        return SimulatorLabelDataset(
            labels=labels,
            buy_labels=buy_labels,
            sell_labels=sell_labels,
            buy_net_r=buy_net_r,
            sell_net_r=sell_net_r,
            buy_exit_bars=buy_exit_bars,
            sell_exit_bars=sell_exit_bars,
            buy_exit_tags=buy_exit_tags,
            sell_exit_tags=sell_exit_tags,
            valid_mask=np.zeros(n, dtype=bool),
            time_targets=time_targets,
        )

    # Apply ONE shared 1.0x cost floor (explicit v1 default vs offline v2)
    is_v2 = pricing_version == "v2"
    req_obs = resolve_v2_require_observed(pricing_version, require_observed_quotes)
    priced = apply_cost_floor(
        candles_df,
        cost_config,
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

    # Deterministic calendar mask (identical to backtester.py; ZERO future knowledge!)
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

    entry_break_cutoff = (
        float(max(ecfg.flat_buffer_minutes, ecfg.min_entry_minutes_before_break))
        if ecfg.min_entry_minutes_before_break is not None
        else float(max_bars + ecfg.flat_buffer_minutes)
    )
    cal_blocked = in_reopen_cooldown | (
        ecfg.use_flat_before_break
        & (force_flat_arr | (mins_until_break <= entry_break_cutoff))
    )

    valid_mask = (~cal_blocked) & (atr > 0.0)
    valid_mask[n - max_bars :] = False  # need full forward horizon `[i+1 .. i+max_bars]`

    valid_indices = np.flatnonzero(valid_mask)

    if use_vectorized and _is_pure_baseline_config(ecfg):
        b_r, b_ex, b_tag = _simulate_side_vectorized_baseline(
            side="BUY",
            valid_indices=valid_indices,
            bid_open=bid_open,
            bid_high=bid_high,
            bid_low=bid_low,
            bid_close=bid_close,
            ask_open=ask_open,
            ask_high=ask_high,
            ask_low=ask_low,
            ask_close=ask_close,
            atr=atr,
            force_flat_arr=force_flat_arr,
            ecfg=ecfg,
            ccfg=cost_config,
            validate_v2=is_v2,
            ask_low_lower=ask_low_lower,
            ask_low_upper=ask_low_upper,
            intrabar_status=intrabar_status,
            open_provenance=open_prov,
            close_provenance=close_prov,
            require_observed_quotes=req_obs,
            bar_times=bar_times,
            bar_close_times=bar_close_times,
            open_quote_times=open_quote_times,
            close_quote_times=close_quote_times,
            cov_bundle=cov_bundle,
            v2_path="m1_vectorized_labels",
        )
        s_r, s_ex, s_tag = _simulate_side_vectorized_baseline(
            side="SELL",
            valid_indices=valid_indices,
            bid_open=bid_open,
            bid_high=bid_high,
            bid_low=bid_low,
            bid_close=bid_close,
            ask_open=ask_open,
            ask_high=ask_high,
            ask_low=ask_low,
            ask_close=ask_close,
            atr=atr,
            force_flat_arr=force_flat_arr,
            ecfg=ecfg,
            ccfg=cost_config,
            validate_v2=is_v2,
            ask_low_lower=ask_low_lower,
            ask_low_upper=ask_low_upper,
            intrabar_status=intrabar_status,
            open_provenance=open_prov,
            close_provenance=close_prov,
            require_observed_quotes=req_obs,
            bar_times=bar_times,
            bar_close_times=bar_close_times,
            open_quote_times=open_quote_times,
            close_quote_times=close_quote_times,
            cov_bundle=cov_bundle,
            v2_path="m1_vectorized_labels",
        )
        buy_net_r[valid_indices] = b_r
        buy_exit_bars[valid_indices] = b_ex
        buy_exit_tags[valid_indices] = b_tag
        sell_net_r[valid_indices] = s_r
        sell_exit_bars[valid_indices] = s_ex
        sell_exit_tags[valid_indices] = s_tag
    else:
        for idx in valid_indices:
            ii = int(idx)
            br, bex, btag = _simulate_single_trade_exact(
                signal_idx=ii,
                side="BUY",
                bid_open=bid_open,
                bid_high=bid_high,
                bid_low=bid_low,
                bid_close=bid_close,
                ask_open=ask_open,
                ask_high=ask_high,
                ask_low=ask_low,
                ask_close=ask_close,
                atr=atr,
                k_vel=k_vel,
                ha_conv=ha_conv,
                force_flat_arr=force_flat_arr,
                ecfg=ecfg,
                ccfg=cost_config,
                validate_v2=is_v2,
                ask_low_lower=ask_low_lower,
                ask_low_upper=ask_low_upper,
                intrabar_status=intrabar_status,
                open_provenance=open_prov,
                close_provenance=close_prov,
                require_observed_quotes=req_obs,
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                close_quote_times=close_quote_times,
                cov_bundle=cov_bundle,
                v2_path="m1_scalar_labels",
            )
            sr, sex, stag = _simulate_single_trade_exact(
                signal_idx=ii,
                side="SELL",
                bid_open=bid_open,
                bid_high=bid_high,
                bid_low=bid_low,
                bid_close=bid_close,
                ask_open=ask_open,
                ask_high=ask_high,
                ask_low=ask_low,
                ask_close=ask_close,
                atr=atr,
                k_vel=k_vel,
                ha_conv=ha_conv,
                force_flat_arr=force_flat_arr,
                ecfg=ecfg,
                ccfg=cost_config,
                validate_v2=is_v2,
                ask_low_lower=ask_low_lower,
                ask_low_upper=ask_low_upper,
                intrabar_status=intrabar_status,
                open_provenance=open_prov,
                close_provenance=close_prov,
                require_observed_quotes=req_obs,
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                close_quote_times=close_quote_times,
                cov_bundle=cov_bundle,
                v2_path="m1_scalar_labels",
            )
            buy_net_r[ii] = br
            buy_exit_bars[ii] = bex
            buy_exit_tags[ii] = btag
            sell_net_r[ii] = sr
            sell_exit_bars[ii] = sex
            sell_exit_tags[ii] = stag

    # Independent per-side binary labels (with optional Open-Gate / meta candidate mask)
    if meta_candidates is not None:
        allow_buy = valid_mask & ((meta_candidates == -1) | (meta_candidates == LABEL_STRIKE_BUY))
        allow_sell = valid_mask & ((meta_candidates == -1) | (meta_candidates == LABEL_STRIKE_SELL))
    else:
        allow_buy = valid_mask
        allow_sell = valid_mask

    buy_ok = allow_buy & (buy_net_r >= float(r_min))
    sell_ok = allow_sell & (sell_net_r >= float(r_min))
    buy_labels[buy_ok] = 1
    sell_labels[sell_ok] = 1

    # 3-class head target: higher net_r wins; tie-break earlier exit bar
    both_ok = buy_ok & sell_ok
    only_buy = buy_ok & ~sell_ok
    only_sell = sell_ok & ~buy_ok

    labels[only_buy] = LABEL_STRIKE_BUY
    time_targets[only_buy] = (buy_exit_bars[only_buy] - np.flatnonzero(only_buy)).astype(np.float32)

    labels[only_sell] = LABEL_STRIKE_SELL
    time_targets[only_sell] = (sell_exit_bars[only_sell] - np.flatnonzero(only_sell)).astype(np.float32)

    if np.any(both_ok):
        bi = np.flatnonzero(both_ok)
        buy_wins_tie = (buy_net_r[bi] > sell_net_r[bi] + 1e-12) | (
            (np.abs(buy_net_r[bi] - sell_net_r[bi]) <= 1e-12) & (buy_exit_bars[bi] <= sell_exit_bars[bi])
        )
        b_sel = bi[buy_wins_tie]
        s_sel = bi[~buy_wins_tie]
        labels[b_sel] = LABEL_STRIKE_BUY
        time_targets[b_sel] = (buy_exit_bars[b_sel] - b_sel).astype(np.float32)
        labels[s_sel] = LABEL_STRIKE_SELL
        time_targets[s_sel] = (sell_exit_bars[s_sel] - s_sel).astype(np.float32)

    return SimulatorLabelDataset(
        labels=labels,
        buy_labels=buy_labels,
        sell_labels=sell_labels,
        buy_net_r=buy_net_r,
        sell_net_r=sell_net_r,
        buy_exit_bars=buy_exit_bars,
        sell_exit_bars=sell_exit_bars,
        buy_exit_tags=buy_exit_tags,
        sell_exit_tags=sell_exit_tags,
        valid_mask=valid_mask,
        time_targets=time_targets,
    )


def build_triple_barrier_labels(
    candles_df: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    tp_atr_mult: float = 2.40,
    sl_atr_mult: float = 1.30,
    max_horizon_bars: int = 48,
    meta_candidates: np.ndarray | None = None,
    gap_threshold_minutes: float = 5.0,
    reopen_cooldown_bars: int = 15,
    r_min: float = DEFAULT_R_MIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper around `build_simulator_labels` returning `(labels, time_targets)`."""
    del gap_threshold_minutes  # superseded by deterministic calendar schedule (zero future knowledge)
    ecfg = replace(
        BASELINE_EXIT_CONFIG,
        tp_atr_mult=float(tp_atr_mult),
        sl_atr_mult=float(sl_atr_mult),
        max_bars=int(max_horizon_bars),
        reopen_cooldown_minutes=int(reopen_cooldown_bars),
    )
    ds = build_simulator_labels(
        candles_df,
        features_df,
        r_min=r_min,
        exit_config=ecfg,
        cost_config=DEFAULT_COST_CONFIG,
        meta_candidates=meta_candidates,
    )
    return ds.labels, ds.time_targets
