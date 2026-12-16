"""Pre-Registered Stage 3.2 Higher-Timeframe Evaluation Runner (`M5`, `M15`, `H1`).

Implements the exact protocol committed at `ac01567` in `docs/experiments.md`:
  - Uses frozen `ml_dragonfly/htf_features.py` (NO feature modifications).
  - Primary slippage = `0.02 * M5_ATR_14 * cost_multiplier` (SL/TIME/FLAT pay slip; TP none).
  - Extra stress column = `0.02 * TF_ATR_14` (logged separately).
  - Strictly one open position at a time per timeframe; next-bar open entry.
  - `--mode sanity`: 50-seed RAND + ALWAYS_LONG + ALWAYS_SHORT per TF; fails if
    `|RAND_mean_exp_1x + RAND_avg_cost_r_1x| > 0.02R` on any timeframe.
  - `--mode variants`: 9 candidate variants (`M5, M15, H1` x `A, B0, B_SHALLOW`) with
    0.5th/99.5th-percentile calendar-day block bootstrap CIs (10,000 resamples),
    99% block-bootstrap ROC-AUC & top-decile net-R lift CIs, measured `se_boot` & `MDE_80`.
  - Holdout is NEVER opened (`assert_no_holdout_rows` enforced).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ml_dragonfly.cost_model import (
    CostConfig,
    DEFAULT_COST_CONFIG,
    PricingVersion,
    UNSUPPORTED_INTRABAR_STATUSES,
    V2CoverageBundle,
    apply_cost_floor,
    assert_v2_htf_input_contract,
    compute_slippage,
    compute_trade_diagnostic_cost_r_v2,
    evaluate_v2_sell_tp_bounds_vectorized,
    extract_v2_coverage_bundle,
    prepare_v2_incomplete_bar_step,
    raise_v2_incomplete_bar_continuity_error,
    resolve_v2_require_observed,
    validate_v2_bar_quotes_for_step,
    validate_v2_fill_bar_continuity,
    validate_v2_holding_bar_continuity,
)
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG, BarSnapshot, ExitConfig, TradeExitState, step_trade_exit
from ml_dragonfly.holdout_guard import assert_no_holdout_rows
from ml_dragonfly.htf_features import (
    B0_HTF_FEATURES,
    B_SHALLOW_HTF_FEATURES,
    STAGE32_TIMEFRAME_SPECS,
    TimeframeName,
    TimeframeSpec,
    build_htf_dataset,
)
from ml_dragonfly.labeling import DEFAULT_R_MIN, LABEL_PERCH, LABEL_STRIKE_BUY, LABEL_STRIKE_SELL

RESEARCH_PARQUET = Path("data/research/XAUUSD_M1_research.parquet")
ERA_B_START_MONTH = "2026-02"
THRESHOLD_GRID = (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70)
TIE_MARGIN = 0.02
BOOTSTRAP_RESAMPLES = 10_000
SANITY_TOLERANCE_R = 0.02
Z_MDE_005_80 = 2.5758293035489004 + 0.8416212335729143  # 3.41745 (alpha=0.005 one-sided, 80% power)
MIN_EDGE_TRADES_COMBINED = 300
MIN_EDGE_TRADES_ERA_B = 75


@dataclass(frozen=True)
class HTFFold:
    month_label: str
    era: str  # "ERA_A" | "ERA_B"
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass
class HTFLabelData:
    buy_labels: np.ndarray
    sell_labels: np.ndarray
    buy_net_r: np.ndarray
    sell_net_r: np.ndarray
    buy_exit_bars: np.ndarray
    sell_exit_bars: np.ndarray
    buy_exit_tags: np.ndarray
    sell_exit_tags: np.ndarray
    buy_cost_r: np.ndarray
    sell_cost_r: np.ndarray
    valid_mask: np.ndarray


def build_htf_folds(times_utc: pd.Series, spec: TimeframeSpec) -> list[HTFFold]:
    """Build rolling `(train_months, val_months, 1m test)` folds with `>= spec.purge_bars` purge."""
    ts = pd.to_datetime(times_utc, utc=True)
    ts_sec = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)

    first_test_m = pd.Timestamp("2024-05-01", tz="UTC") + pd.DateOffset(months=spec.train_months + spec.val_months)
    last_test_m = pd.Timestamp("2026-08-01", tz="UTC")
    test_months = pd.date_range(first_test_m, last_test_m, freq="MS")

    folds: list[HTFFold] = []
    for tm in test_months:
        val_m = tm - pd.DateOffset(months=spec.val_months)
        train_m = val_m - pd.DateOffset(months=spec.train_months)
        next_m = tm + pd.DateOffset(months=1)

        tr_s = int(np.searchsorted(ts_sec, train_m.timestamp(), side="left"))
        va_s = int(np.searchsorted(ts_sec, val_m.timestamp(), side="left"))
        te_s = int(np.searchsorted(ts_sec, tm.timestamp(), side="left"))
        te_e = int(np.searchsorted(ts_sec, next_m.timestamp(), side="left"))

        tr_e = va_s - int(spec.purge_bars)
        va_e = te_s - int(spec.purge_bars)
        if tr_e <= tr_s + 50 or va_e <= va_s + 20 or te_e <= te_s + 10:
            raise ValueError(f"Insufficient bars for {spec.name} fold {tm.strftime('%Y-%m')}")

        m_label = tm.strftime("%Y-%m")
        era = "ERA_B" if m_label >= ERA_B_START_MONTH else "ERA_A"
        folds.append(
            HTFFold(
                month_label=m_label,
                era=era,
                train_start=tr_s,
                train_end=tr_e,
                val_start=va_s,
                val_end=va_e,
                test_start=te_s,
                test_end=te_e,
            )
        )
    return folds


def _simulate_htf_side_vectorized(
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
    eff_spread: np.ndarray,
    sl_tp_atr: np.ndarray,
    slip_atr: np.ndarray,
    force_flat_arr: np.ndarray,
    ecfg: ExitConfig,
    ccfg: CostConfig,
    validate_v2: bool = False,
    ask_low_lower: np.ndarray | None = None,
    ask_low_upper: np.ndarray | None = None,
    eff_open_spread: np.ndarray | None = None,
    eff_close_spread: np.ndarray | None = None,
    intrabar_status: np.ndarray | None = None,
    open_provenance: np.ndarray | None = None,
    close_provenance: np.ndarray | None = None,
    require_observed_quotes: bool = False,
    bar_times: pd.Series | None = None,
    bar_close_times: pd.Series | None = None,
    open_quote_times: pd.Series | None = None,
    close_quote_times: pd.Series | None = None,
    cov_bundle: V2CoverageBundle | None = None,
    bar_minutes: int = 15,
    v2_path: str = "htf_labels",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized equivalent of `step_trade_exit` supporting distinct `sl_tp_atr` & `slip_atr`."""
    m = len(valid_indices)
    net_r = np.zeros(m, dtype=np.float64)
    exit_bars = np.full(m, -1, dtype=np.int64)
    exit_tags = np.full(m, "", dtype=object)
    cost_r = np.zeros(m, dtype=np.float64)
    if m == 0:
        return net_r, exit_bars, exit_tags, cost_r

    fill_idx = valid_indices + 1
    a_sltp = np.maximum(sl_tp_atr[valid_indices], 1e-6)
    a_slip = np.maximum(slip_atr[valid_indices], 1e-6)
    mkt_slip = float(ccfg.slippage_atr_frac) * a_slip * float(ccfg.cost_multiplier)
    stop_slip = mkt_slip if ecfg.apply_stop_slippage else np.zeros(m, dtype=np.float64)
    risk_dist = float(ecfg.sl_atr_mult) * a_sltp

    is_buy = side == "BUY"
    if validate_v2:
        for s_i, f_i in zip(valid_indices, fill_idx):
            validate_v2_fill_bar_continuity(
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                signal_idx=int(s_i),
                fill_idx=int(f_i),
                bar_minutes=bar_minutes,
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
                    f"pricing_v2[{v2_path}]: invalid or unverified HTF BUY entry ask_open at bar {bi} "
                    f"(ask_open={ask_open[bi]!r}, provenance={open_provenance[bi] if open_provenance is not None else 'unknown'!r})."
                )
        else:
            bad = ~np.isfinite(bid_open[fill_idx])
            if np.any(bad):
                bi = int(fill_idx[np.flatnonzero(bad)[0]])
                raise ValueError(f"pricing_v2[{v2_path}]: non-finite HTF SELL entry bid_open at bar {bi}.")

    if is_buy:
        entry = ask_open[fill_idx] + mkt_slip
        sl = entry - risk_dist
        tp = entry + float(ecfg.tp_atr_mult) * a_sltp
    else:
        entry = bid_open[fill_idx] - mkt_slip
        sl = entry + risk_dist
        tp = entry - float(ecfg.tp_atr_mult) * a_sltp

    active = np.ones(m, dtype=bool)
    max_bars = int(ecfg.max_bars)

    bt_ns = bar_times.astype("int64").to_numpy() if (validate_v2 and bar_times is not None) else None
    bct_ns = bar_close_times.astype("int64").to_numpy() if (validate_v2 and bar_close_times is not None) else None
    oqt_ns = open_quote_times.astype("int64").to_numpy() if (validate_v2 and open_quote_times is not None) else None
    bar_step_ns = int(pd.Timedelta(minutes=int(bar_minutes)).value)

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
                    bar_minutes=bar_minutes,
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
                raise ValueError(f"pricing_v2: non-finite HTF bid OHLC at bar {bi}.")

        e_a = entry[act_pos]
        sl_a = sl[act_pos]
        rd_a = risk_dist[act_pos]
        sslip_a = stop_slip[act_pos]

        # 1. Stop-Loss FIRST (honest gap-through open fills)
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
                    raise ValueError(f"pricing_v2: invalid or unverified HTF SELL ask_open at bar {bi}.")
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
                                f"pricing_v2: HTF SELL intrabar stop check at bar {bi} is unsupported "
                                f"(intrabar_ask_status={st!r})."
                            )
                        raise ValueError(f"pricing_v2: missing/invalid HTF ask_high at bar {bi} (status={st!r}).")
            low_hit = (~gap_hit) & (ask_high[j] >= sl_a)
            sl_hit = gap_hit | low_hit
            sl_fill = np.where(gap_hit, ask_open[j] + sslip_a, sl_a + sslip_a)
            sl_r = (e_a - sl_fill) / rd_a

        if np.any(sl_hit):
            hl = np.flatnonzero(sl_hit)
            hp = act_pos[hl]
            net_r[hp] = sl_r[hl]
            exit_bars[hp] = j[hl]
            exit_tags[hp] = np.where(gap_hit[hl], "GAP_STOP_LOSS", "STOP_LOSS")
            active[hp] = False

        rem_loc = np.flatnonzero(~sl_hit)
        if len(rem_loc) == 0:
            continue
        rem_pos = act_pos[rem_loc]
        j_r = j[rem_loc]

        # 2. Take-Profit (limit fill: zero exit slip, zero price improvement)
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
            tl = np.flatnonzero(tp_hit)
            tp_p = rem_pos[tl]
            net_r[tp_p] = tp_r[tl]
            exit_bars[tp_p] = j_r[tl]
            exit_tags[tp_p] = "TAKE_PROFIT"
            active[tp_p] = False

        rem2_loc = np.flatnonzero(~tp_hit)
        if len(rem2_loc) == 0:
            continue
        rem2_pos = rem_pos[rem2_loc]
        j_r2 = j_r[rem2_loc]

        # 3. Scheduled-Break Force-Flat
        if ecfg.use_flat_before_break:
            ff_hit = force_flat_arr[j_r2]
            if np.any(ff_hit):
                fl = np.flatnonzero(ff_hit)
                fp = rem2_pos[fl]
                jf = j_r2[fl]
                if validate_v2 and bar_close_times is not None and close_quote_times is not None:
                    for bi in jf:
                        if (pd.Timestamp(bar_close_times.iloc[int(bi)]) - pd.Timestamp(close_quote_times.iloc[int(bi)])) > pd.Timedelta(minutes=1):
                            raise ValueError(f"pricing_v2[{v2_path}]: FLAT_BEFORE_BREAK at bar {int(bi)} missing final M1 bar.")
                if is_buy:
                    ff_px = bid_close[jf] - mkt_slip[fp]
                    ff_r = (ff_px - entry[fp]) / risk_dist[fp]
                else:
                    if validate_v2:
                        bad_ac = ~np.isfinite(ask_close[jf])
                        if require_observed_quotes and close_provenance is not None:
                            bad_ac = bad_ac | (close_provenance[jf] != "observed")
                        if np.any(bad_ac):
                            bi = int(jf[np.flatnonzero(bad_ac)[0]])
                            raise ValueError(f"pricing_v2[{v2_path}]: invalid or unverified HTF SELL FLAT_BEFORE_BREAK ask_close at bar {bi}.")
                    ff_px = ask_close[jf] + mkt_slip[fp]
                    ff_r = (entry[fp] - ff_px) / risk_dist[fp]
                net_r[fp] = ff_r
                exit_bars[fp] = jf
                exit_tags[fp] = "FLAT_BEFORE_BREAK"
                active[fp] = False
                rem3_loc = np.flatnonzero(~ff_hit)
                rem2_pos = rem2_pos[rem3_loc]
                j_r2 = j_r2[rem3_loc]

        # 4. Time Exit
        if ecfg.use_time_exit and step >= max_bars and len(rem2_pos) > 0:
            if validate_v2 and bar_close_times is not None and close_quote_times is not None:
                for bi in j_r2:
                    if (pd.Timestamp(bar_close_times.iloc[int(bi)]) - pd.Timestamp(close_quote_times.iloc[int(bi)])) > pd.Timedelta(minutes=1):
                        raise ValueError(f"pricing_v2[{v2_path}]: TIME_EXIT at bar {int(bi)} missing final M1 bar.")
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
                        raise ValueError(f"pricing_v2[{v2_path}]: invalid or unverified HTF SELL TIME_EXIT ask_close at bar {bi}.")
                tx_px = ask_close[j_r2] + mkt_slip[rem2_pos]
                tx_r = (entry[rem2_pos] - tx_px) / risk_dist[rem2_pos]
            net_r[rem2_pos] = tx_r
            exit_bars[rem2_pos] = j_r2
            exit_tags[rem2_pos] = "TIME_EXIT"
            active[rem2_pos] = False

    ex_slip = np.where(exit_tags == "TAKE_PROFIT", 0.0, mkt_slip)
    safe_ex = np.maximum(exit_bars, fill_idx)
    if validate_v2 and eff_open_spread is not None and eff_close_spread is not None:
        for idx_k in range(m):
            c_val, _ = compute_trade_diagnostic_cost_r_v2(
                exit_tag=str(exit_tags[idx_k]),
                entry_open_spread=float(eff_open_spread[fill_idx[idx_k]]),
                exit_open_spread=float(eff_open_spread[safe_ex[idx_k]]),
                exit_close_spread=float(eff_close_spread[safe_ex[idx_k]]),
                entry_slip=float(mkt_slip[idx_k]),
                exit_slip=float(ex_slip[idx_k]),
                risk_dist=float(risk_dist[idx_k]),
            )
            cost_r[idx_k] = c_val
    else:
        cost_r = (0.5 * eff_spread[fill_idx] + 0.5 * eff_spread[safe_ex] + mkt_slip + ex_slip) / risk_dist
    return net_r, exit_bars, exit_tags, cost_r


def build_htf_labels(
    tf_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    spec: TimeframeSpec,
    *,
    r_min: float = DEFAULT_R_MIN,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    slippage_basis: str = "m5_atr",
    pricing_version: PricingVersion = "v1",
    require_observed_quotes: bool | None = None,
) -> HTFLabelData:
    """Compute unified simulator labels & exact per-bar net_r / cost_r for `spec`."""
    n = len(tf_df)
    ecfg = replace(BASELINE_EXIT_CONFIG, max_bars=int(spec.max_bars))
    is_v2 = pricing_version == "v2"
    req_obs = resolve_v2_require_observed(pricing_version, require_observed_quotes)
    if is_v2:
        assert_v2_htf_input_contract(tf_df, path=f"htf_labels_{spec.name}")
    priced = apply_cost_floor(
        tf_df,
        cost_config,
        pricing_version=pricing_version,
        bar_minutes=int(spec.bar_minutes) if is_v2 else None,
        require_observed_quotes=req_obs,
    )
    bo = priced["open"].to_numpy(dtype=np.float64)
    bh = priced["high"].to_numpy(dtype=np.float64)
    bl = priced["low"].to_numpy(dtype=np.float64)
    bc = priced["close"].to_numpy(dtype=np.float64)
    ao = priced["ask_open"].to_numpy(dtype=np.float64)
    ah = priced["ask_high"].to_numpy(dtype=np.float64)
    al = priced["ask_low"].to_numpy(dtype=np.float64)
    ac = priced["ask_close"].to_numpy(dtype=np.float64)
    al_lo = priced["ask_low_lower"].to_numpy(dtype=np.float64) if is_v2 else None
    al_hi = priced["ask_low_upper"].to_numpy(dtype=np.float64) if is_v2 else None
    sp = priced["effective_spread"].to_numpy(dtype=np.float64)
    sp_open = priced["effective_open_spread"].to_numpy(dtype=np.float64) if is_v2 else None
    sp_close = priced["effective_close_spread"].to_numpy(dtype=np.float64) if is_v2 else None
    intrabar_st = priced["intrabar_ask_status"].to_numpy(dtype=object) if is_v2 else None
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

    tf_atr = feat_df["tf_atr_14"].to_numpy(dtype=np.float64)
    slip_atr = (
        feat_df["m5_atr_14"].to_numpy(dtype=np.float64)
        if slippage_basis == "m5_atr"
        else tf_atr
    )
    force_flat = feat_df["force_flat"].to_numpy(dtype=bool)
    bar_masked = feat_df["bar_masked"].to_numpy(dtype=bool)

    valid_mask = (~bar_masked) & (tf_atr > 0.0)
    if n > spec.max_bars:
        valid_mask[n - spec.max_bars :] = False
    else:
        valid_mask[:] = False

    v_idx = np.flatnonzero(valid_mask)
    br, bex, btag, bcost = _simulate_htf_side_vectorized(
        side="BUY", valid_indices=v_idx, bid_open=bo, bid_high=bh, bid_low=bl, bid_close=bc,
        ask_open=ao, ask_high=ah, ask_low=al, ask_close=ac, eff_spread=sp,
        sl_tp_atr=tf_atr, slip_atr=slip_atr, force_flat_arr=force_flat, ecfg=ecfg, ccfg=cost_config,
        validate_v2=is_v2, ask_low_lower=al_lo, ask_low_upper=al_hi,
        eff_open_spread=sp_open, eff_close_spread=sp_close,
        intrabar_status=intrabar_st, open_provenance=open_prov, close_provenance=close_prov,
        require_observed_quotes=req_obs, bar_times=bar_times, bar_close_times=bar_close_times,
        open_quote_times=open_quote_times, close_quote_times=close_quote_times, cov_bundle=cov_bundle,
        bar_minutes=int(spec.bar_minutes), v2_path=f"htf_labels_{spec.name}",
    )
    sr, sex, stag, scost = _simulate_htf_side_vectorized(
        side="SELL", valid_indices=v_idx, bid_open=bo, bid_high=bh, bid_low=bl, bid_close=bc,
        ask_open=ao, ask_high=ah, ask_low=al, ask_close=ac, eff_spread=sp,
        sl_tp_atr=tf_atr, slip_atr=slip_atr, force_flat_arr=force_flat, ecfg=ecfg, ccfg=cost_config,
        validate_v2=is_v2, ask_low_lower=al_lo, ask_low_upper=al_hi,
        eff_open_spread=sp_open, eff_close_spread=sp_close,
        intrabar_status=intrabar_st, open_provenance=open_prov, close_provenance=close_prov,
        require_observed_quotes=req_obs, bar_times=bar_times, bar_close_times=bar_close_times,
        open_quote_times=open_quote_times, close_quote_times=close_quote_times, cov_bundle=cov_bundle,
        bar_minutes=int(spec.bar_minutes), v2_path=f"htf_labels_{spec.name}",
    )

    buy_net_r = np.zeros(n, dtype=np.float64)
    sell_net_r = np.zeros(n, dtype=np.float64)
    buy_exit_bars = np.full(n, -1, dtype=np.int64)
    sell_exit_bars = np.full(n, -1, dtype=np.int64)
    buy_exit_tags = np.full(n, "MASKED", dtype=object)
    sell_exit_tags = np.full(n, "MASKED", dtype=object)
    buy_cost_r = np.zeros(n, dtype=np.float64)
    sell_cost_r = np.zeros(n, dtype=np.float64)

    buy_net_r[v_idx] = br
    sell_net_r[v_idx] = sr
    buy_exit_bars[v_idx] = bex
    sell_exit_bars[v_idx] = sex
    buy_exit_tags[v_idx] = btag
    sell_exit_tags[v_idx] = stag
    buy_cost_r[v_idx] = bcost
    sell_cost_r[v_idx] = scost

    buy_labels = (valid_mask & (buy_net_r >= float(r_min))).astype(np.int64)
    sell_labels = (valid_mask & (sell_net_r >= float(r_min))).astype(np.int64)

    return HTFLabelData(
        buy_labels=buy_labels,
        sell_labels=sell_labels,
        buy_net_r=buy_net_r,
        sell_net_r=sell_net_r,
        buy_exit_bars=buy_exit_bars,
        sell_exit_bars=sell_exit_bars,
        buy_exit_tags=buy_exit_tags,
        sell_exit_tags=sell_exit_tags,
        buy_cost_r=buy_cost_r,
        sell_cost_r=sell_cost_r,
        valid_mask=valid_mask,
    )


def run_htf_backtest(
    tf_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    actions: np.ndarray,
    spec: TimeframeSpec,
    *,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
    slippage_basis: str = "m5_atr",
    pricing_version: PricingVersion = "v1",
    require_observed_quotes: bool | None = None,
) -> list[dict[str, Any]]:
    """Sequential single-position-at-a-time HTF backtest calling `step_trade_exit` directly."""
    assert_no_holdout_rows(tf_df, symbol="XAUUSD", allow_holdout=False)
    n = len(tf_df)
    if n < 2:
        return []

    ecfg = replace(BASELINE_EXIT_CONFIG, max_bars=int(spec.max_bars))
    is_v2 = pricing_version == "v2"
    req_obs = resolve_v2_require_observed(pricing_version, require_observed_quotes)
    v2_path = f"htf_backtest_{spec.name}"
    if is_v2:
        assert_v2_htf_input_contract(tf_df, path=v2_path)
    priced = apply_cost_floor(
        tf_df,
        cost_config,
        pricing_version=pricing_version,
        bar_minutes=int(spec.bar_minutes) if is_v2 else None,
        require_observed_quotes=req_obs,
    )
    bo = priced["open"].to_numpy(dtype=np.float64)
    bh = priced["high"].to_numpy(dtype=np.float64)
    bl = priced["low"].to_numpy(dtype=np.float64)
    bc = priced["close"].to_numpy(dtype=np.float64)
    ao = priced["ask_open"].to_numpy(dtype=np.float64)
    ah = priced["ask_high"].to_numpy(dtype=np.float64)
    al = priced["ask_low"].to_numpy(dtype=np.float64)
    ac = priced["ask_close"].to_numpy(dtype=np.float64)
    al_lo = priced["ask_low_lower"].to_numpy(dtype=np.float64) if is_v2 else None
    al_hi = priced["ask_low_upper"].to_numpy(dtype=np.float64) if is_v2 else None
    sp = priced["effective_spread"].to_numpy(dtype=np.float64)
    sp_open = priced["effective_open_spread"].to_numpy(dtype=np.float64) if is_v2 else sp
    sp_close = priced["effective_close_spread"].to_numpy(dtype=np.float64) if is_v2 else sp
    intrabar_st = priced["intrabar_ask_status"].to_numpy(dtype=object) if is_v2 else None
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

    tf_atr = feat_df["tf_atr_14"].to_numpy(dtype=np.float64)
    slip_atr = (
        feat_df["m5_atr_14"].to_numpy(dtype=np.float64)
        if slippage_basis == "m5_atr"
        else tf_atr
    )
    bar_masked = feat_df["bar_masked"].to_numpy(dtype=bool)
    gate_pass = feat_df["spread_gate_pass"].to_numpy(dtype=bool)
    force_flat = feat_df["force_flat"].to_numpy(dtype=bool)
    day_strs = pd.to_datetime(priced["time"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()

    records: list[dict[str, Any]] = []
    i = 0
    while i < n - 1:
        act = int(actions[i])
        if act not in (LABEL_STRIKE_BUY, LABEL_STRIKE_SELL) or bar_masked[i] or not gate_pass[i]:
            i += 1
            continue

        a_sltp = max(float(tf_atr[i]), 1e-6)
        a_slip = max(float(slip_atr[i]), 1e-6)
        slip = compute_slippage(a_slip, cost_config)
        risk_dist = float(ecfg.sl_atr_mult) * a_sltp
        fill_bar = i + 1

        if is_v2:
            validate_v2_fill_bar_continuity(
                bar_times=bar_times,
                bar_close_times=bar_close_times,
                open_quote_times=open_quote_times,
                signal_idx=i,
                fill_idx=fill_bar,
                bar_minutes=int(spec.bar_minutes),
                path=v2_path,
                open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
            )

        if act == LABEL_STRIKE_BUY:
            side = "BUY"
            if is_v2:
                ao_f = float(ao[fill_bar])
                op_f = str(open_prov[fill_bar]) if open_prov is not None else "unknown"
                if not np.isfinite(ao_f) or (req_obs and op_f != "observed"):
                    raise ValueError(
                        f"pricing_v2[{v2_path}]: invalid or unverified HTF BUY entry ask_open at bar {fill_bar} "
                        f"(ask_open={ao_f!r}, provenance={op_f!r})."
                    )
            entry = float(ao[fill_bar]) + slip
            sl = entry - risk_dist
            tp = entry + float(ecfg.tp_atr_mult) * a_sltp
        else:
            side = "SELL"
            if is_v2 and not np.isfinite(float(bo[fill_bar])):
                raise ValueError(f"pricing_v2[{v2_path}]: non-finite HTF SELL entry bid_open at bar {fill_bar}.")
            entry = float(bo[fill_bar]) - slip
            sl = entry + risk_dist
            tp = entry - float(ecfg.tp_atr_mult) * a_sltp

        # Pass a_slip as entry_atr so step_trade_exit computes exact 0.02 * m5_atr slippage!
        state = TradeExitState(
            side=side,
            entry_price=entry,
            initial_stop_loss=sl,
            stop_loss=sl,
            take_profit=tp,
            entry_atr=a_slip,
            max_bars=int(spec.max_bars),
        )

        dec_time = bar_times.iloc[i] if bar_times is not None else None
        fill_time = bar_times.iloc[fill_bar] if bar_times is not None else None
        prefix_ecfg = (
            replace(ecfg, use_flat_before_break=False, use_time_exit=False, use_momentum_exit=False)
            if is_v2
            else ecfg
        )
        exit_bar = n - 1
        for j in range(fill_bar, n):
            if is_v2 and j > fill_bar:
                validate_v2_holding_bar_continuity(
                    bar_times=bar_times,
                    bar_close_times=bar_close_times,
                    open_quote_times=open_quote_times,
                    prev_bar_idx=j - 1,
                    curr_bar_idx=j,
                    bar_minutes=int(spec.bar_minutes),
                    path=v2_path,
                    decision_time=dec_time,
                    fill_time=fill_time,
                    open_quote_duplicates=cov_bundle.open_quote_duplicates if cov_bundle is not None else None,
                )

            if is_v2 and cov_bundle is not None and bool(cov_bundle.bar_incomplete[j]):
                ff_now = bool(ecfg.use_flat_before_break and force_flat[j])
                tx_now = bool(ecfg.use_time_exit and state.max_bars > 0 and (state.bars_held + 1) >= state.max_bars)
                b_t = bar_times.iloc[j] if bar_times is not None else None
                bc_t = bar_close_times.iloc[j] if bar_close_times is not None else None
                cq_t = close_quote_times.iloc[j] if close_quote_times is not None else None
                _, s_bo, s_bh, s_bl, s_bc, s_ao, s_ah, s_al, s_ac = prepare_v2_incomplete_bar_step(
                    bundle=cov_bundle,
                    side=side,
                    bar_idx=j,
                    bid_open=float(bo[j]),
                    ask_open=float(ao[j]),
                    open_provenance=str(open_prov[j]) if open_prov is not None else "unknown",
                    stop_loss=float(state.stop_loss),
                    take_profit=float(state.take_profit),
                    require_observed_quotes=req_obs,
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
                    atr=a_slip,
                    time=None,
                )
                dec = step_trade_exit(
                    state,
                    bar,
                    exit_config=prefix_ecfg,
                    cost_config=cost_config,
                    force_flat_now=False,
                    advance_bar=True,
                )
                state = dec.state
                if state.closed:
                    exit_bar = j
                    break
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

            eff_ask_low = float(al[j])
            if is_v2:
                eff_ask_low = validate_v2_bar_quotes_for_step(
                    side=side,
                    bar_idx=j,
                    bid_open=float(bo[j]),
                    bid_high=float(bh[j]),
                    bid_low=float(bl[j]),
                    bid_close=float(bc[j]),
                    ask_open=float(ao[j]),
                    ask_high=float(ah[j]),
                    ask_low=float(al[j]),
                    ask_close=float(ac[j]),
                    stop_loss=float(state.stop_loss),
                    take_profit=float(state.take_profit),
                    force_flat_now=bool(ecfg.use_flat_before_break and force_flat[j]),
                    is_time_exit_bar=bool(ecfg.use_time_exit and state.max_bars > 0 and (state.bars_held + 1) >= state.max_bars),
                    intrabar_status=str(intrabar_st[j]) if intrabar_st is not None else "missing_or_invalid",
                    open_provenance=str(open_prov[j]) if open_prov is not None else "unknown",
                    close_provenance=str(close_prov[j]) if close_prov is not None else "unknown",
                    require_observed_quotes=req_obs,
                    ask_low_lower=float(al_lo[j]) if al_lo is not None else None,
                    ask_low_upper=float(al_hi[j]) if al_hi is not None else None,
                    path=v2_path,
                    decision_time=dec_time,
                    fill_time=fill_time,
                    bar_time=bar_times.iloc[j] if bar_times is not None else None,
                    bar_close_time=bar_close_times.iloc[j] if bar_close_times is not None else None,
                    close_quote_time=close_quote_times.iloc[j] if close_quote_times is not None else None,
                )
            bar = BarSnapshot(
                bid_open=float(bo[j]),
                bid_high=float(bh[j]),
                bid_low=float(bl[j]),
                bid_close=float(bc[j]),
                ask_open=float(ao[j]),
                ask_high=float(ah[j]),
                ask_low=eff_ask_low,
                ask_close=float(ac[j]),
                atr=a_slip,
                time=None,
            )
            dec = step_trade_exit(
                state,
                bar,
                exit_config=ecfg,
                cost_config=cost_config,
                force_flat_now=bool(force_flat[j]),
                advance_bar=True,
            )
            state = dec.state
            if state.closed:
                exit_bar = j
                break

        if not state.closed:
            if is_v2 and side == "SELL":
                ac_e = float(ac[exit_bar])
                cp_e = str(close_prov[exit_bar]) if close_prov is not None else "unknown"
                if not np.isfinite(ac_e) or (req_obs and cp_e != "observed"):
                    raise ValueError(
                        f"pricing_v2[{v2_path}]: invalid or unverified HTF SELL END_OF_DATA ask_close at bar {exit_bar}."
                    )
            end_px = (float(bc[exit_bar]) - slip) if side == "BUY" else (float(ac[exit_bar]) + slip)
            pnl_r = ((end_px - entry) if side == "BUY" else (entry - end_px)) / risk_dist
            exit_tag = "END_OF_DATA"
        else:
            pnl_r = float(state.realized_r)
            exit_tag = str(state.exit_tag or "")

        ex_slip = 0.0 if exit_tag == "TAKE_PROFIT" else slip
        if is_v2:
            cost_r, exit_spread_status = compute_trade_diagnostic_cost_r_v2(
                exit_tag=exit_tag,
                entry_open_spread=float(sp_open[fill_bar]),
                exit_open_spread=float(sp_open[exit_bar]),
                exit_close_spread=float(sp_close[exit_bar]),
                entry_slip=float(slip),
                exit_slip=float(ex_slip),
                risk_dist=float(risk_dist),
            )
        else:
            cost_r = (0.5 * float(sp[fill_bar]) + 0.5 * float(sp[exit_bar]) + slip + ex_slip) / risk_dist
            exit_spread_status = "v1_close_proxy"

        rec: dict[str, Any] = {
            "signal_bar": i,
            "entry_bar": fill_bar,
            "exit_bar": exit_bar,
            "day_utc": str(day_strs[i]),
            "side": side,
            "pnl_r": float(pnl_r),
            "cost_r": float(cost_r),
            "exit_tag": exit_tag,
            "gap_stop_filled": bool(state.gap_stop_filled),
        }
        if is_v2:
            rec["entry_price"] = float(entry)
            rec["initial_stop_loss"] = float(sl)
            rec["take_profit"] = float(tp)
            rec["exit_spread_status"] = exit_spread_status
            rec["pricing_version"] = "v2"
        records.append(rec)
        i = exit_bar + 1

    return records


def block_bootstrap_expectancy_99(
    records: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Calendar-day block bootstrap with 0.5th / 99.5th percentiles (approx Bonferroni for 9 variants)."""
    n = len(records)
    if n == 0:
        return {
            "trades": 0, "win_rate_pct": 0.0, "expectancy_r": 0.0,
            "ci99_low_p05": 0.0, "ci99_high_p995": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
            "se_boot": 0.0, "implied_sigma_eff": 0.0, "mde_80_r": 0.0, "n_days": 0,
            "avg_cost_r": 0.0, "profit_factor": 0.0, "net_r": 0.0, "max_drawdown_r": 0.0,
            "long_trades": 0, "long_exp_r": 0.0, "short_trades": 0, "short_exp_r": 0.0,
        }

    pnls = np.array([float(r["pnl_r"]) for r in records], dtype=np.float64)
    costs = np.array([float(r["cost_r"]) for r in records], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls < 0])
    gw, gl = float(wins.sum()), float(losses.sum())
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))
    max_dd = float(np.max(peak[1:] - eq))

    by_day_sum: dict[str, float] = {}
    by_day_cnt: dict[str, int] = {}
    for r in records:
        d = str(r["day_utc"])
        by_day_sum[d] = by_day_sum.get(d, 0.0) + float(r["pnl_r"])
        by_day_cnt[d] = by_day_cnt.get(d, 0) + 1
    days = sorted(by_day_sum.keys())
    sums = np.array([by_day_sum[d] for d in days], dtype=np.float64)
    cnts = np.array([by_day_cnt[d] for d in days], dtype=np.float64)
    n_days = len(days)
    point = float(pnls.mean())

    if n_days < 2:
        p05 = p995 = p25 = p975 = point
        se = 0.0
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_days, size=(n_resamples, n_days))
        boot_exp = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
        p05, p25, p975, p995 = [float(x) for x in np.percentile(boot_exp, [0.5, 2.5, 97.5, 99.5])]
        se = float(np.std(boot_exp, ddof=1))

    l_p = [float(r["pnl_r"]) for r in records if r["side"] == "BUY"]
    s_p = [float(r["pnl_r"]) for r in records if r["side"] == "SELL"]
    return {
        "trades": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 2),
        "expectancy_r": round(point, 4),
        "ci99_low_p05": round(p05, 4),
        "ci99_high_p995": round(p995, 4),
        "ci95_low": round(p25, 4),
        "ci95_high": round(p975, 4),
        "se_boot": round(se, 5),
        "implied_sigma_eff": round(se * math.sqrt(n), 4),
        "mde_80_r": round(Z_MDE_005_80 * se, 4),
        "n_days": n_days,
        "avg_cost_r": round(float(costs.mean()), 4),
        "profit_factor": round(pf, 3),
        "net_r": round(float(pnls.sum()), 3),
        "max_drawdown_r": round(max_dd, 3),
        "long_trades": len(l_p),
        "long_exp_r": round(float(np.mean(l_p)), 4) if l_p else 0.0,
        "short_trades": len(s_p),
        "short_exp_r": round(float(np.mean(s_p)), 4) if s_p else 0.0,
    }


def block_bootstrap_auc_and_lift_99(
    probs: np.ndarray,
    labels: np.ndarray,
    net_r: np.ndarray,
    days: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    n_bins: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """Calendar-day block-bootstrap 99% CI ([0.5th, 99.5th]) for ROC-AUC & top-decile net-R lift."""
    n = len(probs)
    if n < 20 or len(np.unique(labels)) < 2:
        return {
            "n_bars": n, "roc_auc": 0.5, "auc_ci99_low": 0.5, "auc_ci99_high": 0.5,
            "auc_excludes_050": False, "avg_net_r": 0.0, "top_decile_net_r": 0.0,
            "top_decile_lift_r": 0.0, "lift_ci99_low": 0.0, "lift_ci99_high": 0.0,
        }

    exact_auc = float(roc_auc_score(labels, probs))
    q90 = float(np.percentile(probs, 90))
    top_mask = probs >= q90
    avg_r = float(net_r.mean())
    top_r = float(net_r[top_mask].mean()) if np.any(top_mask) else avg_r
    lift_pt = top_r - avg_r

    # Quantile-binned per-day pos/neg histograms for fast exact calendar-day block bootstrap
    edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    k_bins = max(2, len(edges) - 1)
    bin_idx = np.clip(np.searchsorted(edges[1:-1], probs, side="right"), 0, k_bins - 1)

    uniq_days, day_inv = np.unique(days, return_inverse=True)
    n_days = len(uniq_days)
    pos_hist = np.zeros((n_days, k_bins), dtype=np.float64)
    neg_hist = np.zeros((n_days, k_bins), dtype=np.float64)
    is_pos = labels > 0
    np.add.at(pos_hist, (day_inv[is_pos], bin_idx[is_pos]), 1.0)
    np.add.at(neg_hist, (day_inv[~is_pos], bin_idx[~is_pos]), 1.0)

    day_all_sum = np.bincount(day_inv, weights=net_r, minlength=n_days).astype(np.float64)
    day_all_cnt = np.bincount(day_inv, minlength=n_days).astype(np.float64)
    day_top_sum = np.bincount(day_inv[top_mask], weights=net_r[top_mask], minlength=n_days).astype(np.float64)
    day_top_cnt = np.bincount(day_inv[top_mask], minlength=n_days).astype(np.float64)

    if n_days < 2:
        auc_lo = auc_hi = exact_auc
        lift_lo = lift_hi = lift_pt
    else:
        rng = np.random.default_rng(seed)
        # Chunked matrix multiply keeps peak RAM tiny (< 40 MB)
        auc_boot = np.empty(n_resamples, dtype=np.float64)
        lift_boot = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for s in range(0, n_resamples, chunk):
            e = min(n_resamples, s + chunk)
            bsz = e - s
            draws = rng.integers(0, n_days, size=(bsz, n_days))
            # Build count weight matrix W (bsz, n_days)
            W = np.zeros((bsz, n_days), dtype=np.float64)
            rows_idx = np.repeat(np.arange(bsz), n_days)
            np.add.at(W, (rows_idx, draws.ravel()), 1.0)

            P = W @ pos_hist
            N = W @ neg_hist
            cum_neg = np.cumsum(N, axis=1) - N
            num = (P * (cum_neg + 0.5 * N)).sum(axis=1)
            den = np.maximum(P.sum(axis=1) * N.sum(axis=1), 1.0)
            auc_boot[s:e] = num / den

            a_r = (W @ day_all_sum) / np.maximum(W @ day_all_cnt, 1.0)
            t_r = (W @ day_top_sum) / np.maximum(W @ day_top_cnt, 1.0)
            lift_boot[s:e] = t_r - a_r

        auc_lo, auc_hi = [float(x) for x in np.percentile(auc_boot, [0.5, 99.5])]
        lift_lo, lift_hi = [float(x) for x in np.percentile(lift_boot, [0.5, 99.5])]

    return {
        "n_bars": n,
        "n_days": n_days,
        "roc_auc": round(exact_auc, 4),
        "auc_ci99_low": round(auc_lo, 4),
        "auc_ci99_high": round(auc_hi, 4),
        "auc_excludes_050": bool((auc_lo > 0.50) or (auc_hi < 0.50)),
        "auc_above_050_ci99": bool(auc_lo > 0.50),
        "avg_net_r": round(avg_r, 4),
        "top_decile_net_r": round(top_r, 4),
        "top_decile_lift_r": round(lift_pt, 4),
        "lift_ci99_low": round(lift_lo, 4),
        "lift_ci99_high": round(lift_hi, 4),
    }


def probs_to_htf_actions(
    p_buy: np.ndarray,
    p_sell: np.ndarray,
    eligible_mask: np.ndarray,
    threshold: float,
) -> np.ndarray:
    buy_hit = eligible_mask & (p_buy >= threshold) & (p_buy >= p_sell + TIE_MARGIN)
    sell_hit = eligible_mask & (p_sell >= threshold) & (p_sell >= p_buy + TIE_MARGIN)
    acts = np.full(len(p_buy), LABEL_PERCH, dtype=np.int64)
    acts[buy_hit] = LABEL_STRIKE_BUY
    acts[sell_hit & ~buy_hit] = LABEL_STRIKE_SELL
    return acts


def select_htf_validation_threshold(
    val_tf: pd.DataFrame,
    val_feat: pd.DataFrame,
    p_buy: np.ndarray,
    p_sell: np.ndarray,
    spec: TimeframeSpec,
) -> tuple[float | None, dict[str, Any]]:
    """Pre-registered validation threshold rule: lowest thr in G with val exp > 0 & trades >= min_val_trades."""
    elig = (~val_feat["bar_masked"].to_numpy(dtype=bool)) & val_feat["spread_gate_pass"].to_numpy(dtype=bool)
    for thr in THRESHOLD_GRID:
        acts = probs_to_htf_actions(p_buy, p_sell, elig, thr)
        recs = run_htf_backtest(
            val_tf, val_feat, acts, spec, cost_config=DEFAULT_COST_CONFIG, slippage_basis="m5_atr"
        )
        if len(recs) >= spec.min_val_trades:
            exp_r = float(np.mean([r["pnl_r"] for r in recs]))
            if exp_r > 0.0:
                return float(thr), {
                    "selected_threshold": float(thr),
                    "val_trades": len(recs),
                    "val_exp_r": round(exp_r, 4),
                }
    return None, {"selected_threshold": None, "val_trades": 0, "val_exp_r": 0.0}


def evaluate_htf_fold_actions(
    tf_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    folds: list[HTFFold],
    fold_actions: dict[str, np.ndarray],
    spec: TimeframeSpec,
) -> dict[str, Any]:
    """Evaluate fixed actions at 1.0x / 1.5x / 2.0x (M5-ATR slip) + 1.0x TF-ATR extra stress."""
    configs = [
        ("cost_1.0x", CostConfig(cost_multiplier=1.0), "m5_atr"),
        ("cost_1.5x", CostConfig(cost_multiplier=1.5), "m5_atr"),
        ("cost_2.0x", CostConfig(cost_multiplier=2.0), "m5_atr"),
        ("stress_1.0x_tf_atr_slip", CostConfig(cost_multiplier=1.0), "tf_atr"),
    ]
    out: dict[str, Any] = {}
    for key, ccfg, sbasis in configs:
        era_recs: dict[str, list[dict[str, Any]]] = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
        monthly: list[dict[str, Any]] = []
        for f in folds:
            c_sl = tf_df.iloc[f.test_start : f.test_end].reset_index(drop=True)
            f_sl = feat_df.iloc[f.test_start : f.test_end].reset_index(drop=True)
            recs = run_htf_backtest(
                c_sl, f_sl, fold_actions[f.month_label], spec, cost_config=ccfg, slippage_basis=sbasis
            )
            era_recs[f.era].extend(recs)
            era_recs["COMBINED"].extend(recs)
            monthly.append(
                {
                    "month": f.month_label,
                    "era": f.era,
                    "trades": len(recs),
                    "exp_r": round(float(np.mean([r["pnl_r"] for r in recs])), 4) if recs else 0.0,
                    "avg_cost_r": round(float(np.mean([r["cost_r"] for r in recs])), 4) if recs else 0.0,
                    "net_r": round(float(np.sum([r["pnl_r"] for r in recs])), 3) if recs else 0.0,
                }
            )
        out[key] = {
            "ERA_A": block_bootstrap_expectancy_99(era_recs["ERA_A"]),
            "ERA_B": block_bootstrap_expectancy_99(era_recs["ERA_B"]),
            "COMBINED": block_bootstrap_expectancy_99(era_recs["COMBINED"]),
            "monthly": monthly,
        }
    return out


def _fit_shallow_lgbm_specialist(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    purge_bars: int,
    seed: int,
) -> lgb.Booster | None:
    if len(y_tr) < 100 or len(np.unique(y_tr)) < 2:
        return None
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "max_depth": 3,
        "num_leaves": 7,
        "min_data_in_leaf": max(100, len(y_tr) // 40),
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.0,
        "lambda_l2": 15.0,
        "verbosity": -1,
        "seed": seed,
    }
    split = int(len(y_tr) * 0.82)
    es_start = split + max(6, int(purge_bars))
    if es_start < len(y_tr) - 40 and len(np.unique(y_tr[:split])) == 2 and len(np.unique(y_tr[es_start:])) == 2:
        dtrain = lgb.Dataset(X_tr[:split], label=y_tr[:split], free_raw_data=False)
        dval = lgb.Dataset(X_tr[es_start:], label=y_tr[es_start:], reference=dtrain, free_raw_data=False)
        return lgb.train(
            params,
            dtrain,
            num_boost_round=250,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
    ds = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
    return lgb.train(params, ds, num_boost_round=100)


def _classify_variant_verdict(
    metrics: dict[str, Any],
    auc_diag: dict[str, Any] | None,
) -> dict[str, Any]:
    c1 = metrics["cost_1.0x"]["COMBINED"]
    c1_b = metrics["cost_1.0x"]["ERA_B"]
    c1_a = metrics["cost_1.0x"]["ERA_A"]
    c15 = metrics["cost_1.5x"]["COMBINED"]

    has_sample = (c1["trades"] >= MIN_EDGE_TRADES_COMBINED) and (c1_b["trades"] >= MIN_EDGE_TRADES_ERA_B)
    passes_edge = (
        has_sample
        and (c1["ci99_low_p05"] > 0.0)
        and (c15["expectancy_r"] > 0.0)
        and (c1_b["expectancy_r"] > 0.0)
    )

    any_auc_above_050 = False
    if auc_diag is not None:
        for ek in ("ERA_A", "ERA_B", "COMBINED"):
            for side in ("buy", "sell"):
                if auc_diag[ek][side].get("auc_above_050_ci99", False):
                    any_auc_above_050 = True

    if passes_edge:
        verdict = "EDGE"
    elif any_auc_above_050:
        verdict = "WEAK_SIGNAL_BELOW_COST"
    elif (not has_sample) and (c1["ci99_low_p05"] <= 0.0 <= c1["ci99_high_p995"]):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NO_EDGE"

    return {
        "verdict": verdict,
        "passes_full_edge_rule": passes_edge,
        "both_eras_positive_1x": bool(c1_a["expectancy_r"] > 0.0 and c1_b["expectancy_r"] > 0.0),
        "combined_1x_p05_low": c1["ci99_low_p05"],
        "combined_15x_exp_r": c15["expectancy_r"],
        "era_b_1x_exp_r": c1_b["expectancy_r"],
        "trades_combined": c1["trades"],
        "trades_era_b": c1_b["trades"],
        "mde_80_r": c1["mde_80_r"],
        "any_auc_ci99_above_050": any_auc_above_050,
    }


def run_stage32_sanity(m1_df: pd.DataFrame, *, n_seeds: int = 50) -> dict[str, Any]:
    """Run Stage 3.2 sanity checks (`RAND` 50 seeds, `ALWAYS_LONG`, `ALWAYS_SHORT`) across M5, M15, H1."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {"stage": "3.2_sanity", "tolerance_r": SANITY_TOLERANCE_R, "timeframes": {}}
    all_passed = True

    for tf_name in ("M5", "M15", "H1"):
        spec = STAGE32_TIMEFRAME_SPECS[tf_name]
        tf_df, feat_df = build_htf_dataset(m1_df, tf_name, cost_config_1x=DEFAULT_COST_CONFIG)
        folds = build_htf_folds(tf_df["time"], spec)
        elig_all = (~feat_df["bar_masked"].to_numpy(dtype=bool)) & feat_df["spread_gate_pass"].to_numpy(dtype=bool)

        # Always-Long & Always-Short
        long_acts = {
            f.month_label: np.where(elig_all[f.test_start : f.test_end], LABEL_STRIKE_BUY, LABEL_PERCH).astype(np.int64)
            for f in folds
        }
        short_acts = {
            f.month_label: np.where(elig_all[f.test_start : f.test_end], LABEL_STRIKE_SELL, LABEL_PERCH).astype(np.int64)
            for f in folds
        }
        ev_long = evaluate_htf_fold_actions(tf_df, feat_df, folds, long_acts, spec)
        ev_short = evaluate_htf_fold_actions(tf_df, feat_df, folds, short_acts, spec)

        # 50-seed RAND via exact precomputed per-bar outcomes (bit-exact with run_htf_backtest)
        precomp = {
            "cost_1.0x": build_htf_labels(tf_df, feat_df, spec, cost_config=CostConfig(cost_multiplier=1.0), slippage_basis="m5_atr"),
            "cost_1.5x": build_htf_labels(tf_df, feat_df, spec, cost_config=CostConfig(cost_multiplier=1.5), slippage_basis="m5_atr"),
            "cost_2.0x": build_htf_labels(tf_df, feat_df, spec, cost_config=CostConfig(cost_multiplier=2.0), slippage_basis="m5_atr"),
            "stress_1.0x_tf_atr_slip": build_htf_labels(tf_df, feat_df, spec, cost_config=CostConfig(cost_multiplier=1.0), slippage_basis="tf_atr"),
        }

        seed_stats: dict[str, dict[str, list[float]]] = {
            k: {"a_exp": [], "b_exp": [], "c_exp": [], "a_cost": [], "b_cost": [], "c_cost": [], "c_tr": [], "a_tr": [], "b_tr": []}
            for k in precomp
        }
        # p_fire calibrated so RAND generates dense realistic sequential trades across every TF
        p_fire = 0.15 if tf_name == "M5" else (0.25 if tf_name == "M15" else 0.40)

        for seed in range(n_seeds):
            rng = np.random.default_rng(20_000 + seed)
            r_acts: dict[str, np.ndarray] = {}
            for f in folds:
                el = elig_all[f.test_start : f.test_end]
                m = len(el)
                u = rng.random(m)
                dirs = rng.integers(1, 3, size=m, dtype=np.int64)
                r_acts[f.month_label] = np.where(el & (u < p_fire), dirs, LABEL_PERCH).astype(np.int64)

            for ck, ld in precomp.items():
                er = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
                ec = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
                for f in folds:
                    acts = r_acts[f.month_label]
                    s0, s1 = f.test_start, f.test_end
                    idx = s0
                    lim = s1 - spec.max_bars - 1
                    while idx < lim:
                        av = int(acts[idx - s0])
                        if av == LABEL_PERCH or not ld.valid_mask[idx] or not elig_all[idx]:
                            idx += 1
                            continue
                        if av == LABEL_STRIKE_BUY:
                            pnl, cst, ex = float(ld.buy_net_r[idx]), float(ld.buy_cost_r[idx]), int(ld.buy_exit_bars[idx])
                        else:
                            pnl, cst, ex = float(ld.sell_net_r[idx]), float(ld.sell_cost_r[idx]), int(ld.sell_exit_bars[idx])
                        er[f.era].append(pnl)
                        ec[f.era].append(cst)
                        er["COMBINED"].append(pnl)
                        ec["COMBINED"].append(cst)
                        idx = ex + 1

                seed_stats[ck]["a_exp"].append(float(np.mean(er["ERA_A"])))
                seed_stats[ck]["b_exp"].append(float(np.mean(er["ERA_B"])))
                seed_stats[ck]["c_exp"].append(float(np.mean(er["COMBINED"])))
                seed_stats[ck]["a_cost"].append(float(np.mean(ec["ERA_A"])))
                seed_stats[ck]["b_cost"].append(float(np.mean(ec["ERA_B"])))
                seed_stats[ck]["c_cost"].append(float(np.mean(ec["COMBINED"])))
                seed_stats[ck]["a_tr"].append(float(len(er["ERA_A"])))
                seed_stats[ck]["b_tr"].append(float(len(er["ERA_B"])))
                seed_stats[ck]["c_tr"].append(float(len(er["COMBINED"])))

        rand_agg: dict[str, Any] = {}
        for ck, d in seed_stats.items():
            c_exp = float(np.mean(d["c_exp"]))
            c_cst = float(np.mean(d["c_cost"]))
            rand_agg[ck] = {
                "n_seeds": n_seeds,
                "mean_trades_combined": round(float(np.mean(d["c_tr"])), 1),
                "mean_trades_era_a": round(float(np.mean(d["a_tr"])), 1),
                "mean_trades_era_b": round(float(np.mean(d["b_tr"])), 1),
                "ERA_A_mean_exp_r": round(float(np.mean(d["a_exp"])), 4),
                "ERA_A_mean_cost_r": round(float(np.mean(d["a_cost"])), 4),
                "ERA_B_mean_exp_r": round(float(np.mean(d["b_exp"])), 4),
                "ERA_B_mean_cost_r": round(float(np.mean(d["b_cost"])), 4),
                "COMBINED_mean_exp_r": round(c_exp, 4),
                "COMBINED_std_exp_r": round(float(np.std(d["c_exp"])), 4),
                "COMBINED_mean_cost_r": round(c_cst, 4),
                "abs_exp_plus_cost_r": round(abs(c_exp + c_cst), 4),
            }

        delta_1x = rand_agg["cost_1.0x"]["abs_exp_plus_cost_r"]
        tf_passed = delta_1x <= SANITY_TOLERANCE_R
        if not tf_passed:
            all_passed = False

        results["timeframes"][tf_name] = {
            "n_folds": len(folds),
            "sanity_passed": tf_passed,
            "abs_exp_plus_cost_1x": delta_1x,
            "RAND_50seeds": rand_agg,
            "ALWAYS_LONG": {k: {e: v[e] for e in ("ERA_A", "ERA_B", "COMBINED")} for k, v in ev_long.items()},
            "ALWAYS_SHORT": {k: {e: v[e] for e in ("ERA_A", "ERA_B", "COMBINED")} for k, v in ev_short.items()},
        }

    results["all_timeframes_passed"] = all_passed
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return results


def run_stage32_variants(m1_df: pd.DataFrame) -> dict[str, Any]:
    """Run all 9 Stage 3.2 candidate variants (`M5, M15, H1` x `A, B0, B_SHALLOW`)."""
    t0 = time.perf_counter()
    out: dict[str, Any] = {"stage": "3.2_variants", "variants": {}}
    total_auc_intervals = 0
    auc_intervals_excluding_050 = 0
    auc_intervals_above_050 = 0

    variant_ids = {
        ("M5", "A"): "V4-M5-A", ("M5", "B0"): "V5-M5-B0", ("M5", "B_SHALLOW"): "V6-M5-BS",
        ("M15", "A"): "V7-M15-A", ("M15", "B0"): "V8-M15-B0", ("M15", "B_SHALLOW"): "V9-M15-BS",
        ("H1", "A"): "V10-H1-A", ("H1", "B0"): "V11-H1-B0", ("H1", "B_SHALLOW"): "V12-H1-BS",
    }

    for tf_name in ("M5", "M15", "H1"):
        spec = STAGE32_TIMEFRAME_SPECS[tf_name]
        tf_df, feat_df = build_htf_dataset(m1_df, tf_name, cost_config_1x=DEFAULT_COST_CONFIG)
        folds = build_htf_folds(tf_df["time"], spec)
        ld_1x = build_htf_labels(tf_df, feat_df, spec, r_min=DEFAULT_R_MIN, cost_config=DEFAULT_COST_CONFIG, slippage_basis="m5_atr")

        elig_all = (~feat_df["bar_masked"].to_numpy(dtype=bool)) & feat_df["spread_gate_pass"].to_numpy(dtype=bool)
        day_all = pd.to_datetime(tf_df["time"], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        ha_dir = feat_df["ha_dir"].to_numpy(dtype=np.float64)
        X_b0_all = feat_df[B0_HTF_FEATURES].to_numpy(dtype=np.float64)
        X_bs_all = feat_df[B_SHALLOW_HTF_FEATURES].to_numpy(dtype=np.float64)

        # --- Model A: Heikin Ashi Color-Flip ---
        ha_acts: dict[str, np.ndarray] = {}
        for f in folds:
            el = elig_all[f.test_start : f.test_end]
            hd = ha_dir[f.test_start : f.test_end]
            prev = np.concatenate(([ha_dir[f.test_start - 1]], hd[:-1]))
            acts = np.full(len(hd), LABEL_PERCH, dtype=np.int64)
            acts[el & (hd > 0) & (prev <= 0)] = LABEL_STRIKE_BUY
            acts[el & (hd < 0) & (prev >= 0)] = LABEL_STRIKE_SELL
            ha_acts[f.month_label] = acts
        ev_a = evaluate_htf_fold_actions(tf_df, feat_df, folds, ha_acts, spec)
        m_traded_a = sum(1 for row in ev_a["cost_1.0x"]["monthly"] if row["trades"] > 0)
        out["variants"][variant_ids[(tf_name, "A")]] = {
            "timeframe": tf_name,
            "model": "A_HeikinAshi",
            "months_traded": f"{m_traded_a}/{len(folds)}",
            "months_traded_frac": round(m_traded_a / len(folds), 3),
            "metrics": ev_a,
            "verdict": _classify_variant_verdict(ev_a, None),
        }

        # --- Model B0 (6-feat L2 Logistic) & Model B_SHALLOW (10-feat Shallow LGBM) ---
        for m_key, X_mat in (("B0", X_b0_all), ("B_SHALLOW", X_bs_all)):
            fold_acts: dict[str, np.ndarray] = {}
            val_log: list[dict[str, Any]] = []
            diag_buf: dict[str, dict[str, list[np.ndarray]]] = {
                e: {"pb": [], "ps": [], "yb": [], "ys": [], "rb": [], "rs": [], "days": []}
                for e in ("ERA_A", "ERA_B", "COMBINED")
            }

            for f_idx, f in enumerate(folds):
                tr_sl = slice(f.train_start, f.train_end)
                va_sl = slice(f.val_start, f.val_end)
                te_sl = slice(f.test_start, f.test_end)

                X_tr_raw = X_mat[tr_sl]
                tr_ok = ld_1x.valid_mask[tr_sl] & elig_all[tr_sl] & np.all(np.isfinite(X_tr_raw), axis=1)
                mu = np.mean(X_tr_raw[tr_ok], axis=0)
                sd = np.maximum(np.std(X_tr_raw[tr_ok], axis=0), 1e-4)
                X_tr = np.clip((np.nan_to_num(X_tr_raw, nan=0.0) - mu) / sd, -6.0, 6.0)
                X_va = np.clip((np.nan_to_num(X_mat[va_sl], nan=0.0) - mu) / sd, -6.0, 6.0)
                X_te = np.clip((np.nan_to_num(X_mat[te_sl], nan=0.0) - mu) / sd, -6.0, 6.0)

                yb_tr = ld_1x.buy_labels[tr_sl][tr_ok]
                ys_tr = ld_1x.sell_labels[tr_sl][tr_ok]
                X_tr_v = X_tr[tr_ok]

                if m_key == "B0":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf_b = LogisticRegression(C=0.1, max_iter=500, random_state=42 + f_idx)
                        clf_s = LogisticRegression(C=0.1, max_iter=500, random_state=142 + f_idx)
                        clf_b.fit(X_tr_v, yb_tr)
                        clf_s.fit(X_tr_v, ys_tr)
                    pb_va = clf_b.predict_proba(X_va)[:, 1]
                    ps_va = clf_s.predict_proba(X_va)[:, 1]
                    pb_te = clf_b.predict_proba(X_te)[:, 1]
                    ps_te = clf_s.predict_proba(X_te)[:, 1]
                else:
                    bst_b = _fit_shallow_lgbm_specialist(X_tr_v, yb_tr, purge_bars=spec.purge_bars, seed=42 + f_idx)
                    bst_s = _fit_shallow_lgbm_specialist(X_tr_v, ys_tr, purge_bars=spec.purge_bars, seed=142 + f_idx)
                    pb_va = bst_b.predict(X_va) if bst_b is not None else np.full(len(X_va), float(yb_tr.mean()))
                    ps_va = bst_s.predict(X_va) if bst_s is not None else np.full(len(X_va), float(ys_tr.mean()))
                    pb_te = bst_b.predict(X_te) if bst_b is not None else np.full(len(X_te), float(yb_tr.mean()))
                    ps_te = bst_s.predict(X_te) if bst_s is not None else np.full(len(X_te), float(ys_tr.mean()))

                thr, vinfo = select_htf_validation_threshold(
                    tf_df.iloc[va_sl].reset_index(drop=True),
                    feat_df.iloc[va_sl].reset_index(drop=True),
                    pb_va,
                    ps_va,
                    spec,
                )
                val_log.append({"month": f.month_label, "era": f.era, **vinfo})

                te_ok = ld_1x.valid_mask[te_sl] & elig_all[te_sl]
                for ek in (f.era, "COMBINED"):
                    diag_buf[ek]["pb"].append(pb_te[te_ok])
                    diag_buf[ek]["ps"].append(ps_te[te_ok])
                    diag_buf[ek]["yb"].append(ld_1x.buy_labels[te_sl][te_ok])
                    diag_buf[ek]["ys"].append(ld_1x.sell_labels[te_sl][te_ok])
                    diag_buf[ek]["rb"].append(ld_1x.buy_net_r[te_sl][te_ok])
                    diag_buf[ek]["rs"].append(ld_1x.sell_net_r[te_sl][te_ok])
                    diag_buf[ek]["days"].append(day_all[te_sl][te_ok])

                if thr is None:
                    fold_acts[f.month_label] = np.full(len(pb_te), LABEL_PERCH, dtype=np.int64)
                else:
                    fold_acts[f.month_label] = probs_to_htf_actions(pb_te, ps_te, elig_all[te_sl], thr)

            ev_m = evaluate_htf_fold_actions(tf_df, feat_df, folds, fold_acts, spec)
            auc_diag: dict[str, Any] = {}
            for ek in ("ERA_A", "ERA_B", "COMBINED"):
                b_d = block_bootstrap_auc_and_lift_99(
                    np.concatenate(diag_buf[ek]["pb"]),
                    np.concatenate(diag_buf[ek]["yb"]),
                    np.concatenate(diag_buf[ek]["rb"]),
                    np.concatenate(diag_buf[ek]["days"]),
                    seed=42,
                )
                s_d = block_bootstrap_auc_and_lift_99(
                    np.concatenate(diag_buf[ek]["ps"]),
                    np.concatenate(diag_buf[ek]["ys"]),
                    np.concatenate(diag_buf[ek]["rs"]),
                    np.concatenate(diag_buf[ek]["days"]),
                    seed=43,
                )
                auc_diag[ek] = {"buy": b_d, "sell": s_d}
                for sd_blk in (b_d, s_d):
                    total_auc_intervals += 1
                    if sd_blk["auc_excludes_050"]:
                        auc_intervals_excluding_050 += 1
                    if sd_blk["auc_above_050_ci99"]:
                        auc_intervals_above_050 += 1

            m_traded = sum(1 for v in val_log if v["selected_threshold"] is not None)
            vid = variant_ids[(tf_name, m_key)]
            out["variants"][vid] = {
                "timeframe": tf_name,
                "model": m_key,
                "months_traded": f"{m_traded}/{len(folds)}",
                "months_traded_frac": round(m_traded / len(folds), 3),
                "validation_selections": val_log,
                "metrics": ev_m,
                "threshold_free_screen_99ci": auc_diag,
                "verdict": _classify_variant_verdict(ev_m, auc_diag),
            }

    out["auc_multiple_testing_summary"] = {
        "total_auc_99ci_intervals": total_auc_intervals,
        "expected_by_chance_at_99ci": round(0.01 * total_auc_intervals, 2),
        "intervals_excluding_050_either_direction": auc_intervals_excluding_050,
        "intervals_strictly_above_050": auc_intervals_above_050,
    }
    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3.2 Higher-Timeframe Walk-Forward Runner (M5, M15, H1).")
    parser.add_argument("--mode", choices=["sanity", "variants"], required=True)
    parser.add_argument("--seeds", type=int, default=50)
    args = parser.parse_args()

    m1_df = pd.read_parquet(RESEARCH_PARQUET)
    assert_no_holdout_rows(m1_df, symbol="XAUUSD", allow_holdout=False)

    feat_sha = hashlib.sha256(Path("ml_dragonfly/htf_features.py").read_bytes()).hexdigest()
    res_sha = hashlib.sha256(RESEARCH_PARQUET.read_bytes()).hexdigest()

    if args.mode == "sanity":
        res = run_stage32_sanity(m1_df, n_seeds=args.seeds)
        res["htf_features_sha256"] = feat_sha
        res["research_parquet_sha256"] = res_sha
        res["holdout_access_log_exists"] = Path("data/holdout/holdout_access.log").exists()
        Path("docs/phase3_stage32_sanity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        if not res["all_timeframes_passed"]:
            raise SystemExit("SANITY_FAILED: |RAND_mean_exp + avg_cost| > 0.02R on one or more timeframes!")
    else:
        res = run_stage32_variants(m1_df)
        res["htf_features_sha256"] = feat_sha
        res["research_parquet_sha256"] = res_sha
        res["holdout_access_log_exists"] = Path("data/holdout/holdout_access.log").exists()
        Path("docs/phase3_stage32_variants.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        # Compact stdout summary
        compact = {
            "stage": res["stage"],
            "elapsed_sec": res["elapsed_sec"],
            "auc_multiple_testing_summary": res["auc_multiple_testing_summary"],
            "holdout_access_log_exists": res["holdout_access_log_exists"],
            "variants": {
                vid: {
                    "months_traded": v["months_traded"],
                    "verdict": v["verdict"],
                    "cost_1.0x": {e: v["metrics"]["cost_1.0x"][e] for e in ("ERA_A", "ERA_B", "COMBINED")},
                    "cost_1.5x_comb": v["metrics"]["cost_1.5x"]["COMBINED"],
                    "stress_tf_atr_comb": v["metrics"]["stress_1.0x_tf_atr_slip"]["COMBINED"],
                    "auc_screen": v.get("threshold_free_screen_99ci"),
                }
                for vid, v in res["variants"].items()
            },
        }
        print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
