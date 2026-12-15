"""Pre-Registered Phase 3 Walk-Forward Evaluation Runner (Research Split ONLY).

Implements the exact protocol locked in `docs/experiments.md`:
  - Stage 3.0: Simulator sanity checks (V0-RAND 50 seeds, V0-LONG, V0-SHORT) — no ML models.
  - Stage 3.1: Baselines (V1-A Heikin Ashi, V2-B0 6-feature L2 Logistic Regression,
               V3-B 32-feature Full-Window LightGBM-Only).
  - Holdout is NEVER opened (`assert_no_holdout_rows` enforced on load & every backtest).
  - Features, Open-Gate, and Labels strictly use 1.0x cost floor; 1.5x/2.0x apply strictly to fills.
  - Calendar-day block bootstrap (10,000 resamples) for single-model & paired ablation CIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_meta_candidates, compute_tsdn_features
from ml_dragonfly.holdout_guard import assert_no_holdout_rows
from ml_dragonfly.labeling import (
    DEFAULT_R_MIN,
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    SimulatorLabelDataset,
    build_simulator_labels,
)
from ml_dragonfly.model import DragonflyEnsemble

RESEARCH_PARQUET = Path("data/research/XAUUSD_M1_research.parquet")
ERA_B_START_MONTH = "2026-02"
PURGE_BARS = 60
THRESHOLD_GRID = (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62, 0.66, 0.70)
MIN_VAL_TRADES = 20
TIE_MARGIN = 0.02
BOOTSTRAP_RESAMPLES = 10_000

B0_CORE_FEATURES = [
    "ha_body_ratio",
    "ema_trend_spread",
    "h1_ema_trend",
    "m5_rsi_norm",
    "vwap_dist_atr",
    "trajectory_efficiency",
]


@dataclass(frozen=True)
class WalkForwardFold:
    month_label: str  # e.g. "2024-12"
    era: str          # "ERA_A" | "ERA_B"
    train_start: int
    train_end: int    # exclusive (after subtracting PURGE_BARS before val_start)
    val_start: int
    val_end: int      # exclusive (after subtracting PURGE_BARS before test_start)
    test_start: int
    test_end: int     # exclusive


def build_monthly_walk_forward_folds(times_utc: pd.Series) -> list[WalkForwardFold]:
    """Build exact rolling 6m Train -> >=60-bar Purge -> 1m Val -> >=60-bar Purge -> 1m Test folds."""
    ts = pd.to_datetime(times_utc, utc=True)
    # 21 monthly test windows from 2024-12 through 2026-08 (ending 2026-08-13)
    test_months = pd.date_range("2024-12-01", "2026-08-01", freq="MS", tz="UTC")
    folds: list[WalkForwardFold] = []
    ts_sec = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)

    for tm in test_months:
        val_m = tm - pd.DateOffset(months=1)
        train_m = val_m - pd.DateOffset(months=6)
        next_m = tm + pd.DateOffset(months=1)

        tr_s = int(np.searchsorted(ts_sec, train_m.timestamp(), side="left"))
        va_s = int(np.searchsorted(ts_sec, val_m.timestamp(), side="left"))
        te_s = int(np.searchsorted(ts_sec, tm.timestamp(), side="left"))
        te_e = int(np.searchsorted(ts_sec, next_m.timestamp(), side="left"))

        tr_e = va_s - PURGE_BARS
        va_e = te_s - PURGE_BARS
        if tr_e <= tr_s + 1000 or va_e <= va_s + 200 or te_e <= te_s + 200:
            raise ValueError(f"Insufficient bars for fold {tm.strftime('%Y-%m')}")

        m_label = tm.strftime("%Y-%m")
        era = "ERA_B" if m_label >= ERA_B_START_MONTH else "ERA_A"
        folds.append(
            WalkForwardFold(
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


def block_bootstrap_expectancy_ci(
    trade_records: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Calendar-day BLOCK bootstrap 95% CI for expectancy in R/trade (10,000 resamples)."""
    if not trade_records:
        return {"mean_r": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_days": 0}

    by_day_sum: dict[str, float] = {}
    by_day_cnt: dict[str, int] = {}
    for rec in trade_records:
        d = str(rec["day_utc"])
        by_day_sum[d] = by_day_sum.get(d, 0.0) + float(rec["pnl_r"])
        by_day_cnt[d] = by_day_cnt.get(d, 0) + 1

    days = sorted(by_day_sum.keys())
    sums = np.array([by_day_sum[d] for d in days], dtype=np.float64)
    cnts = np.array([by_day_cnt[d] for d in days], dtype=np.float64)
    n_days = len(days)
    point = float(sums.sum() / cnts.sum())
    if n_days < 2:
        return {"mean_r": round(point, 4), "ci95_low": round(point, 4), "ci95_high": round(point, 4), "n_days": n_days}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_resamples, n_days))
    boot_sum = sums[idx].sum(axis=1)
    boot_cnt = cnts[idx].sum(axis=1)
    boot_exp = boot_sum / np.maximum(boot_cnt, 1.0)
    lo, hi = np.percentile(boot_exp, [2.5, 97.5])
    return {
        "mean_r": round(point, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_days": n_days,
    }


def paired_block_bootstrap_diff(
    recs_base: list[dict[str, Any]],
    recs_cand: list[dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired calendar-day block bootstrap CI for `expectancy(cand) - expectancy(base)`."""
    all_days = sorted({str(r["day_utc"]) for r in recs_base} | {str(r["day_utc"]) for r in recs_cand})
    if len(all_days) < 2:
        return {"diff_r": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_days": len(all_days)}

    day_idx = {d: i for i, d in enumerate(all_days)}
    n_days = len(all_days)
    b_sum = np.zeros(n_days, dtype=np.float64)
    b_cnt = np.zeros(n_days, dtype=np.float64)
    c_sum = np.zeros(n_days, dtype=np.float64)
    c_cnt = np.zeros(n_days, dtype=np.float64)

    for r in recs_base:
        k = day_idx[str(r["day_utc"])]
        b_sum[k] += float(r["pnl_r"])
        b_cnt[k] += 1.0
    for r in recs_cand:
        k = day_idx[str(r["day_utc"])]
        c_sum[k] += float(r["pnl_r"])
        c_cnt[k] += 1.0

    b_pt = float(b_sum.sum() / max(b_cnt.sum(), 1.0)) if b_cnt.sum() > 0 else 0.0
    c_pt = float(c_sum.sum() / max(c_cnt.sum(), 1.0)) if c_cnt.sum() > 0 else 0.0
    diff_pt = c_pt - b_pt

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_resamples, n_days))
    bs = b_sum[idx].sum(axis=1)
    bc = b_cnt[idx].sum(axis=1)
    cs = c_sum[idx].sum(axis=1)
    cc = c_cnt[idx].sum(axis=1)
    b_exp = np.where(bc > 0, bs / np.maximum(bc, 1.0), 0.0)
    c_exp = np.where(cc > 0, cs / np.maximum(cc, 1.0), 0.0)
    diffs = c_exp - b_exp
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff_r": round(diff_pt, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_days": n_days,
    }


def summarize_trades(records: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Compute complete pre-registered trade metrics + calendar-day block bootstrap 95% CI."""
    n = len(records)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_days": 0,
            "avg_cost_r": 0.0,
            "profit_factor": 0.0,
            "net_r": 0.0,
            "max_drawdown_r": 0.0,
            "long_trades": 0,
            "long_expectancy_r": 0.0,
            "short_trades": 0,
            "short_expectancy_r": 0.0,
        }

    pnls = np.array([float(r["pnl_r"]) for r in records], dtype=np.float64)
    costs = np.array([float(r["cost_r"]) for r in records], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls < 0])
    gw = float(wins.sum())
    gl = float(losses.sum())
    pf = (gw / gl) if gl > 0 else (99.0 if gw > 0 else 0.0)
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))
    max_dd = float(np.max(peak[1:] - eq))

    long_pnls = [float(r["pnl_r"]) for r in records if r["side"] == "BUY"]
    short_pnls = [float(r["pnl_r"]) for r in records if r["side"] == "SELL"]
    ci = block_bootstrap_expectancy_ci(records, seed=seed)

    return {
        "trades": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 2),
        "expectancy_r": ci["mean_r"],
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "n_days": ci["n_days"],
        "avg_cost_r": round(float(costs.mean()), 4),
        "profit_factor": round(pf, 3),
        "net_r": round(float(pnls.sum()), 3),
        "max_drawdown_r": round(max_dd, 3),
        "long_trades": len(long_pnls),
        "long_expectancy_r": round(float(np.mean(long_pnls)), 4) if long_pnls else 0.0,
        "short_trades": len(short_pnls),
        "short_expectancy_r": round(float(np.mean(short_pnls)), 4) if short_pnls else 0.0,
    }


def probs_to_actions_fixed(
    p_buy: np.ndarray,
    p_sell: np.ndarray,
    gate_slice: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Fixed pre-registered decision rule: Open-Gate valid & prob >= thr & margin >= 0.02."""
    allow_b = (gate_slice == -1) | (gate_slice == LABEL_STRIKE_BUY)
    allow_s = (gate_slice == -1) | (gate_slice == LABEL_STRIKE_SELL)
    buy_hit = allow_b & (p_buy >= threshold) & (p_buy >= p_sell + TIE_MARGIN)
    sell_hit = allow_s & (p_sell >= threshold) & (p_sell >= p_buy + TIE_MARGIN)
    actions = np.full(len(p_buy), LABEL_PERCH, dtype=np.int64)
    actions[buy_hit] = LABEL_STRIKE_BUY
    actions[sell_hit & ~buy_hit] = LABEL_STRIKE_SELL
    return actions


def select_validation_threshold_fixed(
    val_candles: pd.DataFrame,
    val_feats: pd.DataFrame,
    p_buy: np.ndarray,
    p_sell: np.ndarray,
    val_gate: np.ndarray,
) -> tuple[float | None, dict[str, Any]]:
    """Pre-registered fixed threshold rule: LOWEST thr in G with val expectancy > 0 & trades >= 20, else None (PERCH)."""
    for thr in THRESHOLD_GRID:
        acts = probs_to_actions_fixed(p_buy, p_sell, val_gate, thr)
        bt = run_real_price_backtest(
            val_candles,
            val_feats,
            acts,
            exit_config=BASELINE_EXIT_CONFIG,
            cost_config=DEFAULT_COST_CONFIG,
        )
        if bt.trades_taken >= MIN_VAL_TRADES and bt.expectancy_r > 0.0:
            return float(thr), {
                "selected_threshold": float(thr),
                "val_trades": bt.trades_taken,
                "val_expectancy_r": round(bt.expectancy_r, 4),
            }
    return None, {"selected_threshold": None, "val_trades": 0, "val_expectancy_r": 0.0}


def compute_ranking_diagnostics(
    p_buy_all: list[np.ndarray],
    p_sell_all: list[np.ndarray],
    y_buy_all: list[np.ndarray],
    y_sell_all: list[np.ndarray],
    r_buy_all: list[np.ndarray],
    r_sell_all: list[np.ndarray],
) -> dict[str, Any]:
    """Compute test-fold ROC-AUC & top-decile vs average realized net-R per side (threshold-independent!)."""
    pb = np.concatenate(p_buy_all)
    ps = np.concatenate(p_sell_all)
    yb = np.concatenate(y_buy_all)
    ys = np.concatenate(y_sell_all)
    rb = np.concatenate(r_buy_all)
    rs = np.concatenate(r_sell_all)

    def _side_diag(p: np.ndarray, y: np.ndarray, r: np.ndarray) -> dict[str, Any]:
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5
        q90 = float(np.percentile(p, 90))
        top_mask = p >= q90
        return {
            "n_bars": int(len(p)),
            "roc_auc": round(auc, 4),
            "avg_net_r": round(float(r.mean()), 4),
            "top_decile_net_r": round(float(r[top_mask].mean()), 4) if np.any(top_mask) else 0.0,
            "top_decile_lift_r": round(float(r[top_mask].mean() - r.mean()), 4) if np.any(top_mask) else 0.0,
            "top_decile_pos_rate_pct": round(100.0 * float(y[top_mask].mean()), 2) if np.any(top_mask) else 0.0,
            "overall_pos_rate_pct": round(100.0 * float(y.mean()), 2),
        }

    return {"buy": _side_diag(pb, yb, rb), "sell": _side_diag(ps, ys, rs)}


def load_research_bundle() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, SimulatorLabelDataset, list[WalkForwardFold]]:
    """Load research parquet ONLY, assert zero holdout overlap, compute 1.0x features/gate/labels & 21 folds."""
    df = pd.read_parquet(RESEARCH_PARQUET)
    assert_no_holdout_rows(df, symbol="XAUUSD", allow_holdout=False)
    fdf = compute_tsdn_features(df, cost_config=DEFAULT_COST_CONFIG)
    gate = compute_meta_candidates(fdf, symbol="XAUUSD")
    label_ds = build_simulator_labels(
        df,
        fdf,
        r_min=DEFAULT_R_MIN,
        exit_config=BASELINE_EXIT_CONFIG,
        cost_config=DEFAULT_COST_CONFIG,
        use_vectorized=True,
    )
    folds = build_monthly_walk_forward_folds(df["time"])
    return df, fdf, gate, label_ds, folds


def evaluate_actions_across_folds(
    df: pd.DataFrame,
    fdf: pd.DataFrame,
    folds: list[WalkForwardFold],
    fold_actions: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Evaluate fixed fold action arrays across 1.0x, 1.5x, 2.0x fill costs, per era & monthly table."""
    result: dict[str, Any] = {}
    for mult in (1.0, 1.5, 2.0):
        ccfg = CostConfig(cost_multiplier=mult)
        era_recs: dict[str, list[dict[str, Any]]] = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
        monthly_rows: list[dict[str, Any]] = []
        for f in folds:
            c_slice = df.iloc[f.test_start : f.test_end].reset_index(drop=True)
            f_slice = fdf.iloc[f.test_start : f.test_end].reset_index(drop=True)
            acts = fold_actions[f.month_label]
            bt = run_real_price_backtest(
                c_slice,
                f_slice,
                acts,
                exit_config=BASELINE_EXIT_CONFIG,
                cost_config=ccfg,
            )
            recs = bt.trade_records
            era_recs[f.era].extend(recs)
            era_recs["COMBINED"].extend(recs)
            monthly_rows.append(
                {
                    "month": f.month_label,
                    "era": f.era,
                    "trades": bt.trades_taken,
                    "win_rate_pct": round(bt.win_rate_pct, 2),
                    "expectancy_r": round(bt.expectancy_r, 4),
                    "avg_cost_r": round(bt.avg_cost_r, 4),
                    "net_r": round(bt.net_r, 3),
                }
            )
        key = f"cost_{mult:.1f}x"
        result[key] = {
            "ERA_A": summarize_trades(era_recs["ERA_A"]),
            "ERA_B": summarize_trades(era_recs["ERA_B"]),
            "COMBINED": summarize_trades(era_recs["COMBINED"]),
            "monthly": monthly_rows,
            "_records": era_recs,
        }
    return result


def run_stage_3_0(
    df: pd.DataFrame,
    fdf: pd.DataFrame,
    gate: np.ndarray,
    folds: list[WalkForwardFold],
    *,
    n_random_seeds: int = 50,
) -> dict[str, Any]:
    """Stage 3.0 — Simulator Sanity Checks (NO ML models): V0-RAND (50 seeds), V0-LONG, V0-SHORT."""
    t0 = time.perf_counter()

    # 1. V0-LONG & V0-SHORT (unconditional on Open-Gate valid bars)
    long_acts: dict[str, np.ndarray] = {}
    short_acts: dict[str, np.ndarray] = {}
    for f in folds:
        g = gate[f.test_start : f.test_end]
        la = np.where((g == -1) | (g == LABEL_STRIKE_BUY), LABEL_STRIKE_BUY, LABEL_PERCH).astype(np.int64)
        sa = np.where((g == -1) | (g == LABEL_STRIKE_SELL), LABEL_STRIKE_SELL, LABEL_PERCH).astype(np.int64)
        long_acts[f.month_label] = la
        short_acts[f.month_label] = sa

    res_long = evaluate_actions_across_folds(df, fdf, folds, long_acts)
    res_short = evaluate_actions_across_folds(df, fdf, folds, short_acts)

    # 2. V0-RAND across 50 independent seeds (p_fire = 0.05 on Open-Gate bars, 50/50 BUY/SELL)
    # Precompute exact per-bar baseline outcomes at 1.0x / 1.5x / 2.0x fill costs for fast exact sequential stepping
    from ml_dragonfly.cost_model import apply_cost_floor, compute_slippage
    from ml_dragonfly.labeling import _simulate_side_vectorized_baseline
    from ml_dragonfly.market_schedule import compute_calendar_schedule_arrays

    ecfg = BASELINE_EXIT_CONFIG
    max_b = int(ecfg.max_bars)
    atr_all = fdf["m5_atr_14"].to_numpy(dtype=np.float64)
    sched = compute_calendar_schedule_arrays(
        df["time"], reopen_cooldown_minutes=ecfg.reopen_cooldown_minutes, flat_buffer_minutes=ecfg.flat_buffer_minutes
    )
    entry_cutoff = float(max_b + ecfg.flat_buffer_minutes)
    cal_blocked = sched["in_reopen_cooldown"] | sched["force_flat"] | (sched["mins_until_break"] <= entry_cutoff)
    force_flat_all = sched["force_flat"]

    precomp: dict[str, dict[str, np.ndarray]] = {}
    for mult in (1.0, 1.5, 2.0):
        ccfg = CostConfig(cost_multiplier=mult)
        priced = apply_cost_floor(df, ccfg)
        bo = priced["open"].to_numpy(dtype=np.float64)
        bh = priced["high"].to_numpy(dtype=np.float64)
        bl = priced["low"].to_numpy(dtype=np.float64)
        bc = priced["close"].to_numpy(dtype=np.float64)
        ao = priced["ask_open"].to_numpy(dtype=np.float64)
        ah = priced["ask_high"].to_numpy(dtype=np.float64)
        al = priced["ask_low"].to_numpy(dtype=np.float64)
        ac = priced["ask_close"].to_numpy(dtype=np.float64)
        sp = priced["effective_spread"].to_numpy(dtype=np.float64)

        valid_mask = (~cal_blocked) & (atr_all > 0.0)
        valid_mask[len(df) - max_b :] = False
        v_idx = np.flatnonzero(valid_mask)

        br, bex, btag = _simulate_side_vectorized_baseline(
            side="BUY", valid_indices=v_idx, bid_open=bo, bid_high=bh, bid_low=bl, bid_close=bc,
            ask_open=ao, ask_high=ah, ask_low=al, ask_close=ac, atr=atr_all,
            force_flat_arr=force_flat_all, ecfg=ecfg, ccfg=ccfg,
        )
        sr, sex, stag = _simulate_side_vectorized_baseline(
            side="SELL", valid_indices=v_idx, bid_open=bo, bid_high=bh, bid_low=bl, bid_close=bc,
            ask_open=ao, ask_high=ah, ask_low=al, ask_close=ac, atr=atr_all,
            force_flat_arr=force_flat_all, ecfg=ecfg, ccfg=ccfg,
        )
        n_all = len(df)
        b_r_full = np.zeros(n_all, dtype=np.float64)
        s_r_full = np.zeros(n_all, dtype=np.float64)
        b_ex_full = np.full(n_all, -1, dtype=np.int64)
        s_ex_full = np.full(n_all, -1, dtype=np.int64)
        b_cost_full = np.zeros(n_all, dtype=np.float64)
        s_cost_full = np.zeros(n_all, dtype=np.float64)

        slip_v = float(ccfg.slippage_atr_frac) * np.maximum(atr_all[v_idx], 1e-6) * float(ccfg.cost_multiplier)
        rd_v = float(ecfg.sl_atr_mult) * np.maximum(atr_all[v_idx], 1e-6)
        b_ex_slip = np.where(btag == "TAKE_PROFIT", 0.0, slip_v)
        s_ex_slip = np.where(stag == "TAKE_PROFIT", 0.0, slip_v)
        b_r_full[v_idx] = br
        s_r_full[v_idx] = sr
        b_ex_full[v_idx] = bex
        s_ex_full[v_idx] = sex
        b_cost_full[v_idx] = (0.5 * sp[v_idx + 1] + 0.5 * sp[bex] + slip_v + b_ex_slip) / rd_v
        s_cost_full[v_idx] = (0.5 * sp[v_idx + 1] + 0.5 * sp[sex] + slip_v + s_ex_slip) / rd_v

        precomp[f"cost_{mult:.1f}x"] = {
            "valid": valid_mask,
            "b_r": b_r_full,
            "s_r": s_r_full,
            "b_ex": b_ex_full,
            "s_ex": s_ex_full,
            "b_cost": b_cost_full,
            "s_cost": s_cost_full,
        }

    rand_seed_summary: dict[str, dict[str, list[float]]] = {
        f"cost_{m:.1f}x": {"ERA_A_exp": [], "ERA_B_exp": [], "COMB_exp": [], "ERA_A_cost": [], "ERA_B_cost": [], "COMB_cost": [], "COMB_trades": []}
        for m in (1.0, 1.5, 2.0)
    }
    first_seed_detail: dict[str, Any] | None = None

    for seed in range(n_random_seeds):
        rng = np.random.default_rng(10_000 + seed)
        r_acts: dict[str, np.ndarray] = {}
        for f in folds:
            g = gate[f.test_start : f.test_end]
            m = len(g)
            u = rng.random(m)
            dirs = rng.integers(1, 3, size=m, dtype=np.int64)  # 1=BUY, 2=SELL
            allow = g != 0
            r_acts[f.month_label] = np.where(allow & (u < 0.05), dirs, LABEL_PERCH).astype(np.int64)

        if seed == 0:
            # Verify seed=0 directly through run_real_price_backtest for full calendar-day block CI detail
            ev0 = evaluate_actions_across_folds(df, fdf, folds, r_acts)
            first_seed_detail = {
                k: {ek: v[ek] for ek in ("ERA_A", "ERA_B", "COMBINED")}
                for k, v in ev0.items()
            }

        for k in ("cost_1.0x", "cost_1.5x", "cost_2.0x"):
            pc = precomp[k]
            valid_m = pc["valid"]
            b_r, s_r = pc["b_r"], pc["s_r"]
            b_ex, s_ex = pc["b_ex"], pc["s_ex"]
            b_c, s_c = pc["b_cost"], pc["s_cost"]
            era_r: dict[str, list[float]] = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
            era_c: dict[str, list[float]] = {"ERA_A": [], "ERA_B": [], "COMBINED": []}
            for f in folds:
                acts = r_acts[f.month_label]
                s0, s1 = f.test_start, f.test_end
                idx = s0
                lim = s1 - max_b - 1
                while idx < lim:
                    a_val = int(acts[idx - s0])
                    if a_val == LABEL_PERCH or not valid_m[idx]:
                        idx += 1
                        continue
                    if a_val == LABEL_STRIKE_BUY:
                        pnl = float(b_r[idx])
                        cst = float(b_c[idx])
                        ex = int(b_ex[idx])
                    else:
                        pnl = float(s_r[idx])
                        cst = float(s_c[idx])
                        ex = int(s_ex[idx])
                    era_r[f.era].append(pnl)
                    era_c[f.era].append(cst)
                    era_r["COMBINED"].append(pnl)
                    era_c["COMBINED"].append(cst)
                    idx = ex + 1

            rand_seed_summary[k]["ERA_A_exp"].append(float(np.mean(era_r["ERA_A"])))
            rand_seed_summary[k]["ERA_B_exp"].append(float(np.mean(era_r["ERA_B"])))
            rand_seed_summary[k]["COMB_exp"].append(float(np.mean(era_r["COMBINED"])))
            rand_seed_summary[k]["ERA_A_cost"].append(float(np.mean(era_c["ERA_A"])))
            rand_seed_summary[k]["ERA_B_cost"].append(float(np.mean(era_c["ERA_B"])))
            rand_seed_summary[k]["COMB_cost"].append(float(np.mean(era_c["COMBINED"])))
            rand_seed_summary[k]["COMB_trades"].append(float(len(era_r["COMBINED"])))

    rand_agg: dict[str, Any] = {}
    for k, d in rand_seed_summary.items():
        rand_agg[k] = {
            "n_seeds": n_random_seeds,
            "mean_trades": round(float(np.mean(d["COMB_trades"])), 1),
            "ERA_A_mean_exp_r": round(float(np.mean(d["ERA_A_exp"])), 4),
            "ERA_A_std_exp_r": round(float(np.std(d["ERA_A_exp"])), 4),
            "ERA_A_mean_cost_r": round(float(np.mean(d["ERA_A_cost"])), 4),
            "ERA_B_mean_exp_r": round(float(np.mean(d["ERA_B_exp"])), 4),
            "ERA_B_std_exp_r": round(float(np.std(d["ERA_B_exp"])), 4),
            "ERA_B_mean_cost_r": round(float(np.mean(d["ERA_B_cost"])), 4),
            "COMBINED_mean_exp_r": round(float(np.mean(d["COMB_exp"])), 4),
            "COMBINED_std_exp_r": round(float(np.std(d["COMB_exp"])), 4),
            "COMBINED_p05_exp_r": round(float(np.percentile(d["COMB_exp"], 5)), 4),
            "COMBINED_p95_exp_r": round(float(np.percentile(d["COMB_exp"], 95)), 4),
            "COMBINED_mean_cost_r": round(float(np.mean(d["COMB_cost"])), 4),
        }

    # Sanity Gate: random entries MUST NOT have clearly positive expectancy
    rand_mean_1x = rand_agg["cost_1.0x"]["COMBINED_mean_exp_r"]
    sanity_passed = rand_mean_1x < 0.0

    def _strip(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: {ek: v[ek] for ek in ("ERA_A", "ERA_B", "COMBINED", "monthly")} for k, v in ev.items()}

    return {
        "stage": "3.0_simulator_sanity",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": len(folds),
        "sanity_passed": sanity_passed,
        "V0_RAND_50seeds": rand_agg,
        "V0_RAND_seed0_detail": first_seed_detail,
        "V0_LONG": _strip(res_long),
        "V0_SHORT": _strip(res_short),
    }


def run_stage_3_1(
    df: pd.DataFrame,
    fdf: pd.DataFrame,
    gate: np.ndarray,
    label_ds: SimulatorLabelDataset,
    folds: list[WalkForwardFold],
) -> dict[str, Any]:
    """Stage 3.1 — Baselines (A) Heikin Ashi, (B0) 6-feat Logistic Regression, (B) 32-feat LightGBM-Only."""
    t0 = time.perf_counter()
    feat_all = fdf[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float32)
    feat_b0 = fdf[B0_CORE_FEATURES].to_numpy(dtype=np.float32)
    ha_dir = fdf["ha_dir"].to_numpy(dtype=np.float64)

    # -----------------------------------------------------------------------
    # Baseline A (V1-A): Existing Heikin Ashi Color-Flip (on Open-Gate valid bars)
    # -----------------------------------------------------------------------
    ha_acts: dict[str, np.ndarray] = {}
    for f in folds:
        g = gate[f.test_start : f.test_end]
        hd = ha_dir[f.test_start : f.test_end]
        prev_hd = np.concatenate(([ha_dir[f.test_start - 1]], hd[:-1]))
        acts = np.full(len(hd), LABEL_PERCH, dtype=np.int64)
        flip_up = (hd > 0) & (prev_hd <= 0) & ((g == -1) | (g == LABEL_STRIKE_BUY))
        flip_dn = (hd < 0) & (prev_hd >= 0) & ((g == -1) | (g == LABEL_STRIKE_SELL))
        acts[flip_up] = LABEL_STRIKE_BUY
        acts[flip_dn] = LABEL_STRIKE_SELL
        ha_acts[f.month_label] = acts
    res_a = evaluate_actions_across_folds(df, fdf, folds, ha_acts)

    # -----------------------------------------------------------------------
    # Baseline B0 (V2-B0): Tiny L2 Logistic Regression (6 core features, independent BUY/SELL)
    # -----------------------------------------------------------------------
    b0_acts: dict[str, np.ndarray] = {}
    b0_val_log: list[dict[str, Any]] = []
    b0_diag_era: dict[str, dict[str, list[np.ndarray]]] = {
        e: {"pb": [], "ps": [], "yb": [], "ys": [], "rb": [], "rs": []}
        for e in ("ERA_A", "ERA_B", "COMBINED")
    }

    for f in folds:
        tr_sl = slice(f.train_start, f.train_end)
        va_sl = slice(f.val_start, f.val_end)
        te_sl = slice(f.test_start, f.test_end)

        X_tr_raw = feat_b0[tr_sl]
        mu = np.mean(X_tr_raw, axis=0)
        sd = np.maximum(np.std(X_tr_raw, axis=0), 1e-4)
        X_tr = np.clip((X_tr_raw - mu) / sd, -6.0, 6.0)
        X_va = np.clip((feat_b0[va_sl] - mu) / sd, -6.0, 6.0)
        X_te = np.clip((feat_b0[te_sl] - mu) / sd, -6.0, 6.0)

        # Exclude calendar-masked bars (valid_mask=False -> weight 0!) & restrict to Open-Gate
        tr_valid = label_ds.valid_mask[tr_sl] & (gate[tr_sl] != 0)
        yb_tr = label_ds.buy_labels[tr_sl][tr_valid]
        ys_tr = label_ds.sell_labels[tr_sl][tr_valid]
        X_tr_v = X_tr[tr_valid]

        clf_b = LogisticRegression(C=0.1, max_iter=500, random_state=42)
        clf_s = LogisticRegression(C=0.1, max_iter=500, random_state=43)
        clf_b.fit(X_tr_v, yb_tr)
        clf_s.fit(X_tr_v, ys_tr)

        pb_va = clf_b.predict_proba(X_va)[:, 1]
        ps_va = clf_s.predict_proba(X_va)[:, 1]
        thr, vinfo = select_validation_threshold_fixed(
            df.iloc[va_sl].reset_index(drop=True),
            fdf.iloc[va_sl].reset_index(drop=True),
            pb_va,
            ps_va,
            gate[va_sl],
        )
        b0_val_log.append({"month": f.month_label, "era": f.era, **vinfo})

        pb_te = clf_b.predict_proba(X_te)[:, 1]
        ps_te = clf_s.predict_proba(X_te)[:, 1]
        te_eval_mask = label_ds.valid_mask[te_sl] & (gate[te_sl] != 0)
        for ek in (f.era, "COMBINED"):
            b0_diag_era[ek]["pb"].append(pb_te[te_eval_mask])
            b0_diag_era[ek]["ps"].append(ps_te[te_eval_mask])
            b0_diag_era[ek]["yb"].append(label_ds.buy_labels[te_sl][te_eval_mask])
            b0_diag_era[ek]["ys"].append(label_ds.sell_labels[te_sl][te_eval_mask])
            b0_diag_era[ek]["rb"].append(label_ds.buy_net_r[te_sl][te_eval_mask])
            b0_diag_era[ek]["rs"].append(label_ds.sell_net_r[te_sl][te_eval_mask])

        if thr is None:
            b0_acts[f.month_label] = np.full(len(pb_te), LABEL_PERCH, dtype=np.int64)
        else:
            b0_acts[f.month_label] = probs_to_actions_fixed(pb_te, ps_te, gate[te_sl], thr)

    res_b0 = evaluate_actions_across_folds(df, fdf, folds, b0_acts)

    # -----------------------------------------------------------------------
    # Baseline B (V3-B): Full-Window LightGBM-Only (32 features, independent BUY/SELL)
    # -----------------------------------------------------------------------
    b_acts: dict[str, np.ndarray] = {}
    b_val_log: list[dict[str, Any]] = []
    b_diag_era: dict[str, dict[str, list[np.ndarray]]] = {
        e: {"pb": [], "ps": [], "yb": [], "ys": [], "rb": [], "rs": []}
        for e in ("ERA_A", "ERA_B", "COMBINED")
    }

    for fold_idx, f in enumerate(folds):
        tr_sl = slice(f.train_start, f.train_end)
        va_sl = slice(f.val_start, f.val_end)
        te_sl = slice(f.test_start, f.test_end)

        ens = DragonflyEnsemble(use_transformer=False)
        ens.fit(
            feat_all[tr_sl],
            label_ds.labels[tr_sl],
            label_ds.time_targets[tr_sl],
            meta_mask=gate[tr_sl],
            valid_mask=label_ds.valid_mask[tr_sl],
            buy_labels=label_ds.buy_labels[tr_sl],
            sell_labels=label_ds.sell_labels[tr_sl],
            seed=42 + fold_idx,
            stack_purge_bars=PURGE_BARS,
        )

        # LightGBM-only predicts row-by-row on normalized features (no 64-bar NN dependency)
        va_out = ens.predict_batch(feat_all[va_sl])
        pb_va = va_out["probs"][:, LABEL_STRIKE_BUY]
        ps_va = va_out["probs"][:, LABEL_STRIKE_SELL]
        thr, vinfo = select_validation_threshold_fixed(
            df.iloc[va_sl].reset_index(drop=True),
            fdf.iloc[va_sl].reset_index(drop=True),
            pb_va,
            ps_va,
            gate[va_sl],
        )
        b_val_log.append({"month": f.month_label, "era": f.era, **vinfo})

        te_out = ens.predict_batch(feat_all[te_sl])
        pb_te = te_out["probs"][:, LABEL_STRIKE_BUY]
        ps_te = te_out["probs"][:, LABEL_STRIKE_SELL]
        te_eval_mask = label_ds.valid_mask[te_sl] & (gate[te_sl] != 0)
        for ek in (f.era, "COMBINED"):
            b_diag_era[ek]["pb"].append(pb_te[te_eval_mask])
            b_diag_era[ek]["ps"].append(ps_te[te_eval_mask])
            b_diag_era[ek]["yb"].append(label_ds.buy_labels[te_sl][te_eval_mask])
            b_diag_era[ek]["ys"].append(label_ds.sell_labels[te_sl][te_eval_mask])
            b_diag_era[ek]["rb"].append(label_ds.buy_net_r[te_sl][te_eval_mask])
            b_diag_era[ek]["rs"].append(label_ds.sell_net_r[te_sl][te_eval_mask])

        if thr is None:
            b_acts[f.month_label] = np.full(len(pb_te), LABEL_PERCH, dtype=np.int64)
        else:
            b_acts[f.month_label] = probs_to_actions_fixed(pb_te, ps_te, gate[te_sl], thr)

    res_b = evaluate_actions_across_folds(df, fdf, folds, b_acts)

    # Paired calendar-day block bootstrap comparisons at 1.0x fill costs
    def _paired_summary(base_ev: dict[str, Any], cand_ev: dict[str, Any]) -> dict[str, Any]:
        out_p: dict[str, Any] = {}
        for era in ("ERA_A", "ERA_B", "COMBINED"):
            out_p[era] = paired_block_bootstrap_diff(
                base_ev["cost_1.0x"]["_records"][era],
                cand_ev["cost_1.0x"]["_records"][era],
            )
        # Count monthly folds where cand expectancy > base expectancy (only on folds where at least one traded)
        bm = base_ev["cost_1.0x"]["monthly"]
        cm = cand_ev["cost_1.0x"]["monthly"]
        wins_m = sum(1 for b_row, c_row in zip(bm, cm) if c_row["expectancy_r"] > b_row["expectancy_r"])
        out_p["months_improved"] = f"{wins_m}/{len(bm)}"
        out_p["months_improved_pct"] = round(100.0 * wins_m / max(1, len(bm)), 1)
        return out_p

    def _strip(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: {ek: v[ek] for ek in ("ERA_A", "ERA_B", "COMBINED", "monthly")} for k, v in ev.items()}

    def _edge_verdict(ev: dict[str, Any]) -> dict[str, Any]:
        c1 = ev["cost_1.0x"]["COMBINED"]
        c15 = ev["cost_1.5x"]["COMBINED"]
        meets = (c1["trades"] > 0) and (c1["ci95_low"] > 0.0) and (c15["expectancy_r"] > 0.0)
        return {
            "meets_preregistered_edge_rule": meets,
            "verdict": "EDGE_FOUND" if meets else "NO_EDGE_FOUND",
            "combined_1_0x_ci95_low": c1["ci95_low"],
            "combined_1_5x_exp_r": c15["expectancy_r"],
        }

    return {
        "stage": "3.1_baselines_A_B0_B",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": len(folds),
        "V1_A_HeikinAshi": {
            "metrics": _strip(res_a),
            "edge_verdict": _edge_verdict(res_a),
        },
        "V2_B0_Logistic6": {
            "features": B0_CORE_FEATURES,
            "metrics": _strip(res_b0),
            "validation_selections": b0_val_log,
            "ranking_diagnostics": {
                ek: compute_ranking_diagnostics(
                    d["pb"], d["ps"], d["yb"], d["ys"], d["rb"], d["rs"]
                )
                for ek, d in b0_diag_era.items()
            },
            "paired_vs_A_1_0x": _paired_summary(res_a, res_b0),
            "edge_verdict": _edge_verdict(res_b0),
        },
        "V3_B_LightGBM32": {
            "n_features": len(TSDN_FEATURE_NAMES),
            "metrics": _strip(res_b),
            "validation_selections": b_val_log,
            "ranking_diagnostics": {
                ek: compute_ranking_diagnostics(
                    d["pb"], d["ps"], d["yb"], d["ys"], d["rb"], d["rs"]
                )
                for ek, d in b_diag_era.items()
            },
            "paired_vs_A_1_0x": _paired_summary(res_a, res_b),
            "paired_vs_B0_1_0x": _paired_summary(res_b0, res_b),
            "edge_verdict": _edge_verdict(res_b),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-registered Phase 3 Stage 3.0 / 3.1 evaluation.")
    parser.add_argument("--stage", choices=["3.0", "3.1"], required=True)
    parser.add_argument("--seeds", type=int, default=50)
    args = parser.parse_args()

    exp_sha = hashlib.sha256(Path("docs/experiments.md").read_bytes()).hexdigest()[:16]
    df, fdf, gate, label_ds, folds = load_research_bundle()

    if args.stage == "3.0":
        out = run_stage_3_0(df, fdf, gate, folds, n_random_seeds=args.seeds)
        out["preregistered_experiments_md_sha16"] = exp_sha
        out["holdout_access_log_exists"] = Path("data/holdout/holdout_access.log").exists()
        Path("docs/phase3_stage30_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k not in ("V0_LONG", "V0_SHORT")}, indent=2))
        print("\n--- V0_LONG SUMMARY ---")
        print(json.dumps({k: {e: v[e] for e in ("ERA_A", "ERA_B", "COMBINED")} for k, v in out["V0_LONG"].items()}, indent=2))
        print("\n--- V0_SHORT SUMMARY ---")
        print(json.dumps({k: {e: v[e] for e in ("ERA_A", "ERA_B", "COMBINED")} for k, v in out["V0_SHORT"].items()}, indent=2))
    else:
        out = run_stage_3_1(df, fdf, gate, label_ds, folds)
        out["preregistered_experiments_md_sha16"] = exp_sha
        out["holdout_access_log_exists"] = Path("data/holdout/holdout_access.log").exists()
        Path("docs/phase3_stage31_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        summary = {
            "stage": out["stage"],
            "elapsed_sec": out["elapsed_sec"],
            "preregistered_experiments_md_sha16": exp_sha,
            "holdout_access_log_exists": out["holdout_access_log_exists"],
        }
        for key in ("V1_A_HeikinAshi", "V2_B0_Logistic6", "V3_B_LightGBM32"):
            blk = out[key]
            summary[key] = {
                "edge_verdict": blk["edge_verdict"],
                "metrics": {
                    ck: {e: cv[e] for e in ("ERA_A", "ERA_B", "COMBINED")}
                    for ck, cv in blk["metrics"].items()
                },
            }
            if "ranking_diagnostics" in blk:
                summary[key]["ranking_diagnostics"] = blk["ranking_diagnostics"]
            if "paired_vs_A_1_0x" in blk:
                summary[key]["paired_vs_A_1_0x"] = blk["paired_vs_A_1_0x"]
            if "paired_vs_B0_1_0x" in blk:
                summary[key]["paired_vs_B0_1_0x"] = blk["paired_vs_B0_1_0x"]
            if "validation_selections" in blk:
                summary[key]["months_traded"] = sum(
                    1 for s in blk["validation_selections"] if s["selected_threshold"] is not None
                )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
