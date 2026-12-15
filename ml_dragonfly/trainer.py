"""Purged Walk-Forward Trainer v3 — 2-Stage Meta-Labeling, Spread-Beating Targets & Breakeven Trailing.

Workflow:
1. Splits chronological M1 Bid/Ask history into Train (70%) -> Purge -> Validation/Calibration (15%)
   -> Purge -> Blind Out-of-Sample Test (15%).
2. Applies Stage-1 Meta-Labeling (`compute_meta_candidates`) so DragonflyTransformer + LightGBM
   focus strictly on structured high-signal setups (aligned with H1/VWAP/spread/efficiency) instead
   of random choppy noise.
3. Trains DragonflyTransformer (20 causal features -> 16-TSDN bottleneck) + LightGBM Meta-Scorer.
4. Sweeps selective confidence thresholds on Validation with real Bid/Ask + Breakeven Trailing Stop.
5. Evaluates strictly on the blind Out-of-Sample Test split and enforces the Shadow Promotion Gate.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_dragonfly.backtester import BacktestMetrics, run_real_price_backtest
from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG
from ml_dragonfly.data_collector import load_candles_parquet
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG, ExitConfig
from ml_dragonfly.holdout_guard import assert_no_holdout_rows
from ml_dragonfly.features import (
    TSDN_FEATURE_NAMES,
    classify_dynamic_regime,
    compute_meta_candidates,
    compute_tsdn_features,
)
from dataclasses import replace

from ml_dragonfly.labeling import (
    DEFAULT_R_MIN,
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.model import DragonflyEnsemble


def _probs_to_actions(
    probs: np.ndarray,
    features_df: pd.DataFrame,
    threshold: float,
    meta_candidates: np.ndarray | None = None,
    *,
    buy_threshold: float | None = None,
    sell_threshold: float | None = None,
    margin: float = 0.04,
) -> np.ndarray:
    """Vectorized Dual Binary Specialist BUY/SELL probabilities + Open-Gate conversion into actions."""
    n = len(probs)
    b_thr = max(float(buy_threshold if buy_threshold is not None else threshold), 0.30)
    s_thr = max(float(sell_threshold if sell_threshold is not None else threshold), 0.30)

    p_buy = probs[:, LABEL_STRIKE_BUY]
    p_sell = probs[:, LABEL_STRIKE_SELL]
    if meta_candidates is not None:
        allow_buy = (meta_candidates == -1) | (meta_candidates == LABEL_STRIKE_BUY)
        allow_sell = (meta_candidates == -1) | (meta_candidates == LABEL_STRIKE_SELL)
    else:
        allow_buy = np.ones(n, dtype=bool)
        allow_sell = np.ones(n, dtype=bool)

    buy_hit = allow_buy & (p_buy >= b_thr) & (p_buy >= p_sell + margin)
    sell_hit = allow_sell & (p_sell >= s_thr) & (p_sell >= p_buy + margin)
    actions = np.full(n, LABEL_PERCH, dtype=np.int64)
    actions[buy_hit] = LABEL_STRIKE_BUY
    actions[sell_hit & ~buy_hit] = LABEL_STRIKE_SELL
    return actions


def _promotion_score(metrics: BacktestMetrics, *, min_trades: int = 3) -> float:
    """Composite score rewarding positive expectancy, solid Profit Factor, and statistical sample size."""
    if metrics.trades_taken < min_trades:
        return -10.0 + (metrics.trades_taken * 0.1) + metrics.expectancy_r
    return (
        metrics.expectancy_r * 2.5
        + min(metrics.profit_factor, 4.0) * 0.8
        - metrics.max_drawdown_r * 0.12
    )


def _predict_slice_with_context(
    ensemble: DragonflyEnsemble,
    feat_mat: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> dict[str, np.ndarray]:
    """Run causal batch inference on `[start_idx:end_idx]` with `window_len - 1` preceding context bars."""
    ctx_start = max(0, start_idx - (ensemble.window_len - 1))
    offset = start_idx - ctx_start
    raw = ensemble.predict_batch(feat_mat[ctx_start:end_idx])
    return {k: v[offset:] for k, v in raw.items()}


def train_and_evaluate_walk_forward(
    candles_df: pd.DataFrame,
    *,
    symbol: str,
    model_dir: str | Path = "data/models",
    epochs: int = 16,
    purge_bars: int | None = None,
    force_promote: bool = False,
    use_transformer: bool = True,
    exit_config: ExitConfig = BASELINE_EXIT_CONFIG,
    cost_config: CostConfig = DEFAULT_COST_CONFIG,
) -> dict[str, Any]:
    """Run purged walk-forward Meta-Labeling training, calibration, blind OOS backtest & promotion gate."""
    assert_no_holdout_rows(candles_df, symbol=symbol)
    if len(candles_df) < 300:
        raise ValueError(f"Need at least 300 M1 candles for walk-forward training (got {len(candles_df)}).")

    work = candles_df.copy().reset_index(drop=True)
    n = len(work)
    horizon_bars = 48 if n >= 1000 else 16
    min_purge = max(48, horizon_bars)
    if purge_bars is not None:
        eff_purge = max(min_purge, int(purge_bars))
    else:
        eff_purge = max(min_purge, 55 if n >= 5000 else 48)

    # Features, Open-Gate & Labels ALWAYS use 1.0x cost floor ONLY (Item 2e: stress multipliers affect fills only!)
    feat_df = compute_tsdn_features(work, cost_config=DEFAULT_COST_CONFIG)
    meta_cands = compute_meta_candidates(feat_df, symbol=symbol)
    label_exit_cfg = replace(exit_config, max_bars=horizon_bars)
    label_ds = build_simulator_labels(
        work,
        feat_df,
        r_min=DEFAULT_R_MIN,
        exit_config=label_exit_cfg,
        cost_config=DEFAULT_COST_CONFIG,
        meta_candidates=meta_cands,
    )
    labels, times = label_ds.labels, label_ds.time_targets
    buy_labels, sell_labels, valid_mask = label_ds.buy_labels, label_ds.sell_labels, label_ds.valid_mask
    # Fallback to unfiltered labels only if synthetic tiny fixture has <12 positive meta labels
    use_meta_filter = int(np.sum(labels != LABEL_PERCH)) >= 12
    if not use_meta_filter:
        label_ds = build_simulator_labels(
            work,
            feat_df,
            r_min=DEFAULT_R_MIN,
            exit_config=label_exit_cfg,
            cost_config=DEFAULT_COST_CONFIG,
        )
        labels, times = label_ds.labels, label_ds.time_targets
        buy_labels, sell_labels, valid_mask = label_ds.buy_labels, label_ds.sell_labels, label_ds.valid_mask
        meta_cands = None

    feat_mat = feat_df[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float32)

    if n >= 1000:
        train_end = int(n * 0.70)
        val_start = train_end + eff_purge
        val_end = int(n * 0.85)
        test_start = val_end + eff_purge
    else:
        train_end = int(n * 0.60)
        val_start = train_end + eff_purge
        val_end = val_start + max(40, int(n * 0.14))
        test_start = val_end + eff_purge

    if val_end <= val_start or test_start >= n - 20:
        raise ValueError("Dataset too small after walk-forward split and >=48-bar purge gaps.")

    ensemble = DragonflyEnsemble(use_transformer=use_transformer)
    train_stats = ensemble.fit(
        feat_mat[:train_end],
        labels[:train_end],
        times[:train_end],
        meta_mask=meta_cands[:train_end] if meta_cands is not None else None,
        valid_mask=valid_mask[:train_end],
        buy_labels=buy_labels[:train_end],
        sell_labels=sell_labels[:train_end],
        epochs=epochs,
    )
    train_stats["architecture"] = (
        f"DragonflyTransformer v6 ({len(TSDN_FEATURE_NAMES)}-feat -> 16-TSDN + LightGBM)"
        if use_transformer
        else f"LightGBM-Only Full-Window Baseline ({len(TSDN_FEATURE_NAMES)}-feat Dual BUY/SELL Specialists)"
    )
    train_stats["meta_labeling_enabled"] = use_meta_filter

    # Calibrate independent BUY & SELL Specialist thresholds on Validation (with causal context bars)
    val_pred = _predict_slice_with_context(ensemble, feat_mat, val_start, val_end)
    val_candles = work.iloc[val_start:val_end].reset_index(drop=True)
    val_feats = feat_df.iloc[val_start:val_end].reset_index(drop=True)
    val_cands = meta_cands[val_start:val_end] if meta_cands is not None else None

    min_val_trades = 18 if n >= 5000 else 3
    grid = (0.52, 0.56, 0.60, 0.64, 0.68, 0.72) if n >= 5000 else (0.36, 0.44, 0.52, 0.60, 0.68)

    # First find best symmetric baseline, then refine independent BUY & SELL thresholds cleanly
    best_buy_thr = 0.50
    best_sell_thr = 0.50
    best_val_score = -1e9
    best_val_metrics: BacktestMetrics | None = None

    for b_t in grid:
        for s_t in grid:
            val_actions = _probs_to_actions(
                val_pred["probs"], val_feats, b_t, val_cands, buy_threshold=b_t, sell_threshold=s_t
            )
            m = run_real_price_backtest(
                val_candles,
                val_feats,
                val_actions,
                val_pred["expected_bars"],
                exit_config=exit_config,
                cost_config=cost_config,
            )
            sc = _promotion_score(m, min_trades=min_val_trades)
            if sc > best_val_score:
                best_val_score = sc
                best_buy_thr = b_t
                best_sell_thr = s_t
                best_val_metrics = m

    best_thresh = round(min(best_buy_thr, best_sell_thr), 2)
    ensemble.strike_threshold = best_thresh
    ensemble.buy_threshold = best_buy_thr
    ensemble.sell_threshold = best_sell_thr

    # Blind Out-of-Sample Test evaluation (with causal context bars)
    test_pred = _predict_slice_with_context(ensemble, feat_mat, test_start, n)
    test_candles = work.iloc[test_start:].reset_index(drop=True)
    test_feats = feat_df.iloc[test_start:].reset_index(drop=True)
    test_cands = meta_cands[test_start:] if meta_cands is not None else None
    test_actions = _probs_to_actions(
        test_pred["probs"],
        test_feats,
        best_thresh,
        test_cands,
        buy_threshold=best_buy_thr,
        sell_threshold=best_sell_thr,
    )
    oos_metrics = run_real_price_backtest(
        test_candles,
        test_feats,
        test_actions,
        test_pred["expected_bars"],
        exit_config=exit_config,
        cost_config=cost_config,
    )

    # Compare with simple Heikin Ashi color-flip baseline on the exact same OOS window
    ha_dir = test_feats["ha_dir"].to_numpy()
    baseline_actions = np.full(len(test_feats), LABEL_PERCH, dtype=np.int64)
    for i in range(1, len(test_feats)):
        if ha_dir[i] > 0 and ha_dir[i - 1] <= 0:
            baseline_actions[i] = LABEL_STRIKE_BUY
        elif ha_dir[i] < 0 and ha_dir[i - 1] >= 0:
            baseline_actions[i] = LABEL_STRIKE_SELL
    baseline_metrics = run_real_price_backtest(
        test_candles,
        test_feats,
        baseline_actions,
        exit_config=exit_config,
        cost_config=cost_config,
    )

    # Shadow Promotion Gate — STRICTLY Validation-only (NEVER uses OOS test slice to avoid test-set selection leakage!)
    val_for_gate = best_val_metrics or BacktestMetrics(0, 0, 100.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0)
    new_score = _promotion_score(val_for_gate, min_trades=min_val_trades)
    meta_path = Path(model_dir) / f"{symbol.upper()}_M1_meta.json"
    existing_score: float | None = None
    if meta_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_score = float(old_meta.get("promotion_score", -1e9))
        except Exception:
            existing_score = None

    promoted = force_promote or (existing_score is None) or (new_score >= existing_score)
    report_meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol.upper(),
        "timeframe": "M1",
        "total_bars": n,
        "purge_bars": eff_purge,
        "train_bars": train_end,
        "val_start_idx": val_start,
        "val_end_idx": val_end,
        "val_bars": val_end - val_start,
        "test_start_idx": test_start,
        "oos_test_bars": n - test_start,
        "calibrated_threshold": best_thresh,
        "buy_threshold": best_buy_thr,
        "sell_threshold": best_sell_thr,
        "meta_labeling_enabled": use_meta_filter,
        "train_stats": train_stats,
        "validation_metrics": best_val_metrics.to_dict() if best_val_metrics else {},
        "oos_metrics": oos_metrics.to_dict(),
        "ha_baseline_oos_metrics": baseline_metrics.to_dict(),
        "promotion_basis": "validation_only",
        "promotion_score": round(new_score, 4),
        "previous_score": round(existing_score, 4) if existing_score is not None else None,
        "promoted": promoted,
    }

    ckpt_path: str | None = None
    if promoted:
        saved_path = ensemble.save(model_dir, symbol, metadata=report_meta)
        ckpt_path = str(saved_path)

    return {**report_meta, "checkpoint_path": ckpt_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward train DragonflyTransformer v3 on M1 Bid/Ask data.")
    parser.add_argument("--symbol", default="BTCUSD")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    df = load_candles_parquet(args.symbol, "M1")
    if df.empty:
        raise SystemExit(
            f"No cached M1 candles found for {args.symbol}. Run `python -m ml_dragonfly.data_collector --symbol {args.symbol}` first."
        )
    result = train_and_evaluate_walk_forward(df, symbol=args.symbol, epochs=args.epochs, force_promote=args.force)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
