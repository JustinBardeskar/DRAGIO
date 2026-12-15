"""Unit tests for pre-registered Phase 3 walk-forward fold builder, block bootstrap, & threshold selector."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ml_dragonfly.features import TSDN_FEATURE_NAMES
from ml_dragonfly.phase3_runner import (
    B0_CORE_FEATURES,
    MIN_VAL_TRADES,
    PURGE_BARS,
    block_bootstrap_expectancy_ci,
    build_monthly_walk_forward_folds,
    paired_block_bootstrap_diff,
    probs_to_actions_fixed,
    select_validation_threshold_fixed,
)


def test_b0_core_features_exist_in_tsdn_features() -> None:
    assert len(B0_CORE_FEATURES) <= 6
    assert set(B0_CORE_FEATURES).issubset(set(TSDN_FEATURE_NAMES))


def test_monthly_walk_forward_folds_enforce_60bar_purge_and_exact_eras() -> None:
    # Build synthetic 30-min timestamps spanning 2024-05-01 -> 2026-08-13 (enough bars per month)
    idx = pd.date_range("2024-05-01T00:00:00Z", "2026-08-13T23:55:00Z", freq="5min")
    folds = build_monthly_walk_forward_folds(pd.Series(idx))
    assert len(folds) == 21
    assert folds[0].month_label == "2024-12"
    assert folds[0].era == "ERA_A"
    assert folds[-1].month_label == "2026-08"
    assert folds[-1].era == "ERA_B"
    assert sum(1 for f in folds if f.era == "ERA_A") == 14
    assert sum(1 for f in folds if f.era == "ERA_B") == 7

    for f in folds:
        assert f.val_start - f.train_end >= PURGE_BARS
        assert f.test_start - f.val_end >= PURGE_BARS
        assert f.train_start < f.train_end < f.val_start < f.val_end < f.test_start < f.test_end


def test_block_bootstrap_and_paired_diff_ci() -> None:
    # 20 calendar days, all positive +0.5R -> CI strictly positive
    recs_pos = [{"day_utc": f"2026-03-{d:02d}", "pnl_r": 0.5, "cost_r": 0.08, "side": "BUY"} for d in range(1, 21)]
    ci = block_bootstrap_expectancy_ci(recs_pos, n_resamples=1000, seed=42)
    assert ci["mean_r"] == pytest.approx(0.5)
    assert ci["ci95_low"] == pytest.approx(0.5)
    assert ci["ci95_high"] == pytest.approx(0.5)
    assert ci["n_days"] == 20

    # Paired diff: candidate (+0.4R/day) vs base (-0.2R/day) -> diff = +0.6R
    recs_base = [{"day_utc": f"2026-03-{d:02d}", "pnl_r": -0.2, "cost_r": 0.08, "side": "BUY"} for d in range(1, 21)]
    recs_cand = [{"day_utc": f"2026-03-{d:02d}", "pnl_r": 0.4, "cost_r": 0.08, "side": "BUY"} for d in range(1, 21)]
    diff = paired_block_bootstrap_diff(recs_base, recs_cand, n_resamples=1000, seed=42)
    assert diff["diff_r"] == pytest.approx(0.6)
    assert diff["ci95_low"] == pytest.approx(0.6)


def test_fixed_threshold_selector_returns_none_when_no_threshold_qualifies() -> None:
    # Flat zero-move series -> all trades lose spread + slippage -> NO threshold has exp > 0 -> must return None (PERCH)!
    n = 400
    base = datetime(2026, 6, 10, 8, 0, tzinfo=timezone.utc)
    cdf = pd.DataFrame(
        {
            "time": pd.to_datetime([base + timedelta(minutes=i) for i in range(n)], utc=True),
            "open": [3300.0] * n,
            "high": [3300.2] * n,
            "low": [3299.8] * n,
            "close": [3300.0] * n,
            "ask_open": [3300.24] * n,
            "ask_high": [3300.44] * n,
            "ask_low": [3300.04] * n,
            "ask_close": [3300.24] * n,
            "volume": [100.0] * n,
        }
    )
    fdf = pd.DataFrame({"m5_atr_14": [4.0] * n, "atr_14": [4.0] * n})
    pb = np.full(n, 0.60)
    ps = np.full(n, 0.20)
    gate = np.full(n, -1, dtype=np.int64)

    thr, info = select_validation_threshold_fixed(cdf, fdf, pb, ps, gate)
    assert thr is None
    assert info["selected_threshold"] is None
    assert MIN_VAL_TRADES == 20

    acts = probs_to_actions_fixed(pb, ps, gate, 0.50)
    assert np.all(acts == 1)
