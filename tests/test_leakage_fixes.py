"""Unit tests for Phase 2b leakage fixes: time-ordered stacking, validation-only promotion, and online_learner slot fix."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_dragonfly.backtester import BacktestMetrics
from ml_dragonfly.model import (
    N_FEATURES,
    WINDOW_LEN,
    DragonflyEnsemble,
    _gather_window_batch,
    build_sliding_windows,
)
from ml_dragonfly.online_learner import build_live_replay_meta_row
from ml_dragonfly.trainer import _promotion_score, train_and_evaluate_walk_forward


def test_batched_window_gather_matches_explicit_sliding_windows_exactly() -> None:
    rng = np.random.default_rng(7)
    mat = rng.normal(0.0, 1.0, size=(200, N_FEATURES)).astype(np.float32)
    full_wins, end_idx = build_sliding_windows(mat, WINDOW_LEN)
    gathered = _gather_window_batch(mat, end_idx, WINDOW_LEN)
    assert gathered.shape == full_wins.shape
    assert np.array_equal(gathered, full_wins)


def test_stacking_uses_time_ordered_unseen_split_with_purge_ge_48() -> None:
    rng = np.random.default_rng(42)
    n = 420
    feat = rng.normal(0.0, 1.0, size=(n, N_FEATURES)).astype(np.float32)
    labels = rng.choice([0, 1, 2], size=n, p=[0.6, 0.2, 0.2]).astype(np.int64)
    times = rng.uniform(5.0, 40.0, size=n).astype(np.float32)

    ens = DragonflyEnsemble()
    stats = ens.fit(feat, labels, times, epochs=2, batch_size=64, stack_purge_bars=48)

    assert stats["stacking_leak_free"] is True
    nn_start, nn_end = stats["nn_train_bars_range"]
    lgb_start, lgb_end = stats["lgb_train_bars_range"]
    assert nn_end < lgb_start
    assert (lgb_start - nn_end) >= 48
    assert stats["stacking_purge_bars"] >= 48
    assert stats["nn_train_windows"] >= 64
    assert stats["lgb_train_windows"] >= 32
    assert lgb_end == n - 1


def test_trainer_promotion_uses_validation_only_not_oos(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 600
    t0 = datetime(2025, 3, 1, 0, 0, tzinfo=timezone.utc)
    t_axis = np.arange(n, dtype=np.float64)
    wave = 3000.0 + 16.0 * np.sin(t_axis / 15.0) + np.cumsum(rng.normal(0, 0.5, n))
    rows = []
    for i in range(n):
        o = wave[i - 1] if i > 0 else wave[i]
        c = wave[i]
        rows.append(
            {
                "time": t0 + timedelta(minutes=i),
                "open": o,
                "high": max(o, c) + 0.5,
                "low": min(o, c) - 0.5,
                "close": c,
                "ask_open": o + 0.24,
                "ask_high": max(o, c) + 0.74,
                "ask_low": min(o, c) - 0.26,
                "ask_close": c + 0.24,
                "volume": 120.0,
            }
        )
    df1 = pd.DataFrame(rows)

    # Perturb ONLY the OOS tail (after test_start) massively -> promotion_score MUST stay identical!
    df2 = df1.copy()
    df2.loc[540:, ["open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close"]] += 200.0

    r1 = train_and_evaluate_walk_forward(df1, symbol="XAUUSD", model_dir=tmp_path / "m1", epochs=2, force_promote=True)
    r2 = train_and_evaluate_walk_forward(df2, symbol="XAUUSD", model_dir=tmp_path / "m2", epochs=2, force_promote=True)

    assert r1["promotion_basis"] == "validation_only"
    assert r1["promotion_score"] == r2["promotion_score"]
    vm = r1["validation_metrics"]
    recomputed_val_score = round(
        _promotion_score(
            BacktestMetrics(
                total_bars=vm["total_bars"],
                trades_taken=vm["trades_taken"],
                perch_rate_pct=vm["perch_rate_pct"],
                win_rate_pct=vm["win_rate_pct"],
                tp_hits=vm["tp_hits"],
                sl_hits=vm["sl_hits"],
                fast_aborts=vm["fast_aborts"],
                profit_factor=vm["profit_factor"],
                expectancy_r=vm["expectancy_r"],
                net_r=vm["net_r"],
                max_drawdown_r=vm["max_drawdown_r"],
                breakeven_saves=vm["breakeven_saves"],
            ),
            min_trades=3,
        ),
        4,
    )
    assert abs(r1["promotion_score"] - recomputed_val_score) < 1e-3


def test_online_learner_meta_row_does_not_corrupt_surprise_or_gate_slots() -> None:
    ens = DragonflyEnsemble()
    ens.mean = np.zeros(N_FEATURES, dtype=np.float32)
    ens.std = np.ones(N_FEATURES, dtype=np.float32)

    raw_feats = [0.0] * N_FEATURES
    raw_feats[6] = 4.25  # Distinct Kalman spotlight surprise value — must NEVER leak into nn_surprise slot!
    exp_no_nn = {"tsdn_vector": [0.1] * 16, "raw_features": raw_feats}
    row_fallback = build_live_replay_meta_row(ens, exp_no_nn, default_surprise=0.33, default_gate=0.47)
    assert row_fallback.shape == (16 + N_FEATURES + 2,)
    assert np.isclose(row_fallback[-2], 0.33)  # Uses Transformer baseline surprise, NOT raw_feats[6]=4.25
    assert np.isclose(row_fallback[-1], 0.47)  # Uses Transformer baseline gate, NOT hardcoded 0.65

    exp_with_nn = {
        "tsdn_vector": [0.1] * 16,
        "raw_features": raw_feats,
        "nn_surprise": 0.88,
        "cstmd1_gate": 0.91,
    }
    row_exact = build_live_replay_meta_row(ens, exp_with_nn, default_surprise=0.33, default_gate=0.47)
    assert np.isclose(row_exact[-2], 0.88)
    assert np.isclose(row_exact[-1], 0.91)
