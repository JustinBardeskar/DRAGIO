"""Unit tests for strict causality (Kalman + 32 TSDN features) and trailing-N train/live feature parity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ml_dragonfly.features import (
    LIVE_PARITY_MIN_BARS,
    STRICT_PARITY_BARS,
    TSDN_FEATURE_NAMES,
    compute_tsdn_features,
    run_kalman_kinematics,
)


def _make_synthetic_gold(n: int = 2600, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2025, 6, 2, 0, 0, tzinfo=timezone.utc)
    rets = rng.normal(0.0, 0.8, size=n)
    close = 3300.0 + np.cumsum(rets)
    open_ = np.concatenate([[3300.0], close[:-1]])
    high = np.maximum(open_, close) + np.abs(rng.normal(0.4, 0.2, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.4, 0.2, size=n))
    spread = np.full(n, 0.24, dtype=np.float64)
    return pd.DataFrame(
        {
            "time": [t0 + timedelta(minutes=i) for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "ask_open": open_ + spread,
            "ask_high": high + spread,
            "ask_low": low + spread,
            "ask_close": close + spread,
            "volume": rng.integers(50, 500, size=n).astype(np.float64),
        }
    )


def test_kalman_and_all_32_features_are_strictly_causal_including_first_50_bars() -> None:
    df1 = _make_synthetic_gold(n=300, seed=7)
    df2 = df1.copy()

    # Heavily perturb bars after cutoff t=20 (inside the old 50-bar base_var lookahead window!)
    cutoff = 20
    for col in ("open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close"):
        df2.loc[cutoff + 1 :, col] = df2.loc[cutoff + 1 :, col] + 500.0
    df2.loc[cutoff + 1 :, "volume"] = df2.loc[cutoff + 1 :, "volume"] * 10.0

    # 1. Kalman filter must be bit-for-bit identical up to cutoff
    k1 = run_kalman_kinematics(df1["close"].to_numpy())
    k2 = run_kalman_kinematics(df2["close"].to_numpy())
    for arr1, arr2 in zip(k1, k2):
        assert np.max(np.abs(arr1[: cutoff + 1] - arr2[: cutoff + 1])) == 0.0

    # 2. All 32 TSDN features must be identical up to cutoff
    f1 = compute_tsdn_features(df1)[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float64)
    f2 = compute_tsdn_features(df2)[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float64)
    assert np.max(np.abs(f1[: cutoff + 1] - f2[: cutoff + 1])) == 0.0


def test_kalman_is_slice_start_invariant_after_warmup() -> None:
    df = _make_synthetic_gold(n=600, seed=99)
    prices = df["close"].to_numpy()
    p_full, v_full, a_full, s_full = run_kalman_kinematics(prices)
    p_sub, v_sub, a_sub, s_sub = run_kalman_kinematics(prices[300:])

    # After 100 bars of warmup inside the trailing slice, Kalman states must match full history to < 1e-6
    assert abs(p_full[-1] - p_sub[-1]) < 1e-6
    assert abs(v_full[-1] - v_sub[-1]) < 1e-6
    assert abs(a_full[-1] - a_sub[-1]) < 1e-6
    assert abs(s_full[-1] - s_sub[-1]) < 1e-6


def test_trailing_window_feature_parity_meets_tolerances() -> None:
    df = _make_synthetic_gold(n=2600, seed=42)
    full_mat = compute_tsdn_features(df)[TSDN_FEATURE_NAMES].to_numpy(dtype=np.float64)
    sample_idxs = [2100, 2250, 2400, 2550, 2599]

    max_diff_1000 = 0.0
    max_diff_1500 = 0.0
    for idx in sample_idxs:
        sub_1000 = compute_tsdn_features(df.iloc[idx - LIVE_PARITY_MIN_BARS + 1 : idx + 1].reset_index(drop=True))
        d1000 = float(np.max(np.abs(sub_1000[TSDN_FEATURE_NAMES].iloc[-1].to_numpy(dtype=np.float64) - full_mat[idx])))
        max_diff_1000 = max(max_diff_1000, d1000)

        sub_1500 = compute_tsdn_features(df.iloc[idx - STRICT_PARITY_BARS + 1 : idx + 1].reset_index(drop=True))
        d1500 = float(np.max(np.abs(sub_1500[TSDN_FEATURE_NAMES].iloc[-1].to_numpy(dtype=np.float64) - full_mat[idx])))
        max_diff_1500 = max(max_diff_1500, d1500)

    assert max_diff_1000 < 5e-3
    assert max_diff_1500 < 1e-4
