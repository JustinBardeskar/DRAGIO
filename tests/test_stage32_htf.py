"""Unit tests for Stage 3.2 higher-timeframe causality (truncation invariance, completed HTF bars,
partial-bar masking), M5-ATR slippage parity (`build_htf_labels` == `run_htf_backtest`),
0.5th-percentile block bootstrap, and 99% block-bootstrap ROC-AUC screen.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ml_dragonfly.cost_model import DEFAULT_COST_CONFIG
from ml_dragonfly.htf_features import (
    B_SHALLOW_HTF_FEATURES,
    STAGE32_TIMEFRAME_SPECS,
    build_htf_dataset,
)
from ml_dragonfly.labeling import LABEL_PERCH, LABEL_STRIKE_BUY, LABEL_STRIKE_SELL
from ml_dragonfly.stage32_runner import (
    Z_MDE_005_80,
    block_bootstrap_auc_and_lift_99,
    block_bootstrap_expectancy_99,
    build_htf_labels,
    run_htf_backtest,
)


def _make_multi_day_m1_df(n_minutes: int = 4 * 1440, seed: int = 77) -> pd.DataFrame:
    """Create contiguous multi-day M1 Bid/Ask DataFrame spanning multiple daily breaks & H1/H4 bars."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 6, 8, 0, 0, tzinfo=timezone.utc)  # Monday UTC
    times = []
    for k in range(n_minutes):
        t = start + timedelta(minutes=k)
        # Simulate real daily maintenance close 20:55-21:59 UTC (EDT)
        if (t.hour == 20 and t.minute >= 55) or (t.hour == 21):
            continue
        times.append(t)
    n = len(times)
    closes = 3350.0 + np.cumsum(rng.normal(0.0, 0.9, size=n))
    opens = np.concatenate(([closes[0]], closes[:-1] + rng.normal(0.0, 0.15, size=n - 1)))
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.6, 0.3, size=n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.6, 0.3, size=n))
    sp = np.full(n, 0.24, dtype=np.float64)
    return pd.DataFrame(
        {
            "time": pd.to_datetime(times, utc=True),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "ask_open": opens + sp,
            "ask_high": highs + sp,
            "ask_low": lows + sp,
            "ask_close": closes + sp,
            "volume": rng.uniform(50.0, 200.0, size=n),
        }
    )


@pytest.mark.parametrize("tf_name", ["M5", "M15", "H1"])
def test_htf_truncation_causality_m5_m15_h1(tf_name: str) -> None:
    """Item 6c: features at bar `t` are bit-identical when all M1 data after `t + bar_length` is deleted."""
    m1_full = _make_multi_day_m1_df(n_minutes=3 * 1440, seed=101)
    spec = STAGE32_TIMEFRAME_SPECS[tf_name]
    tf_full, feat_full = build_htf_dataset(m1_full, tf_name, cost_config_1x=DEFAULT_COST_CONFIG)

    # Pick 5 interior bars across different hours & days (including right before and after H1/H4 closes)
    check_cols = B_SHALLOW_HTF_FEATURES + ["tf_atr_14", "m5_atr_14", "effective_spread_1x"]
    probe_idxs = np.linspace(max(10, len(tf_full) // 3), len(tf_full) - 5, num=5, dtype=int)

    for idx in probe_idxs:
        bar_open = tf_full["time"].iloc[idx]
        bar_close = tf_full["close_time"].iloc[idx]
        # Delete ALL M1 bars at or after `bar_close` (= `t + bar_length`), keeping strictly `< bar_close`
        m1_trunc = m1_full[m1_full["time"] < bar_close].reset_index(drop=True)
        tf_tr, feat_tr = build_htf_dataset(m1_trunc, tf_name, cost_config_1x=DEFAULT_COST_CONFIG)
        assert tf_tr["time"].iloc[-1] == bar_open

        for col in check_cols:
            v_full = float(feat_full[col].iloc[idx])
            v_tr = float(feat_tr[col].iloc[-1])
            assert v_full == pytest.approx(v_tr, abs=1e-12), (
                f"Lookahead detected in {tf_name} feature {col} at {bar_open}: full={v_full} vs trunc={v_tr}"
            )
        assert bool(feat_full["bar_masked"].iloc[idx]) == bool(feat_tr["bar_masked"].iloc[-1])
        assert bool(feat_full["spread_gate_pass"].iloc[idx]) == bool(feat_tr["spread_gate_pass"].iloc[-1])


def test_htf_completed_higher_tf_bars_only_and_partial_bar_masking() -> None:
    """Items 6a & 6b: incomplete higher-TF bars are NEVER leaked; partial bars (`m1_count < bar_min`) are masked."""
    m1 = _make_multi_day_m1_df(n_minutes=2 * 1440, seed=202)
    tf_h1, feat_h1 = build_htf_dataset(m1, "H1", cost_config_1x=DEFAULT_COST_CONFIG)

    # Daily 20:00-20:54 UTC (55 M1 bars) MUST be flagged as partial (`m1_count=55 < 60`) and `bar_masked=True`
    close_hr = tf_h1[tf_h1["time"].dt.hour == 20]
    assert len(close_hr) >= 1
    assert bool(close_hr["is_partial"].all())
    assert bool(feat_h1.loc[close_hr.index, "bar_masked"].all())

    # Inject a massive +$500 price spike ONLY in the last 10 minutes of the 14:00-15:00 H1 bar (14:50-14:59 UTC)
    # The 14:15-14:30 M15 bar closes at 14:30 UTC (BEFORE 15:00 H1 closes), so its `htf_ema_trend` MUST NOT change!
    m1_spike = m1.copy()
    t_spike = (m1_spike["time"] >= pd.Timestamp("2026-06-09T14:50:00Z")) & (
        m1_spike["time"] < pd.Timestamp("2026-06-09T15:00:00Z")
    )
    assert int(t_spike.sum()) == 10
    for col in ("open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close"):
        m1_spike.loc[t_spike, col] += 500.0

    tf_m15_a, feat_m15_a = build_htf_dataset(m1, "M15", cost_config_1x=DEFAULT_COST_CONFIG)
    tf_m15_b, feat_m15_b = build_htf_dataset(m1_spike, "M15", cost_config_1x=DEFAULT_COST_CONFIG)
    row_1415 = tf_m15_a["time"] == pd.Timestamp("2026-06-09T14:15:00Z")
    assert int(row_1415.sum()) == 1
    assert float(feat_m15_a.loc[row_1415, "htf_ema_trend"].iloc[0]) == pytest.approx(
        float(feat_m15_b.loc[row_1415, "htf_ema_trend"].iloc[0]), abs=1e-12
    )


@pytest.mark.parametrize("tf_name", ["M5", "M15", "H1"])
def test_htf_labeler_exact_parity_with_run_htf_backtest_m5_atr_slippage(tf_name: str) -> None:
    """Verify vectorized `build_htf_labels` == direct `step_trade_exit` `run_htf_backtest` with M5-ATR slippage."""
    m1 = _make_multi_day_m1_df(n_minutes=5 * 1440, seed=303)
    spec = STAGE32_TIMEFRAME_SPECS[tf_name]
    tf_df, feat_df = build_htf_dataset(m1, tf_name, cost_config_1x=DEFAULT_COST_CONFIG)
    ld = build_htf_labels(tf_df, feat_df, spec, cost_config=DEFAULT_COST_CONFIG, slippage_basis="m5_atr")

    elig = ld.valid_mask & feat_df["spread_gate_pass"].to_numpy(dtype=bool)
    valid_idxs = np.flatnonzero(elig)
    assert len(valid_idxs) >= 15

    # Check 20 isolated entries (10 BUY + 10 SELL) match bit-exact to 1e-12
    rng = np.random.default_rng(404)
    picks = rng.choice(valid_idxs, size=min(20, len(valid_idxs)), replace=False)
    for k, idx in enumerate(picks):
        ii = int(idx)
        is_buy = (k % 2 == 0)
        end_i = min(len(tf_df), ii + spec.max_bars + 2)
        sub_c = tf_df.iloc[ii:end_i].reset_index(drop=True)
        sub_f = feat_df.iloc[ii:end_i].reset_index(drop=True)
        acts = np.full(len(sub_c), LABEL_PERCH, dtype=np.int64)
        acts[0] = LABEL_STRIKE_BUY if is_buy else LABEL_STRIKE_SELL
        recs = run_htf_backtest(
            sub_c, sub_f, acts, spec, cost_config=DEFAULT_COST_CONFIG, slippage_basis="m5_atr"
        )
        assert len(recs) == 1
        rec = recs[0]
        exp_r = float(ld.buy_net_r[ii] if is_buy else ld.sell_net_r[ii])
        exp_cost = float(ld.buy_cost_r[ii] if is_buy else ld.sell_cost_r[ii])
        exp_ex = int(ld.buy_exit_bars[ii] if is_buy else ld.sell_exit_bars[ii]) - ii
        exp_tag = str(ld.buy_exit_tags[ii] if is_buy else ld.sell_exit_tags[ii])
        assert rec["pnl_r"] == pytest.approx(exp_r, abs=1e-12)
        assert rec["cost_r"] == pytest.approx(exp_cost, abs=1e-12)
        assert rec["exit_bar"] == exp_ex
        assert rec["exit_tag"] == exp_tag


def test_stage32_bootstrap_05_percentile_and_binned_auc_accuracy() -> None:
    """Verify 0.5th-percentile CI, measured MDE_80, and fast binned calendar-day block-bootstrap AUC."""
    rng = np.random.default_rng(55)
    recs = [
        {"day_utc": f"2026-04-{(i % 25) + 1:02d}", "pnl_r": float(rng.normal(0.35, 0.8)), "cost_r": 0.04, "side": "BUY"}
        for i in range(400)
    ]
    st = block_bootstrap_expectancy_99(recs, n_resamples=2000, seed=42)
    assert st["ci99_low_p05"] < st["ci95_low"] < st["expectancy_r"] < st["ci95_high"] < st["ci99_high_p995"]
    assert st["mde_80_r"] == pytest.approx(Z_MDE_005_80 * st["se_boot"], abs=1e-3)

    # Strong synthetic signal vs pure noise AUC 99% block-bootstrap CI
    n_bars = 3000
    days = np.array([f"2026-05-{(i % 30) + 1:02d}" for i in range(n_bars)])
    signal = rng.normal(0.0, 1.0, size=n_bars)
    y_sig = (signal + rng.normal(0.0, 0.9, size=n_bars) > 0.4).astype(np.int64)
    p_sig = 1.0 / (1.0 + np.exp(-signal))
    net_r = np.where(y_sig == 1, 1.5, -0.8)

    d_sig = block_bootstrap_auc_and_lift_99(p_sig, y_sig, net_r, days, n_resamples=1000, seed=42)
    assert d_sig["roc_auc"] > 0.75
    assert d_sig["auc_above_050_ci99"] is True
    assert d_sig["lift_ci99_low"] > 0.0

    p_noise = rng.uniform(0.0, 1.0, size=n_bars)
    d_noise = block_bootstrap_auc_and_lift_99(p_noise, y_sig, net_r, days, n_resamples=1000, seed=42)
    assert d_noise["auc_ci99_low"] <= 0.50 <= d_noise["auc_ci99_high"]
    assert d_noise["auc_above_050_ci99"] is False
