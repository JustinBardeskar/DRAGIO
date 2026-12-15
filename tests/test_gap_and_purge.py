"""Unit tests for gap-awareness (labeling + backtester) and >=48-bar purge enforcement across all dataset sizes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.features import compute_gap_block_mask, compute_tsdn_features
from ml_dragonfly.labeling import LABEL_PERCH, LABEL_STRIKE_BUY, build_triple_barrier_labels
from ml_dragonfly.trainer import train_and_evaluate_walk_forward


def _make_df_with_weekend_gap(n_before: int = 80, n_after: int = 80, jump: float = 40.0) -> pd.DataFrame:
    """Create contiguous Friday bars, a 48-hour weekend gap with a +$40 jump, and contiguous Sunday/Monday bars."""
    t_fri = datetime(2026, 5, 1, 19, 30, tzinfo=timezone.utc)
    t_sun = datetime(2026, 5, 3, 22, 0, tzinfo=timezone.utc)
    rows = []
    px = 4500.0
    for i in range(n_before):
        o = px
        c = px + 0.05
        rows.append(
            {
                "time": t_fri + timedelta(minutes=i),
                "open": o,
                "high": c + 0.15,
                "low": o - 0.15,
                "close": c,
                "ask_open": o + 0.24,
                "ask_high": c + 0.39,
                "ask_low": o + 0.09,
                "ask_close": c + 0.24,
                "volume": 100.0,
            }
        )
        px = c
    px += jump  # Huge weekend reopen gap!
    for i in range(n_after):
        o = px
        c = px + 0.30
        rows.append(
            {
                "time": t_sun + timedelta(minutes=i),
                "open": o,
                "high": c + 0.20,
                "low": o - 0.10,
                "close": c,
                "ask_open": o + 0.24,
                "ask_high": c + 0.44,
                "ask_low": o + 0.14,
                "ask_close": c + 0.24,
                "volume": 100.0,
            }
        )
        px = c
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def test_labeling_drops_gap_crossing_horizons_and_reopen_cooldown() -> None:
    df = _make_df_with_weekend_gap(n_before=80, n_after=80, jump=40.0)
    feats = compute_tsdn_features(df)
    gap_info = compute_gap_block_mask(df, gap_threshold_minutes=5.0, horizon_bars=48, reopen_cooldown_bars=15)

    # Gap occurs at index 80
    assert gap_info["is_gap_bar"][80] is True or bool(gap_info["is_gap_bar"][80])
    # Bars 32..79 have 48-bar horizon crossing index 80; bars 80..94 are in 15-bar reopen cooldown
    assert np.all(gap_info["horizon_crosses_gap"][32:80])
    assert np.all(gap_info["in_reopen_cooldown"][80:95])
    assert not gap_info["in_reopen_cooldown"][95]

    labels, _ = build_triple_barrier_labels(
        df, feats, tp_atr_mult=2.0, sl_atr_mult=1.2, max_horizon_bars=48, reopen_cooldown_bars=15
    )
    # Despite the massive +$40 weekend jump, NO bar in 32..79 may be labeled STRIKE_BUY!
    assert np.all(labels[32:80] == LABEL_PERCH)
    # And NO bar in the 15-bar reopen cooldown (80..94) may be labeled non-PERCH!
    assert np.all(labels[80:95] == LABEL_PERCH)


def test_backtester_blocks_entries_crossing_gap_and_during_reopen_cooldown() -> None:
    df = _make_df_with_weekend_gap(n_before=80, n_after=80, jump=40.0)
    feats = compute_tsdn_features(df)

    # Try firing a BUY right before the weekend gap (bar 60 -> cannot finish 45m before gap at bar 80)
    actions_pre_gap = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    actions_pre_gap[60] = LABEL_STRIKE_BUY
    m_pre = run_real_price_backtest(df, feats, actions_pre_gap, reopen_cooldown_bars=15)
    assert m_pre.trades_taken == 0

    # Try firing a BUY during the 15-bar reopen cooldown (bar 85)
    actions_cool = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    actions_cool[85] = LABEL_STRIKE_BUY
    m_cool = run_real_price_backtest(df, feats, actions_cool, reopen_cooldown_bars=15)
    assert m_cool.trades_taken == 0

    # Bar 96 (after 15-bar reopen cooldown, with no gap ahead) IS allowed to trade
    actions_ok = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    actions_ok[96] = LABEL_STRIKE_BUY
    m_ok = run_real_price_backtest(df, feats, actions_ok, reopen_cooldown_bars=15)
    assert m_ok.trades_taken == 1


def test_trainer_enforces_purge_at_least_48_on_every_dataset_size(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    t0 = datetime(2025, 4, 1, 0, 0, tzinfo=timezone.utc)
    for n in (520, 1200):
        t_axis = np.arange(n, dtype=np.float64)
        wave = 3200.0 + 18.0 * np.sin(t_axis / 16.0) + np.cumsum(rng.normal(0, 0.7, n))
        rows = []
        for i in range(n):
            o = wave[i - 1] if i > 0 else wave[i]
            c = wave[i]
            hi = max(o, c) + 0.6
            lo = min(o, c) - 0.6
            rows.append(
                {
                    "time": t0 + timedelta(minutes=i),
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "ask_open": o + 0.24,
                    "ask_high": hi + 0.24,
                    "ask_low": lo + 0.24,
                    "ask_close": c + 0.24,
                    "volume": 100.0,
                }
            )
        df = pd.DataFrame(rows)
        # Even if caller passes purge_bars=10, trainer MUST clamp to >= 48
        rep = train_and_evaluate_walk_forward(
            df, symbol="XAUUSD", model_dir=tmp_path / f"m_{n}", epochs=2, purge_bars=10, force_promote=True
        )
        assert rep["purge_bars"] >= 48
        assert rep["val_start_idx"] - rep["train_bars"] >= 48
        assert rep["test_start_idx"] - rep["val_end_idx"] >= 48
