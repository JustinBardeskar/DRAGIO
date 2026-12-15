"""Unit tests proving locked holdout protection, SHA-256 tamper detection, and access logging."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.data_collector import audit_candle_dataframe, load_candles_parquet, save_candles_parquet
from ml_dragonfly.features import compute_tsdn_features
from ml_dragonfly.final_holdout_test import load_locked_holdout
from ml_dragonfly.holdout_guard import HoldoutAccessError, HoldoutIntegrityError, sha256_file
from ml_dragonfly.trainer import train_and_evaluate_walk_forward


def _make_df(start_dt: datetime, n: int = 80) -> pd.DataFrame:
    rows = []
    px = 3600.0
    for i in range(n):
        o = px
        c = px + (0.2 if i % 2 == 0 else -0.15)
        h = max(o, c) + 0.1
        lo = min(o, c) - 0.1
        rows.append(
            {
                "time": start_dt + timedelta(minutes=i),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "ask_open": o + 0.20,
                "ask_high": h + 0.20,
                "ask_low": lo + 0.20,
                "ask_close": c + 0.20,
                "volume": 50.0,
            }
        )
        px = c
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def test_trainer_refuses_holdout_rows(tmp_path: Path) -> None:
    df_holdout = _make_df(datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc), n=320)
    with pytest.raises(HoldoutAccessError):
        train_and_evaluate_walk_forward(df_holdout, symbol="XAUUSD", model_dir=tmp_path / "models", epochs=1)


def test_backtester_refuses_holdout_rows_unless_explicitly_allowed() -> None:
    df_holdout = _make_df(datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc), n=80)
    feats = compute_tsdn_features(df_holdout)
    actions = np.zeros(len(df_holdout), dtype=np.int64)

    with pytest.raises(HoldoutAccessError):
        run_real_price_backtest(df_holdout, feats, actions)

    # Explicitly permitted ONLY for final_holdout_test
    m = run_real_price_backtest(df_holdout, feats, actions, allow_holdout=True)
    assert m.trades_taken == 0


def test_data_loader_refuses_holdout_dir_and_holdout_rows(tmp_path: Path) -> None:
    holdout_dir = tmp_path / "holdout"
    holdout_dir.mkdir(parents=True)
    df_clean = _make_df(datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc), n=20)
    df_clean.to_parquet(holdout_dir / "XAUUSD_M1.parquet", index=False)

    # Refuses any path inside a holdout directory
    with pytest.raises(HoldoutAccessError):
        load_candles_parquet("XAUUSD", "M1", base_dir=holdout_dir)

    with pytest.raises(HoldoutAccessError):
        save_candles_parquet(df_clean, "XAUUSD", "M1", base_dir=holdout_dir)

    # Refuses even a non-holdout directory if the parquet contains locked holdout timestamps
    other_dir = tmp_path / "other"
    other_dir.mkdir(parents=True)
    df_bad = _make_df(datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc), n=20)
    df_bad.to_parquet(other_dir / "XAUUSD_M1.parquet", index=False)
    with pytest.raises(HoldoutAccessError):
        load_candles_parquet("XAUUSD", "M1", base_dir=other_dir)


def test_final_holdout_loader_verifies_sha256_logs_access_and_fails_on_tamper(tmp_path: Path) -> None:
    h_dir = tmp_path / "holdout"
    h_dir.mkdir(parents=True)
    holdout_pq = h_dir / "XAUUSD_M1_holdout.parquet"
    warmup_pq = h_dir / "XAUUSD_M1_holdout_warmup.parquet"
    meta_path = tmp_path / "holdout.json"
    log_path = h_dir / "holdout_access.log"

    df_warm = _make_df(datetime(2026, 8, 14, 10, 0, tzinfo=timezone.utc), n=30)
    df_hold = _make_df(datetime(2026, 8, 15, 0, 0, tzinfo=timezone.utc), n=40)
    df_warm.to_parquet(warmup_pq, index=False)
    df_hold.to_parquet(holdout_pq, index=False)

    meta = {
        "symbol": "XAUUSD",
        "holdout_start_utc": "2026-08-15T00:00:00+00:00",
        "holdout_end_utc": "2026-11-15T00:00:00+00:00",
        "holdout_parquet": str(holdout_pq),
        "holdout_sha256": sha256_file(holdout_pq),
        "holdout_rows": len(df_hold),
        "warmup_parquet": str(warmup_pq),
        "warmup_sha256": sha256_file(warmup_pq),
        "warmup_rows": len(df_warm),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Valid load succeeds and appends audit entry to holdout_access.log
    warm_loaded, hold_loaded, loaded_meta = load_locked_holdout(
        meta_path=meta_path,
        access_log_path=log_path,
        caller_script="test_holdout_guard.py",
    )
    assert len(warm_loaded) == 30
    assert len(hold_loaded) == 40
    assert loaded_meta["holdout_sha256"] == meta["holdout_sha256"]
    log_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    assert "script=test_holdout_guard.py" in log_lines[0]
    assert f"sha256={meta['holdout_sha256']}" in log_lines[0]
    assert "git=" in log_lines[0]

    # Modify holdout parquet -> SHA-256 check MUST fail before returning data
    df_tampered = df_hold.copy()
    df_tampered.loc[0, "close"] = 9999.0
    df_tampered.to_parquet(holdout_pq, index=False)
    with pytest.raises(HoldoutIntegrityError):
        load_locked_holdout(meta_path=meta_path, access_log_path=log_path, caller_script="tamper_test")


def test_audit_candle_dataframe_detects_weekday_gap_across_datetime_units() -> None:
    # Wednesday bars with a 15-minute intraday gap stored in microsecond precision (as Parquet does)
    df1 = _make_df(datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc), n=5)
    df2 = _make_df(datetime(2026, 3, 4, 10, 20, tzinfo=timezone.utc), n=5)
    combined = pd.concat([df1, df2], ignore_index=True)
    combined["time"] = combined["time"].astype("datetime64[us, UTC]")
    res = audit_candle_dataframe(combined)
    assert res["duplicate_timestamps"] == 0
    assert res["strictly_monotonic_utc"] is True
    assert res["unexpected_weekday_gaps_gt_5m_count"] == 1
    assert res["unexpected_weekday_gaps_gt_5m"][0]["minutes"] == 16.0
