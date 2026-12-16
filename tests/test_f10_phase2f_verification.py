"""Phase 2F — Targeted Verification of Holding Continuity, UTC Grid/Prefix Evidence & Strict SELL Bounds.

Complements the 21 unchanged Phase 2E tests and 30 unchanged Phase 2B/2D tests by asserting:
  1. Exact typed `ContinuityError` (with `.reason`, `.bar_idx`, `.expected_time`, `.first_gap_time`)
     at the FIRST unresolved gap — never an unrelated exception — for BOTH later visible TP and
     later visible SL across all 5 v2 paths (`m1_backtest`, `m1_scalar_labels`, `m1_vectorized_labels`,
     `htf_backtest_M15`, `htf_labels_M15`) and both sides (`BUY`, `SELL`).
  2. Distinction between scheduled session closure (`reason="scheduled_session_gap"`) and missing
     open-session bar (`reason="missing_open_session_bar"`) while holding an active trade.
  3. Exact UTC minute-grid verification in `resample_m1_ohlcv_v2` (missing, duplicate, off-grid;
     no silent deduplication or forward-fill; exact `bucket_coverage_status`, `verified_prefix_m1_count`,
     `first_gap_time`), plus `ContinuityError` for both later visible SL and TP.
  4. Proven prefix exit followed by a gap AND a conflicting post-gap price (BUY & SELL, both HTF
     paths): prefix-only evidence preserves the pre-gap exit and ignores post-gap prices, while
     conflicting SL+TP inside the prefix preserves conservative SL-first priority.
  5. Incomplete HTF bar lacking prefix evidence (`prefix_*` absent): refuses to infer intrabar
     ordering from aggregate OHLC (`ContinuityError(reason="missing_prefix_evidence")`), while
     preserving a valid opening gap-stop at `open_quote_time == bar_time`.
  6. Unresolved gap before `max_bars` or dataset end raises `ContinuityError` (never `TIME_EXIT`
     or `END_OF_DATA`).
  7. Strict 1-ULP SELL bounds (`TP < L` -> `NO_HIT`, `L <= TP < U` -> `AmbiguousTargetError`,
     `TP >= U` -> `HIT`) and `ask_low = NaN` / non-exact status whenever `U > L`.
"""

from __future__ import annotations

import os
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ml_dragonfly.holdout_guard as holdout_guard_mod
from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.cost_model import (
    AmbiguousTargetError,
    ContinuityError,
    CostConfig,
    apply_cost_floor_v2,
    evaluate_v2_sell_tp_bound,
    evaluate_v2_sell_tp_bounds_vectorized,
    resample_m1_ohlcv_v2,
)
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.htf_features import STAGE32_TIMEFRAME_SPECS
from ml_dragonfly.labeling import (
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.stage32_runner import build_htf_labels, run_htf_backtest


@pytest.fixture(autouse=True)
def _phase2f_hermetic_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Require active pre-collection isolation and block sockets + holdout metadata."""
    assert os.environ.get("DRAGIO_PRECOLLECTION_ISOLATION") == "1", (
        "Phase 2F tests require pre-collection process-level isolation launcher."
    )
    for env_key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EXN_API_KEY",
        "EXN_PRIVATE_KEY",
        "EXN_PRIVATE_KEY_FILE",
        "EXN_ACCOUNT_ID",
        "EXN_DISCOVERY_BASE_URL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    def _deny_all_sockets(self: socket.socket, address: Any) -> Any:
        raise RuntimeError(f"All sockets blocked: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _deny_all_sockets)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny_all_sockets)
    monkeypatch.setattr(holdout_guard_mod, "DEFAULT_HOLDOUT_META_PATH", tmp_path / "nonexistent_holdout.json")
    monkeypatch.chdir(tmp_path)


def _make_flat_v2_frame(
    *,
    start_utc: str,
    n_bars: int,
    freq: str,
    base_price: float = 3000.0,
) -> pd.DataFrame:
    times = pd.date_range(start_utc, periods=n_bars, freq=freq, tz="UTC")
    delta = pd.Timedelta(freq)
    bo = np.full(n_bars, base_price, dtype=np.float64)
    bh = np.full(n_bars, base_price + 0.10, dtype=np.float64)
    bl = np.full(n_bars, base_price - 0.10, dtype=np.float64)
    bc = np.full(n_bars, base_price, dtype=np.float64)
    return pd.DataFrame(
        {
            "time": times,
            "close_time": times + delta,
            "open_quote_time": times,
            "close_quote_time": times + delta - pd.Timedelta(microseconds=1),
            "open_quote_provenance": np.full(n_bars, "observed", dtype=object),
            "close_quote_provenance": np.full(n_bars, "observed", dtype=object),
            "open": bo,
            "high": bh,
            "low": bl,
            "close": bc,
            "ask_open": bo + 0.44,
            "ask_high": bh + 0.44,
            "ask_low": bl + 0.44,
            "ask_close": bc + 0.44,
            "volume": np.full(n_bars, 100.0, dtype=np.float64),
        }
    )


def _make_single_signal_feat(n_bars: int, sig: int, atr: float = 1.0) -> pd.DataFrame:
    bm = np.ones(n_bars, dtype=bool)
    bm[sig] = False
    atr_m1 = np.zeros(n_bars, dtype=np.float64)
    atr_m1[sig] = atr
    return pd.DataFrame(
        {
            "tf_atr_14": np.full(n_bars, atr, dtype=np.float64),
            "m5_atr_14": atr_m1,
            "bar_masked": bm,
            "spread_gate_pass": np.ones(n_bars, dtype=bool),
            "force_flat": np.zeros(n_bars, dtype=bool),
        }
    )


def _apply_later_event(df: pd.DataFrame, bar_idx: int, side: str, later_event: str) -> None:
    if later_event == "TP":
        if side == "BUY":
            df.loc[bar_idx, "high"] = 3004.00
            df.loc[bar_idx, "ask_high"] = 3004.44
        else:
            df.loc[bar_idx, ["open", "high", "low", "close"]] = 2996.00
            df.loc[bar_idx, ["ask_open", "ask_high", "ask_low", "ask_close"]] = 2996.24
    elif later_event == "SL":
        if side == "BUY":
            df.loc[bar_idx, "low"] = 2996.00
            df.loc[bar_idx, "ask_low"] = 2996.44
        else:
            df.loc[bar_idx, "high"] = 3003.00
            df.loc[bar_idx, "ask_high"] = 3003.44
    else:
        raise ValueError(later_event)


# ==============================================================================
# 1. Exact ContinuityError at first unresolved gap (later visible TP AND SL)
# ==============================================================================


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("later_event", ["TP", "SL"])
def test_phase2f_m1_missing_whole_bar_raises_continuity_error_for_later_tp_and_sl(
    side: str, later_event: str
) -> None:
    """All 3 M1 paths raise exact ContinuityError(reason='missing_open_session_bar') at the first
    missing bar (12:12Z) whether the post-gap visible bar contains a TP OR an SL.
    """
    sig = 10
    missing_idx = 12  # 12:12Z
    later_idx = 13    # 12:13Z -> shifts to index 12 after dropping missing_idx
    df = _make_flat_v2_frame(start_utc="2025-06-11T12:00:00Z", n_bars=80, freq="1min")
    missing_ts = pd.Timestamp(df["time"].iloc[missing_idx])
    later_ts = pd.Timestamp(df["time"].iloc[later_idx])
    _apply_later_event(df, later_idx, side, later_event)

    df_gap = df.drop(index=missing_idx).reset_index(drop=True)
    feat_gap = _make_single_signal_feat(len(df_gap), sig, atr=1.0)
    act_gap = np.full(len(df_gap), LABEL_PERCH, dtype=np.int64)
    act_gap[sig] = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    for path_name, fn in (
        (
            "m1_backtest",
            lambda: run_real_price_backtest(
                df_gap, feat_gap, act_gap, exit_config=BASELINE_EXIT_CONFIG,
                cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
            ),
        ),
        (
            "m1_scalar_labels",
            lambda: build_simulator_labels(
                df_gap, feat_gap, exit_config=BASELINE_EXIT_CONFIG,
                cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2",
            ),
        ),
        (
            "m1_vectorized_labels",
            lambda: build_simulator_labels(
                df_gap, feat_gap, exit_config=BASELINE_EXIT_CONFIG,
                cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2",
            ),
        ),
    ):
        with pytest.raises(ContinuityError) as exc_info:
            fn()
        err = exc_info.value
        assert err.path == path_name
        assert err.reason == "missing_open_session_bar"
        assert err.bar_idx == missing_idx
        assert err.expected_time == missing_ts
        assert err.actual_time == later_ts
        assert err.first_gap_time == missing_ts


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("later_event", ["TP", "SL"])
def test_phase2f_htf_m15_missing_whole_bar_raises_continuity_error_for_later_tp_and_sl(
    side: str, later_event: str
) -> None:
    """Both HTF M15 paths raise exact ContinuityError(reason='missing_open_session_bar') at the
    first missing M15 bar (13:30Z) whether the post-gap visible bar contains a TP OR an SL.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    sig = 4
    missing_idx = 6  # 13:30Z
    later_idx = 7    # 13:45Z
    df = _make_flat_v2_frame(start_utc="2025-06-11T12:00:00Z", n_bars=26, freq="15min")
    missing_ts = pd.Timestamp(df["time"].iloc[missing_idx])
    later_ts = pd.Timestamp(df["time"].iloc[later_idx])
    _apply_later_event(df, later_idx, side, later_event)

    df_gap = df.drop(index=missing_idx).reset_index(drop=True)
    feat_gap = _make_single_signal_feat(len(df_gap), sig, atr=1.0)
    act_gap = np.full(len(df_gap), LABEL_PERCH, dtype=np.int64)
    act_gap[sig] = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    for path_name, fn in (
        (
            "htf_backtest_M15",
            lambda: run_htf_backtest(
                df_gap, feat_gap, act_gap, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
            ),
        ),
        (
            "htf_labels_M15",
            lambda: build_htf_labels(
                df_gap, feat_gap, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
            ),
        ),
    ):
        with pytest.raises(ContinuityError) as exc_info:
            fn()
        err = exc_info.value
        assert err.path == path_name
        assert err.reason == "missing_open_session_bar"
        assert err.bar_idx == missing_idx
        assert err.expected_time == missing_ts
        assert err.actual_time == later_ts
        assert err.first_gap_time == missing_ts


def test_phase2f_holding_across_scheduled_closure_distinguished_from_open_session_gap() -> None:
    """When force-flat is disabled and an active trade attempts to step across the 20:55Z -> 22:00Z
    scheduled daily close, ContinuityError reports reason='scheduled_session_gap' at 20:55Z.
    """
    pre = _make_flat_v2_frame(start_utc="2025-06-11T20:45:00Z", n_bars=10, freq="1min")   # 20:45..20:54Z
    post = _make_flat_v2_frame(start_utc="2025-06-11T22:00:00Z", n_bars=60, freq="1min")  # 22:00..22:59Z
    df = pd.concat([pre, post], ignore_index=True)
    feat = _make_single_signal_feat(len(df), sig=0, atr=1.0)
    act = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    act[0] = LABEL_STRIKE_BUY
    ecfg_no_flat = replace(BASELINE_EXIT_CONFIG, use_flat_before_break=False)

    for path_name, fn in (
        ("m1_backtest", lambda: run_real_price_backtest(df, feat, act, exit_config=ecfg_no_flat, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
        ("m1_scalar_labels", lambda: build_simulator_labels(df, feat, exit_config=ecfg_no_flat, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2")),
        ("m1_vectorized_labels", lambda: build_simulator_labels(df, feat, exit_config=ecfg_no_flat, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2")),
    ):
        with pytest.raises(ContinuityError) as exc_info:
            fn()
        err = exc_info.value
        assert err.path == path_name
        assert err.reason == "scheduled_session_gap"
        assert err.bar_idx == 10
        assert err.expected_time == pd.Timestamp("2025-06-11T20:55:00Z")
        assert err.actual_time == pd.Timestamp("2025-06-11T22:00:00Z")


# ==============================================================================
# 2. UTC Minute-Grid Coverage & Exact ContinuityError on Interior/Dup/Off-Grid (TP & SL)
# ==============================================================================


@pytest.mark.parametrize("defect_kind", ["missing_1420", "dup_1415_no_1420", "offgrid_141530_no_1420", "offgrid_142030_no_1420"])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("later_event", ["TP", "SL"])
def test_phase2f_htf_utc_grid_defects_raise_continuity_error_at_first_defect(
    defect_kind: str, side: str, later_event: str
) -> None:
    """UTC minute-grid defects inside M15 fill bucket [14:15..14:30) are detected without silent
    deduplication/forward-fill and raise exact ContinuityError at first_gap_time for both later TP & SL.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    m1 = _make_flat_v2_frame(start_utc="2025-06-11T10:00:00Z", n_bars=540, freq="1min")
    dec_idx = 16
    fill_idx = 17
    f_start = fill_idx * 15  # 255 = 14:15Z
    m1_1420 = f_start + 5
    m1_1425 = f_start + 10
    _apply_later_event(m1, m1_1425, side, later_event)

    if defect_kind == "missing_1420":
        m1_def = m1.drop(index=m1_1420).reset_index(drop=True)
        exp_gap_ts = pd.Timestamp("2025-06-11T14:20:00Z")
        exp_pref_cnt = 5
        exp_reason = "interior_or_coverage_gap"
    elif defect_kind == "dup_1415_no_1420":
        dup_row = m1.iloc[[f_start]].copy()
        m1_def = pd.concat([m1.drop(index=m1_1420), dup_row], ignore_index=True).sort_values("time").reset_index(drop=True)
        exp_gap_ts = pd.Timestamp("2025-06-11T14:15:00Z")
        exp_pref_cnt = 0
        exp_reason = "duplicate_open_quote"
    elif defect_kind == "offgrid_141530_no_1420":
        off_row = m1.iloc[[f_start]].copy()
        off_row.loc[off_row.index[0], "time"] = pd.Timestamp("2025-06-11T14:15:30Z")
        m1_def = pd.concat([m1.drop(index=m1_1420), off_row], ignore_index=True).sort_values("time").reset_index(drop=True)
        exp_gap_ts = pd.Timestamp("2025-06-11T14:15:30Z")
        exp_pref_cnt = 0
        exp_reason = "interior_or_coverage_gap"
    else:  # offgrid_142030_no_1420
        off_row = m1.iloc[[f_start]].copy()
        off_row.loc[off_row.index[0], "time"] = pd.Timestamp("2025-06-11T14:20:30Z")
        m1_def = pd.concat([m1.drop(index=m1_1420), off_row], ignore_index=True).sort_values("time").reset_index(drop=True)
        exp_gap_ts = pd.Timestamp("2025-06-11T14:20:00Z")
        exp_pref_cnt = 5
        exp_reason = "interior_or_coverage_gap"

    tf = resample_m1_ohlcv_v2(m1_def, "15min", 15)
    row = tf.iloc[fill_idx]
    assert bool(row["is_partial"]) is True
    assert str(row["bucket_coverage_status"]) == "interior_gap"
    assert int(row["missing_m1_count"]) == 1
    assert int(row["verified_prefix_m1_count"]) == exp_pref_cnt
    assert pd.Timestamp(row["first_gap_time"]) == exp_gap_ts
    assert bool(row["has_duplicate_timestamps"]) is (defect_kind == "dup_1415_no_1420")
    assert bool(row["has_offgrid_timestamps"]) is (defect_kind in ("offgrid_141530_no_1420", "offgrid_142030_no_1420"))

    feat = _make_single_signal_feat(len(tf), dec_idx, atr=1.0)
    act = np.full(len(tf), LABEL_PERCH, dtype=np.int64)
    act[dec_idx] = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    for path_name, fn in (
        ("htf_backtest_M15", lambda: run_htf_backtest(tf, feat, act, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
        ("htf_labels_M15", lambda: build_htf_labels(tf, feat, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
    ):
        with pytest.raises(ContinuityError) as exc_info:
            fn()
        err = exc_info.value
        assert err.path == path_name
        assert err.bar_idx == fill_idx
        assert err.reason == exp_reason
        assert err.first_gap_time == exp_gap_ts


# ==============================================================================
# 3. Proven Prefix Exit Followed by Gap + Conflicting Post-Gap Price
# ==============================================================================


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("prefix_outcome", ["TP", "SL"])
def test_phase2f_proven_prefix_exit_stands_despite_gap_and_conflicting_post_gap_price(
    side: str, prefix_outcome: str
) -> None:
    """When an exit (TP or SL) is ALREADY proven inside the verified contiguous prefix [14:15..14:19]
    before missing minute 14:20, a conflicting post-gap price at 14:25 (SL after prefix TP, or TP
    after prefix SL) MUST NOT alter or overturn the proven prefix exit in HTF backtest or HTF labels.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    m1 = _make_flat_v2_frame(start_utc="2025-06-11T10:00:00Z", n_bars=540, freq="1min")
    dec_idx = 16
    fill_idx = 17
    f_start = fill_idx * 15  # 14:15Z
    m1_1419 = f_start + 4    # inside verified prefix [14:15..14:19]
    m1_1420 = f_start + 5    # missing interior minute (gap)
    m1_1425 = f_start + 10   # post-gap conflicting price!

    # Inject proven exit at 14:19 AND conflicting opposite event post-gap at 14:25
    _apply_later_event(m1, m1_1419, side, prefix_outcome)
    opposite_event = "SL" if prefix_outcome == "TP" else "TP"
    _apply_later_event(m1, m1_1425, side, opposite_event)

    m1_gap = m1.drop(index=m1_1420).reset_index(drop=True)
    tf = resample_m1_ohlcv_v2(m1_gap, "15min", 15)
    assert str(tf["bucket_coverage_status"].iloc[fill_idx]) == "interior_gap"
    assert int(tf["verified_prefix_m1_count"].iloc[fill_idx]) == 5
    assert pd.Timestamp(tf["first_gap_time"].iloc[fill_idx]) == pd.Timestamp("2025-06-11T14:20:00Z")

    feat = _make_single_signal_feat(len(tf), dec_idx, atr=1.0)
    act = np.full(len(tf), LABEL_PERCH, dtype=np.int64)
    act[dec_idx] = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    expected_tag = "TAKE_PROFIT" if prefix_outcome == "TP" else "STOP_LOSS"

    bt_recs = run_htf_backtest(tf, feat, act, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert len(bt_recs) == 1
    assert bt_recs[0]["exit_tag"] == expected_tag
    assert int(bt_recs[0]["exit_bar"]) == fill_idx

    # For labels, also check the tested side matches (other side must also resolve cleanly inside prefix,
    # which holds here because 14:19's +-4.0 move stops out the opposite side within [14:15..14:19]!)
    lbl = build_htf_labels(tf, feat, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    if side == "BUY":
        assert str(lbl.buy_exit_tags[dec_idx]) == expected_tag
        assert int(lbl.buy_exit_bars[dec_idx]) == fill_idx
        assert float(lbl.buy_net_r[dec_idx]) == pytest.approx(float(bt_recs[0]["pnl_r"]), abs=1e-12)
    else:
        assert str(lbl.sell_exit_tags[dec_idx]) == expected_tag
        assert int(lbl.sell_exit_bars[dec_idx]) == fill_idx
        assert float(lbl.sell_net_r[dec_idx]) == pytest.approx(float(bt_recs[0]["pnl_r"]), abs=1e-12)


def test_phase2f_conflicting_sl_and_tp_inside_verified_prefix_preserves_stop_priority() -> None:
    """When BOTH SL and TP occur inside the verified prefix [14:15..14:19] before missing 14:20,
    existing conservative SL-first stop priority resolves STOP_LOSS (not TAKE_PROFIT).
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    m1 = _make_flat_v2_frame(start_utc="2025-06-11T10:00:00Z", n_bars=540, freq="1min")
    dec_idx = 16
    fill_idx = 17
    f_start = fill_idx * 15
    m1.loc[f_start + 2, "high"] = 3004.00
    m1.loc[f_start + 2, "ask_high"] = 3004.44
    m1.loc[f_start + 4, "low"] = 2997.00
    m1.loc[f_start + 4, "ask_low"] = 2997.44
    m1_gap = m1.drop(index=f_start + 5).reset_index(drop=True)  # drop 14:20
    tf = resample_m1_ohlcv_v2(m1_gap, "15min", 15)

    feat = _make_single_signal_feat(len(tf), dec_idx, atr=1.0)
    act = np.full(len(tf), LABEL_PERCH, dtype=np.int64)
    act[dec_idx] = LABEL_STRIKE_BUY

    bt = run_htf_backtest(tf, feat, act, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    lbl = build_htf_labels(tf, feat, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt[0]["exit_tag"] == "STOP_LOSS"
    assert str(lbl.buy_exit_tags[dec_idx]) == "STOP_LOSS"


# ==============================================================================
# 4. Incomplete HTF Bar Lacking Prefix Evidence (Never Infer From Aggregate OHLC)
# ==============================================================================


def test_phase2f_incomplete_htf_without_prefix_evidence_refuses_aggregate_tp_but_keeps_open_gap_sl() -> None:
    """Hand-built incomplete HTF bar (`is_partial=True`, no `prefix_*` columns):
      - Aggregate `high` above BUY TP MUST raise ContinuityError(reason='missing_prefix_evidence'),
        never inferring a win from aggregate OHLC.
      - Valid opening gap-stop (`bid_open <= SL` at `open_quote_time == bar_time`) still stands.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    tf = _make_flat_v2_frame(start_utc="2025-06-11T12:00:00Z", n_bars=26, freq="15min")
    tf["is_partial"] = False
    tf.loc[6, "is_partial"] = True  # bar 6 (13:30Z) incomplete, NO prefix_* columns!
    tf.loc[6, "high"] = 3005.00     # aggregate high > BUY TP
    tf.loc[6, "ask_high"] = 3005.44

    feat = _make_single_signal_feat(len(tf), sig=4, atr=1.0)
    act = np.full(len(tf), LABEL_PERCH, dtype=np.int64)
    act[4] = LABEL_STRIKE_BUY

    for path_name, fn in (
        ("htf_backtest_M15", lambda: run_htf_backtest(tf, feat, act, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
        ("htf_labels_M15", lambda: build_htf_labels(tf, feat, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
    ):
        with pytest.raises(ContinuityError) as exc_info:
            fn()
        assert exc_info.value.path == path_name
        assert exc_info.value.reason == "missing_prefix_evidence"
        assert exc_info.value.bar_idx == 6

    # Valid opening gap-stop at bar 6 open (13:30Z) DOES stand without touching intrabar extrema!
    tf_gap_sl = tf.copy()
    tf_gap_sl.loc[6, "open"] = 2997.00
    tf_gap_sl.loc[6, "low"] = 2997.00
    tf_gap_sl.loc[6, "ask_open"] = 2997.44
    tf_gap_sl.loc[6, "ask_low"] = 2997.44
    bt_sl = run_htf_backtest(tf_gap_sl, feat, act, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert len(bt_sl) == 1 and bt_sl[0]["exit_tag"] == "GAP_STOP_LOSS" and int(bt_sl[0]["exit_bar"]) == 6


# ==============================================================================
# 5. Missing Bar Before End-of-Data Raises ContinuityError (Never END_OF_DATA)
# ==============================================================================


def test_phase2f_missing_bar_before_end_of_data_raises_continuity_error_not_end_of_data() -> None:
    """If a bar is missing during holding before the end of a short slice, backtester raises
    ContinuityError at the missing bar rather than returning END_OF_DATA.
    """
    df = _make_flat_v2_frame(start_utc="2025-06-11T12:00:00Z", n_bars=25, freq="1min")
    missing_ts = pd.Timestamp(df["time"].iloc[15])
    df_gap = df.drop(index=15).reset_index(drop=True)  # drop 12:15Z inside active short slice
    feat = _make_single_signal_feat(len(df_gap), sig=10, atr=1.0)
    act = np.full(len(df_gap), LABEL_PERCH, dtype=np.int64)
    act[10] = LABEL_STRIKE_BUY

    with pytest.raises(ContinuityError) as exc_info:
        run_real_price_backtest(
            df_gap, feat, act, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
        )
    assert exc_info.value.reason == "missing_open_session_bar"
    assert exc_info.value.expected_time == missing_ts
    assert exc_info.value.bar_idx == 15


# ==============================================================================
# 6. Strict 1-ULP SELL Bounds & Positive-Width Metadata Invariant
# ==============================================================================


def test_phase2f_strict_one_ulp_sell_bounds_and_positive_width_nan_invariant() -> None:
    """Even a 1-ULP positive interval [L, nextafter(L, +inf)):
      - TP < L -> NO_HIT
      - TP == L (< U) -> AmbiguousTargetError
      - TP == U -> HIT
      - TP > U -> HIT
      - apply_cost_floor_v2 exposes ask_low=NaN and non-exact status whenever U > L.
    """
    U_1ulp = float(100.10 + 0.24)  # exact IEEE-754 upper bound for bid_high=100.10, floor=0.24
    L_1ulp = float(np.nextafter(U_1ulp, -np.inf))
    below_l = float(np.nextafter(L_1ulp, -np.inf))
    above_u = float(np.nextafter(U_1ulp, np.inf))
    assert below_l < L_1ulp < U_1ulp < above_u

    # Scalar & vectorized helpers
    assert evaluate_v2_sell_tp_bound(tp=below_l, lower_bound=L_1ulp, upper_bound=U_1ulp, intrabar_status="bounded_ask_low", path="h", bar_idx=0) == "NO_HIT"
    with pytest.raises(AmbiguousTargetError):
        evaluate_v2_sell_tp_bound(tp=L_1ulp, lower_bound=L_1ulp, upper_bound=U_1ulp, intrabar_status="bounded_ask_low", path="h", bar_idx=0)
    assert evaluate_v2_sell_tp_bound(tp=U_1ulp, lower_bound=L_1ulp, upper_bound=U_1ulp, intrabar_status="bounded_ask_low", path="h", bar_idx=0) == "HIT"
    assert evaluate_v2_sell_tp_bound(tp=above_u, lower_bound=L_1ulp, upper_bound=U_1ulp, intrabar_status="bounded_ask_low", path="h", bar_idx=0) == "HIT"

    with pytest.raises(AmbiguousTargetError):
        evaluate_v2_sell_tp_bounds_vectorized(
            tp=np.array([L_1ulp]), lower_bound=np.array([L_1ulp]), upper_bound=np.array([U_1ulp]),
            intrabar_status=np.array(["bounded_ask_low"], dtype=object),
            bar_indices=np.array([0]), signal_indices=np.array([0]), bar_times=None, path="hv",
        )
    assert evaluate_v2_sell_tp_bounds_vectorized(
        tp=np.array([below_l, U_1ulp, above_u]),
        lower_bound=np.array([L_1ulp, L_1ulp, L_1ulp]),
        upper_bound=np.array([U_1ulp, U_1ulp, U_1ulp]),
        intrabar_status=np.array(["bounded_ask_low"] * 3, dtype=object),
        bar_indices=np.array([0, 0, 0]),
        signal_indices=np.array([0, 0, 0]),
        bar_times=None,
        path="hv",
    ).tolist() == [False, True, True]

    # apply_cost_floor_v2: 1-ULP positive width (raw_ask_low = L_1ulp, bid_high + 0.24 = U_1ulp)
    df_1ulp = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T14:15:00Z"], utc=True),
            "close_time": pd.to_datetime(["2025-06-11T14:30:00Z"], utc=True),
            "open": [100.00], "high": [100.10], "low": [100.00], "close": [100.00],
            "ask_open": [100.40], "ask_high": [100.40], "ask_low": [L_1ulp], "ask_close": [100.40],
            "volume": [100.0],
        }
    )
    p = apply_cost_floor_v2(df_1ulp, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    assert float(p["ask_low_lower"].iloc[0]) == L_1ulp
    assert float(p["ask_low_upper"].iloc[0]) == U_1ulp
    assert np.isnan(p["ask_low"].iloc[0])
    assert not str(p["intrabar_ask_status"].iloc[0]).endswith("_exact")
