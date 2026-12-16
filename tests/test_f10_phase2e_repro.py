"""Phase 2E — Isolated Synthetic Reproductions for Holding-Period Gaps, Ordering, Precision & 200-Bar Coverage.

Test-only reproduction file (ZERO production edits, ZERO edits to Phase 2A/2B/2C/2D tests).
Runs strictly under pre-collection process-level isolation (`DRAGIO_PRECOLLECTION_ISOLATION=1`).

Intentional defect reproductions assert the required safe behavior (zero xfail, zero weakened
assertions) so current pricing_v2 defects surface as crisp, reproducible AssertionErrors with
exact observed outputs; working controls and verified behaviors PASS.

Coverage:
  - Item 1: Holding-period missing whole bar after entry (BUY & SELL across all 5 v2 paths)
            with paired complete reference paths (one stops out, one survives to later TP).
  - Item 2: Missing interior M1 minute (14:20 in M15), duplicate timestamp replacing missing
            minute (m1_count=15, is_partial=False), off-grid timestamp replacing missing minute
            (15 unique timestamps, is_partial=False), expected UTC minute-grid audit, silent
            holding-horizon extension / definite TIME_EXIT across missing bars, and scheduled
            break control.
  - Item 3: Ordering controls — gap after proven exit on complete earlier bar (PASSING control),
            missing trailing minute (14:29) after earlier visible TP (14:19) in same M15 bucket,
            same-minute SL+TP conservative priority control, and explicit distinction among
            aggregate-only, contiguous-prefix, and ordered M1 evidence.
  - Item 4: SELL TP bounds at np.nextafter(U, -inf), U, and np.nextafter(U, +inf) for both
            ordinary and sub-epsilon positive intervals (helper + end-to-end across all 5 paths),
            and check whether positive-width intervals expose finite scalar ask_low / *_exact.
  - Item 5: Restored full unmasked 200-bar M1 sequence regression (scalar decision 18 / fill 19 /
            bar 65 + vectorized traversal reported separately).
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ml_dragonfly.holdout_guard as holdout_guard_mod
from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.cost_model import (
    AmbiguousTargetError,
    CostConfig,
    apply_cost_floor_v2,
    evaluate_v2_sell_tp_bound,
    evaluate_v2_sell_tp_bounds_vectorized,
    resample_m1_ohlcv_v2,
)
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.features import compute_tsdn_features
from ml_dragonfly.htf_features import STAGE32_TIMEFRAME_SPECS, build_htf_dataset
from ml_dragonfly.labeling import (
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.stage32_runner import build_htf_labels, run_htf_backtest


@pytest.fixture(autouse=True)
def _phase2e_hermetic_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Require active pre-collection isolation and block sockets + holdout metadata."""
    assert os.environ.get("DRAGIO_PRECOLLECTION_ISOLATION") == "1", (
        "Phase 2E tests require pre-collection process-level isolation launcher."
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


# ==============================================================================
# Helpers
# ==============================================================================


def _make_v2_bar_frame(
    *,
    start_utc: str,
    n_bars: int,
    freq: str,
    base_price: float = 3000.0,
    spread: float = 0.24,
) -> pd.DataFrame:
    """Build valid normal-hours v2 bar frame with paired provenance and exact flat bars."""
    times = pd.date_range(start_utc, periods=n_bars, freq=freq, tz="UTC")
    delta = pd.Timedelta(freq)
    bo = np.full(n_bars, base_price, dtype=np.float64)
    bh = np.full(n_bars, base_price + 0.10, dtype=np.float64)
    bl = np.full(n_bars, base_price - 0.10, dtype=np.float64)
    bc = np.full(n_bars, base_price, dtype=np.float64)
    # Keep raw_ask_low >= bid_high + spread (exact L == U) so SELL TP is never ambiguous unless crafted
    ao = bo + spread + 0.20
    ah = bh + spread + 0.20
    al = bl + spread + 0.20
    ac = bc + spread + 0.20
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
            "ask_open": ao,
            "ask_high": ah,
            "ask_low": al,
            "ask_close": ac,
            "volume": np.full(n_bars, 100.0, dtype=np.float64),
        }
    )


def _make_single_signal_feat(n_bars: int, signal_idx: int, atr: float = 1.0) -> pd.DataFrame:
    bm = np.ones(n_bars, dtype=bool)
    bm[signal_idx] = False
    return pd.DataFrame(
        {
            "tf_atr_14": np.where(np.arange(n_bars) == signal_idx, atr, 0.0),
            "m5_atr_14": np.where(np.arange(n_bars) == signal_idx, atr, 0.0),
            "bar_masked": bm,
            "spread_gate_pass": np.ones(n_bars, dtype=bool),
            "force_flat": np.zeros(n_bars, dtype=bool),
        }
    )


def _configure_gap_reference_pair(
    *,
    side: str,
    freq: str,
    n_bars: int,
    signal_idx: int,
    atr: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Build two complete reference frames identical except at bar `signal_idx + 2`:
      - Ref 1 stops out at `signal_idx + 2` (STOP_LOSS).
      - Ref 2 survives `signal_idx + 2` and hits definite TAKE_PROFIT at `signal_idx + 3`.
    Removing bar `signal_idx + 2` makes Ref 1 and Ref 2 bit-for-bit identical!
    """
    df_surv = _make_v2_bar_frame(start_utc="2025-06-11T12:00:00Z", n_bars=n_bars, freq=freq, base_price=3000.0)
    # Bar s+3 hits definite TP (for BUY: bid_high >= ~3002.86; for SELL: exact L==U <= ~2997.58)
    tp_bar = signal_idx + 3
    if side == "BUY":
        df_surv.loc[tp_bar, "high"] = 3004.00
        df_surv.loc[tp_bar, "ask_high"] = 3004.44
    else:
        # Exact bar where raw_ask_low >= bid_high + 0.24 so L == U = 2996.24 <= TP (~2997.58)
        df_surv.loc[tp_bar, "open"] = 2996.00
        df_surv.loc[tp_bar, "high"] = 2996.00
        df_surv.loc[tp_bar, "low"] = 2996.00
        df_surv.loc[tp_bar, "close"] = 2996.00
        df_surv.loc[tp_bar, "ask_open"] = 2996.24
        df_surv.loc[tp_bar, "ask_high"] = 2996.24
        df_surv.loc[tp_bar, "ask_low"] = 2996.24
        df_surv.loc[tp_bar, "ask_close"] = 2996.24

    df_stop = df_surv.copy()
    gap_bar = signal_idx + 2
    if side == "BUY":
        # Hits SL (~2999.16) at bar s+2
        df_stop.loc[gap_bar, "low"] = 2997.50
        df_stop.loc[gap_bar, "ask_low"] = 2997.94
    else:
        # Hits SL (~3001.28) at bar s+2
        df_stop.loc[gap_bar, "high"] = 3002.50
        df_stop.loc[gap_bar, "ask_high"] = 3002.94

    feat = _make_single_signal_feat(n_bars, signal_idx, atr=atr)
    return df_stop, df_surv, feat, gap_bar


def _solve_exact_sell_fill_bid_open(target_tp: float, atr: float) -> float:
    """Solve bid_open[fill] in float64 so `(bid_open - 0.02*atr) - 2.40*atr == target_tp` bit-for-bit."""
    slip = 0.02 * atr
    tp_dist = 2.40 * atr
    cand = target_tp + tp_dist + slip
    best = cand
    # Search ±8 ULPs around cand to hit exact IEEE-754 float64 target_tp
    x = cand
    for _ in range(8):
        if (x - slip) - tp_dist == target_tp:
            return x
        x = float(np.nextafter(x, np.inf))
    x = cand
    for _ in range(8):
        if (x - slip) - tp_dist == target_tp:
            return x
        x = float(np.nextafter(x, -np.inf))
    raise AssertionError(f"Exact IEEE-754 TP construction infeasible for target_tp={target_tp!r}, atr={atr!r}")


# ==============================================================================
# Item 1 & Item 2: Holding-period missing whole bar after entry (BUY & SELL, ALL 5 paths)
# ==============================================================================


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_item1_missing_whole_bar_after_entry_m1_all_three_paths(side: str) -> None:
    """REPRO (expected FAIL on current v2): missing whole M1 bar after entry must NOT award definite TP.

    Proves two complete reference paths (one stops at bar s+2, one survives to TP at bar s+3)
    become identical once bar s+2 is removed, yet M1 backtest, M1 scalar labels, and M1 vectorized
    labels all silently skip the gap and award definite TAKE_PROFIT.
    """
    sig = 10
    act_code = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL
    df_stop, df_surv, feat, gap_bar = _configure_gap_reference_pair(side=side, freq="1min", n_bars=80, signal_idx=sig)
    actions = np.full(len(df_stop), LABEL_PERCH, dtype=np.int64)
    actions[sig] = act_code

    # 1. Verify complete reference paths diverge cleanly: Ref 1 -> STOP_LOSS, Ref 2 -> TAKE_PROFIT
    bt_stop = run_real_price_backtest(df_stop, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    bt_surv = run_real_price_backtest(df_surv, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_stop.trade_records[0]["exit_tag"] == "STOP_LOSS"
    assert bt_surv.trade_records[0]["exit_tag"] == "TAKE_PROFIT"

    # 2. Remove bar s+2 from BOTH complete paths and prove remaining inputs are bit-for-bit identical
    g1 = df_stop.drop(index=gap_bar).reset_index(drop=True)
    g2 = df_surv.drop(index=gap_bar).reset_index(drop=True)
    assert g1.equals(g2)
    feat_g = feat.drop(index=gap_bar).reset_index(drop=True)
    act_g = np.delete(actions, gap_bar)

    # 3. Actual M1 backtest, M1 scalar labels, M1 vectorized labels MUST reject the holding-period gap!
    observed: dict[str, Any] = {}
    for name, fn in (
        ("m1_backtest", lambda: run_real_price_backtest(g1, feat_g, act_g, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2").trade_records[0]),
        ("m1_scalar_labels", lambda: build_simulator_labels(g1, feat_g, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2")),
        ("m1_vectorized_labels", lambda: build_simulator_labels(g1, feat_g, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2")),
    ):
        try:
            res = fn()
            if name == "m1_backtest":
                observed[name] = (res["exit_tag"], int(res["exit_bar"]), round(float(res["pnl_r"]), 4))
            else:
                tag = str(res.buy_exit_tags[sig] if side == "BUY" else res.sell_exit_tags[sig])
                lbl = int(res.buy_labels[sig] if side == "BUY" else res.sell_labels[sig])
                net_r = float(res.buy_net_r[sig] if side == "BUY" else res.sell_net_r[sig])
                observed[name] = (tag, lbl, round(net_r, 4))
        except Exception as exc:
            observed[name] = f"RAISED {type(exc).__name__}: {exc}"

    assert all(isinstance(v, str) and v.startswith("RAISED") for v in observed.values()), (
        f"HOLDING-GAP DEFECT REPRODUCED (M1 {side}, missing bar {df_stop['time'].iloc[gap_bar]}): "
        f"paths silently stepped across missing bar and produced definite outcomes: {observed}"
    )


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_item1_missing_whole_bar_after_entry_htf_m15_both_paths(side: str) -> None:
    """REPRO (expected FAIL on current v2): missing whole M15 bar after entry must NOT award definite TP."""
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    sig = 4
    act_code = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL
    df_stop, df_surv, feat, gap_bar = _configure_gap_reference_pair(side=side, freq="15min", n_bars=26, signal_idx=sig)
    actions = np.full(len(df_stop), LABEL_PERCH, dtype=np.int64)
    actions[sig] = act_code

    r_stop = run_htf_backtest(df_stop, feat, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    r_surv = run_htf_backtest(df_surv, feat, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert r_stop[0]["exit_tag"] == "STOP_LOSS"
    assert r_surv[0]["exit_tag"] == "TAKE_PROFIT"

    g1 = df_stop.drop(index=gap_bar).reset_index(drop=True)
    g2 = df_surv.drop(index=gap_bar).reset_index(drop=True)
    assert g1.equals(g2)
    feat_g = feat.drop(index=gap_bar).reset_index(drop=True)
    act_g = np.delete(actions, gap_bar)

    observed: dict[str, Any] = {}
    for name, fn in (
        ("htf_backtest_M15", lambda: run_htf_backtest(g1, feat_g, act_g, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")[0]),
        ("htf_labels_M15", lambda: build_htf_labels(g1, feat_g, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
    ):
        try:
            res = fn()
            if name == "htf_backtest_M15":
                observed[name] = (res["exit_tag"], int(res["exit_bar"]), round(float(res["pnl_r"]), 4))
            else:
                tag = str(res.buy_exit_tags[sig] if side == "BUY" else res.sell_exit_tags[sig])
                lbl = int(res.buy_labels[sig] if side == "BUY" else res.sell_labels[sig])
                net_r = float(res.buy_net_r[sig] if side == "BUY" else res.sell_net_r[sig])
                observed[name] = (tag, lbl, round(net_r, 4))
        except Exception as exc:
            observed[name] = f"RAISED {type(exc).__name__}: {exc}"

    assert all(isinstance(v, str) and v.startswith("RAISED") for v in observed.values()), (
        f"HOLDING-GAP DEFECT REPRODUCED (HTF M15 {side}, missing bar {df_stop['time'].iloc[gap_bar]}): "
        f"paths silently stepped across missing bar and produced definite outcomes: {observed}"
    )


# ==============================================================================
# Item 2: Missing interior M1 minute, duplicate replacement, off-grid replacement, horizon extension
# ==============================================================================


def _build_m1_for_m15_interior_gap(*, side: str) -> tuple[pd.DataFrame, pd.DataFrame, int, int, int]:
    """Build 36 complete M15 bars (540 M1 bars, 10:00Z..18:59Z) where:
      - M15 dec_idx = 16 (14:00..14:15Z), fill_idx = 17 (14:15..14:30Z, M1 idx 255..269).
      - Ref 1 hits SL at 14:20 (M1 idx 260); Ref 2 stays flat at 14:20.
      - Both hit definite TP at 14:25 (M1 idx 265).
      - 14:15 (open) and 14:29 (close) are valid and observed.
    """
    n_m1 = 540
    m1_surv = _make_v2_bar_frame(start_utc="2025-06-11T10:00:00Z", n_bars=n_m1, freq="1min", base_price=3000.0)
    dec_idx = 16
    fill_idx = 17
    fill_m1_start = fill_idx * 15  # 255 = 14:15Z
    m1_1420 = fill_m1_start + 5    # 260 = 14:20Z
    m1_1425 = fill_m1_start + 10   # 265 = 14:25Z
    assert m1_surv["time"].iloc[m1_1420] == pd.Timestamp("2025-06-11T14:20:00Z")
    assert m1_surv["time"].iloc[m1_1425] == pd.Timestamp("2025-06-11T14:25:00Z")

    if side == "BUY":
        m1_surv.loc[m1_1425, "high"] = 3004.00
        m1_surv.loc[m1_1425, "ask_high"] = 3004.44
    else:
        # Make the entire fill bucket's raw_ask_low achieve exact L == U <= TP (~2997.58)
        # Wait: bid_high across the bucket is 3000.10, so raw_ask_low=2996.24 has L=2996.24, U=min(3000.44, 2996.48)=2996.48 <= TP 2997.58 (definite HIT!)
        m1_surv.loc[m1_1425, "low"] = 2996.00
        m1_surv.loc[m1_1425, "ask_low"] = 2996.24

    m1_stop = m1_surv.copy()
    if side == "BUY":
        m1_stop.loc[m1_1420, "low"] = 2997.50
        m1_stop.loc[m1_1420, "ask_low"] = 2997.94
    else:
        m1_stop.loc[m1_1420, "high"] = 3002.50
        m1_stop.loc[m1_1420, "ask_high"] = 3002.94

    return m1_stop, m1_surv, dec_idx, fill_idx, m1_1420


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("corruption", ["missing_1420", "duplicate_1415_replacing_1420", "offgrid_141530_replacing_1420"])
def test_item2_interior_m1_gap_duplicate_and_offgrid_htf_m15(side: str, corruption: str) -> None:
    """REPRO (expected FAIL on current v2): missing 14:20, duplicate 14:15 hiding it (m1_count=15),
    and off-grid 14:15:30 hiding it (15 unique timestamps!) must NOT award definite TP at 14:25.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    m1_stop, m1_surv, dec_idx, fill_idx, m1_1420 = _build_m1_for_m15_interior_gap(side=side)
    act_code = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    # 1. Verify complete M15 reference paths diverge: Ref 1 -> STOP_LOSS, Ref 2 -> TAKE_PROFIT
    tf_stop_full = resample_m1_ohlcv_v2(m1_stop, "15min", 15)
    tf_surv_full = resample_m1_ohlcv_v2(m1_surv, "15min", 15)
    feat = _make_single_signal_feat(len(tf_stop_full), dec_idx, atr=1.0)
    actions = np.full(len(tf_stop_full), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = act_code

    r_stop = run_htf_backtest(tf_stop_full, feat, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    r_surv = run_htf_backtest(tf_surv_full, feat, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert r_stop[0]["exit_tag"] == "STOP_LOSS"
    assert r_surv[0]["exit_tag"] == "TAKE_PROFIT"

    # 2. Apply corruption to BOTH complete M1 streams and prove resulting inputs are identical
    def _corrupt(m1_in: pd.DataFrame) -> pd.DataFrame:
        dropped = m1_in.drop(index=m1_1420).reset_index(drop=True)
        if corruption == "missing_1420":
            return dropped
        if corruption == "duplicate_1415_replacing_1420":
            dup = dropped.iloc[[fill_idx * 15]].copy()  # duplicate 14:15:00Z row
            return pd.concat([dropped, dup], ignore_index=True).sort_values("time").reset_index(drop=True)
        if corruption == "offgrid_141530_replacing_1420":
            off = dropped.iloc[[fill_idx * 15]].copy()
            off["time"] = pd.Timestamp("2025-06-11T14:15:30Z")  # off-grid timestamp inside [14:15, 14:30)
            return pd.concat([dropped, off], ignore_index=True).sort_values("time").reset_index(drop=True)
        raise ValueError(corruption)

    c1 = _corrupt(m1_stop)
    c2 = _corrupt(m1_surv)
    assert c1.equals(c2)

    # 3. Verify against the expected UTC minute grid (NOT just row counts or unique counts!)
    expected_grid = list(pd.date_range("2025-06-11T14:15:00Z", periods=15, freq="1min", tz="UTC"))
    bucket_rows = c1[(c1["time"] >= pd.Timestamp("2025-06-11T14:15:00Z")) & (c1["time"] < pd.Timestamp("2025-06-11T14:30:00Z"))]
    actual_ts = list(bucket_rows["time"])
    assert pd.Timestamp("2025-06-11T14:20:00Z") not in set(actual_ts)
    assert set(actual_ts) != set(expected_grid)
    if corruption == "duplicate_1415_replacing_1420":
        assert len(actual_ts) == 15 and len(set(actual_ts)) == 14
    elif corruption == "offgrid_141530_replacing_1420":
        assert len(actual_ts) == 15 and len(set(actual_ts)) == 15  # 15 UNIQUE timestamps yet 14:20 is missing!

    tf_c = resample_m1_ohlcv_v2(c1, "15min", 15)
    m1_count_obs = int(tf_c["m1_count"].iloc[fill_idx])
    is_partial_obs = bool(tf_c["is_partial"].iloc[fill_idx])

    # 4. Run actual HTF backtest & HTF labels — MUST reject, not award definite TAKE_PROFIT!
    observed: dict[str, Any] = {}
    for name, fn in (
        ("htf_backtest_M15", lambda: run_htf_backtest(tf_c, feat, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")[0]),
        ("htf_labels_M15", lambda: build_htf_labels(tf_c, feat, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")),
    ):
        try:
            res = fn()
            if name == "htf_backtest_M15":
                observed[name] = (res["exit_tag"], int(res["exit_bar"]), round(float(res["pnl_r"]), 4))
            else:
                tag = str(res.buy_exit_tags[dec_idx] if side == "BUY" else res.sell_exit_tags[dec_idx])
                lbl = int(res.buy_labels[dec_idx] if side == "BUY" else res.sell_labels[dec_idx])
                observed[name] = (tag, lbl)
        except Exception as exc:
            observed[name] = f"RAISED {type(exc).__name__}: {exc}"

    assert all(isinstance(v, str) and v.startswith("RAISED") for v in observed.values()), (
        f"INTERIOR-GAP DEFECT REPRODUCED ({corruption}, {side}): "
        f"m1_count={m1_count_obs}, is_partial={is_partial_obs}, outcomes={observed}"
    )


def test_item2_missing_interval_silently_extends_horizon_and_produces_definite_timeout() -> None:
    """REPRO (expected FAIL on current v2): missing 5 bars inside M1 holding window silently extends
    wall-clock holding time from 48m to 53m and emits definite TIME_EXIT.
    """
    sig = 10
    df_full = _make_v2_bar_frame(start_utc="2025-06-11T12:00:00Z", n_bars=120, freq="1min", base_price=3000.0)
    feat_full = _make_single_signal_feat(len(df_full), sig, atr=1.0)
    actions_full = np.full(len(df_full), LABEL_PERCH, dtype=np.int64)
    actions_full[sig] = LABEL_STRIKE_BUY

    bt_full = run_real_price_backtest(df_full, feat_full, actions_full, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_full.trade_records[0]["exit_tag"] == "TIME_EXIT"
    expected_exit_time = df_full["close_time"].iloc[int(bt_full.trade_records[0]["exit_bar"])]
    assert expected_exit_time == pd.Timestamp("2025-06-11T12:59:00Z")  # 12:11 entry + 48m

    # Drop 5 interior bars (indices 20..24) after entry at bar 11
    drop_idxs = list(range(20, 25))
    df_gap = df_full.drop(index=drop_idxs).reset_index(drop=True)
    feat_gap = feat_full.drop(index=drop_idxs).reset_index(drop=True)
    act_gap = np.delete(actions_full, drop_idxs)

    try:
        bt_gap = run_real_price_backtest(df_gap, feat_gap, act_gap, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    except ValueError:
        return  # Fixed behavior: rejected gap inside holding horizon
    obs_rec = bt_gap.trade_records[0]
    obs_exit_time = df_gap["close_time"].iloc[int(obs_rec["exit_bar"])]
    pytest.fail(
        f"HORIZON-EXTENSION DEFECT REPRODUCED: missing 5 bars caused definite exit_tag={obs_rec['exit_tag']!r} "
        f"at wall-clock {obs_exit_time} (expected <= {expected_exit_time}; extended by "
        f"{(obs_exit_time - expected_exit_time).total_seconds()/60:.0f} min across unobserved gap)."
    )


def test_item2_scheduled_break_distinct_control_passes() -> None:
    """Control (expected PASS): scheduled daily break force-flats cleanly before break (no gap jump)
    and rejects unmasked fill attempts directly across the break as 'scheduled session gap'.
    """
    # Build M1 bars from 20:30Z to 20:54Z (daily close 20:55Z EDT = 16:55 EDT) + reopen 22:00Z..22:15Z
    pre = _make_v2_bar_frame(start_utc="2025-06-11T20:30:00Z", n_bars=25, freq="1min", base_price=3000.0)
    post = _make_v2_bar_frame(start_utc="2025-06-11T22:00:00Z", n_bars=15, freq="1min", base_price=3005.0)
    df = pd.concat([pre, post], ignore_index=True)

    # Active trade entered at bar 1 (20:31Z) with min_entry_minutes_before_break=5 force-flats at 20:50Z (bar 20)
    # BEFORE the 20:55Z -> 22:00Z scheduled break!
    from dataclasses import replace

    ecfg = replace(BASELINE_EXIT_CONFIG, min_entry_minutes_before_break=5)
    feat = _make_single_signal_feat(len(df), signal_idx=0, atr=1.0)
    actions = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    actions[0] = LABEL_STRIKE_BUY
    bt = run_real_price_backtest(df, feat, actions, exit_config=ecfg, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt.trades_taken == 1
    assert bt.trade_records[0]["exit_tag"] == "FLAT_BEFORE_BREAK"
    assert df["time"].iloc[int(bt.trade_records[0]["exit_bar"])] == pd.Timestamp("2025-06-11T20:50:00Z")

    # Attempting an unmasked fill directly across 20:55Z -> 22:00Z raises 'scheduled session gap'
    ecfg_no_flat = replace(BASELINE_EXIT_CONFIG, use_flat_before_break=False)
    feat2 = _make_single_signal_feat(len(df), signal_idx=24, atr=1.0)  # 20:54Z -> expected fill 20:55Z (closed!)
    act2 = np.full(len(df), LABEL_PERCH, dtype=np.int64)
    act2[24] = LABEL_STRIKE_BUY
    with pytest.raises(ValueError, match="scheduled session gap"):
        run_real_price_backtest(df, feat2, act2, exit_config=ecfg_no_flat, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")


# ==============================================================================
# Item 3: Ordering Controls (gap after exit, trailing missing minute after earlier TP, same-minute SL+TP)
# ==============================================================================


def test_item3_gap_after_proven_exit_on_complete_earlier_bar_stands() -> None:
    """Control (expected PASS): a missing bar strictly AFTER an exit already proven on a complete
    earlier bar does NOT undo the exit across M1 and HTF M15 paths.
    """
    # (a) M1: signal 10 (12:10), entry 11 (12:11), definite BUY TP on complete bar 12 (12:12),
    #     bar 13 (12:13) REMOVED (strictly after exit at 12:12!).
    sig = 10
    df_full = _make_v2_bar_frame(start_utc="2025-06-11T12:00:00Z", n_bars=80, freq="1min", base_price=3000.0)
    df_full.loc[12, "high"] = 3004.00
    df_full.loc[12, "ask_high"] = 3004.44
    feat_full = _make_single_signal_feat(len(df_full), sig, atr=1.0)
    actions_full = np.full(len(df_full), LABEL_PERCH, dtype=np.int64)
    actions_full[sig] = LABEL_STRIKE_BUY

    df_post_gap = df_full.drop(index=13).reset_index(drop=True)
    feat_post_gap = feat_full.drop(index=13).reset_index(drop=True)
    act_post_gap = np.delete(actions_full, 13)

    bt_full = run_real_price_backtest(df_full, feat_full, actions_full, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    bt_gap = run_real_price_backtest(df_post_gap, feat_post_gap, act_post_gap, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_gap.trade_records[0]["exit_tag"] == "TAKE_PROFIT"
    assert bt_gap.trade_records[0]["pnl_r"] == pytest.approx(bt_full.trade_records[0]["pnl_r"], abs=1e-12)

    lbl_sc = build_simulator_labels(df_post_gap, feat_post_gap, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2")
    lbl_vc = build_simulator_labels(df_post_gap, feat_post_gap, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2")
    assert str(lbl_sc.buy_exit_tags[sig]) == "TAKE_PROFIT" and str(lbl_vc.buy_exit_tags[sig]) == "TAKE_PROFIT"

    # (b) HTF M15: signal 4, entry 5, definite BUY TP on complete bar 6, bar 7 REMOVED!
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    tf_full = _make_v2_bar_frame(start_utc="2025-06-11T12:00:00Z", n_bars=26, freq="15min", base_price=3000.0)
    tf_full.loc[6, "high"] = 3004.00
    tf_full.loc[6, "ask_high"] = 3004.44
    tfeat_full = _make_single_signal_feat(len(tf_full), 4, atr=1.0)
    tact_full = np.full(len(tf_full), LABEL_PERCH, dtype=np.int64)
    tact_full[4] = LABEL_STRIKE_BUY

    tf_gap = tf_full.drop(index=7).reset_index(drop=True)
    tfeat_gap = tfeat_full.drop(index=7).reset_index(drop=True)
    tact_gap = np.delete(tact_full, 7)

    htf_bt = run_htf_backtest(tf_gap, tfeat_gap, tact_gap, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    htf_lbl = build_htf_labels(tf_gap, tfeat_gap, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert htf_bt[0]["exit_tag"] == "TAKE_PROFIT"
    assert str(htf_lbl.buy_exit_tags[4]) == "TAKE_PROFIT"


def test_item3_missing_trailing_minute_after_earlier_tp_distinguishes_evidence_levels() -> None:
    """Control (expected PASS): distinguish ordered M1 evidence vs contiguous-prefix coverage vs
    aggregate-only M15 bar when trailing minute 14:29 is missing after visible BUY TP at 14:19,
    plus same-minute SL+TP conservative priority control.
    """
    n_m1 = 540
    m1 = _make_v2_bar_frame(start_utc="2025-06-11T10:00:00Z", n_bars=n_m1, freq="1min", base_price=3000.0)
    fill_start = 17 * 15       # 255 = 14:15Z (valid open)
    m1_1419 = fill_start + 4   # 259 = 14:19Z (clean BUY TP, bid_low strictly > SL)
    m1_1429 = fill_start + 14  # 269 = 14:29Z (trailing minute to drop)
    assert m1["time"].iloc[m1_1419] == pd.Timestamp("2025-06-11T14:19:00Z")
    assert m1["time"].iloc[m1_1429] == pd.Timestamp("2025-06-11T14:29:00Z")

    m1.loc[m1_1419, "high"] = 3004.00
    m1.loc[m1_1419, "ask_high"] = 3004.44
    m1_drop_1429 = m1.drop(index=m1_1429).reset_index(drop=True)

    # 1. Ordered M1 evidence (complete contiguous M1 bars 14:15..14:19 before missing 14:29):
    #    BUY enters at 14:15 (signal at 14:14 = idx 254), exits TAKE_PROFIT at 14:19 (idx 259); 14:29 never reached!
    feat_m1 = _make_single_signal_feat(len(m1_drop_1429), signal_idx=fill_start - 1, atr=1.0)
    act_m1 = np.full(len(m1_drop_1429), LABEL_PERCH, dtype=np.int64)
    act_m1[fill_start - 1] = LABEL_STRIKE_BUY
    bt_m1 = run_real_price_backtest(m1_drop_1429, feat_m1, act_m1, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_m1.trade_records[0]["exit_tag"] == "TAKE_PROFIT"
    assert m1_drop_1429["time"].iloc[int(bt_m1.trade_records[0]["exit_bar"])] == pd.Timestamp("2025-06-11T14:19:00Z")

    # 2. Contiguous-prefix coverage check on M15 bucket [14:15..14:29):
    #    [14:15..14:28] has 14 consecutive on-grid minutes with ZERO gaps before missing 14:29,
    #    and bid_low across [14:15..14:28] > SL, so the visible TP in [14:15..14:28] precedes 14:29.
    b_rows = m1_drop_1429[(m1_drop_1429["time"] >= pd.Timestamp("2025-06-11T14:15:00Z")) & (m1_drop_1429["time"] < pd.Timestamp("2025-06-11T14:30:00Z"))]
    prefix_expected = list(pd.date_range("2025-06-11T14:15:00Z", periods=14, freq="1min", tz="UTC"))
    assert list(b_rows["time"]) == prefix_expected  # contiguous prefix intact; only trailing 14:29 missing!

    # 3. Contrast with aggregate-only M15 bar: if 14:20 is missing instead of 14:29 (with TP at 14:25),
    #    aggregate OHLC, m1_count=14, is_partial=True, and open_quote_time=14:15Z are IDENTICAL;
    #    only contiguous-prefix / M1 timestamps distinguish safe trailing 14:29 from unsafe interior 14:20!
    m1_int = _make_v2_bar_frame(start_utc="2025-06-11T10:00:00Z", n_bars=n_m1, freq="1min", base_price=3000.0)
    m1_int.loc[fill_start + 10, "high"] = 3004.00  # 14:25 TP
    m1_int.loc[fill_start + 10, "ask_high"] = 3004.44
    m1_drop_1420 = m1_int.drop(index=fill_start + 5).reset_index(drop=True)
    tf_trail = resample_m1_ohlcv_v2(m1_drop_1429, "15min", 15).iloc[17]
    tf_inter = resample_m1_ohlcv_v2(m1_drop_1420, "15min", 15).iloc[17]
    for col in ("open", "high", "low", "close", "ask_open", "ask_high", "ask_low", "ask_close", "m1_count", "is_partial", "open_quote_time"):
        assert tf_trail[col] == tf_inter[col]

    # 4. Same-minute SL + TP inside 14:19: M1 high/low does NOT establish intra-minute order;
    #    existing conservative SL-first priority MUST resolve as STOP_LOSS (not TAKE_PROFIT)!
    m1_both = m1_drop_1429.copy()
    m1_both.loc[m1_1419, "low"] = 2997.50  # SL also breached inside 14:19!
    m1_both.loc[m1_1419, "ask_low"] = 2997.94
    bt_both = run_real_price_backtest(m1_both, feat_m1, act_m1, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_both.trade_records[0]["exit_tag"] == "STOP_LOSS"


# ==============================================================================
# Item 4: SELL Bounds Precision (`nextafter(U, -inf)`, `U`, `nextafter(U, +inf)`)
# ==============================================================================


def test_item4_helper_sell_bounds_sub_epsilon_positive_interval_passes() -> None:
    """Helper control (expected PASS): sub-epsilon positive interval (0 < U - L <= 1e-12)
    raises AmbiguousTargetError at nextafter(U, -inf) and hits at U and nextafter(U, +inf).
    """
    L = 100.34 - 5e-13
    U = 100.34
    below_u = float(np.nextafter(U, -np.inf))
    above_u = float(np.nextafter(U, np.inf))
    assert L <= below_u < U < above_u
    assert 0.0 < (U - L) <= 1e-12

    # Scalar helper
    with pytest.raises(AmbiguousTargetError):
        evaluate_v2_sell_tp_bound(tp=below_u, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0)
    assert evaluate_v2_sell_tp_bound(tp=U, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0) == "HIT"
    assert evaluate_v2_sell_tp_bound(tp=above_u, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0) == "HIT"

    # Vectorized helper
    with pytest.raises(AmbiguousTargetError):
        evaluate_v2_sell_tp_bounds_vectorized(
            tp=np.array([below_u]), lower_bound=np.array([L]), upper_bound=np.array([U]),
            intrabar_status=np.array(["floor_bounded"], dtype=object),
            bar_indices=np.array([0]), signal_indices=np.array([0]), bar_times=None, path="helper_vec",
        )
    assert evaluate_v2_sell_tp_bounds_vectorized(
        tp=np.array([U, above_u]), lower_bound=np.array([L, L]), upper_bound=np.array([U, U]),
        intrabar_status=np.array(["floor_bounded", "floor_bounded"], dtype=object),
        bar_indices=np.array([0, 0]), signal_indices=np.array([0, 0]), bar_times=None, path="helper_vec",
    ).tolist() == [True, True]


def test_item4_helper_sell_bounds_ordinary_interval_nextafter_below_u() -> None:
    """REPRO (expected FAIL on current v2): ordinary positive interval (L=100.24, U=100.34)
    with TP = nextafter(U, -inf) must be AMBIGUOUS, not rounded into a guaranteed HIT.
    """
    L = 100.24
    U = 100.34
    below_u = float(np.nextafter(U, -np.inf))
    above_u = float(np.nextafter(U, np.inf))
    assert L <= below_u < U < above_u

    assert evaluate_v2_sell_tp_bound(tp=U, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0) == "HIT"
    assert evaluate_v2_sell_tp_bound(tp=above_u, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0) == "HIT"

    # Expect AmbiguousTargetError for strictly below U in BOTH scalar and vectorized helpers
    obs_below: dict[str, str] = {}
    try:
        obs_below["scalar"] = evaluate_v2_sell_tp_bound(
            tp=below_u, lower_bound=L, upper_bound=U, intrabar_status="floor_bounded", path="helper", bar_idx=0
        )
    except AmbiguousTargetError:
        obs_below["scalar"] = "AMBIGUOUS"
    try:
        vec_hit = bool(
            evaluate_v2_sell_tp_bounds_vectorized(
                tp=np.array([below_u]), lower_bound=np.array([L]), upper_bound=np.array([U]),
                intrabar_status=np.array(["floor_bounded"], dtype=object),
                bar_indices=np.array([0]), signal_indices=np.array([0]), bar_times=None, path="helper_vec",
            )[0]
        )
        obs_below["vectorized"] = "HIT" if vec_hit else "NO_HIT"
    except AmbiguousTargetError:
        obs_below["vectorized"] = "AMBIGUOUS"

    assert obs_below == {"scalar": "AMBIGUOUS", "vectorized": "AMBIGUOUS"}, (
        f"HELPER PRECISION DEFECT REPRODUCED (ordinary interval L={L}, U={U}, nextafter(U,-inf)={below_u!r}): {obs_below}"
    )


def test_item4_positive_width_interval_must_not_expose_finite_ask_low_or_exact_status() -> None:
    """REPRO (expected FAIL on current v2): sub-epsilon positive interval (0 < U - L <= 1e-12)
    must NOT expose a finite scalar ask_low or an *_exact status in apply_cost_floor_v2.
    """
    raw_lo = 100.34 - 5e-13  # bid_high + 0.24 = 100.10 + 0.24 = 100.34 -> L = 100.34 - 5e-13, U = 100.34
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T14:15:00Z"], utc=True),
            "close_time": pd.to_datetime(["2025-06-11T14:30:00Z"], utc=True),
            "open": [100.00], "high": [100.10], "low": [100.00], "close": [100.00],
            "ask_open": [100.40], "ask_high": [100.40], "ask_low": [raw_lo], "ask_close": [100.40],
            "volume": [100.0],
        }
    )
    priced = apply_cost_floor_v2(df, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    L = float(priced["ask_low_lower"].iloc[0])
    U = float(priced["ask_low_upper"].iloc[0])
    scalar_al = float(priced["ask_low"].iloc[0])
    status = str(priced["intrabar_ask_status"].iloc[0])

    assert 0.0 < (U - L) <= 1e-12
    assert np.isnan(scalar_al) and not status.endswith("_exact"), (
        f"PRECISION METADATA DEFECT REPRODUCED: positive-width interval (U-L={U-L:.3e}) exposed "
        f"finite scalar ask_low={scalar_al!r} and status={status!r}!"
    )


@pytest.mark.parametrize("interval_kind", ["sub_epsilon", "ordinary"])
def test_item4_end_to_end_all_five_paths_nextafter_bounds(interval_kind: str) -> None:
    """End-to-end 5-path precision test at exact IEEE-754 `nextafter(U, -inf)`, `U`, and `nextafter(U, +inf)`.
      - `sub_epsilon`: expected PASS across all 5 paths (proving internal consumers use (L, U), not scalar ask_low).
      - `ordinary`: expected FAIL at `nextafter(U, -inf)` (reproducing `tp >= U - eps` rounding into HIT).
    """
    if interval_kind == "sub_epsilon":
        bar = {
            "open": 100.00, "high": 100.10, "low": 100.00, "close": 100.00,
            "ask_open": 100.40, "ask_high": 100.40, "ask_low": 100.34 - 5e-13, "ask_close": 100.40,
        }
    else:
        bar = {
            "open": 100.00, "high": 100.10, "low": 100.00, "close": 100.00,
            "ask_open": 100.40, "ask_high": 100.40, "ask_low": 100.20, "ask_close": 100.40,
        }

    # Read exact IEEE-754 L and U produced by apply_cost_floor_v2 (note: 100.10 + 0.24 != 100.34 in binary float64!)
    probe_df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T14:15:00Z"], utc=True),
            "close_time": pd.to_datetime(["2025-06-11T14:30:00Z"], utc=True),
            **{k: [v] for k, v in bar.items()},
            "volume": [100.0],
        }
    )
    probe_priced = apply_cost_floor_v2(probe_df, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    L_exp = float(probe_priced["ask_low_lower"].iloc[0])
    U_exp = float(probe_priced["ask_low_upper"].iloc[0])
    if interval_kind == "sub_epsilon":
        assert 0.0 < (U_exp - L_exp) <= 1e-12
    else:
        assert (U_exp - L_exp) > 0.05

    below_u = float(np.nextafter(U_exp, -np.inf))
    above_u = float(np.nextafter(U_exp, np.inf))
    assert L_exp <= below_u < U_exp < above_u

    atr = 1.50
    spec_m15 = STAGE32_TIMEFRAME_SPECS["M15"]

    def _run_five_for_tp(target_tp: float) -> dict[str, str]:
        fill_bo = _solve_exact_sell_fill_bid_open(target_tp, atr)
        assert (fill_bo - 0.02 * atr) - 2.40 * atr == target_tp

        def _make_series(freq: str, n: int, sig: int) -> tuple[pd.DataFrame, pd.DataFrame]:
            df = _make_v2_bar_frame(start_utc="2025-06-11T12:00:00Z", n_bars=n, freq=freq, base_price=102.00)
            f_i, c_i = sig + 1, sig + 2
            df.loc[f_i, ["open", "high", "low", "close"]] = [fill_bo, fill_bo + 0.10, 102.00, 102.00]
            df.loc[f_i, ["ask_open", "ask_high", "ask_low", "ask_close"]] = [fill_bo + 0.24, fill_bo + 0.34, 102.24, 102.24]
            for k, v in bar.items():
                df.loc[c_i, k] = v
            return df, _make_single_signal_feat(n, sig, atr=atr)

        m1_df, m1_feat = _make_series("1min", 80, 10)
        m1_act = np.full(80, LABEL_PERCH, dtype=np.int64)
        m1_act[10] = LABEL_STRIKE_SELL
        m15_df, m15_feat = _make_series("15min", 26, 4)
        m15_act = np.full(26, LABEL_PERCH, dtype=np.int64)
        m15_act[4] = LABEL_STRIKE_SELL

        out: dict[str, str] = {}
        for name, fn in (
            ("m1_bt", lambda: run_real_price_backtest(m1_df, m1_feat, m1_act, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2").trade_records[0]["exit_tag"]),
            ("m1_sc", lambda: str(build_simulator_labels(m1_df, m1_feat, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2").sell_exit_tags[10])),
            ("m1_vec", lambda: str(build_simulator_labels(m1_df, m1_feat, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2").sell_exit_tags[10])),
            ("htf_bt", lambda: run_htf_backtest(m15_df, m15_feat, m15_act, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")[0]["exit_tag"]),
            ("htf_lbl", lambda: str(build_htf_labels(m15_df, m15_feat, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2").sell_exit_tags[4])),
        ):
            try:
                out[name] = fn()
            except AmbiguousTargetError:
                out[name] = "AMBIGUOUS"
        return out

    # U and nextafter(U, +inf) MUST be definite TAKE_PROFIT on all 5 paths
    assert _run_five_for_tp(U_exp) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}
    assert _run_five_for_tp(above_u) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # nextafter(U, -inf) MUST be AMBIGUOUS on all 5 paths
    res_below = _run_five_for_tp(below_u)
    assert res_below == {k: "AMBIGUOUS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}, (
        f"END-TO-END PRECISION DEFECT ({interval_kind}, TP=nextafter(U,-inf)={below_u!r}, U={U_exp!r}): {res_below}"
    )


# ==============================================================================
# Item 5: Restore full unmasked 200-bar M1 regression (scalar + vectorized separately)
# ==============================================================================


def _make_original_200_bar_m1_session() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact original 200-bar synthetic M1 session from Phase 2A/2B (`start=12:44Z`, `n=200`)."""
    n_m1_bars = 200
    times = pd.date_range("2025-06-11T12:44:00Z", periods=n_m1_bars, freq="1min", tz="UTC")
    idx = np.arange(n_m1_bars, dtype=np.float64)
    base = 3000.0 + 3.0 * np.sin(idx * 0.07) + 0.5 * np.cos(idx * 0.23)
    bo = base.copy()
    bc = np.roll(base, -1)
    bc[-1] = base[-1] + 0.20
    bh = np.maximum(bo, bc) + 1.20
    bl = np.minimum(bo, bc) - 1.20
    df = pd.DataFrame(
        {
            "time": times, "open": bo, "high": bh, "low": bl, "close": bc,
            "ask_open": bo + 0.24, "ask_high": bh + 1.10, "ask_low": bl + 0.24, "ask_close": bc + 0.24,
            "volume": np.full(n_m1_bars, 150.0, dtype=np.float64),
        }
    )
    feat = compute_tsdn_features(df, cost_config=CostConfig(cost_multiplier=1.0))
    return df, feat


def test_item5_full_200_bar_m1_scalar_ambiguity_decision18_fill19_bar65() -> None:
    """Restored full unmasked 200-bar M1 scalar regression (expected PASS):
    verifies AmbiguousTargetError at decision 18 (13:02Z), fill 19 (13:03Z), bar 65 (13:49Z).
    """
    m1_df, feat_df = _make_original_200_bar_m1_session()
    with pytest.raises(AmbiguousTargetError) as exc_info:
        build_simulator_labels(
            m1_df, feat_df, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2",
        )
    e = exc_info.value
    assert e.path == "m1_scalar_labels"
    assert e.bar_idx == 65
    assert e.decision_time == pd.Timestamp("2025-06-11T13:02:00Z")  # bar 18
    assert e.fill_time == pd.Timestamp("2025-06-11T13:03:00Z")      # bar 19
    assert e.bar_time == pd.Timestamp("2025-06-11T13:49:00Z")       # bar 65
    assert e.lower_bound == pytest.approx(2995.62087702, abs=1e-6)
    assert e.upper_bound == pytest.approx(2995.86087702, abs=1e-6)
    assert e.tp == pytest.approx(2995.70802204, abs=1e-6)
    print(f"\n[Item 5 Scalar 200-bar] {e}")


def test_item5_full_200_bar_m1_vectorized_ambiguity_reported_separately() -> None:
    """Full unmasked 200-bar M1 vectorized run (expected PASS): step-major traversal stops at
    its first ambiguous (decision, bar) pair, reported separately from scalar traversal order.
    """
    m1_df, feat_df = _make_original_200_bar_m1_session()
    with pytest.raises(AmbiguousTargetError) as exc_info:
        build_simulator_labels(
            m1_df, feat_df, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2",
        )
    e = exc_info.value
    assert e.path == "m1_vectorized_labels"
    assert e.lower_bound <= e.tp < e.upper_bound
    print(f"\n[Item 5 Vectorized 200-bar] {e}")
