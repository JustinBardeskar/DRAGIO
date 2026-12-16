"""Phase 2A — Isolated F10 Synthetic Reproduction Tests (NO production edits, NO real data).

Reproduces the intra-bar future-spread defect in `ml_dragonfly.cost_model.apply_cost_floor`
across:
  1. Direct `apply_cost_floor` at 1.0x during normal NY hours (closing spread 0.24 vs 0.90).
  2. Complementary raw `ask_open` sensitivity test (changing ONLY raw `ask_open` above floor).
  3. Below-floor control (opening & closing spread 0.16 < 0.24 floor).
  4. `recorded_spread` branch test (verified provenance: closing spread saved by `apply_cost_floor`).
  5. HTF M15 label simulator (`build_htf_labels`) and executable backtester (`run_htf_backtest`), BUY & SELL.
  6. M1 label simulator (`build_simulator_labels`) and executable backtester (`run_real_price_backtest`), BUY & SELL.

Expected failures demonstrating F10 are NOT marked `xfail` and expected values are NOT weakened.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import ml_dragonfly.backtester as backtester_mod
import ml_dragonfly.holdout_guard as holdout_guard_mod
import ml_dragonfly.labeling as labeling_mod
import ml_dragonfly.stage32_runner as stage32_mod
from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.cost_model import CostConfig, apply_cost_floor
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_tsdn_features
from ml_dragonfly.htf_features import B_SHALLOW_HTF_FEATURES, STAGE32_TIMEFRAME_SPECS, build_htf_dataset
from ml_dragonfly.labeling import (
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.stage32_runner import build_htf_labels, run_htf_backtest


@pytest.fixture(autouse=True)
def _strict_hermetic_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Enforce zero credentials, zero network (even localhost), and zero access to real data/holdout files."""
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
        raise RuntimeError(f"All network sockets blocked in isolated F10 test: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _deny_all_sockets)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny_all_sockets)
    # Prevent holdout_guard from even touching real `data/holdout.json`
    monkeypatch.setattr(holdout_guard_mod, "DEFAULT_HOLDOUT_META_PATH", tmp_path / "nonexistent_holdout.json")
    monkeypatch.chdir(tmp_path)


def _assert_valid_ohlc(df: pd.DataFrame) -> None:
    assert (df["high"] >= df["open"]).all() and (df["high"] >= df["close"]).all()
    assert (df["low"] <= df["open"]).all() and (df["low"] <= df["close"]).all()
    assert (df["ask_high"] >= df["ask_open"]).all() and (df["ask_high"] >= df["ask_close"]).all()
    assert (df["ask_low"] <= df["ask_open"]).all() and (df["ask_low"] <= df["ask_close"]).all()
    assert (df["ask_open"] >= df["open"]).all() and (df["ask_close"] >= df["close"]).all()
    assert (df["ask_high"] >= df["high"]).all() and (df["ask_low"] >= df["low"]).all()


def _make_two_bar_normal_frame(
    *,
    fill_open_spread: float = 0.24,
    fill_close_spread: float = 0.24,
    include_recorded_spread: float | None = None,
) -> pd.DataFrame:
    """Two normal-hours M15 bars on Wed 2025-06-11 (14:00Z & 14:15Z = 10:00 & 10:15 EDT)."""
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T14:00:00Z", "2025-06-11T14:15:00Z"], utc=True),
            "open": [2999.00, 3000.00],
            "high": [3002.00, 3005.00],
            "low": [2997.00, 2995.00],
            "close": [3000.00, 3001.00],
            "ask_open": [2999.24, 3000.00 + fill_open_spread],
            "ask_high": [3002.24, 3006.50],  # strictly encloses 3000.00+0.80 and 3001.00+0.90
            "ask_low": [2997.24, 2995.16],   # strictly encloses 2995.16..3001.90
            "ask_close": [3000.24, 3001.00 + fill_close_spread],
            "volume": [100.0, 120.0],
        }
    )
    if include_recorded_spread is not None:
        df["recorded_spread"] = [0.24, include_recorded_spread]
    _assert_valid_ohlc(df)
    return df


def _make_synthetic_m1_session(
    *,
    start_utc: str = "2025-06-11T08:00:00Z",
    n_m1_bars: int = 750,
    perturb_m1_idx: int | None = None,
    perturb_ask_close_spread: float = 0.24,
) -> pd.DataFrame:
    """Deterministic normal-hours synthetic M1 Bid/Ask session (Wed 2025-06-11 08:00Z..20:29Z = 04:00..16:29 EDT).

    All bars have realistic ATR (~2.0-4.0 on M15, ~1.5 on M5) so spread/ATR << 0.22 passes spread gate.
    """
    times = pd.date_range(start_utc, periods=n_m1_bars, freq="1min", tz="UTC")
    idx = np.arange(n_m1_bars, dtype=np.float64)
    # Deterministic gentle oscillation with ~0.60 M1 range -> ~2.5 M5 ATR, ~4.0 M15 ATR
    base = 3000.0 + 3.0 * np.sin(idx * 0.07) + 0.5 * np.cos(idx * 0.23)
    bid_open = base.copy()
    bid_close = np.roll(base, -1)
    bid_close[-1] = base[-1] + 0.20
    bid_high = np.maximum(bid_open, bid_close) + 1.20
    bid_low = np.minimum(bid_open, bid_close) - 1.20

    ask_open = bid_open + 0.24
    ask_close = bid_close + 0.24
    # Ask high strictly encloses both 0.24 and 0.90 closing spreads without changing across A vs B
    ask_high = bid_high + 1.10
    ask_low = bid_low + 0.24

    if perturb_m1_idx is not None:
        ask_close[perturb_m1_idx] = bid_close[perturb_m1_idx] + perturb_ask_close_spread

    df = pd.DataFrame(
        {
            "time": times,
            "open": bid_open,
            "high": bid_high,
            "low": bid_low,
            "close": bid_close,
            "ask_open": ask_open,
            "ask_high": ask_high,
            "ask_low": ask_low,
            "ask_close": ask_close,
            "volume": np.full(n_m1_bars, 150.0, dtype=np.float64),
        }
    )
    _assert_valid_ohlc(df)
    return df


# --- Item 4: Focused failing regression test on `apply_cost_floor` ---


def test_f10_apply_cost_floor_ask_open_must_not_depend_on_future_ask_close() -> None:
    """F10 REPRO (expected FAIL): changing ONLY fill-bar ask_close (0.24 -> 0.90) must NOT move ask_open."""
    df_a = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_b = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.90)
    assert "recorded_spread" not in df_a.columns and "recorded_spread" not in df_b.columns

    cfg_1x = CostConfig(cost_multiplier=1.0)
    priced_a = apply_cost_floor(df_a, cfg_1x)
    priced_b = apply_cost_floor(df_b, cfg_1x)

    ao_a = float(priced_a["ask_open"].iloc[1])
    ao_b = float(priced_b["ask_open"].iloc[1])
    diff = ao_b - ao_a

    assert ao_a == pytest.approx(3000.24, abs=1e-9), f"Baseline floored ask_open mismatch: {ao_a}"
    assert ao_b == pytest.approx(3000.24, abs=1e-9), (
        f"F10 REPRODUCED: 14:15 ask_open shifted by {diff:+.6f} "
        f"(A={ao_a:.6f} vs B={ao_b:.6f}) when ONLY 14:30 ask_close spread changed 0.24 -> 0.90"
    )


# --- Item 5: Complementary raw ask_open, below-floor control, and recorded_spread branch ---


def test_f10_apply_cost_floor_ask_open_must_respond_to_opening_spread_above_floor() -> None:
    """Complementary test (expected FAIL): changing ONLY raw ask_open above floor must move priced ask_open."""
    df_base = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_wide_open = _make_two_bar_normal_frame(fill_open_spread=0.80, fill_close_spread=0.24)

    cfg_1x = CostConfig(cost_multiplier=1.0)
    priced_base = apply_cost_floor(df_base, cfg_1x)
    priced_wide = apply_cost_floor(df_wide_open, cfg_1x)

    ao_base = float(priced_base["ask_open"].iloc[1])
    ao_wide = float(priced_wide["ask_open"].iloc[1])
    assert ao_base == pytest.approx(3000.24, abs=1e-9)
    assert ao_wide == pytest.approx(3000.80, abs=1e-9), (
        f"Opening quote ignored: expected 3000.80 when raw ask_open=3000.80 (>0.24 floor), "
        f"got {ao_wide:.6f} (delta={ao_wide - 3000.80:+.6f})"
    )


def test_f10_apply_cost_floor_below_floor_control() -> None:
    """Control (expected PASS): when both open & close spreads are 0.16 (< 0.24 floor), floor applies."""
    df_below = _make_two_bar_normal_frame(fill_open_spread=0.16, fill_close_spread=0.16)
    priced = apply_cost_floor(df_below, CostConfig(cost_multiplier=1.0))

    assert float(priced["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(priced["ask_close"].iloc[1]) == pytest.approx(3001.24, abs=1e-9)
    assert float(priced["effective_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)


def test_f10_apply_cost_floor_recorded_spread_branch_does_not_override_ask_open() -> None:
    """`recorded_spread` branch (expected FAIL): closing-derived recorded_spread=0.90 overwrites raw ask_open=3000.24."""
    df_rec = _make_two_bar_normal_frame(
        fill_open_spread=0.24,
        fill_close_spread=0.24,
        include_recorded_spread=0.90,
    )
    priced = apply_cost_floor(df_rec, CostConfig(cost_multiplier=1.0))
    ao = float(priced["ask_open"].iloc[1])
    assert ao == pytest.approx(3000.24, abs=1e-9), (
        f"F10 REPRODUCED via recorded_spread branch: closing recorded_spread=0.90 overwrote "
        f"ask_open to {ao:.6f} (expected 3000.24, delta={ao - 3000.24:+.6f})"
    )


# --- Item 6: Reproduce through actual HTF (M15) label & backtest paths ---


def _build_m15_pair_for_1415_fill() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Build paired synthetic M15 datasets identical except for 14:29->14:30Z M1 ask_close on fill bar 25.

    Start 08:00Z:
      - M15 bar 24 = 14:00Z..14:15Z (decision bar, M1 indices 360..374)
      - M15 bar 25 = 14:15Z..14:30Z (fill bar, M1 indices 375..389; bar 389 closes at 14:30Z)
    """
    m1_a = _make_synthetic_m1_session(start_utc="2025-06-11T08:00:00Z", n_m1_bars=750, perturb_m1_idx=389, perturb_ask_close_spread=0.24)
    m1_b = _make_synthetic_m1_session(start_utc="2025-06-11T08:00:00Z", n_m1_bars=750, perturb_m1_idx=389, perturb_ask_close_spread=0.90)

    tf_a, feat_a = build_htf_dataset(m1_a, "M15", cost_config_1x=CostConfig(cost_multiplier=1.0))
    tf_b, feat_b = build_htf_dataset(m1_b, "M15", cost_config_1x=CostConfig(cost_multiplier=1.0))

    dec_idx = 24
    assert tf_a["time"].iloc[dec_idx] == pd.Timestamp("2025-06-11T14:00:00Z")
    assert tf_a["time"].iloc[dec_idx + 1] == pd.Timestamp("2025-06-11T14:15:00Z")
    assert tf_a["close_time"].iloc[dec_idx + 1] == pd.Timestamp("2025-06-11T14:30:00Z")

    # Decision-bar features, ATR, and eligibility MUST be identical (decision bar unaffected)
    assert bool(feat_a["bar_masked"].iloc[dec_idx]) is False and bool(feat_b["bar_masked"].iloc[dec_idx]) is False
    assert bool(feat_a["spread_gate_pass"].iloc[dec_idx]) is True and bool(feat_b["spread_gate_pass"].iloc[dec_idx]) is True
    assert float(feat_a["tf_atr_14"].iloc[dec_idx]) == pytest.approx(float(feat_b["tf_atr_14"].iloc[dec_idx]), abs=1e-12)
    assert float(feat_a["m5_atr_14"].iloc[dec_idx]) == pytest.approx(float(feat_b["m5_atr_14"].iloc[dec_idx]), abs=1e-12)
    np.testing.assert_allclose(
        feat_a[B_SHALLOW_HTF_FEATURES].iloc[dec_idx].to_numpy(dtype=np.float64),
        feat_b[B_SHALLOW_HTF_FEATURES].iloc[dec_idx].to_numpy(dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )
    # Raw opening quotes on fill bar 25 are identical; only closing ask_close differs by 0.66
    assert float(tf_a["open"].iloc[dec_idx + 1]) == pytest.approx(float(tf_b["open"].iloc[dec_idx + 1]), abs=1e-12)
    assert float(tf_a["ask_open"].iloc[dec_idx + 1]) == pytest.approx(float(tf_b["ask_open"].iloc[dec_idx + 1]), abs=1e-12)
    assert float(tf_b["ask_close"].iloc[dec_idx + 1] - tf_a["ask_close"].iloc[dec_idx + 1]) == pytest.approx(0.66, abs=1e-9)
    return tf_a, feat_a, tf_b, feat_b, dec_idx


def test_f10_htf_m15_backtest_buy_entry_captured_from_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTF M15 backtest BUY (expected FAIL): captures real TradeExitState passed to step_trade_exit."""
    tf_a, feat_a, tf_b, feat_b, dec_idx = _build_m15_pair_for_1415_fill()
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    actions = np.full(len(tf_a), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_BUY

    real_step = stage32_mod.step_trade_exit
    captured: list[Any] = []

    def _spy_step(state, bar, **kwargs):
        if state.bars_held == 0:
            captured.append(state)
        return real_step(state, bar, **kwargs)

    monkeypatch.setattr(stage32_mod, "step_trade_exit", _spy_step)

    recs_a = run_htf_backtest(tf_a, feat_a, actions, spec, cost_config=CostConfig(cost_multiplier=1.0))
    recs_b = run_htf_backtest(tf_b, feat_b, actions, spec, cost_config=CostConfig(cost_multiplier=1.0))

    assert len(recs_a) == 1 and len(recs_b) == 1, "Expected 1 BUY trade in each backtest"
    assert len(captured) == 2
    st_a, st_b = captured[0], captured[1]

    assert st_a.risk_dist == pytest.approx(st_b.risk_dist, abs=1e-9)
    diff = st_b.entry_price - st_a.entry_price
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9), (
        f"F10 REPRODUCED in HTF M15 run_htf_backtest BUY: entry_price shifted by {diff:+.6f} "
        f"(A={st_a.entry_price:.6f} vs B={st_b.entry_price:.6f}), "
        f"SL shifted by {st_b.initial_stop_loss - st_a.initial_stop_loss:+.6f}, "
        f"TP shifted by {st_b.take_profit - st_a.take_profit:+.6f}"
    )
    assert st_b.initial_stop_loss == pytest.approx(st_a.initial_stop_loss, abs=1e-9)
    assert st_b.take_profit == pytest.approx(st_a.take_profit, abs=1e-9)


def test_f10_htf_m15_backtest_sell_opening_bid_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTF M15 backtest SELL (expected PASS): SELL opens on bid_open - slip, invariant to 14:30 ask_close."""
    tf_a, feat_a, tf_b, feat_b, dec_idx = _build_m15_pair_for_1415_fill()
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    actions = np.full(len(tf_a), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_SELL

    real_step = stage32_mod.step_trade_exit
    captured: list[Any] = []

    def _spy_step(state, bar, **kwargs):
        if state.bars_held == 0:
            captured.append(state)
        return real_step(state, bar, **kwargs)

    monkeypatch.setattr(stage32_mod, "step_trade_exit", _spy_step)

    recs_a = run_htf_backtest(tf_a, feat_a, actions, spec, cost_config=CostConfig(cost_multiplier=1.0))
    recs_b = run_htf_backtest(tf_b, feat_b, actions, spec, cost_config=CostConfig(cost_multiplier=1.0))

    assert len(recs_a) == 1 and len(recs_b) == 1
    assert len(captured) == 2
    st_a, st_b = captured[0], captured[1]
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9)
    assert st_b.initial_stop_loss == pytest.approx(st_a.initial_stop_loss, abs=1e-9)
    assert st_b.take_profit == pytest.approx(st_a.take_profit, abs=1e-9)
    assert st_b.risk_dist == pytest.approx(st_a.risk_dist, abs=1e-9)


def test_f10_htf_m15_label_simulator_buy_ask_open_input_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTF M15 build_htf_labels (expected FAIL): captures exact ask_open/bid_open passed to _simulate_htf_side_vectorized."""
    tf_a, feat_a, tf_b, feat_b, dec_idx = _build_m15_pair_for_1415_fill()
    spec = STAGE32_TIMEFRAME_SPECS["M15"]

    real_vec = stage32_mod._simulate_htf_side_vectorized
    seen_buy: list[dict[str, float]] = []
    seen_sell: list[dict[str, float]] = []

    def _spy_vec(**kwargs):
        v_idx = kwargs["valid_indices"]
        assert dec_idx in v_idx, "Decision bar 24 must be valid/eligible in build_htf_labels"
        fill_i = dec_idx + 1
        rec = {
            "ask_open_fill": float(kwargs["ask_open"][fill_i]),
            "bid_open_fill": float(kwargs["bid_open"][fill_i]),
            "sl_tp_atr": float(kwargs["sl_tp_atr"][dec_idx]),
            "slip_atr": float(kwargs["slip_atr"][dec_idx]),
        }
        if kwargs["side"] == "BUY":
            seen_buy.append(rec)
        else:
            seen_sell.append(rec)
        return real_vec(**kwargs)

    monkeypatch.setattr(stage32_mod, "_simulate_htf_side_vectorized", _spy_vec)

    lbl_a = build_htf_labels(tf_a, feat_a, spec, cost_config=CostConfig(cost_multiplier=1.0))
    lbl_b = build_htf_labels(tf_b, feat_b, spec, cost_config=CostConfig(cost_multiplier=1.0))

    assert bool(lbl_a.valid_mask[dec_idx]) is True and bool(lbl_b.valid_mask[dec_idx]) is True
    assert len(seen_buy) == 2 and len(seen_sell) == 2
    # SELL bid_open & sizing inputs are identical
    assert seen_sell[1]["bid_open_fill"] == pytest.approx(seen_sell[0]["bid_open_fill"], abs=1e-9)
    assert seen_buy[1]["sl_tp_atr"] == pytest.approx(seen_buy[0]["sl_tp_atr"], abs=1e-9)
    assert seen_buy[1]["slip_atr"] == pytest.approx(seen_buy[0]["slip_atr"], abs=1e-9)

    diff = seen_buy[1]["ask_open_fill"] - seen_buy[0]["ask_open_fill"]
    assert seen_buy[1]["ask_open_fill"] == pytest.approx(seen_buy[0]["ask_open_fill"], abs=1e-9), (
        f"F10 REPRODUCED in HTF M15 build_htf_labels BUY: fill-bar ask_open shifted by {diff:+.6f} "
        f"(A={seen_buy[0]['ask_open_fill']:.6f} vs B={seen_buy[1]['ask_open_fill']:.6f})"
    )


# --- Item 6: Reproduce through actual M1 label & backtest paths ---


def _build_m1_pair_for_1415_fill() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Paired synthetic M1 session: decision bar i=90 (14:14Z), fill bar i+1=91 (14:15Z..14:16Z)."""
    dec_idx = 90
    fill_idx = 91
    # Start 12:44Z -> bar 90 = 14:14Z, bar 91 = 14:15Z, total 200 bars (ends 16:03Z, well before 20:55Z break)
    m1_a = _make_synthetic_m1_session(start_utc="2025-06-11T12:44:00Z", n_m1_bars=200, perturb_m1_idx=fill_idx, perturb_ask_close_spread=0.24)
    m1_b = _make_synthetic_m1_session(start_utc="2025-06-11T12:44:00Z", n_m1_bars=200, perturb_m1_idx=fill_idx, perturb_ask_close_spread=0.90)

    feat_a = compute_tsdn_features(m1_a, cost_config=CostConfig(cost_multiplier=1.0))
    feat_b = compute_tsdn_features(m1_b, cost_config=CostConfig(cost_multiplier=1.0))

    assert m1_a["time"].iloc[dec_idx] == pd.Timestamp("2025-06-11T14:14:00Z")
    assert m1_a["time"].iloc[fill_idx] == pd.Timestamp("2025-06-11T14:15:00Z")
    np.testing.assert_allclose(
        feat_a[TSDN_FEATURE_NAMES].iloc[dec_idx].to_numpy(dtype=np.float64),
        feat_b[TSDN_FEATURE_NAMES].iloc[dec_idx].to_numpy(dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )
    assert float(feat_a["m5_atr_14"].iloc[dec_idx]) == pytest.approx(float(feat_b["m5_atr_14"].iloc[dec_idx]), abs=1e-12)
    return m1_a, feat_a, m1_b, feat_b, dec_idx


def test_f10_m1_backtest_buy_entry_captured_from_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    """M1 run_real_price_backtest BUY (expected FAIL): captures real TradeExitState & trade_records[0]."""
    m1_a, feat_a, m1_b, feat_b, dec_idx = _build_m1_pair_for_1415_fill()
    actions = np.full(len(m1_a), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_BUY

    real_step = backtester_mod.step_trade_exit
    captured: list[Any] = []

    def _spy_step(state, bar, **kwargs):
        if state.bars_held == 0:
            captured.append(state)
        return real_step(state, bar, **kwargs)

    monkeypatch.setattr(backtester_mod, "step_trade_exit", _spy_step)

    res_a = run_real_price_backtest(m1_a, feat_a, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0))
    res_b = run_real_price_backtest(m1_b, feat_b, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0))

    assert res_a.trades_taken == 1 and res_b.trades_taken == 1
    assert len(captured) == 2
    st_a, st_b = captured[0], captured[1]
    assert st_a.entry_price == pytest.approx(res_a.trade_records[0]["entry_price"], abs=1e-12)
    assert st_b.entry_price == pytest.approx(res_b.trade_records[0]["entry_price"], abs=1e-12)
    assert st_a.risk_dist == pytest.approx(st_b.risk_dist, abs=1e-9)

    diff = st_b.entry_price - st_a.entry_price
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9), (
        f"F10 REPRODUCED in M1 run_real_price_backtest BUY: entry_price shifted by {diff:+.6f} "
        f"(A={st_a.entry_price:.6f} vs B={st_b.entry_price:.6f}), "
        f"SL shifted by {st_b.initial_stop_loss - st_a.initial_stop_loss:+.6f}, "
        f"TP shifted by {st_b.take_profit - st_a.take_profit:+.6f}"
    )


def test_f10_m1_backtest_sell_opening_bid_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
    """M1 run_real_price_backtest SELL (expected PASS): SELL opens on bid_open - slip, invariant to ask_close."""
    m1_a, feat_a, m1_b, feat_b, dec_idx = _build_m1_pair_for_1415_fill()
    actions = np.full(len(m1_a), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_SELL

    res_a = run_real_price_backtest(m1_a, feat_a, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0))
    res_b = run_real_price_backtest(m1_b, feat_b, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0))

    assert res_a.trades_taken == 1 and res_b.trades_taken == 1
    ra, rb = res_a.trade_records[0], res_b.trade_records[0]
    assert rb["entry_price"] == pytest.approx(ra["entry_price"], abs=1e-9)
    assert rb["initial_stop_loss"] == pytest.approx(ra["initial_stop_loss"], abs=1e-9)
    assert rb["take_profit"] == pytest.approx(ra["take_profit"], abs=1e-9)


def test_f10_m1_label_simulator_exact_buy_and_sell_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    """M1 build_simulator_labels(use_vectorized=False) (expected FAIL on BUY, PASS on SELL): captures TradeExitState."""
    m1_a, feat_a, m1_b, feat_b, dec_idx = _build_m1_pair_for_1415_fill()

    real_single = labeling_mod._simulate_single_trade_exact
    real_step = labeling_mod.step_trade_exit
    captured_states: dict[tuple[str, str], Any] = {}
    current_tag = {"run": "A"}

    def _spy_single(**kwargs):
        if kwargs["signal_idx"] == dec_idx:
            side = kwargs["side"]
            def _spy_step_local(state, bar, **skw):
                if state.bars_held == 0 and (current_tag["run"], side) not in captured_states:
                    captured_states[(current_tag["run"], side)] = state
                return real_step(state, bar, **skw)
            monkeypatch.setattr(labeling_mod, "step_trade_exit", _spy_step_local)
            try:
                return real_single(**kwargs)
            finally:
                monkeypatch.setattr(labeling_mod, "step_trade_exit", real_step)
        return real_single(**kwargs)

    monkeypatch.setattr(labeling_mod, "_simulate_single_trade_exact", _spy_single)

    current_tag["run"] = "A"
    lbl_a = build_simulator_labels(m1_a, feat_a, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False)
    current_tag["run"] = "B"
    lbl_b = build_simulator_labels(m1_b, feat_b, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False)

    assert bool(lbl_a.valid_mask[dec_idx]) is True and bool(lbl_b.valid_mask[dec_idx]) is True
    # SELL opening bid & initial SL/TP MUST be identical
    s_a, s_b = captured_states[("A", "SELL")], captured_states[("B", "SELL")]
    assert s_b.entry_price == pytest.approx(s_a.entry_price, abs=1e-9)
    assert s_b.initial_stop_loss == pytest.approx(s_a.initial_stop_loss, abs=1e-9)
    assert s_b.take_profit == pytest.approx(s_a.take_profit, abs=1e-9)
    assert s_b.risk_dist == pytest.approx(s_a.risk_dist, abs=1e-9)

    # BUY entry & initial SL/TP MUST be identical (currently FAILS by +0.66)
    b_a, b_b = captured_states[("A", "BUY")], captured_states[("B", "BUY")]
    assert b_b.risk_dist == pytest.approx(b_a.risk_dist, abs=1e-9)
    diff = b_b.entry_price - b_a.entry_price
    assert b_b.entry_price == pytest.approx(b_a.entry_price, abs=1e-9), (
        f"F10 REPRODUCED in M1 build_simulator_labels BUY: entry_price shifted by {diff:+.6f} "
        f"(A={b_a.entry_price:.6f} vs B={b_b.entry_price:.6f}), "
        f"SL shifted by {b_b.initial_stop_loss - b_a.initial_stop_loss:+.6f}, "
        f"TP shifted by {b_b.take_profit - b_a.take_profit:+.6f}"
    )
