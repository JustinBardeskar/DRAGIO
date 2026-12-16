"""Phase 2B — Isolated Offline `pricing_v2` Regression, Parity & Characterization Tests.

Preserves `tests/test_f10_future_spread_repro.py` verbatim as the Phase 2A v1 baseline.
Runs strictly under pre-collection process-level isolation (audit hook blocking repo data/
backups/.env/parquet/db and all network sockets) with synthetic in-memory data only.

Coverage:
  1. Process-level isolation self-verification (no access to .env, data/, holdout, DB, network).
  2. Explicit v1 characterization (default v1 unchanged; v1 pandas first()/last() NaN skipping).
  3. All 10 Phase 2A cases explicitly on `pricing_version="v2"` (zero weakened assertions).
  4. M1 vectorized vs scalar label parity on v2 + M15 label/backtest parity on v2.
  5. Known synthetic BUY outcome flip (v1 SL/0 -> v2 TP/1) proving non-empty parity.
  6. SELL gap-stop exit invariance to later closing spread (v1 fails vs v2 passes).
  7. Missing first ask with valid later ask (`resample_m1_ohlcv_v2`), provenance taxonomy
     (observed / synthetic / unknown / missing / invalid), bid-as-ask fallback rejection in
     strict mode, and non-retroactive missing closing ask.
  8. Rollover boundaries at close, inside bar, and at open (Summer EDT & Winter EST DST),
     bar availability vs quote event time, explicit quote timestamps, and mixed-floor bounds.
  9. Repeated v2 pricing idempotency, 1x -> 2x repricing parity, rejection of ambiguous v1-priced
     inputs, and explicit unsupported errors for stress / mixed-floor SELL intrabar checks.
  10. Diagnostic `cost_r` accounting separation from `net_r` (gap-open, close-time, unknown intrabar).
"""

from __future__ import annotations

import os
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
from ml_dragonfly.cost_model import (
    CostConfig,
    apply_cost_floor,
    apply_cost_floor_v2,
    compute_slippage,
    resample_m1_ohlcv_v2,
)
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.features import TSDN_FEATURE_NAMES, compute_tsdn_features
from ml_dragonfly.htf_features import (
    B_SHALLOW_HTF_FEATURES,
    STAGE32_TIMEFRAME_SPECS,
    _resample_m1_ohlcv,
    build_htf_dataset,
)
from ml_dragonfly.labeling import (
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.stage32_runner import build_htf_labels, run_htf_backtest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _hermetic_per_test_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Defense-in-depth fixture layered on top of pre-collection process-level isolation."""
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
        raise RuntimeError(f"All network sockets blocked in isolated test: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _deny_all_sockets)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny_all_sockets)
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
    ask_low_spread: float = 0.16,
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
            "ask_high": [3002.24, 3006.50],
            "ask_low": [2997.24, 2995.00 + ask_low_spread],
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
    """Deterministic normal-hours synthetic M1 Bid/Ask session."""
    times = pd.date_range(start_utc, periods=n_m1_bars, freq="1min", tz="UTC")
    idx = np.arange(n_m1_bars, dtype=np.float64)
    base = 3000.0 + 3.0 * np.sin(idx * 0.07) + 0.5 * np.cos(idx * 0.23)
    bid_open = base.copy()
    bid_close = np.roll(base, -1)
    bid_close[-1] = base[-1] + 0.20
    bid_high = np.maximum(bid_open, bid_close) + 1.20
    bid_low = np.minimum(bid_open, bid_close) - 1.20

    ask_open = bid_open + 0.24
    ask_close = bid_close + 0.24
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


def _build_m15_pair_for_1415_fill(*, n_m1_bars: int = 705) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Build normal-hours M15 pair (08:00Z..19:44Z = 47 complete bars when n_m1_bars=705, ending before 19:55Z rollover).

    Uses `resample_m1_ohlcv_v2` for `tf_a`/`tf_b` to satisfy the v2 paired-quote provenance contract.
    """
    m1_a = _make_synthetic_m1_session(
        start_utc="2025-06-11T08:00:00Z", n_m1_bars=n_m1_bars, perturb_m1_idx=389, perturb_ask_close_spread=0.24
    )
    m1_b = _make_synthetic_m1_session(
        start_utc="2025-06-11T08:00:00Z", n_m1_bars=n_m1_bars, perturb_m1_idx=389, perturb_ask_close_spread=0.90
    )
    _, feat_a = build_htf_dataset(m1_a, "M15", cost_config_1x=CostConfig(cost_multiplier=1.0))
    _, feat_b = build_htf_dataset(m1_b, "M15", cost_config_1x=CostConfig(cost_multiplier=1.0))
    tf_a = resample_m1_ohlcv_v2(m1_a, "15min", 15)
    tf_b = resample_m1_ohlcv_v2(m1_b, "15min", 15)
    dec_idx = 24
    assert tf_a["time"].iloc[dec_idx] == pd.Timestamp("2025-06-11T14:00:00Z")
    assert tf_a["time"].iloc[dec_idx + 1] == pd.Timestamp("2025-06-11T14:15:00Z")
    assert tf_a["close_time"].iloc[dec_idx + 1] == pd.Timestamp("2025-06-11T14:30:00Z")
    np.testing.assert_allclose(
        feat_a[B_SHALLOW_HTF_FEATURES].iloc[dec_idx].to_numpy(dtype=np.float64),
        feat_b[B_SHALLOW_HTF_FEATURES].iloc[dec_idx].to_numpy(dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )
    return tf_a, feat_a, tf_b, feat_b, dec_idx


def _build_m1_pair_for_1415_fill() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    dec_idx = 90
    fill_idx = 91
    m1_a = _make_synthetic_m1_session(
        start_utc="2025-06-11T12:44:00Z", n_m1_bars=200, perturb_m1_idx=fill_idx, perturb_ask_close_spread=0.24
    )
    m1_b = _make_synthetic_m1_session(
        start_utc="2025-06-11T12:44:00Z", n_m1_bars=200, perturb_m1_idx=fill_idx, perturb_ask_close_spread=0.90
    )
    feat_a = compute_tsdn_features(m1_a, cost_config=CostConfig(cost_multiplier=1.0))
    feat_b = compute_tsdn_features(m1_b, cost_config=CostConfig(cost_multiplier=1.0))
    np.testing.assert_allclose(
        feat_a[TSDN_FEATURE_NAMES].iloc[dec_idx].to_numpy(dtype=np.float64),
        feat_b[TSDN_FEATURE_NAMES].iloc[dec_idx].to_numpy(dtype=np.float64),
        atol=1e-12,
        rtol=0.0,
    )
    return m1_a, feat_a, m1_b, feat_b, dec_idx


# ==============================================================================
# 1. Process-level isolation verification (when launched with isolated bootstrap)
# ==============================================================================


def test_process_level_isolation_blocks_real_data_and_network() -> None:
    """Verify real project data/credentials/holdout and all sockets are unreachable."""
    for env_key in ("GEMINI_API_KEY", "EXN_API_KEY", "EXN_PRIVATE_KEY", "EXN_ACCOUNT_ID"):
        assert env_key not in os.environ

    # Network blocked (both external and localhost)
    with pytest.raises(RuntimeError):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.connect(("127.0.0.1", 80))
        finally:
            s.close()

    # When pre-collection audit hook is installed, absolute paths into repo data/ & .env are blocked
    if os.environ.get("DRAGIO_PRECOLLECTION_ISOLATION") == "1":
        for forbidden_path in (
            REPO_ROOT / ".env",
            REPO_ROOT / "data" / "dragio.db",
            REPO_ROOT / "data" / "holdout.json",
            REPO_ROOT / "data" / "holdout" / "XAUUSD_M1_holdout.parquet",
            REPO_ROOT / "data" / "research" / "XAUUSD_M1_research.parquet",
        ):
            with pytest.raises(PermissionError):
                open(forbidden_path, "rb")


# ==============================================================================
# 2. Explicit v1 characterization (defaults preserved for historical repro)
# ==============================================================================


def test_v1_default_characterization_preserved_unchanged() -> None:
    """Default `apply_cost_floor` remains v1 and still exhibits F10 (+0.66 shift)."""
    df_a = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_b = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.90)
    p_def_a = apply_cost_floor(df_a, CostConfig(cost_multiplier=1.0))
    p_def_b = apply_cost_floor(df_b, CostConfig(cost_multiplier=1.0))
    p_v1_b = apply_cost_floor(df_b, CostConfig(cost_multiplier=1.0), pricing_version="v1")

    assert float(p_def_a["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(p_def_b["ask_open"].iloc[1]) == pytest.approx(3000.90, abs=1e-9)
    assert float(p_v1_b["ask_open"].iloc[1]) == pytest.approx(3000.90, abs=1e-9)


def test_v1_htf_resampler_characterization_first_skips_missing_ask() -> None:
    """Characterize v1 `_resample_m1_ohlcv`: pandas first() skips NaN and pairs row-0 bid with row-1 ask."""
    times = pd.date_range("2025-06-11T14:15:00Z", periods=15, freq="1min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "time": times,
            "open": [3000.00] + [3001.00] * 14,
            "high": [3002.00] * 15,
            "low": [2999.00] * 15,
            "close": [3001.00] * 15,
            "ask_open": [np.nan] + [3001.50] * 14,
            "ask_high": [3002.24] * 15,
            "ask_low": [2999.24] * 15,
            "ask_close": [3001.24] * 15,
            "volume": [100.0] * 15,
        }
    )
    v1_res = _resample_m1_ohlcv(m1, "15min", 15)
    # v1 pairs row-0 bid (3000.00) with row-1 ask (3001.50)!
    assert float(v1_res["open"].iloc[0]) == pytest.approx(3000.00, abs=1e-9)
    assert float(v1_res["ask_open"].iloc[0]) == pytest.approx(3001.50, abs=1e-9)


# ==============================================================================
# 3. All 10 original Phase 2A cases explicitly on pricing_version="v2"
# ==============================================================================


def test_v2_case01_ask_open_does_not_depend_on_future_ask_close() -> None:
    df_a = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_b = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.90)
    priced_a = apply_cost_floor(df_a, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)
    priced_b = apply_cost_floor(df_b, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)

    assert float(priced_a["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(priced_b["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(priced_a["effective_open_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced_b["effective_open_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced_b["ask_close"].iloc[1]) == pytest.approx(3001.90, abs=1e-9)
    assert float(priced_b["effective_close_spread"].iloc[1]) == pytest.approx(0.90, abs=1e-9)
    assert float(priced_b["effective_spread"].iloc[1]) == pytest.approx(0.90, abs=1e-9)
    assert str(priced_b["effective_spread_basis"].iloc[1]) == "close"


def test_v2_case02_ask_open_responds_to_raw_opening_spread_above_floor() -> None:
    df_base = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_wide = _make_two_bar_normal_frame(fill_open_spread=0.80, fill_close_spread=0.24)
    p_base = apply_cost_floor(df_base, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)
    p_wide = apply_cost_floor(df_wide, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)

    assert float(p_base["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(p_wide["ask_open"].iloc[1]) == pytest.approx(3000.80, abs=1e-9)
    assert float(p_wide["ask_close"].iloc[1]) == pytest.approx(3001.24, abs=1e-9)


def test_v2_case03_below_floor_control() -> None:
    df_below = _make_two_bar_normal_frame(fill_open_spread=0.16, fill_close_spread=0.16)
    priced = apply_cost_floor(df_below, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)

    assert float(priced["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(priced["ask_close"].iloc[1]) == pytest.approx(3001.24, abs=1e-9)
    assert float(priced["effective_open_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced["effective_close_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced["effective_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    # Modeled floor-bounded intrabar low is distinguished from observed and raw_ask_low is preserved
    assert str(priced["intrabar_ask_status"].iloc[1]) == "floor_bounded"
    assert float(priced["raw_ask_low"].iloc[1]) == pytest.approx(2995.16, abs=1e-9)


def test_v2_case04_legacy_recorded_spread_is_closing_only_never_overrides_ask_open() -> None:
    df_rec = _make_two_bar_normal_frame(
        fill_open_spread=0.24, fill_close_spread=0.24, include_recorded_spread=0.90
    )
    priced = apply_cost_floor(df_rec, CostConfig(cost_multiplier=1.0), pricing_version="v2", bar_minutes=15)
    assert float(priced["ask_open"].iloc[1]) == pytest.approx(3000.24, abs=1e-9)
    assert float(priced["ask_close"].iloc[1]) == pytest.approx(3001.90, abs=1e-9)
    assert float(priced["recorded_open_spread"].iloc[1]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced["recorded_close_spread"].iloc[1]) == pytest.approx(0.90, abs=1e-9)


def test_v2_case05_htf_m15_backtest_buy_entry_invariant_to_closing_spread(monkeypatch: pytest.MonkeyPatch) -> None:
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
    recs_a = run_htf_backtest(tf_a, feat_a, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    recs_b = run_htf_backtest(tf_b, feat_b, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    assert len(recs_a) == 1 and len(recs_b) == 1 and len(captured) == 2
    st_a, st_b = captured[0], captured[1]
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9)
    assert st_b.initial_stop_loss == pytest.approx(st_a.initial_stop_loss, abs=1e-9)
    assert st_b.take_profit == pytest.approx(st_a.take_profit, abs=1e-9)
    assert st_b.risk_dist == pytest.approx(st_a.risk_dist, abs=1e-9)


def test_v2_case06_htf_m15_backtest_sell_opening_bid_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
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
    recs_a = run_htf_backtest(tf_a, feat_a, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    recs_b = run_htf_backtest(tf_b, feat_b, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    assert len(recs_a) == 1 and len(recs_b) == 1 and len(captured) == 2
    st_a, st_b = captured[0], captured[1]
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9)
    assert st_b.initial_stop_loss == pytest.approx(st_a.initial_stop_loss, abs=1e-9)
    assert st_b.take_profit == pytest.approx(st_a.take_profit, abs=1e-9)
    assert st_b.risk_dist == pytest.approx(st_a.risk_dist, abs=1e-9)


def test_v2_case07_htf_m15_label_simulator_buy_ask_open_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    tf_a, feat_a, tf_b, feat_b, dec_idx = _build_m15_pair_for_1415_fill()
    spec = STAGE32_TIMEFRAME_SPECS["M15"]

    real_vec = stage32_mod._simulate_htf_side_vectorized
    seen_buy: list[dict[str, float]] = []
    seen_sell: list[dict[str, float]] = []

    def _spy_vec(**kwargs):
        fill_i = dec_idx + 1
        rec = {
            "ask_open_fill": float(kwargs["ask_open"][fill_i]),
            "bid_open_fill": float(kwargs["bid_open"][fill_i]),
            "sl_tp_atr": float(kwargs["sl_tp_atr"][dec_idx]),
            "slip_atr": float(kwargs["slip_atr"][dec_idx]),
        }
        (seen_buy if kwargs["side"] == "BUY" else seen_sell).append(rec)
        return real_vec(**kwargs)

    monkeypatch.setattr(stage32_mod, "_simulate_htf_side_vectorized", _spy_vec)
    lbl_a = build_htf_labels(tf_a, feat_a, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    lbl_b = build_htf_labels(tf_b, feat_b, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    assert bool(lbl_a.valid_mask[dec_idx]) is True and bool(lbl_b.valid_mask[dec_idx]) is True
    assert seen_buy[1]["ask_open_fill"] == pytest.approx(seen_buy[0]["ask_open_fill"], abs=1e-9)
    assert seen_sell[1]["bid_open_fill"] == pytest.approx(seen_sell[0]["bid_open_fill"], abs=1e-9)
    assert float(lbl_b.buy_net_r[dec_idx]) == pytest.approx(float(lbl_a.buy_net_r[dec_idx]), abs=1e-9)

    # Also verify that if the session crosses 19:45Z..20:00Z (15:45..16:00 EDT mixed-floor rollover bar)
    # with raw ask_low below the $0.32 rollover floor, v2 explicitly refuses SELL intrabar labeling!
    tf_mix, feat_mix, _, _, _ = _build_m15_pair_for_1415_fill(n_m1_bars=750)
    with pytest.raises(NotImplementedError, match="ambiguous_mixed_floor"):
        build_htf_labels(tf_mix, feat_mix, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")


def test_v2_case08_m1_backtest_buy_entry_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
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
    res_a = run_real_price_backtest(
        m1_a, feat_a, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
    )
    res_b = run_real_price_backtest(
        m1_b, feat_b, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
    )

    assert res_a.trades_taken == 1 and res_b.trades_taken == 1 and len(captured) == 2
    st_a, st_b = captured[0], captured[1]
    assert st_b.entry_price == pytest.approx(st_a.entry_price, abs=1e-9)
    assert st_b.initial_stop_loss == pytest.approx(st_a.initial_stop_loss, abs=1e-9)
    assert st_b.take_profit == pytest.approx(st_a.take_profit, abs=1e-9)
    assert res_b.trade_records[0]["entry_price"] == pytest.approx(res_a.trade_records[0]["entry_price"], abs=1e-9)


def test_v2_case09_m1_backtest_sell_opening_bid_unaffected() -> None:
    m1_a, feat_a, m1_b, feat_b, dec_idx = _build_m1_pair_for_1415_fill()
    actions = np.full(len(m1_a), LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_SELL

    res_a = run_real_price_backtest(
        m1_a, feat_a, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
    )
    res_b = run_real_price_backtest(
        m1_b, feat_b, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2"
    )

    assert res_a.trades_taken == 1 and res_b.trades_taken == 1
    ra, rb = res_a.trade_records[0], res_b.trade_records[0]
    assert rb["entry_price"] == pytest.approx(ra["entry_price"], abs=1e-9)
    assert rb["initial_stop_loss"] == pytest.approx(ra["initial_stop_loss"], abs=1e-9)
    assert rb["take_profit"] == pytest.approx(ra["take_profit"], abs=1e-9)


def test_v2_case10_m1_label_simulator_exact_buy_and_sell_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # Restrict valid_mask to dec_idx=90 so unrelated synthetic bars (e.g. bar 18 hitting Phase 2D
    # AmbiguousTargetError on a bounded SELL TP) do not abort this entry-invariance test.
    feat_a_dec = feat_a.copy()
    feat_b_dec = feat_b.copy()
    feat_a_dec["m5_atr_14"] = np.where(np.arange(len(m1_a)) == dec_idx, feat_a["m5_atr_14"].to_numpy(), 0.0)
    feat_b_dec["m5_atr_14"] = np.where(np.arange(len(m1_b)) == dec_idx, feat_b["m5_atr_14"].to_numpy(), 0.0)

    current_tag["run"] = "A"
    lbl_a = build_simulator_labels(
        m1_a, feat_a_dec, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0),
        use_vectorized=False, pricing_version="v2",
    )
    current_tag["run"] = "B"
    lbl_b = build_simulator_labels(
        m1_b, feat_b_dec, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0),
        use_vectorized=False, pricing_version="v2",
    )

    assert bool(lbl_a.valid_mask[dec_idx]) is True and bool(lbl_b.valid_mask[dec_idx]) is True
    for side in ("BUY", "SELL"):
        s_a, s_b = captured_states[("A", side)], captured_states[("B", side)]
        assert s_b.entry_price == pytest.approx(s_a.entry_price, abs=1e-9)
        assert s_b.initial_stop_loss == pytest.approx(s_a.initial_stop_loss, abs=1e-9)
        assert s_b.take_profit == pytest.approx(s_a.take_profit, abs=1e-9)
        assert s_b.risk_dist == pytest.approx(s_a.risk_dist, abs=1e-9)


# ==============================================================================
# 4. Parity (M1 vec vs scalar; M15 label vs backtest) + Known BUY outcome flip
# ==============================================================================


def test_v2_m1_vectorized_vs_scalar_label_parity_and_known_buy_outcome_flip() -> None:
    """Known BUY outcome flip (v1 SL/0 -> v2 TP/1) AND exact M1 vectorized vs scalar parity on v2."""
    n = 160
    times = pd.date_range("2025-06-11T12:00:00Z", periods=n, freq="1min", tz="UTC")
    # Flat low-volatility warmup so ATR is ~1.0 -> SL=1.30, TP=2.40
    bid_open = np.full(n, 3000.00, dtype=np.float64)
    bid_high = np.full(n, 3000.50, dtype=np.float64)
    bid_low = np.full(n, 2999.50, dtype=np.float64)
    bid_close = np.full(n, 3000.00, dtype=np.float64)
    ask_open = bid_open + 0.24
    ask_high = bid_high + 1.20
    ask_low = bid_low + 0.24
    ask_close = bid_close + 0.24

    dec_idx = 80
    fill_idx = 81
    # Fill bar 81 has normal 0.24 opening spread, HUGE 1.20 closing spread!
    # Under v2: BUY entry ~ 3000.24 + 0.02 = 3000.26, SL ~ 2998.96, TP ~ 3002.66
    # Under v1: BUY entry ~ 3001.20 + 0.02 = 3001.22, SL ~ 2999.92, TP ~ 3003.62
    ask_close[fill_idx] = bid_close[fill_idx] + 1.20
    ask_high[fill_idx] = max(ask_high[fill_idx], ask_close[fill_idx] + 0.20)

    # Bar 82 dips to bid_low = 2999.40 (hits v1 SL 2999.92, survives v2 SL 2998.96!)
    # and then bar 83 rallies to bid_high = 3003.10 (hits v2 TP 3002.66!).
    bid_low[82] = 2999.40
    ask_low[82] = 2999.64
    bid_high[83] = 3003.10
    ask_high[83] = 3004.30

    df = pd.DataFrame(
        {
            "time": times, "open": bid_open, "high": bid_high, "low": bid_low, "close": bid_close,
            "ask_open": ask_open, "ask_high": ask_high, "ask_low": ask_low, "ask_close": ask_close,
            "volume": np.full(n, 100.0),
        }
    )
    _assert_valid_ohlc(df)
    feat = pd.DataFrame({"m5_atr_14": np.full(n, 1.0, dtype=np.float64)})

    lbl_v1 = build_simulator_labels(df, feat, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v1")
    lbl_v2_vec = build_simulator_labels(df, feat, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2")
    lbl_v2_exact = build_simulator_labels(df, feat, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2")

    # Known synthetic outcome flip: v1 falsely hits STOP_LOSS (label=0), v2 cleanly hits TAKE_PROFIT (label=1)!
    assert lbl_v1.buy_exit_tags[dec_idx] == "STOP_LOSS"
    assert int(lbl_v1.buy_labels[dec_idx]) == 0
    assert float(lbl_v1.buy_net_r[dec_idx]) < 0.0

    assert lbl_v2_vec.buy_exit_tags[dec_idx] == "TAKE_PROFIT"
    assert int(lbl_v2_vec.buy_labels[dec_idx]) == 1
    assert float(lbl_v2_vec.buy_net_r[dec_idx]) > 1.8

    # Exact M1 vectorized vs scalar parity across ALL valid bars on v2
    vm = lbl_v2_vec.valid_mask
    assert int(vm.sum()) > 50
    np.testing.assert_array_equal(lbl_v2_vec.valid_mask, lbl_v2_exact.valid_mask)
    np.testing.assert_allclose(lbl_v2_vec.buy_net_r[vm], lbl_v2_exact.buy_net_r[vm], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(lbl_v2_vec.sell_net_r[vm], lbl_v2_exact.sell_net_r[vm], atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(lbl_v2_vec.buy_exit_bars[vm], lbl_v2_exact.buy_exit_bars[vm])
    np.testing.assert_array_equal(lbl_v2_vec.sell_exit_bars[vm], lbl_v2_exact.sell_exit_bars[vm])
    np.testing.assert_array_equal(lbl_v2_vec.buy_exit_tags[vm], lbl_v2_exact.buy_exit_tags[vm])
    np.testing.assert_array_equal(lbl_v2_vec.sell_exit_tags[vm], lbl_v2_exact.sell_exit_tags[vm])
    np.testing.assert_array_equal(lbl_v2_vec.buy_labels, lbl_v2_exact.buy_labels)
    np.testing.assert_array_equal(lbl_v2_vec.sell_labels, lbl_v2_exact.sell_labels)
    np.testing.assert_array_equal(lbl_v2_vec.labels, lbl_v2_exact.labels)

    # Also verify backtest matches labeler on dec_idx
    actions = np.full(n, LABEL_PERCH, dtype=np.int64)
    actions[dec_idx] = LABEL_STRIKE_BUY
    bt_v1 = run_real_price_backtest(df, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v1")
    bt_v2 = run_real_price_backtest(df, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert bt_v1.trades_taken == 1 and bt_v1.trade_records[0]["exit_tag"] == "STOP_LOSS"
    assert bt_v2.trades_taken == 1 and bt_v2.trade_records[0]["exit_tag"] == "TAKE_PROFIT"
    assert bt_v2.trade_records[0]["pnl_r"] == pytest.approx(float(lbl_v2_vec.buy_net_r[dec_idx]), abs=1e-12)


def test_v2_m15_label_vs_backtest_exact_parity_nonempty() -> None:
    """M15 `build_htf_labels` vs `run_htf_backtest` exact parity on v2 over a non-empty trade set."""
    _, _, tf_b, feat_b, dec_idx = _build_m15_pair_for_1415_fill()
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    lbl = build_htf_labels(tf_b, feat_b, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # Pick multiple non-overlapping valid bars (including dec_idx=24 with perturbed closing spread!)
    valid_idxs = [i for i in np.flatnonzero(lbl.valid_mask) if bool(feat_b["spread_gate_pass"].iloc[i])]
    chosen = [i for i in valid_idxs if i <= dec_idx - spec.max_bars - 1][:1] + [dec_idx]
    assert len(chosen) >= 2

    for side_act, side_name in ((LABEL_STRIKE_BUY, "BUY"), (LABEL_STRIKE_SELL, "SELL")):
        actions = np.full(len(tf_b), LABEL_PERCH, dtype=np.int64)
        for ci in chosen:
            actions[ci] = side_act
        recs = run_htf_backtest(tf_b, feat_b, actions, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
        assert len(recs) == len(chosen)
        for rec in recs:
            sb = int(rec["signal_bar"])
            if side_name == "BUY":
                assert rec["pnl_r"] == pytest.approx(float(lbl.buy_net_r[sb]), abs=1e-12)
                assert int(rec["exit_bar"]) == int(lbl.buy_exit_bars[sb])
                assert rec["exit_tag"] == str(lbl.buy_exit_tags[sb])
                expected_c = float(lbl.buy_cost_r[sb])
            else:
                assert rec["pnl_r"] == pytest.approx(float(lbl.sell_net_r[sb]), abs=1e-12)
                assert int(rec["exit_bar"]) == int(lbl.sell_exit_bars[sb])
                assert rec["exit_tag"] == str(lbl.sell_exit_tags[sb])
                expected_c = float(lbl.sell_cost_r[sb])
            if np.isnan(expected_c):
                assert np.isnan(rec["cost_r"])
            else:
                assert rec["cost_r"] == pytest.approx(expected_c, abs=1e-12)


# ==============================================================================
# 5. SELL gap-stop exit: hold opening quote fixed, vary later closing spread
# ==============================================================================


def test_v2_sell_gap_stop_exit_invariant_to_later_closing_spread() -> None:
    """SELL gap-stop: opening quote fixed, later closing spread 0.24 vs 0.90 -> gap fill unchanged on v2 (shifted on v1)."""
    n = 120
    times = pd.date_range("2025-06-11T12:00:00Z", periods=n, freq="1min", tz="UTC")

    def _make_gap_frame(gap_bar_close_spread: float) -> pd.DataFrame:
        bo = np.full(n, 3000.00, dtype=np.float64)
        bh = np.full(n, 3000.40, dtype=np.float64)
        bl = np.full(n, 2999.60, dtype=np.float64)
        bc = np.full(n, 3000.00, dtype=np.float64)
        ao = bo + 0.24
        ah = bh + 0.30  # 3000.70 < SL (3001.28), so bar 51 survives to reach bar 52 gap-stop
        al = bl + 0.24
        ac = bc + 0.24

        # Decision bar 50 -> SELL entry at bar 51: bid_open=3000.00, slip=0.02, entry=2999.98, SL=3001.28
        # Bar 52 gaps UP at open: bid_open=3002.00, ask_open=3002.24 (>= SL 3001.28 -> GAP_STOP_LOSS!)
        # Only bar 52's ask_close spread varies (0.24 vs 0.90), while ask_open stays fixed at 3002.24!
        bo[52] = 3002.00
        bh[52] = 3003.00
        bl[52] = 3001.80
        bc[52] = 3002.10
        ao[52] = 3002.24
        ah[52] = 3004.20
        al[52] = 3002.04
        ac[52] = bc[52] + gap_bar_close_spread

        df = pd.DataFrame(
            {
                "time": times, "open": bo, "high": bh, "low": bl, "close": bc,
                "ask_open": ao, "ask_high": ah, "ask_low": al, "ask_close": ac,
                "volume": np.full(n, 100.0),
            }
        )
        _assert_valid_ohlc(df)
        return df

    df_a = _make_gap_frame(0.24)
    df_b = _make_gap_frame(0.90)
    feat = pd.DataFrame({"m5_atr_14": np.full(n, 1.0, dtype=np.float64)})
    actions = np.full(n, LABEL_PERCH, dtype=np.int64)
    actions[50] = LABEL_STRIKE_SELL

    # v1 characterization: gap stop shifts when closing spread changes!
    bt_v1_a = run_real_price_backtest(df_a, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v1")
    bt_v1_b = run_real_price_backtest(df_b, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v1")
    assert bt_v1_a.trade_records[0]["exit_tag"] == "GAP_STOP_LOSS"
    assert abs(bt_v1_b.trade_records[0]["pnl_r"] - bt_v1_a.trade_records[0]["pnl_r"]) > 0.4

    # v2 fix: gap stop fill, pnl_r, and opening-spread diagnostic cost_r MUST be identical!
    bt_v2_a = run_real_price_backtest(df_a, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    bt_v2_b = run_real_price_backtest(df_b, feat, actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    ra, rb = bt_v2_a.trade_records[0], bt_v2_b.trade_records[0]
    assert ra["exit_tag"] == "GAP_STOP_LOSS" and rb["exit_tag"] == "GAP_STOP_LOSS"
    assert ra["gap_stop_filled"] is True and rb["gap_stop_filled"] is True
    assert rb["pnl_r"] == pytest.approx(ra["pnl_r"], abs=1e-9)
    assert ra["exit_spread_status"] == "observed_open" and rb["exit_spread_status"] == "observed_open"
    assert rb["cost_r"] == pytest.approx(ra["cost_r"], abs=1e-9)

    # Exact hand-checked fill: entry = 3000.00 - 0.02 = 2999.98, gap_fill = 3002.24 + 0.02 = 3002.26, risk_dist = 1.30
    expected_pnl_r = (2999.98 - 3002.26) / 1.30
    expected_cost_r = (0.5 * 0.24 + 0.5 * 0.24 + 0.02 + 0.02) / 1.30
    assert ra["pnl_r"] == pytest.approx(expected_pnl_r, abs=1e-9)
    assert ra["cost_r"] == pytest.approx(expected_cost_r, abs=1e-9)


# ==============================================================================
# 6. Missing data, paired resampling, provenance & non-retroactive missing close
# ==============================================================================


def test_v2_paired_resampler_missing_first_ask_does_not_substitute_later_ask() -> None:
    """Missing row-0 ask_open stays NaN ('missing') in resample_m1_ohlcv_v2 even when row-1 ask is valid."""
    times = pd.date_range("2025-06-11T14:15:00Z", periods=15, freq="1min", tz="UTC")
    m1 = pd.DataFrame(
        {
            "time": times,
            "open": [3000.00] + [3001.00] * 14,
            "high": [3002.00] * 15,
            "low": [2999.00] * 15,
            "close": [3001.00] * 15,
            "ask_open": [np.nan] + [3001.50] * 14,
            "ask_high": [3002.24] * 15,
            "ask_low": [2999.24] * 15,
            "ask_close": [3001.24] * 15,
            "volume": [100.0] * 15,
        }
    )
    res = resample_m1_ohlcv_v2(m1, "15min", 15)
    assert len(res) == 1
    assert float(res["open"].iloc[0]) == pytest.approx(3000.00, abs=1e-9)
    assert np.isnan(res["ask_open"].iloc[0])
    assert str(res["open_quote_provenance"].iloc[0]) == "missing"
    # Closing quote from last row (14:29) is valid and independent!
    assert float(res["ask_close"].iloc[0]) == pytest.approx(3001.24, abs=1e-9)
    assert str(res["close_quote_provenance"].iloc[0]) == "observed"
    assert res["close_time"].iloc[0] == pd.Timestamp("2025-06-11T14:30:00Z")
    assert res["close_quote_time"].iloc[0] < res["close_time"].iloc[0]

    priced = apply_cost_floor_v2(res, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    assert np.isnan(priced["ask_open"].iloc[0])
    assert bool(priced["open_quote_valid"].iloc[0]) is False
    assert bool(priced["close_quote_valid"].iloc[0]) is True


def test_v2_bid_as_ask_fallback_never_labeled_observed_and_strict_mode_rejects() -> None:
    """Bid-as-ask fallback (ask == bid) is 'unknown' (or 'synthetic'), NEVER 'observed', and rejected in strict mode."""
    df = _make_two_bar_normal_frame(fill_open_spread=0.0, fill_close_spread=0.24)
    p_non_strict = apply_cost_floor_v2(df, CostConfig(cost_multiplier=1.0), bar_minutes=15, require_observed_quotes=False)
    assert str(p_non_strict["open_quote_provenance"].iloc[1]) == "unknown"
    assert str(p_non_strict["open_quote_provenance"].iloc[1]) != "observed"
    assert str(p_non_strict["close_quote_provenance"].iloc[1]) == "observed"

    p_strict = apply_cost_floor_v2(df, CostConfig(cost_multiplier=1.0), bar_minutes=15, require_observed_quotes=True)
    assert bool(p_strict["open_quote_valid"].iloc[1]) is False
    assert np.isnan(p_strict["ask_open"].iloc[1])

    # Explicit synthetic tag is preserved and rejected in strict mode
    df_syn = _make_two_bar_normal_frame(fill_open_spread=0.24, fill_close_spread=0.24)
    df_syn["open_quote_provenance"] = ["observed", "synthetic"]
    p_syn = apply_cost_floor_v2(df_syn, CostConfig(cost_multiplier=1.0), bar_minutes=15, require_observed_quotes=True)
    assert str(p_syn["open_quote_provenance"].iloc[1]) == "synthetic"
    assert bool(p_syn["open_quote_valid"].iloc[1]) is False
    assert np.isnan(p_syn["ask_open"].iloc[1])


def test_v2_missing_opening_ask_rejected_while_missing_closing_ask_does_not_cancel_valid_buy() -> None:
    """Missing ask_open rejects BUY fill; missing ask_close does NOT retroactively cancel a valid BUY fill."""
    n = 120
    times = pd.date_range("2025-06-11T12:00:00Z", periods=n, freq="1min", tz="UTC")
    base_df = pd.DataFrame(
        {
            "time": times,
            "open": np.full(n, 3000.00),
            "high": np.full(n, 3000.50),
            "low": np.full(n, 2999.50),
            "close": np.full(n, 3000.00),
            "ask_open": np.full(n, 3000.24),
            "ask_high": np.full(n, 3000.74),
            "ask_low": np.full(n, 2999.74),
            "ask_close": np.full(n, 3000.24),
            "volume": np.full(n, 100.0),
        }
    )
    feat = pd.DataFrame({"m5_atr_14": np.full(n, 1.0, dtype=np.float64)})
    actions = np.full(n, LABEL_PERCH, dtype=np.int64)
    actions[50] = LABEL_STRIKE_BUY

    # (a) Missing opening ask at fill bar 51 -> MUST raise ValueError
    df_miss_open = base_df.copy()
    df_miss_open.loc[51, "ask_open"] = np.nan
    with pytest.raises(ValueError, match="ask_open"):
        run_real_price_backtest(
            df_miss_open, feat, actions, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
        )

    # (b) Missing closing ask at fill bar 51 -> valid BUY opening fill MUST succeed cleanly!
    df_miss_close = base_df.copy()
    df_miss_close.loc[51, "ask_close"] = np.nan
    df_miss_close.loc[53, "high"] = 3003.50  # BUY hits TAKE_PROFIT cleanly at bar 53
    df_miss_close.loc[53, "ask_high"] = 3003.74
    bt = run_real_price_backtest(
        df_miss_close, feat, actions, exit_config=BASELINE_EXIT_CONFIG,
        cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
    )
    assert bt.trades_taken == 1
    rec = bt.trade_records[0]
    assert rec["exit_tag"] == "TAKE_PROFIT"
    assert rec["entry_price"] == pytest.approx(3000.26, abs=1e-9)
    assert rec["pnl_r"] == pytest.approx(2.40 / 1.30, abs=1e-9)
    assert rec["exit_spread_status"] == "unknown_intrabar"
    assert np.isnan(rec["cost_r"])


# ==============================================================================
# 7. Rollover boundaries (close, inside, open) across Summer EDT & Winter EST
# ==============================================================================


def test_v2_rollover_boundaries_summer_edt_and_winter_est() -> None:
    """Verify [open, close) quote-time vs availability-time rollover floors across DST."""
    # Summer EDT (2025-06-11, UTC-4): daily close 16:55 EDT = 20:55Z; pre-close rollover starts 15:55 EDT = 19:55Z;
    # reopen 18:00 EDT = 22:00Z; post-reopen rollover ends 19:00 EDT = 23:00Z.
    # Winter EST (2026-02-11, UTC-5): daily close 16:55 EST = 21:55Z; pre-close rollover starts 15:55 EST = 20:55Z;
    # reopen 18:00 EST = 23:00Z; post-reopen rollover ends 19:00 EST = 00:00Z next day.
    bars = [
        # (open_utc, close_utc, exp_open_floor, exp_close_floor, exp_mixed, desc)
        # Summer EDT
        ("2025-06-11T19:50:00Z", "2025-06-11T19:55:00Z", 0.24, 0.24, False, "EDT rollover starts exactly at close -> all normal"),
        ("2025-06-11T19:45:00Z", "2025-06-11T20:00:00Z", 0.24, 0.32, True,  "EDT rollover starts inside bar -> mixed floor"),
        ("2025-06-11T19:55:00Z", "2025-06-11T20:00:00Z", 0.32, 0.32, False, "EDT rollover starts exactly at open -> all rollover"),
        ("2025-06-11T22:00:00Z", "2025-06-11T22:15:00Z", 0.32, 0.32, False, "EDT reopen rollover at open -> all rollover"),
        ("2025-06-11T22:45:00Z", "2025-06-11T23:00:00Z", 0.32, 0.32, False, "EDT rollover ends exactly at close -> all quotes < 23:00Z rollover"),
        ("2025-06-11T23:00:00Z", "2025-06-11T23:15:00Z", 0.24, 0.24, False, "EDT post-rollover at open -> all normal"),
        # Winter EST (1h shift)
        ("2026-02-11T20:50:00Z", "2026-02-11T20:55:00Z", 0.24, 0.24, False, "EST rollover starts exactly at close -> all normal"),
        ("2026-02-11T20:45:00Z", "2026-02-11T21:00:00Z", 0.24, 0.32, True,  "EST rollover starts inside bar -> mixed floor"),
        ("2026-02-11T20:55:00Z", "2026-02-11T21:00:00Z", 0.32, 0.32, False, "EST rollover starts exactly at open -> all rollover"),
        ("2026-02-11T23:00:00Z", "2026-02-11T23:15:00Z", 0.32, 0.32, False, "EST reopen rollover at open -> all rollover"),
        ("2026-02-11T23:45:00Z", "2026-02-12T00:00:00Z", 0.32, 0.32, False, "EST rollover ends exactly at close -> all rollover"),
        ("2026-02-12T00:00:00Z", "2026-02-12T00:15:00Z", 0.24, 0.24, False, "EST post-rollover at open -> all normal"),
    ]
    n = len(bars)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime([b[0] for b in bars], utc=True),
            "close_time": pd.to_datetime([b[1] for b in bars], utc=True),
            "open": [3000.0] * n,
            "high": [3002.0] * n,
            "low": [2998.0] * n,
            "close": [3000.5] * n,
            "ask_open": [3000.16] * n,
            "ask_high": [3002.16] * n,
            "ask_low": [2998.16] * n,
            "ask_close": [3000.66] * n,
            "volume": [100.0] * n,
        }
    )
    priced = apply_cost_floor_v2(df, CostConfig(cost_multiplier=1.0))

    for idx, (_, _, exp_of, exp_cf, exp_mix, desc) in enumerate(bars):
        assert float(priced["open_floor"].iloc[idx]) == pytest.approx(exp_of, abs=1e-9), desc
        assert float(priced["close_floor"].iloc[idx]) == pytest.approx(exp_cf, abs=1e-9), desc
        assert float(priced["effective_open_spread"].iloc[idx]) == pytest.approx(exp_of, abs=1e-9), desc
        assert float(priced["effective_close_spread"].iloc[idx]) == pytest.approx(exp_cf, abs=1e-9), desc
        assert bool(priced["is_mixed_floor_bar"].iloc[idx]) is exp_mix, desc
        if exp_mix:
            # Mixed-floor bar with raw 0.16 spread: MUST NOT apply max_floor=0.32 as though observed!
            assert str(priced["intrabar_ask_status"].iloc[idx]) == "ambiguous_mixed_floor", desc
            assert np.isnan(priced["ask_high"].iloc[idx]) and np.isnan(priced["ask_low"].iloc[idx]), desc
            assert float(priced["ask_high_min_bound"].iloc[idx]) == pytest.approx(3002.24, abs=1e-9)
            assert float(priced["ask_high_max_bound"].iloc[idx]) == pytest.approx(3002.32, abs=1e-9)
            assert float(priced["raw_ask_high"].iloc[idx]) == pytest.approx(3002.16, abs=1e-9)

    # Explicit quote timestamps override close_time - 1us convention
    df_explicit = df.iloc[[1]].copy().reset_index(drop=True)  # 19:45..20:00Z EDT
    # Last quote actually happened at 19:54:00Z (still normal before 19:55Z rollover!)
    df_explicit["open_quote_time"] = pd.to_datetime(["2025-06-11T19:45:00Z"], utc=True)
    df_explicit["close_quote_time"] = pd.to_datetime(["2025-06-11T19:54:00Z"], utc=True)
    p_exp = apply_cost_floor_v2(df_explicit, CostConfig(cost_multiplier=1.0))
    assert float(p_exp["open_floor"].iloc[0]) == pytest.approx(0.24, abs=1e-9)
    assert float(p_exp["close_floor"].iloc[0]) == pytest.approx(0.24, abs=1e-9)
    assert bool(p_exp["is_mixed_floor_bar"].iloc[0]) is False


def test_v2_mixed_floor_bar_sell_intrabar_raises_not_implemented() -> None:
    """SELL intrabar SL/TP check on an ambiguous mixed-floor bar raises NotImplementedError instead of inventing a path."""
    # Two M15 bars: bar 0 = 19:30..19:45Z (decision), bar 1 = 19:45..20:00Z (mixed-floor fill bar!)
    # Note: 19:45Z EDT is 70m before 20:55Z close; use short horizon (max_bars=1) so bar 0 is unmasked.
    tf = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T19:30:00Z", "2025-06-11T19:45:00Z"], utc=True),
            "close_time": pd.to_datetime(["2025-06-11T19:45:00Z", "2025-06-11T20:00:00Z"], utc=True),
            "open_quote_time": pd.to_datetime(["2025-06-11T19:30:00Z", "2025-06-11T19:45:00Z"], utc=True),
            "close_quote_time": pd.to_datetime(["2025-06-11T19:44:59.999999Z", "2025-06-11T19:59:59.999999Z"], utc=True),
            "open_quote_provenance": ["observed", "observed"],
            "close_quote_provenance": ["observed", "observed"],
            "open": [3000.0, 3000.0],
            "high": [3001.0, 3001.0],
            "low": [2999.0, 2999.0],
            "close": [3000.0, 3000.0],
            "ask_open": [3000.24, 3000.16],
            "ask_high": [3001.24, 3001.16],  # below 0.32 close_floor -> ambiguous_mixed_floor!
            "ask_low": [2999.24, 2999.16],
            "ask_close": [3000.24, 3000.16],
            "volume": [100.0, 100.0],
        }
    )
    feat = pd.DataFrame(
        {
            "tf_atr_14": [1.0, 1.0],
            "m5_atr_14": [1.0, 1.0],
            "bar_masked": [False, False],
            "spread_gate_pass": [True, True],
            "force_flat": [False, False],
        }
    )
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    actions_sell = np.array([LABEL_STRIKE_SELL, LABEL_PERCH], dtype=np.int64)
    with pytest.raises(NotImplementedError, match="ambiguous_mixed_floor"):
        run_htf_backtest(tf, feat, actions_sell, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # BUY on the same mixed-floor bar uses exact open_floor=0.24 & bid OHLC -> SUCCEEDS cleanly!
    actions_buy = np.array([LABEL_STRIKE_BUY, LABEL_PERCH], dtype=np.int64)
    recs_buy = run_htf_backtest(tf, feat, actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert len(recs_buy) == 1
    assert recs_buy[0]["entry_price"] == pytest.approx(3000.26, abs=1e-9)


# ==============================================================================
# 8. Repeated pricing, multiplier repricing (1x -> 2x), ambiguous v1 rejection, stress
# ==============================================================================


def test_v2_repeated_pricing_and_multiplier_repricing_and_v1_rejection() -> None:
    """v2(v2(raw)) == v2(raw); v2(v2(raw, 1x), 2x) == v2(raw, 2x); v2(v1(raw)) raises ValueError."""
    raw = _make_two_bar_normal_frame(fill_open_spread=0.40, fill_close_spread=0.90, ask_low_spread=0.24)
    p1 = apply_cost_floor_v2(raw, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    p1_twice = apply_cost_floor_v2(p1, CostConfig(cost_multiplier=1.0), bar_minutes=15)
    p2_direct = apply_cost_floor_v2(raw, CostConfig(cost_multiplier=2.0), bar_minutes=15)
    p2_repriced = apply_cost_floor_v2(p1, CostConfig(cost_multiplier=2.0), bar_minutes=15)

    for col in (
        "ask_open", "ask_close", "effective_open_spread", "effective_close_spread",
        "effective_spread", "recorded_open_spread", "recorded_close_spread",
        "raw_ask_open", "raw_ask_high", "raw_ask_low", "raw_ask_close",
        "ask_high_min_bound", "ask_high_max_bound", "ask_low_min_bound", "ask_low_max_bound",
    ):
        np.testing.assert_allclose(p1_twice[col].to_numpy(dtype=np.float64), p1[col].to_numpy(dtype=np.float64), atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(p2_repriced[col].to_numpy(dtype=np.float64), p2_direct[col].to_numpy(dtype=np.float64), atol=1e-12, equal_nan=True)

    assert float(p2_direct["ask_open"].iloc[1]) == pytest.approx(3000.80, abs=1e-9)
    assert float(p2_direct["ask_close"].iloc[1]) == pytest.approx(3002.80, abs=1e-9)
    assert str(p2_direct["intrabar_ask_status"].iloc[1]) == "unsupported_stress_intrabar"
    assert np.isnan(p2_direct["ask_high"].iloc[1]) and np.isnan(p2_direct["ask_low"].iloc[1])

    # Ambiguous already-priced v1 frame MUST be rejected (cannot recover raw ask_open!)
    v1_priced = apply_cost_floor(raw, CostConfig(cost_multiplier=1.0), pricing_version="v1")
    with pytest.raises(ValueError, match="Ambiguous already-priced"):
        apply_cost_floor_v2(v1_priced, CostConfig(cost_multiplier=1.0), bar_minutes=15)


def test_v2_stress_multiplier_buy_succeeds_and_sell_intrabar_raises_not_implemented() -> None:
    """At 2.0x stress: BUY uses exact 2.0x ask_open & bid exits; SELL intrabar raises NotImplementedError."""
    m1_a, feat_a, _, _, dec_idx = _build_m1_pair_for_1415_fill()

    actions_buy = np.full(len(m1_a), LABEL_PERCH, dtype=np.int64)
    actions_buy[dec_idx] = LABEL_STRIKE_BUY
    bt_buy_2x = run_real_price_backtest(
        m1_a, feat_a, actions_buy, exit_config=BASELINE_EXIT_CONFIG,
        cost_config=CostConfig(cost_multiplier=2.0), pricing_version="v2",
    )
    assert bt_buy_2x.trades_taken == 1
    # Verify exact 2.0x entry price = bid_open + 0.48 + 2.0 * 0.02 * atr (no double deduction)
    fill_bar = dec_idx + 1
    atr_dec = float(feat_a["m5_atr_14"].iloc[dec_idx])
    slip_2x = compute_slippage(atr_dec, CostConfig(cost_multiplier=2.0))
    exp_entry = float(m1_a["open"].iloc[fill_bar]) + 0.48 + slip_2x
    assert bt_buy_2x.trade_records[0]["entry_price"] == pytest.approx(exp_entry, abs=1e-9)

    actions_sell = np.full(len(m1_a), LABEL_PERCH, dtype=np.int64)
    actions_sell[dec_idx] = LABEL_STRIKE_SELL
    with pytest.raises(NotImplementedError, match="unsupported_stress_intrabar"):
        run_real_price_backtest(
            m1_a, feat_a, actions_sell, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=2.0), pricing_version="v2",
        )


# ==============================================================================
# 9. Diagnostic `cost_r` accounting separation from `net_r` (close-time exit)
# ==============================================================================


def test_v2_time_exit_cost_r_uses_entry_open_and_exit_close_spread_without_double_deduction() -> None:
    """TIME_EXIT uses opening spread at entry + closing spread at exit; net_r embeds spread once only."""
    n = 120
    times = pd.date_range("2025-06-11T12:00:00Z", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "time": times,
            "open": np.full(n, 3000.00),
            "high": np.full(n, 3000.30),
            "low": np.full(n, 2999.70),
            "close": np.full(n, 3000.00),
            "ask_open": np.full(n, 3000.24),
            "ask_high": np.full(n, 3001.20),
            "ask_low": np.full(n, 2999.94),
            "ask_close": np.full(n, 3000.24),
            "volume": np.full(n, 100.0),
        }
    )
    # Signal bar 20 -> fill bar 21 (open spread 0.40, close spread 0.90 — must use 0.40 at entry!)
    # With max_bars=48, TIME_EXIT occurs at bar 20 + 48 = 68 (close=3000.10, ask_close=3000.70 -> close spread 0.60!)
    df.loc[21, "ask_open"] = 3000.40
    df.loc[21, "ask_close"] = 3000.90
    df.loc[68, "close"] = 3000.10
    df.loc[68, "ask_close"] = 3000.70
    _assert_valid_ohlc(df)

    feat = pd.DataFrame({"m5_atr_14": np.full(n, 1.0, dtype=np.float64)})
    actions = np.full(n, LABEL_PERCH, dtype=np.int64)
    actions[20] = LABEL_STRIKE_BUY

    bt = run_real_price_backtest(
        df, feat, actions, exit_config=BASELINE_EXIT_CONFIG,
        cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
    )
    assert bt.trades_taken == 1
    rec = bt.trade_records[0]
    assert rec["exit_tag"] == "TIME_EXIT"
    assert int(rec["exit_bar"]) == 68
    assert rec["exit_spread_status"] == "observed_close"

    # Realized net_r = ((bid_close[68] - slip) - (ask_open[21] + slip)) / 1.30 (spread embedded ONCE, NOT deducted twice!)
    exp_pnl_r = ((3000.10 - 0.02) - (3000.40 + 0.02)) / 1.30
    # Diagnostic cost_r = (0.5 * eff_open_spread[21] + 0.5 * eff_close_spread[68] + slip + slip) / 1.30
    exp_cost_r = (0.5 * 0.40 + 0.5 * 0.60 + 0.02 + 0.02) / 1.30
    assert rec["pnl_r"] == pytest.approx(exp_pnl_r, abs=1e-9)
    assert bt.net_r == pytest.approx(exp_pnl_r, abs=1e-9)
    assert rec["cost_r"] == pytest.approx(exp_cost_r, abs=1e-9)
    assert bt.avg_cost_r == pytest.approx(exp_cost_r, abs=1e-9)
