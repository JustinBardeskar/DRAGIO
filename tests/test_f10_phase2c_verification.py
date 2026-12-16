"""Phase 2C / 2D — Independent Verification & Regression Tests for `pricing_v2`.

Preserves the original Phase 2C counterexamples as evidence and converts their defect-confirming
assertions into strict Phase 2D regression expectations:
  - Item 2: Paired-path uniform-floor 1x SELL TP counterexample (Path A adj_low=100.34 vs
            Path B adj_low=100.24, identical raw OHLC, TP=100.30) AND the previously "observed"
            false-TP counterexample (raw_ask_low=100.25 > bid_low+0.24=100.24, true adj_low=100.40)
            now raise typed `AmbiguousTargetError` across ALL 5 production v2 paths (M1 backtest,
            M1 scalar labels, M1 vectorized labels, HTF M15 backtest, HTF M15 labels).
  - Item 3: Full 6-case boundary matrix (`TP < L`, `TP == L` when `L < U`, `L < TP < U`,
            `TP == U`, `TP > U`, and `L == U`), earlier `STOP_LOSS` & `GAP_STOP_LOSS` priority,
            inconsistent-bound rejection, and independent tickwise oracle verification of
            production `ask_low_lower` / `ask_low_upper` across canonical + 200 random tick paths.
  - Item 4: Enforced v2 HTF contract — legacy pandas `first()`/`last()` rejected, missing first ask
            rejected, missing first M1 row (14:16 source for 14:15 fill) rejected, missing entire
            fill bucket rejected (distinguishing open-session missing data vs scheduled session gap),
            valid 14:15 opening followed by missing final row / `is_partial=True` / missing closing
            quote NOT retroactively vetoed at entry (validated only if a close-time exit needs it),
            and `require_observed_quotes=True` by default for v2 without changing v1 defaults.
  - Item 5: Exact schedule-constant reconciliation for bar 47 (15:45-16:00 EDT / 19:45-20:00Z)
            proving an unmasked executable SELL trade entered at bar 34 (16:45Z) reaches bar 47
            while `force_flat[47] == False` and raises `NotImplementedError("ambiguous_mixed_floor")`.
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
    apply_cost_floor,
    apply_cost_floor_v2,
    resample_m1_ohlcv_v2,
)
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG
from ml_dragonfly.htf_features import (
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
from ml_dragonfly.market_schedule import (
    DAILY_CLOSE_NY,
    DAILY_REOPEN_NY,
    NY_TZ,
    compute_calendar_schedule_arrays,
)
from ml_dragonfly.stage32_runner import build_htf_labels, run_htf_backtest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _phase2c_hermetic_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Require active pre-collection isolation and block sockets + holdout metadata."""
    assert os.environ.get("DRAGIO_PRECOLLECTION_ISOLATION") == "1", (
        "Phase 2C/2D tests require pre-collection process-level isolation launcher."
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
# Independent tickwise oracle (ZERO calls to production pricing code)
# ==============================================================================


def _aggregate_ticks_raw_and_floored_oracle(
    ticks: list[tuple[float, float]],
    *,
    spread_floor: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute raw OHLC and true tickwise-floored OHLC independently BEFORE aggregation."""
    assert len(ticks) >= 2
    bids = [b for b, _ in ticks]
    asks = [a for _, a in ticks]
    for b, a in ticks:
        assert a >= b, f"Invalid crossed tick ({b}, {a})"

    adj_asks = [max(a, b + spread_floor) for b, a in ticks]
    raw_ohlc = {
        "open": bids[0],
        "high": max(bids),
        "low": min(bids),
        "close": bids[-1],
        "ask_open": asks[0],
        "ask_high": max(asks),
        "ask_low": min(asks),
        "ask_close": asks[-1],
    }
    oracle_adj = {
        "adj_ask_open": adj_asks[0],
        "adj_ask_high": max(adj_asks),
        "adj_ask_low": min(adj_asks),
        "adj_ask_close": adj_asks[-1],
    }
    return raw_ohlc, oracle_adj


def _build_counterexample_bar_series(
    *,
    shared_raw_bar: dict[str, float],
    freq: str,
    n_bars: int,
    signal_idx: int,
    tp_target: float = 100.30,
    atr: float = 1.50,
    fill_ask_high_override: float | None = None,
    c_ask_open_override: float | None = None,
    c_ask_high_override: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct valid normal-hours bar series with v2 paired provenance where SELL enters at
    `signal_idx + 1` with exact `TP = tp_target` and encounters `shared_raw_bar` at `signal_idx + 2`.

    Exact arithmetic (`BASELINE_EXIT_CONFIG`: sl=1.30x, tp=2.40x, 1x slip=0.02*atr):
      - tp_dist = 2.40 * atr, sl_dist = 1.30 * atr, slip = 0.02 * atr
      - entry = tp_target + tp_dist  ->  bid_open[fill] = entry + slip
      - SL = entry + sl_dist
      - Default surrounding bars stay strictly in [101.50, 102.50] with wide ask (> tp_target) so
        only bar `signal_idx + 2` can interact with TP/SL; subsequent bars resolve cleanly to TIME_EXIT.
    """
    times = pd.date_range("2025-06-11T12:00:00Z", periods=n_bars, freq=freq, tz="UTC")
    bar_delta = pd.Timedelta(freq)
    slip = 0.02 * atr
    tp_dist = 2.40 * atr
    sl_dist = 1.30 * atr
    entry_px = tp_target + tp_dist
    sl_px = entry_px + sl_dist
    fill_bid_open = entry_px + slip

    # Keep background bars safely between TP and SL with tight exact bars (bid_high + 0.24 <= ask_low
    # NOT required for background because TP=100.30 < 101.74 = background L, so background is definite NO_HIT!)
    bo = np.full(n_bars, 102.00, dtype=np.float64)
    bh = np.full(n_bars, 102.30, dtype=np.float64)
    bl = np.full(n_bars, 101.70, dtype=np.float64)
    bc = np.full(n_bars, 102.00, dtype=np.float64)
    ao = bo + 0.24
    ah = bh + 0.24
    al = bl + 0.24
    ac = bc + 0.24

    # Fill bar (signal_idx + 1): opens at fill_bid_open, stays below SL and above TP
    f_idx = signal_idx + 1
    bo[f_idx] = fill_bid_open
    bh[f_idx] = fill_bid_open + 0.15
    bl[f_idx] = 102.00
    bc[f_idx] = 102.00
    ao[f_idx] = fill_bid_open + 0.24
    ah[f_idx] = (fill_bid_open + 0.39) if fill_ask_high_override is None else fill_ask_high_override
    al[f_idx] = 102.24
    ac[f_idx] = 102.24
    assert ah[f_idx] < sl_px or fill_ask_high_override is not None

    # Counterexample bar (signal_idx + 2): exact shared raw OHLC
    c_idx = signal_idx + 2
    bo[c_idx] = shared_raw_bar["open"]
    bh[c_idx] = shared_raw_bar["high"]
    bl[c_idx] = shared_raw_bar["low"]
    bc[c_idx] = shared_raw_bar["close"]
    ao[c_idx] = shared_raw_bar["ask_open"] if c_ask_open_override is None else c_ask_open_override
    ah[c_idx] = shared_raw_bar["ask_high"] if c_ask_high_override is None else c_ask_high_override
    al[c_idx] = shared_raw_bar["ask_low"]
    ac[c_idx] = shared_raw_bar["ask_close"]
    if c_ask_open_override is not None:
        ah[c_idx] = max(ah[c_idx], ao[c_idx])

    df = pd.DataFrame(
        {
            "time": times,
            "close_time": times + bar_delta,
            "open_quote_time": times,
            "close_quote_time": times + bar_delta - pd.Timedelta(microseconds=1),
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
    # Mask all bars except `signal_idx` for labelers so only the controlled counterexample trade is evaluated
    bar_masked = np.ones(n_bars, dtype=bool)
    bar_masked[signal_idx] = False
    feat = pd.DataFrame(
        {
            "tf_atr_14": np.full(n_bars, atr, dtype=np.float64),
            "m5_atr_14": np.full(n_bars, atr, dtype=np.float64),
            "bar_masked": bar_masked,
            "spread_gate_pass": np.ones(n_bars, dtype=bool),
            "force_flat": np.zeros(n_bars, dtype=bool),
        }
    )
    return df, feat


# ==============================================================================
# Item 2 (converted to Phase 2D regression): ALL 5 paths raise AmbiguousTargetError
# ==============================================================================


def test_item2_paired_path_counterexample_all_five_v2_paths_raise_ambiguous_target_error() -> None:
    """Phase 2D regression on the preserved Path A/B counterexample (adj_low A=100.34, B=100.24, TP=100.30):
    ALL 5 production v2 paths MUST raise `AmbiguousTargetError` with exact path, timestamps, TP, L, U.
    """
    floor = 0.24
    tp_target = 100.30

    path_a_ticks = [(100.00, 100.40), (100.10, 100.20), (100.00, 100.40)]
    path_b_ticks = [(100.00, 100.40), (100.10, 100.20), (100.00, 100.20), (100.00, 100.40)]

    raw_a, oracle_a = _aggregate_ticks_raw_and_floored_oracle(path_a_ticks, spread_floor=floor)
    raw_b, oracle_b = _aggregate_ticks_raw_and_floored_oracle(path_b_ticks, spread_floor=floor)

    assert raw_a == raw_b
    assert oracle_a["adj_ask_low"] == pytest.approx(100.34, abs=1e-12)
    assert oracle_b["adj_ask_low"] == pytest.approx(100.24, abs=1e-12)
    assert oracle_a["adj_ask_low"] > tp_target and oracle_b["adj_ask_low"] <= tp_target

    # 1. apply_cost_floor_v2 MUST NOT expose lower bound L=100.24 as scalar ask_low!
    m1_df, m1_feat = _build_counterexample_bar_series(shared_raw_bar=raw_a, freq="1min", n_bars=80, signal_idx=10, tp_target=tp_target)
    priced_m1 = apply_cost_floor_v2(m1_df, CostConfig(cost_multiplier=1.0), bar_minutes=1)
    c_idx = 12
    assert str(priced_m1["intrabar_ask_status"].iloc[c_idx]) == "floor_bounded"
    assert np.isnan(priced_m1["ask_low"].iloc[c_idx])
    assert float(priced_m1["ask_low_lower"].iloc[c_idx]) == pytest.approx(100.24, abs=1e-12)
    assert float(priced_m1["ask_low_upper"].iloc[c_idx]) == pytest.approx(100.34, abs=1e-12)
    # Note: min(bid_high, raw_ask_low) + floor = min(100.10, 100.20) + 0.24 = 100.34 <= min(100.40, 100.40)!
    assert oracle_a["adj_ask_low"] == pytest.approx(float(priced_m1["ask_low_upper"].iloc[c_idx]), abs=1e-12)

    # 2. M1 executable backtester
    m1_actions = np.full(len(m1_df), LABEL_PERCH, dtype=np.int64)
    m1_actions[10] = LABEL_STRIKE_SELL
    with pytest.raises(AmbiguousTargetError) as exc_m1_bt:
        run_real_price_backtest(
            m1_df, m1_feat, m1_actions, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
        )
    assert exc_m1_bt.value.path == "m1_backtest"
    assert exc_m1_bt.value.bar_idx == c_idx
    assert exc_m1_bt.value.tp == pytest.approx(100.30, abs=1e-9)
    assert exc_m1_bt.value.lower_bound == pytest.approx(100.24, abs=1e-9)
    assert exc_m1_bt.value.upper_bound == pytest.approx(100.34, abs=1e-9)
    assert exc_m1_bt.value.decision_time == m1_df["time"].iloc[10]
    assert exc_m1_bt.value.fill_time == m1_df["time"].iloc[11]
    assert exc_m1_bt.value.bar_time == m1_df["time"].iloc[c_idx]

    # 3. M1 scalar labeler (use_vectorized=False)
    m1_feat_lbl = m1_feat.copy()
    m1_feat_lbl["m5_atr_14"] = np.where(np.arange(len(m1_df)) == 10, 1.50, 0.0)
    with pytest.raises(AmbiguousTargetError) as exc_m1_sc:
        build_simulator_labels(
            m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2",
        )
    assert exc_m1_sc.value.path == "m1_scalar_labels"
    assert exc_m1_sc.value.bar_idx == c_idx
    assert exc_m1_sc.value.lower_bound == pytest.approx(100.24, abs=1e-9)
    assert exc_m1_sc.value.upper_bound == pytest.approx(100.34, abs=1e-9)

    # 4. M1 vectorized labeler (use_vectorized=True)
    with pytest.raises(AmbiguousTargetError) as exc_m1_vec:
        build_simulator_labels(
            m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG,
            cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2",
        )
    assert exc_m1_vec.value.path == "m1_vectorized_labels"
    assert exc_m1_vec.value.bar_idx == c_idx
    assert exc_m1_vec.value.lower_bound == pytest.approx(100.24, abs=1e-9)
    assert exc_m1_vec.value.upper_bound == pytest.approx(100.34, abs=1e-9)

    # 5. HTF M15 executable backtester & 6. HTF M15 labeler
    spec_m15 = STAGE32_TIMEFRAME_SPECS["M15"]
    m15_df, m15_feat = _build_counterexample_bar_series(shared_raw_bar=raw_a, freq="15min", n_bars=26, signal_idx=4, tp_target=tp_target)
    c_m15 = 6
    m15_actions = np.full(len(m15_df), LABEL_PERCH, dtype=np.int64)
    m15_actions[4] = LABEL_STRIKE_SELL

    with pytest.raises(AmbiguousTargetError) as exc_htf_bt:
        run_htf_backtest(
            m15_df, m15_feat, m15_actions, spec_m15,
            cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
        )
    assert exc_htf_bt.value.path == "htf_backtest_M15"
    assert exc_htf_bt.value.bar_idx == c_m15
    assert exc_htf_bt.value.decision_time == m15_df["time"].iloc[4]
    assert exc_htf_bt.value.fill_time == m15_df["time"].iloc[5]
    assert exc_htf_bt.value.bar_time == m15_df["time"].iloc[c_m15]

    with pytest.raises(AmbiguousTargetError) as exc_htf_lbl:
        build_htf_labels(
            m15_df, m15_feat, spec_m15,
            cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2",
        )
    assert exc_htf_lbl.value.path == "htf_labels_M15"
    assert exc_htf_lbl.value.bar_idx == c_m15
    assert exc_htf_lbl.value.lower_bound == pytest.approx(100.24, abs=1e-9)
    assert exc_htf_lbl.value.upper_bound == pytest.approx(100.34, abs=1e-9)


def test_item2_previously_observed_false_tp_now_raises_ambiguous_across_all_five_paths() -> None:
    """Preserved Phase 2C bonus counterexample (`raw_ask_low = 100.25 > bid_low + 0.24 = 100.24`,
    true tickwise adj_low = 100.40): previously mislabeled 'observed', now `bounded_ask_low` with
    L=100.25, U=100.44 and raises `AmbiguousTargetError` for TP=100.35 across all 5 v2 paths!
    """
    floor = 0.24
    tp_target = 100.35
    ticks = [(100.00, 100.50), (100.00, 100.40), (100.20, 100.25), (100.00, 100.50)]
    raw, oracle = _aggregate_ticks_raw_and_floored_oracle(ticks, spread_floor=floor)
    assert raw["low"] == 100.00 and raw["high"] == 100.20 and raw["ask_low"] == 100.25
    assert oracle["adj_ask_low"] == pytest.approx(100.40, abs=1e-12)

    m1_df, m1_feat = _build_counterexample_bar_series(shared_raw_bar=raw, freq="1min", n_bars=80, signal_idx=10, tp_target=tp_target)
    priced = apply_cost_floor_v2(m1_df, CostConfig(cost_multiplier=1.0), bar_minutes=1)
    assert str(priced["intrabar_ask_status"].iloc[12]) == "bounded_ask_low"
    assert np.isnan(priced["ask_low"].iloc[12])
    assert float(priced["ask_low_lower"].iloc[12]) == pytest.approx(100.25, abs=1e-12)
    # min(adj_open=100.50, adj_close=100.50, max(100.25, min(100.20, 100.25)+0.24=100.44)) = 100.44
    assert float(priced["ask_low_upper"].iloc[12]) == pytest.approx(100.44, abs=1e-12)

    m1_actions = np.full(len(m1_df), LABEL_PERCH, dtype=np.int64)
    m1_actions[10] = LABEL_STRIKE_SELL
    m1_feat_lbl = m1_feat.copy()
    m1_feat_lbl["m5_atr_14"] = np.where(np.arange(len(m1_df)) == 10, 1.50, 0.0)

    with pytest.raises(AmbiguousTargetError):
        run_real_price_backtest(m1_df, m1_feat, m1_actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    with pytest.raises(AmbiguousTargetError):
        build_simulator_labels(m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2")
    with pytest.raises(AmbiguousTargetError):
        build_simulator_labels(m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2")

    spec_m15 = STAGE32_TIMEFRAME_SPECS["M15"]
    m15_df, m15_feat = _build_counterexample_bar_series(shared_raw_bar=raw, freq="15min", n_bars=26, signal_idx=4, tp_target=tp_target)
    m15_actions = np.full(len(m15_df), LABEL_PERCH, dtype=np.int64)
    m15_actions[4] = LABEL_STRIKE_SELL
    with pytest.raises(AmbiguousTargetError):
        run_htf_backtest(m15_df, m15_feat, m15_actions, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    with pytest.raises(AmbiguousTargetError):
        build_htf_labels(m15_df, m15_feat, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")


# ==============================================================================
# Item 3: Full 6-case TP boundary matrix, SL priority, invalid bounds & oracle
# ==============================================================================


def test_item3_all_six_tp_boundary_cases_and_earlier_stop_priority_on_production_v2() -> None:
    """Exercise TP < L, TP == L (L < U), L < TP < U, TP == U, TP > U, L == U,
    plus earlier STOP_LOSS & GAP_STOP_LOSS priority across production v2 paths.
    """
    floor = 0.24
    # Shared bar: L = 100.24, U = min(100.40, 100.40, max(100.20, min(100.10, 100.20)+0.24)) = 100.34
    raw_ab, _ = _aggregate_ticks_raw_and_floored_oracle(
        [(100.00, 100.40), (100.10, 100.20), (100.00, 100.40)], spread_floor=floor
    )

    def _run_all_five(raw_bar: dict[str, float], tp_val: float, **kw: Any) -> dict[str, Any]:
        m1_df, m1_feat = _build_counterexample_bar_series(shared_raw_bar=raw_bar, freq="1min", n_bars=80, signal_idx=10, tp_target=tp_val, **kw)
        m1_actions = np.full(len(m1_df), LABEL_PERCH, dtype=np.int64)
        m1_actions[10] = LABEL_STRIKE_SELL
        m1_feat_lbl = m1_feat.copy()
        m1_feat_lbl["m5_atr_14"] = np.where(np.arange(len(m1_df)) == 10, 1.50, 0.0)

        spec_m15 = STAGE32_TIMEFRAME_SPECS["M15"]
        m15_df, m15_feat = _build_counterexample_bar_series(shared_raw_bar=raw_bar, freq="15min", n_bars=26, signal_idx=4, tp_target=tp_val, **kw)
        m15_actions = np.full(len(m15_df), LABEL_PERCH, dtype=np.int64)
        m15_actions[4] = LABEL_STRIKE_SELL

        out: dict[str, Any] = {}
        for name, fn in (
            ("m1_bt", lambda: run_real_price_backtest(m1_df, m1_feat, m1_actions, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2").trade_records[0]["exit_tag"]),
            ("m1_sc", lambda: str(build_simulator_labels(m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=False, pricing_version="v2").sell_exit_tags[10])),
            ("m1_vec", lambda: str(build_simulator_labels(m1_df, m1_feat_lbl, exit_config=BASELINE_EXIT_CONFIG, cost_config=CostConfig(cost_multiplier=1.0), use_vectorized=True, pricing_version="v2").sell_exit_tags[10])),
            ("htf_bt", lambda: run_htf_backtest(m15_df, m15_feat, m15_actions, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")[0]["exit_tag"]),
            ("htf_lbl", lambda: str(build_htf_labels(m15_df, m15_feat, spec_m15, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2").sell_exit_tags[4])),
        ):
            try:
                out[name] = fn()
            except AmbiguousTargetError:
                out[name] = "AMBIGUOUS"
        return out

    # 1. TP < L (100.20 < 100.24) -> definite miss -> TIME_EXIT on all 5 paths
    assert _run_all_five(raw_ab, 100.20) == {k: "TIME_EXIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 2. TP == L when L < U (100.24 == L < U=100.34) -> AMBIGUOUS on all 5 paths
    assert _run_all_five(raw_ab, 100.24) == {k: "AMBIGUOUS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 3. L < TP < U (100.30) -> AMBIGUOUS on all 5 paths
    assert _run_all_five(raw_ab, 100.30) == {k: "AMBIGUOUS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 3b. TP = U - 1e-9 (must NEVER round uncertainty into a guaranteed hit!) -> AMBIGUOUS on all 5 paths
    assert _run_all_five(raw_ab, 100.34 - 1e-9) == {k: "AMBIGUOUS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 4. TP == U (100.34) -> definite TAKE_PROFIT on all 5 paths
    assert _run_all_five(raw_ab, 100.34) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 5. TP > U (100.40) -> definite TAKE_PROFIT on all 5 paths
    assert _run_all_five(raw_ab, 100.40) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 6. Exact point L == U (raw_ask_low=100.40 >= bid_high + 0.24 = 100.10 + 0.24 = 100.34)
    raw_exact, oracle_exact = _aggregate_ticks_raw_and_floored_oracle(
        [(100.00, 100.50), (100.10, 100.40), (100.05, 100.50)], spread_floor=floor
    )
    assert oracle_exact["adj_ask_low"] == pytest.approx(100.40, abs=1e-12)
    assert _run_all_five(raw_exact, 100.39) == {k: "TIME_EXIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}
    assert _run_all_five(raw_exact, 100.40) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}
    assert _run_all_five(raw_exact, 100.45) == {k: "TAKE_PROFIT" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")}

    # 7. Earlier STOP_LOSS priority: fill bar already hits SL -> STOP_LOSS (never reaches ambiguous bar!)
    assert _run_all_five(raw_ab, 100.30, fill_ask_high_override=106.50) == {
        k: "STOP_LOSS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")
    }
    # Same-bar SL priority over ambiguous TP: bar c_idx hits ask_high >= SL (105.85) AND TP=100.30 in [L, U)
    assert _run_all_five(raw_ab, 100.30, c_ask_high_override=106.50) == {
        k: "STOP_LOSS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")
    }
    # Same-bar GAP_STOP_LOSS priority over ambiguous TP: bar c_idx opens ask_open >= SL (105.85)
    assert _run_all_five(raw_ab, 100.30, c_ask_open_override=106.20) == {
        k: "GAP_STOP_LOSS" for k in ("m1_bt", "m1_sc", "m1_vec", "htf_bt", "htf_lbl")
    }


def test_item3_production_bounds_verified_against_independent_tickwise_oracle_and_invalid_rejected() -> None:
    """Verify production `apply_cost_floor_v2` bounds `[ask_low_lower, ask_low_upper]` against
    an independent tickwise oracle across canonical + 200 random valid tick paths, and reject invalid OHLC.
    """
    floor = 0.24
    rng = np.random.default_rng(2026)
    canonical = [
        [(100.00, 100.40), (100.10, 100.20), (100.00, 100.40)],
        [(100.00, 100.40), (100.10, 100.20), (100.00, 100.20), (100.00, 100.40)],
        [(100.00, 100.40), (100.20, 100.20), (100.00, 100.40)],
        [(100.00, 100.50), (100.20, 100.20), (100.00, 100.50)],
        [(100.00, 100.50), (100.00, 100.40), (100.20, 100.25), (100.00, 100.50)],
        [(100.00, 100.50), (100.10, 100.40), (100.05, 100.50)],
    ]
    all_paths = list(canonical)
    for _ in range(200):
        k = int(rng.integers(2, 12))
        bids = 100.0 + rng.uniform(-0.5, 0.5, size=k)
        # Keep endpoint spreads > 0 so quotes are observed
        spreads = rng.uniform(0.01, 0.60, size=k)
        all_paths.append([(float(bids[i]), float(bids[i] + spreads[i])) for i in range(k)])

    rows = []
    oracles = []
    base_ts = pd.Timestamp("2025-06-11T12:00:00Z")
    for idx, ticks in enumerate(all_paths):
        raw, oracle = _aggregate_ticks_raw_and_floored_oracle(ticks, spread_floor=floor)
        oracles.append(oracle)
        rows.append(
            {
                "time": base_ts + pd.Timedelta(minutes=idx),
                "close_time": base_ts + pd.Timedelta(minutes=idx + 1),
                **raw,
                "volume": 100.0,
            }
        )

    df = pd.DataFrame(rows)
    priced = apply_cost_floor_v2(df, CostConfig(cost_multiplier=1.0), bar_minutes=1)
    for i, oracle in enumerate(oracles):
        L = float(priced["ask_low_lower"].iloc[i])
        U = float(priced["ask_low_upper"].iloc[i])
        ah = float(priced["ask_high"].iloc[i])
        assert L <= U + 1e-12
        assert L - 1e-12 <= oracle["adj_ask_low"] <= U + 1e-12
        assert ah == pytest.approx(oracle["adj_ask_high"], abs=1e-12)
        if U - L > 1e-12:
            assert np.isnan(priced["ask_low"].iloc[i])
        else:
            assert float(priced["ask_low"].iloc[i]) == pytest.approx(oracle["adj_ask_low"], abs=1e-12)

    # Inconsistent raw OHLC (raw_ask_open < raw_ask_low) -> flagged missing_or_invalid & NaN bounds
    bad_df = df.iloc[[0]].copy().reset_index(drop=True)
    bad_df.loc[0, "ask_open"] = 100.10  # strictly < raw_ask_low = 100.20!
    p_bad = apply_cost_floor_v2(bad_df, CostConfig(cost_multiplier=1.0), bar_minutes=1)
    assert str(p_bad["intrabar_ask_status"].iloc[0]) == "missing_or_invalid"
    assert np.isnan(p_bad["ask_low_lower"].iloc[0]) and np.isnan(p_bad["ask_low_upper"].iloc[0])


# ==============================================================================
# Item 4 (converted to Phase 2D regression): Enforced v2 HTF contract & non-retroactive close
# ==============================================================================


def test_item4_v2_htf_contract_enforced_and_non_retroactive_valid_open() -> None:
    """Verify all Phase 2D HTF input contract requirements:
      1. Legacy `_resample_m1_ohlcv` frame rejected by BOTH `build_htf_labels` and `run_htf_backtest`.
      2. Missing first ask_open rejected (`ValueError`).
      3. Missing first M1 row (14:16 source for 14:15 fill) rejected (`ValueError`).
      4. Missing ENTIRE fill bucket (index i+1 jumps from 14:00 to 14:30) rejected as missing open-session data.
      5. Scheduled session gap distinguished explicitly from open-session missing data.
      6. Valid 14:15 opening followed by missing final row (`is_partial=True`) or missing `ask_close`
         is NOT retroactively vetoed at entry; closing data is validated ONLY when a close-time exit needs it.
      7. `require_observed_quotes=True` by default for v2 (bid-as-ask fallback rejected by default),
         while v1 defaults remain untouched.
    """
    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    n_m1 = 540  # 36 complete normal-hours M15 bars: 10:00Z .. 18:59Z (36 - max_bars(16) = 20 > dec_idx=16!)
    times = pd.date_range("2025-06-11T10:00:00Z", periods=n_m1, freq="1min", tz="UTC")
    m1_base = pd.DataFrame(
        {
            "time": times,
            "open": np.full(n_m1, 3000.00),
            "high": np.full(n_m1, 3001.00),
            "low": np.full(n_m1, 2999.00),
            "close": np.full(n_m1, 3000.00),
            "ask_open": np.full(n_m1, 3000.24),
            "ask_high": np.full(n_m1, 3001.24),
            "ask_low": np.full(n_m1, 2999.24),
            "ask_close": np.full(n_m1, 3000.24),
            "volume": np.full(n_m1, 100.0),
        }
    )
    dec_idx = 16   # 14:00..14:15Z
    fill_idx = 17  # 14:15..14:30Z (M1 idx 255..269)
    m1_fill_start = fill_idx * 15
    assert times[m1_fill_start] == pd.Timestamp("2025-06-11T14:15:00Z")

    def _make_feat(n_rows: int) -> pd.DataFrame:
        bm = np.ones(n_rows, dtype=bool)
        if dec_idx < n_rows:
            bm[dec_idx] = False
        return pd.DataFrame(
            {
                "tf_atr_14": np.full(n_rows, 2.0),
                "m5_atr_14": np.full(n_rows, 2.0),
                "bar_masked": bm,
                "spread_gate_pass": np.ones(n_rows, dtype=bool),
                "force_flat": np.zeros(n_rows, dtype=bool),
            }
        )

    # --- 1. Legacy `_resample_m1_ohlcv` frame REJECTED by both HTF v2 entry points ---
    legacy_tf, legacy_feat = build_htf_dataset(m1_base, "M15", cost_config_1x=CostConfig(cost_multiplier=1.0))
    actions_buy = np.full(len(legacy_tf), LABEL_PERCH, dtype=np.int64)
    actions_buy[dec_idx] = LABEL_STRIKE_BUY
    with pytest.raises(ValueError, match="legacy HTF frame rejected"):
        run_htf_backtest(legacy_tf, _make_feat(len(legacy_tf)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    with pytest.raises(ValueError, match="legacy HTF frame rejected"):
        build_htf_labels(legacy_tf, _make_feat(len(legacy_tf)), spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    # v1 STILL accepts legacy_tf unchanged!
    assert len(run_htf_backtest(legacy_tf, _make_feat(len(legacy_tf)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v1")) == 1

    # --- 2. Missing first ask_open at 14:15 (valid 14:16 ask) -> REJECTED ---
    m1_miss_ask = m1_base.copy()
    m1_miss_ask.loc[m1_fill_start, "ask_open"] = np.nan
    m1_miss_ask.loc[m1_fill_start + 1, "ask_open"] = 3001.80
    v2_miss_ask = resample_m1_ohlcv_v2(m1_miss_ask, "15min", 15)
    with pytest.raises(ValueError, match="ask_open"):
        run_htf_backtest(v2_miss_ask, _make_feat(len(v2_miss_ask)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # --- 3. Missing first M1 row (14:15 dropped; bucket starts at 14:16) -> REJECTED ---
    m1_drop_first = m1_base.drop(index=m1_fill_start).reset_index(drop=True)
    v2_drop_first = resample_m1_ohlcv_v2(m1_drop_first, "15min", 15)
    assert v2_drop_first["open_quote_time"].iloc[fill_idx] == pd.Timestamp("2025-06-11T14:16:00Z")
    with pytest.raises(ValueError, match="refusing backdated quote"):
        run_htf_backtest(v2_drop_first, _make_feat(len(v2_drop_first)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    with pytest.raises(ValueError, match="refusing backdated quote"):
        build_htf_labels(v2_drop_first, _make_feat(len(v2_drop_first)), spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # --- 4. Entirely missing fill bucket (14:15..14:30 dropped; index i+1 jumps to 14:30) -> REJECTED ---
    m1_drop_bucket = m1_base.drop(index=range(m1_fill_start, m1_fill_start + 15)).reset_index(drop=True)
    v2_drop_bucket = resample_m1_ohlcv_v2(m1_drop_bucket, "15min", 15)
    assert v2_drop_bucket["time"].iloc[dec_idx] == pd.Timestamp("2025-06-11T14:00:00Z")
    assert v2_drop_bucket["time"].iloc[dec_idx + 1] == pd.Timestamp("2025-06-11T14:30:00Z")
    act_drop = np.full(len(v2_drop_bucket), LABEL_PERCH, dtype=np.int64)
    act_drop[dec_idx] = LABEL_STRIKE_BUY
    with pytest.raises(ValueError, match="missing fill bucket.*open session"):
        run_htf_backtest(v2_drop_bucket, _make_feat(len(v2_drop_bucket)), act_drop, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # --- 5. Scheduled session gap (16:40..16:55 EDT -> next bar 18:00 EDT) distinguished from missing data ---
    sched_tf = pd.DataFrame(
        {
            "time": pd.to_datetime(["2025-06-11T20:40:00Z", "2025-06-11T22:00:00Z"], utc=True),
            "close_time": pd.to_datetime(["2025-06-11T20:55:00Z", "2025-06-11T22:15:00Z"], utc=True),
            "open_quote_time": pd.to_datetime(["2025-06-11T20:40:00Z", "2025-06-11T22:00:00Z"], utc=True),
            "close_quote_time": pd.to_datetime(["2025-06-11T20:54:59.999999Z", "2025-06-11T22:14:59.999999Z"], utc=True),
            "open_quote_provenance": ["observed", "observed"],
            "close_quote_provenance": ["observed", "observed"],
            "open": [3000.0, 3001.0], "high": [3001.0, 3002.0], "low": [2999.0, 3000.0], "close": [3000.5, 3001.5],
            "ask_open": [3000.32, 3001.32], "ask_high": [3001.32, 3002.32], "ask_low": [2999.32, 3000.32], "ask_close": [3000.82, 3001.82],
            "volume": [100.0, 100.0],
        }
    )
    sched_feat = pd.DataFrame(
        {"tf_atr_14": [2.0, 2.0], "m5_atr_14": [2.0, 2.0], "bar_masked": [False, True], "spread_gate_pass": [True, True], "force_flat": [False, False]}
    )
    with pytest.raises(ValueError, match="scheduled session gap"):
        run_htf_backtest(sched_tf, sched_feat, np.array([LABEL_STRIKE_BUY, LABEL_PERCH]), spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # --- 6. Non-retroactive: valid 14:15 opening followed by missing final row (14:29) -> is_partial=True
    #        or missing ask_close -> MUST NOT veto valid 14:15 BUY opening fill! ---
    m1_drop_last = m1_base.copy()
    # Rally at 14:20 so BUY hits TAKE_PROFIT cleanly (+4.80 above entry 3000.28 -> TP=3005.08)
    m1_drop_last.loc[m1_fill_start + 5, "high"] = 3006.00
    m1_drop_last.loc[m1_fill_start + 5, "ask_high"] = 3006.24
    # Drop final M1 row (14:29) -> fill bar has is_partial=True, valid 14:15 open!
    m1_drop_last = m1_drop_last.drop(index=m1_fill_start + 14).reset_index(drop=True)
    v2_drop_last = resample_m1_ohlcv_v2(m1_drop_last, "15min", 15)
    assert bool(v2_drop_last["is_partial"].iloc[fill_idx]) is True
    assert v2_drop_last["open_quote_time"].iloc[fill_idx] == pd.Timestamp("2025-06-11T14:15:00Z")
    recs_ok = run_htf_backtest(v2_drop_last, _make_feat(len(v2_drop_last)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    assert len(recs_ok) == 1 and recs_ok[0]["exit_tag"] == "TAKE_PROFIT"
    assert recs_ok[0]["entry_price"] == pytest.approx(3000.28, abs=1e-9)

    # When a close-time exit (FLAT_BEFORE_BREAK) DOES need the missing 14:29 closing bar -> rejected ONLY then!
    m1_drop_last_flat = m1_base.drop(index=m1_fill_start + 14).reset_index(drop=True)
    v2_drop_last_flat = resample_m1_ohlcv_v2(m1_drop_last_flat, "15min", 15)
    feat_flat = _make_feat(len(v2_drop_last_flat))
    feat_flat.loc[fill_idx, "force_flat"] = True
    with pytest.raises(ValueError, match="missing final M1 bar"):
        run_htf_backtest(v2_drop_last_flat, feat_flat, actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")

    # --- 7. Default `require_observed_quotes=True` in v2 rejects bid-as-ask fallback by default ---
    m1_bid_fb = m1_base.copy()
    m1_bid_fb.loc[m1_fill_start, "ask_open"] = m1_bid_fb.loc[m1_fill_start, "open"]  # spread == 0.0 -> 'unknown'
    v2_fb = resample_m1_ohlcv_v2(m1_bid_fb, "15min", 15)
    assert str(v2_fb["open_quote_provenance"].iloc[fill_idx]) == "unknown"
    with pytest.raises(ValueError, match="unverified"):
        run_htf_backtest(v2_fb, _make_feat(len(v2_fb)), actions_buy, spec, cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2")
    # Explicit opt-out still works when intentionally requested
    recs_opt_out = run_htf_backtest(
        v2_fb, _make_feat(len(v2_fb)), actions_buy, spec,
        cost_config=CostConfig(cost_multiplier=1.0), pricing_version="v2", require_observed_quotes=False,
    )
    assert len(recs_opt_out) == 1


# ==============================================================================
# Item 5: Rollover schedule reconciliation & unmasked executable SELL reaching bar 47
# ==============================================================================


def test_item5_rollover_reconciliation_unmasked_executable_sell_reaches_bar47() -> None:
    """Reconcile bar 47 with schedule constants and prove an UNMASKED EXECUTABLE SELL (not a masked label)
    entered at bar 34 (16:45Z) reaches bar 47 (19:45-20:00Z = 15:45-16:00 EDT) while force_flat[47] == False.
    """
    assert DAILY_CLOSE_NY == (16, 55)
    assert DAILY_REOPEN_NY == (18, 0)
    cfg = CostConfig(cost_multiplier=1.0)

    times = pd.date_range("2025-06-11T08:00:00Z", periods=750, freq="1min", tz="UTC")
    idx = np.arange(750, dtype=np.float64)
    base = 3000.0 + 3.0 * np.sin(idx * 0.07) + 0.5 * np.cos(idx * 0.23)
    bo = base.copy()
    bc = np.roll(base, -1)
    bc[-1] = base[-1] + 0.20
    bh = np.maximum(bo, bc) + 1.20
    bl = np.minimum(bo, bc) - 1.20
    m1 = pd.DataFrame(
        {
            "time": times, "open": bo, "high": bh, "low": bl, "close": bc,
            "ask_open": bo + 0.24, "ask_high": bh + 1.10, "ask_low": bl + 0.24, "ask_close": bc + 0.24,
            "volume": np.full(750, 150.0),
        }
    )

    spec = STAGE32_TIMEFRAME_SPECS["M15"]
    _, feat = build_htf_dataset(m1, "M15", cost_config_1x=cfg)
    tf = resample_m1_ohlcv_v2(m1, "15min", 15)
    priced = apply_cost_floor_v2(tf, cfg, bar_minutes=15)

    assert pd.Timestamp(tf["time"].iloc[47]) == pd.Timestamp("2025-06-11T19:45:00Z")
    assert pd.Timestamp(tf["close_time"].iloc[47]) == pd.Timestamp("2025-06-11T20:00:00Z")
    assert float(priced["open_floor"].iloc[47]) == pytest.approx(0.24, abs=1e-9)
    assert float(priced["close_floor"].iloc[47]) == pytest.approx(0.32, abs=1e-9)
    assert str(priced["intrabar_ask_status"].iloc[47]) == "ambiguous_mixed_floor"

    sched = compute_calendar_schedule_arrays(tf["close_time"], reopen_cooldown_minutes=15, flat_buffer_minutes=5)
    assert float(sched["mins_until_break"][34]) == pytest.approx(250.0, abs=1e-9)
    assert float(sched["mins_until_break"][47]) == pytest.approx(55.0, abs=1e-9)
    assert bool(feat["bar_masked"].iloc[34]) is False
    assert bool(feat["force_flat"].iloc[47]) is False

    feat_exec = feat.copy()
    feat_exec["tf_atr_14"] = 10.0
    feat_exec["m5_atr_14"] = 2.0
    actions_sell = np.full(len(tf), LABEL_PERCH, dtype=np.int64)
    actions_sell[34] = LABEL_STRIKE_SELL
    with pytest.raises(NotImplementedError, match="bar 47.*ambiguous_mixed_floor"):
        run_htf_backtest(tf, feat_exec, actions_sell, spec, cost_config=cfg, pricing_version="v2")
