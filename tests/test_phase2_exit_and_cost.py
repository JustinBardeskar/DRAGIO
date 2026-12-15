"""Phase 2 tests: unified exit simulator, backtester==live parity, shared cost floor,
deterministic calendar schedule, gap-through stop fills, feature versioning, N=2000 live fetch,
and fair full-window LightGBM-only baseline switch.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from backend.live_predictor import DragonflyLiveLoop
from ml_dragonfly.backtester import run_real_price_backtest
from ml_dragonfly.cost_model import (
    CostConfig,
    DEFAULT_COST_CONFIG,
    apply_cost_floor,
    compute_effective_spread_array,
    compute_slippage,
)
from ml_dragonfly.exit_simulator import (
    BASELINE_EXIT_CONFIG,
    BarSnapshot,
    ExitConfig,
    TradeExitState,
    step_trade_exit,
)
from ml_dragonfly.features import (
    FEATURES_VERSION,
    LIVE_PARITY_MIN_BARS,
    TSDN_FEATURE_NAMES,
    compute_meta_candidates,
    compute_tsdn_features,
)
from ml_dragonfly.labeling import (
    DEFAULT_R_MIN,
    LABEL_PERCH,
    LABEL_STRIKE_BUY,
    LABEL_STRIKE_SELL,
    build_simulator_labels,
)
from ml_dragonfly.market_schedule import (
    compute_calendar_schedule_arrays,
    is_in_scheduled_reopen_cooldown,
    minutes_until_scheduled_break,
    should_force_flat_before_break,
)
from ml_dragonfly.model import DragonflyEnsemble, FeatureVersionMismatchError
from ml_dragonfly.profit_manager import evaluate_open_trade_profit_action
from trading_engine.models import Candle


# ---------------------------------------------------------------------------
# Helpers for deterministic candle & feature fixtures
# ---------------------------------------------------------------------------


def _make_sequence_df(
    start_utc: datetime,
    bars: list[tuple[float, float, float, float]],
    *,
    spread: float = 0.24,
    atr: float = 4.0,
    kalman_vel: list[float] | None = None,
    ha_wick: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create matched M1 Bid/Ask candles_df and minimal features_df for parity replay."""
    rows = []
    frows = []
    for idx, (o, h, l, c) in enumerate(bars):
        t = start_utc + timedelta(minutes=idx)
        rows.append(
            {
                "time": t,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "ask_open": o + spread,
                "ask_high": h + spread,
                "ask_low": l + spread,
                "ask_close": c + spread,
                "volume": 100.0,
            }
        )
        frows.append(
            {
                "m5_atr_14": atr,
                "atr_14": atr,
                "kalman_velocity": kalman_vel[idx] if kalman_vel is not None else 0.3,
                "ha_wick_conviction": ha_wick[idx] if ha_wick is not None else 0.5,
            }
        )
    cdf = pd.DataFrame(rows)
    cdf["time"] = pd.to_datetime(cdf["time"], utc=True)
    fdf = pd.DataFrame(frows)
    return cdf, fdf


def _replay_live_manager_sequence(
    candles_df: pd.DataFrame,
    features_df: pd.DataFrame,
    *,
    entry_bar: int,
    side: str,
    exit_config: ExitConfig,
    cost_config: CostConfig,
    open_lots: float = 0.10,
) -> dict[str, Any]:
    """Replay the exact same M1 candle sequence through `evaluate_open_trade_profit_action` (next-bar open fill)."""
    priced = apply_cost_floor(candles_df, cost_config)
    fill_bar = entry_bar + 1
    atr_entry = float(features_df["m5_atr_14"].iloc[entry_bar])
    slip = compute_slippage(atr_entry, cost_config)
    if side == "BUY":
        entry_px = float(priced["ask_open"].iloc[fill_bar]) + slip
        sl_px = entry_px - float(exit_config.sl_atr_mult) * atr_entry
        tp_px = entry_px + float(exit_config.tp_atr_mult) * atr_entry
    else:
        entry_px = float(priced["open"].iloc[fill_bar]) - slip
        sl_px = entry_px + float(exit_config.sl_atr_mult) * atr_entry
        tp_px = entry_px - float(exit_config.tp_atr_mult) * atr_entry

    partial_taken = False
    be_armed = False
    trail_active = False
    trail_px: float | None = None
    peak_r = 0.0
    realized_r = 0.0
    rem_weight = 1.0
    rem_lots = open_lots

    for step_idx in range(1, len(priced) - entry_bar):
        j = entry_bar + step_idx
        bar_ts = pd.Timestamp(priced["time"].iloc[j]).to_pydatetime()
        dec = evaluate_open_trade_profit_action(
            side=side,
            entry_price=entry_px,
            stop_loss=sl_px,
            take_profit=tp_px,
            open_lots=rem_lots,
            live_bid=float(priced["close"].iloc[j]),
            live_ask=float(priced["ask_close"].iloc[j]),
            bid_open=float(priced["open"].iloc[j]),
            bid_high=float(priced["high"].iloc[j]),
            bid_low=float(priced["low"].iloc[j]),
            ask_open=float(priced["ask_open"].iloc[j]),
            ask_high=float(priced["ask_high"].iloc[j]),
            ask_low=float(priced["ask_low"].iloc[j]),
            atr_14=float(features_df["m5_atr_14"].iloc[j]),
            volume_min=Decimal("0.01"),
            volume_step=Decimal("0.01"),
            partial_tp_taken=partial_taken,
            breakeven_armed=be_armed,
            trailing_active=trail_active,
            trailing_stop_price=trail_px,
            peak_r=peak_r,
            realized_r=realized_r,
            remaining_weight=rem_weight,
            kalman_velocity=float(features_df["kalman_velocity"].iloc[j]),
            ha_wick_conviction=float(features_df["ha_wick_conviction"].iloc[j]),
            bars_held=step_idx - 1,
            max_bars=exit_config.max_bars,
            bar_time=bar_ts,
            advance_bar=True,
            exit_config=exit_config,
            cost_config=cost_config,
        )
        partial_taken = dec["partial_tp_taken"]
        be_armed = dec["breakeven_armed"]
        trail_active = dec["trailing_active"]
        trail_px = dec["trailing_stop_price"]
        peak_r = dec["peak_r"]
        realized_r = dec["realized_r"]
        rem_weight = dec["remaining_weight"]
        if dec["action"] == "PARTIAL_CLOSE":
            rem_lots = round(rem_lots - dec["close_volume"], 4)
        elif dec["action"] == "CLOSE_FULL":
            return {
                "exit_bar": j,
                "exit_tag": dec["exit_tag"],
                "total_r": dec["total_r"],
                "gap_stop_filled": dec["gap_stop_filled"],
            }

    return {"exit_bar": len(priced) - 1, "exit_tag": "END_OF_DATA", "total_r": realized_r, "gap_stop_filled": False}


# ---------------------------------------------------------------------------
# Item 1: N = 2000 live fetch pagination (2 calls, zero exness.py edits)
# ---------------------------------------------------------------------------


def test_live_fetch_paginates_to_2000_bars() -> None:
    assert LIVE_PARITY_MIN_BARS == 2000

    base = datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc)
    calls = {"get_candles": 0, "signed_get": 0}

    class _FakeAdapter:
        account_id = "21000218232"

        async def discover_access_point(self) -> str:
            return "https://ap-fake.exness.com"

        async def get_candles(self, sym: str, tf: str, count: int, price_type: str) -> list[Candle]:
            calls["get_candles"] += 1
            assert count == 1000
            assert price_type == "both"
            # Return newest 1000 bars: [base + 1000m .. base + 1999m]
            return [
                Candle(
                    instrument=sym,
                    timeframe=tf,
                    open_time=base + timedelta(minutes=1000 + i),
                    open=3000.0,
                    high=3001.0,
                    low=2999.0,
                    close=3000.5,
                    ask_open=3000.24,
                    ask_high=3001.24,
                    ask_low=2999.24,
                    ask_close=3000.74,
                    volume=50.0,
                    is_closed=True,
                )
                for i in range(1000)
            ]

        async def _signed_get(self, ap: str, path: str) -> dict[str, Any]:
            calls["signed_get"] += 1
            assert "count=-1000" in path
            # Return older 1000 bars: [base + 0m .. base + 999m]
            return {
                "candles": [
                    {
                        "time": (base + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "bid": {"open": 3000.0, "high": 3001.0, "low": 2999.0, "close": 3000.5},
                        "ask": {"open": 3000.24, "high": 3001.24, "low": 2999.24, "close": 3000.74},
                        "volume": 50.0,
                    }
                    for i in range(1000)
                ]
            }

    bars = asyncio.run(DragonflyLiveLoop._fetch_recent_m1_candles(_FakeAdapter(), "XAUUSD"))
    assert calls["get_candles"] == 1
    assert calls["signed_get"] == 1
    assert len(bars) == 2000
    assert bars[0].open_time == base
    assert bars[-1].open_time == base + timedelta(minutes=1999)
    assert all(bars[i].open_time < bars[i + 1].open_time for i in range(len(bars) - 1))


# ---------------------------------------------------------------------------
# Item 2: Feature versioning refuses incompatible models
# ---------------------------------------------------------------------------


def test_feature_version_refuses_legacy_and_mismatched_checkpoints(tmp_path: Path) -> None:
    # 1. Missing features_version (simulating pre-v6 legacy checkpoint)
    legacy_pt = tmp_path / "XAUUSD_M1_dragonfly.pt"
    torch.save({"arch": "transformer_v5", "n_features": len(TSDN_FEATURE_NAMES), "window_len": 64}, legacy_pt)
    with pytest.raises(FeatureVersionMismatchError, match="features_version"):
        DragonflyEnsemble.load(tmp_path, "XAUUSD")

    # 2. Wrong features_version stamped in checkpoint & meta.json
    torch.save(
        {
            "arch": "transformer_v5",
            "n_features": len(TSDN_FEATURE_NAMES),
            "window_len": 64,
            "features_version": "v5_old_kalman",
        },
        legacy_pt,
    )
    meta_path = tmp_path / "XAUUSD_M1_meta.json"
    meta_path.write_text(json.dumps({"features_version": "v5_old_kalman"}), encoding="utf-8")
    with pytest.raises(FeatureVersionMismatchError, match="v5_old_kalman"):
        DragonflyEnsemble.load(tmp_path, "XAUUSD")

    # 3. Also verify untouched legacy production model on disk (read-only) refuses to load
    prod_dir = Path("data/models")
    if (prod_dir / "XAUUSD_M1_dragonfly.pt").exists():
        with pytest.raises(FeatureVersionMismatchError):
            DragonflyEnsemble.load(prod_dir, "XAUUSD")


# ---------------------------------------------------------------------------
# Item 4: Deterministic calendar schedule (zero future knowledge)
# ---------------------------------------------------------------------------


def test_deterministic_calendar_schedule_rules() -> None:
    # Summer EDT (UTC-4): daily close is 16:55 ET = 20:55 UTC, reopen is 18:00 ET = 22:00 UTC
    assert minutes_until_scheduled_break(datetime(2026, 6, 10, 20, 50, tzinfo=timezone.utc)) == pytest.approx(5.0)
    assert should_force_flat_before_break(datetime(2026, 6, 10, 20, 50, tzinfo=timezone.utc), buffer_minutes=5) is True
    assert should_force_flat_before_break(datetime(2026, 6, 10, 20, 40, tzinfo=timezone.utc), buffer_minutes=5) is False

    # Reopen cooldown: 22:00-22:14 UTC (18:00-18:14 EDT) blocked; 22:15 UTC allowed
    assert is_in_scheduled_reopen_cooldown(datetime(2026, 6, 10, 22, 5, tzinfo=timezone.utc), cooldown_minutes=15) is True
    assert is_in_scheduled_reopen_cooldown(datetime(2026, 6, 10, 22, 15, tzinfo=timezone.utc), cooldown_minutes=15) is False

    # Winter EST (UTC-5): daily close is 16:55 ET = 21:55 UTC
    assert minutes_until_scheduled_break(datetime(2026, 1, 14, 21, 51, tzinfo=timezone.utc)) == pytest.approx(4.0)
    assert should_force_flat_before_break(datetime(2026, 1, 14, 21, 51, tzinfo=timezone.utc), buffer_minutes=5) is True

    # US Holiday early close: July 3, 2026 (observed Independence Day, Friday) closes early at 13:15 EDT = 17:15 UTC
    assert minutes_until_scheduled_break(datetime(2026, 7, 3, 17, 11, tzinfo=timezone.utc)) == pytest.approx(4.0)
    assert should_force_flat_before_break(datetime(2026, 7, 3, 17, 11, tzinfo=timezone.utc), buffer_minutes=5) is True

    # Vectorized array matches scalar functions identically
    ts_series = pd.Series(
        [
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            datetime(2026, 6, 10, 20, 52, tzinfo=timezone.utc),
            datetime(2026, 6, 10, 22, 5, tzinfo=timezone.utc),
            datetime(2026, 6, 10, 22, 20, tzinfo=timezone.utc),
        ]
    )
    arr = compute_calendar_schedule_arrays(ts_series, reopen_cooldown_minutes=15, flat_buffer_minutes=5)
    assert arr["force_flat"].tolist() == [False, True, False, False]
    assert arr["in_reopen_cooldown"].tolist() == [False, False, True, False]


# ---------------------------------------------------------------------------
# Item 5: Gap-through stop fills (fixed SL AND trailing/BE stop)
# ---------------------------------------------------------------------------


def test_gap_through_stop_fills_worse_than_sl_for_buy_and_sell() -> None:
    cfg = BASELINE_EXIT_CONFIG
    cost = CostConfig(slippage_atr_frac=0.02, cost_multiplier=1.0)
    # Fixed SL BUY: entry=3000, SL=2995 (risk=5), bar opens at 2985 -> fills at 2985 - slip (~-3.0R, NOT -1.0R!)
    st_buy = TradeExitState(
        side="BUY",
        entry_price=3000.0,
        initial_stop_loss=2995.0,
        stop_loss=2995.0,
        take_profit=3012.0,
        entry_atr=4.0,
        max_bars=45,
    )
    bar_gap_down = BarSnapshot(
        bid_open=2985.0,
        bid_high=2988.0,
        bid_low=2984.0,
        bid_close=2986.0,
        ask_open=2985.24,
        ask_high=2988.24,
        ask_low=2984.24,
        ask_close=2986.24,
        atr=4.0,
        time=datetime(2026, 6, 10, 14, 1, tzinfo=timezone.utc),
    )
    dec_buy = step_trade_exit(st_buy, bar_gap_down, exit_config=cfg, cost_config=cost)
    assert dec_buy.action == "CLOSE_FULL"
    assert dec_buy.exit_tag == "GAP_STOP_LOSS"
    assert dec_buy.gap_stop_filled is True
    slip = compute_slippage(4.0, cost)
    assert dec_buy.fill_price == pytest.approx(2985.0 - slip)
    assert dec_buy.total_r < -2.9  # strictly worse than -1.0R!

    # Fixed SL SELL: entry=3000, SL=3005 (risk=5), bar ask opens at 3015 -> fills at 3015 + slip (~-3.0R!)
    st_sell = TradeExitState(
        side="SELL",
        entry_price=3000.0,
        initial_stop_loss=3005.0,
        stop_loss=3005.0,
        take_profit=2988.0,
        entry_atr=4.0,
        max_bars=45,
    )
    bar_gap_up = BarSnapshot(
        bid_open=3014.76,
        bid_high=3016.0,
        bid_low=3014.0,
        bid_close=3015.0,
        ask_open=3015.0,
        ask_high=3016.24,
        ask_low=3014.24,
        ask_close=3015.24,
        atr=4.0,
        time=datetime(2026, 6, 10, 14, 1, tzinfo=timezone.utc),
    )
    dec_sell = step_trade_exit(st_sell, bar_gap_up, exit_config=cfg, cost_config=cost)
    assert dec_sell.action == "CLOSE_FULL"
    assert dec_sell.exit_tag == "GAP_STOP_LOSS"
    assert dec_sell.gap_stop_filled is True
    assert dec_sell.fill_price == pytest.approx(3015.0 + slip)
    assert dec_sell.total_r < -2.9

    # Trailing stop gap-through: trailing SL armed at 3006, bar opens at 2998 -> fills at 2998 - slip!
    st_trail = TradeExitState(
        side="BUY",
        entry_price=3000.0,
        initial_stop_loss=2995.0,
        stop_loss=3006.0,
        take_profit=3020.0,
        entry_atr=4.0,
        max_bars=45,
        breakeven_armed=True,
        trailing_active=True,
        peak_r=2.0,
    )
    bar_trail_gap = BarSnapshot(
        bid_open=2998.0,
        bid_high=3001.0,
        bid_low=2997.0,
        bid_close=3000.0,
        ask_open=2998.24,
        ask_high=3001.24,
        ask_low=2997.24,
        ask_close=3000.24,
        atr=4.0,
        time=datetime(2026, 6, 10, 14, 5, tzinfo=timezone.utc),
    )
    dec_trail = step_trade_exit(st_trail, bar_trail_gap, exit_config=cfg, cost_config=cost)
    assert dec_trail.action == "CLOSE_FULL"
    assert dec_trail.exit_tag == "GAP_TRAILING_PROFIT"
    assert dec_trail.gap_stop_filled is True
    assert dec_trail.fill_price == pytest.approx(2998.0 - slip)
    assert dec_trail.total_r < 0.0  # gap through trailing stop turns winner into real loss


# ---------------------------------------------------------------------------
# Item 8: Shared Cost Floor (single source of truth across all modules)
# ---------------------------------------------------------------------------


def test_shared_cost_floor_normal_rollover_multipliers_and_single_source() -> None:
    times = [
        datetime(2025, 6, 10, 14, 0, tzinfo=timezone.utc),  # normal, flat $0.16 recorded -> $0.24
        datetime(2025, 6, 10, 21, 30, tzinfo=timezone.utc),  # rollover (21-23 UTC), $0.16 -> $0.32
        datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),  # real wider spread $0.45 -> preserved
    ]
    raw = pd.DataFrame(
        {
            "time": pd.to_datetime(times, utc=True),
            "open": [3000.0, 3000.0, 3000.0],
            "high": [3001.0, 3001.0, 3001.0],
            "low": [2999.0, 2999.0, 2999.0],
            "close": [3000.0, 3000.0, 3000.0],
            "ask_open": [3000.16, 3000.16, 3000.45],
            "ask_high": [3001.16, 3001.16, 3001.45],
            "ask_low": [2999.16, 2999.16, 2999.45],
            "ask_close": [3000.16, 3000.16, 3000.45],
            "volume": [100.0, 100.0, 100.0],
        }
    )

    c1 = apply_cost_floor(raw, DEFAULT_COST_CONFIG)
    assert c1["effective_spread"].tolist() == pytest.approx([0.24, 0.32, 0.45])
    assert (c1["ask_close"] - c1["close"]).tolist() == pytest.approx([0.24, 0.32, 0.45])

    c15 = apply_cost_floor(raw, CostConfig(cost_multiplier=1.5))
    assert c15["effective_spread"].tolist() == pytest.approx([0.36, 0.48, 0.675])

    c20 = apply_cost_floor(raw, CostConfig(cost_multiplier=2.0))
    assert c20["effective_spread"].tolist() == pytest.approx([0.48, 0.64, 0.90])

    # Verify compute_tsdn_features & Open-Gate consume apply_cost_floor (NOT raw $0.16)
    base = datetime(2025, 6, 10, 10, 0, tzinfo=timezone.utc)
    n_bars = 120
    cheap_df = pd.DataFrame(
        {
            "time": pd.to_datetime([base + timedelta(minutes=i) for i in range(n_bars)], utc=True),
            "open": [3000.0 + 0.05 * i for i in range(n_bars)],
            "high": [3000.6 + 0.05 * i for i in range(n_bars)],
            "low": [2999.4 + 0.05 * i for i in range(n_bars)],
            "close": [3000.2 + 0.05 * i for i in range(n_bars)],
            "ask_open": [3000.16 + 0.05 * i for i in range(n_bars)],
            "ask_high": [3000.76 + 0.05 * i for i in range(n_bars)],
            "ask_low": [2999.56 + 0.05 * i for i in range(n_bars)],
            "ask_close": [3000.36 + 0.05 * i for i in range(n_bars)],
            "volume": [100.0] * n_bars,
        }
    )
    feats_1x = compute_tsdn_features(cheap_df, cost_config=DEFAULT_COST_CONFIG)
    assert float(feats_1x["spread"].min()) >= 0.24 - 1e-9
    feats_2x = compute_tsdn_features(cheap_df, cost_config=CostConfig(cost_multiplier=2.0))
    assert float(feats_2x["spread"].min()) >= 0.48 - 1e-9
    # Open-Gate uses the floored spread_to_atr / spread_to_m5 directly
    gate_1x = compute_meta_candidates(feats_1x, symbol="XAUUSD") != 0
    gate_2x = compute_meta_candidates(feats_2x, symbol="XAUUSD") != 0
    assert int(gate_2x.sum()) <= int(gate_1x.sum())

    # Static source audit: no modeling/simulator module computes raw `ask_close - close` outside cost_model.py
    for rel in (
        "ml_dragonfly/features.py",
        "ml_dragonfly/labeling.py",
        "ml_dragonfly/backtester.py",
        "ml_dragonfly/exit_simulator.py",
        "ml_dragonfly/profit_manager.py",
    ):
        src = Path(rel).read_text(encoding="utf-8")
        assert "ask_close - " not in src, f"{rel} recomputed raw spread separately from cost_model.py!"
        assert '["ask_close"] -' not in src, f"{rel} recomputed raw spread separately from cost_model.py!"


# ---------------------------------------------------------------------------
# Item 6 & 10: Exact Backtester == Live Profit Manager Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scenario,side,start_utc,bars,exit_cfg,expected_tag",
    [
        # (a) Fixed SL hit (BUY): fill bar 1 open=3000 -> entry=3000.32, sl=2995.12 (1.3*4), tp=3009.92 (2.4*4)
        (
            "sl_hit_buy",
            "BUY",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3001.0, 2999.5, 3000.0),
                (3000.0, 3000.5, 2999.0, 2999.2),
                (2999.0, 2999.2, 2994.0, 2995.0),
                (2995.0, 2996.0, 2994.0, 2995.5),
            ],
            BASELINE_EXIT_CONFIG,
            "STOP_LOSS",
        ),
        # (b) Gap-through SL hit (BUY): fill bar 1 open=3000 -> bar 2 gaps open at 2990.0 (< SL 2995.12)
        (
            "sl_gap_buy",
            "BUY",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3001.0, 2999.5, 3000.0),
                (3000.0, 3000.5, 2999.0, 2999.2),
                (2990.0, 2991.0, 2989.0, 2990.5),
                (2990.5, 2992.0, 2990.0, 2991.0),
            ],
            BASELINE_EXIT_CONFIG,
            "GAP_STOP_LOSS",
        ),
        # (c) Fixed TP hit (SELL): fill bar 1 open=2999.5 -> entry=2999.42, sl=3004.62, tp=2989.82
        (
            "tp_hit_sell",
            "SELL",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3000.5, 2999.5, 3000.0),
                (2999.5, 3000.0, 2995.0, 2996.0),
                (2996.0, 2996.5, 2988.0, 2989.0),
                (2989.0, 2990.0, 2988.0, 2989.5),
            ],
            BASELINE_EXIT_CONFIG,
            "TAKE_PROFIT",
        ),
        # (d) Conservative SL-before-TP tie-break when same M1 bar spans both SL and TP
        (
            "conservative_sl_before_tp",
            "BUY",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3001.0, 2999.5, 3000.0),
                (3000.0, 3015.0, 2992.0, 3012.0),
                (3012.0, 3013.0, 3011.0, 3012.5),
            ],
            BASELINE_EXIT_CONFIG,
            "STOP_LOSS",
        ),
        # (e) Time exit (max_bars=3)
        (
            "time_exit",
            "BUY",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3000.5, 2999.5, 3000.0),
                (3000.1, 3001.0, 2999.8, 3000.5),
                (3000.5, 3001.2, 3000.0, 3000.8),
                (3000.8, 3001.5, 3000.2, 3001.0),
                (3001.0, 3002.0, 3000.5, 3001.5),
            ],
            ExitConfig(max_bars=3),
            "TIME_EXIT",
        ),
        # (f) Force flat before scheduled daily break (16:55 EDT = 20:55 UTC, entry at 20:44 = 11m before break -> allowed, flattened at 20:50 = 5m before break)
        (
            "flat_before_break",
            "BUY",
            datetime(2026, 6, 10, 20, 44, tzinfo=timezone.utc),
            [
                (3000.0, 3000.5, 2999.5, 3000.0),  # 20:44 UTC (11m before break -> entry allowed)
                (3000.1, 3000.6, 2999.8, 3000.2),  # 20:45
                (3000.2, 3000.7, 2999.9, 3000.3),  # 20:46
                (3000.3, 3000.8, 3000.0, 3000.4),  # 20:47
                (3000.4, 3000.9, 3000.1, 3000.5),  # 20:48
                (3000.5, 3001.0, 3000.2, 3000.6),  # 20:49
                (3000.6, 3001.1, 3000.3, 3000.7),  # 20:50 UTC (5m before break -> FLAT_BEFORE_BREAK!)
                (3000.7, 3001.0, 3000.0, 3000.5),
            ],
            ExitConfig(max_bars=48, use_flat_before_break=True, flat_buffer_minutes=5, min_entry_minutes_before_break=10),
            "FLAT_BEFORE_BREAK",
        ),
        # (g) Partial close + Breakeven + ATR Trail (explicitly enabled): fill bar 1 open=3000.0 -> entry=3000.32, sl=2995.12 (R=5.2), tp=3009.92
        (
            "partial_be_trail",
            "BUY",
            datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),
            [
                (3000.0, 3000.5, 2999.5, 3000.0),
                (3000.0, 3006.5, 2999.8, 3006.3),  # +1.15R -> 50% partial close + BE armed
                (3006.3, 3009.0, 3006.0, 3008.4),  # +1.55R (< TP 3009.92!) -> ATR trail armed at 3008.4 - 4.0 = 3004.4
                (3008.0, 3008.2, 3003.0, 3003.5),  # dips to 3003.0 <= trail 3004.4 -> TRAILING_PROFIT
                (3003.5, 3004.0, 3003.0, 3003.8),
            ],
            ExitConfig(
                use_partial_close=True,
                use_breakeven_lock=True,
                use_atr_trail=True,
            ),
            "TRAILING_PROFIT",
        ),
    ],
)
def test_backtester_and_live_profit_manager_exact_parity(
    scenario: str,
    side: str,
    start_utc: datetime,
    bars: list[tuple[float, float, float, float]],
    exit_cfg: ExitConfig,
    expected_tag: str,
) -> None:
    cdf, fdf = _make_sequence_df(start_utc, bars, spread=0.24, atr=4.0)
    actions = np.full(len(cdf), LABEL_PERCH, dtype=np.int64)
    actions[0] = LABEL_STRIKE_BUY if side == "BUY" else LABEL_STRIKE_SELL

    bt = run_real_price_backtest(
        cdf,
        fdf,
        actions,
        exit_config=exit_cfg,
        cost_config=DEFAULT_COST_CONFIG,
    )
    assert bt.trades_taken == 1, f"{scenario}: expected 1 trade in backtest"
    bt_rec = bt.trade_records[0]

    live_rec = _replay_live_manager_sequence(
        cdf,
        fdf,
        entry_bar=0,
        side=side,
        exit_config=exit_cfg,
        cost_config=DEFAULT_COST_CONFIG,
    )

    assert bt_rec["exit_tag"] == expected_tag
    assert live_rec["exit_tag"] == expected_tag
    assert live_rec["exit_bar"] == bt_rec["exit_bar"]
    assert live_rec["total_r"] == pytest.approx(bt_rec["pnl_r"], abs=1e-3)
    assert live_rec["gap_stop_filled"] == bt_rec["gap_stop_filled"]


def test_momentum_exit_off_in_baseline_and_parity_when_enabled() -> None:
    start_utc = datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc)
    bars = [
        (3000.0, 3000.5, 2999.5, 3000.0),  # signal bar 0
        (3000.0, 3008.5, 2999.8, 3008.2),  # fill bar 1 open=3000.0 -> entry=3000.32 (R=5.2), close=3008.2 (+1.515R < TP 3009.92)
        (3008.2, 3008.4, 3007.0, 3007.5),
    ]
    cdf, fdf = _make_sequence_df(
        start_utc,
        bars,
        spread=0.24,
        atr=4.0,
        kalman_vel=[0.3, -0.50, -0.50],
        ha_wick=[0.5, -0.60, -0.60],
    )
    actions = np.array([LABEL_STRIKE_BUY, LABEL_PERCH, LABEL_PERCH], dtype=np.int64)

    # 1. Baseline (use_momentum_exit=False): must NOT close on momentum flip
    bt_base = run_real_price_backtest(
        cdf, fdf, actions, exit_config=ExitConfig(max_bars=2), cost_config=DEFAULT_COST_CONFIG
    )
    live_base = _replay_live_manager_sequence(
        cdf, fdf, entry_bar=0, side="BUY", exit_config=ExitConfig(max_bars=2), cost_config=DEFAULT_COST_CONFIG
    )
    assert bt_base.trade_records[0]["exit_tag"] == "TIME_EXIT"
    assert live_base["exit_tag"] == "TIME_EXIT"
    assert live_base["total_r"] == pytest.approx(bt_base.trade_records[0]["pnl_r"], abs=1e-3)

    # 2. Explicitly enabled (use_momentum_exit=True): BOTH backtester and live close on bar 1 with MOMENTUM_PROFIT_LOCK
    mom_cfg = ExitConfig(max_bars=10, use_momentum_exit=True)
    bt_mom = run_real_price_backtest(cdf, fdf, actions, exit_config=mom_cfg, cost_config=DEFAULT_COST_CONFIG)
    live_mom = _replay_live_manager_sequence(
        cdf, fdf, entry_bar=0, side="BUY", exit_config=mom_cfg, cost_config=DEFAULT_COST_CONFIG
    )
    assert bt_mom.trade_records[0]["exit_tag"] == "MOMENTUM_PROFIT_LOCK"
    assert live_mom["exit_tag"] == "MOMENTUM_PROFIT_LOCK"
    assert live_mom["exit_bar"] == bt_mom.trade_records[0]["exit_bar"] == 1
    assert live_mom["total_r"] == pytest.approx(bt_mom.trade_records[0]["pnl_r"], abs=1e-3)


# ---------------------------------------------------------------------------
# Item 11: Fair LightGBM-only switch trains on FULL training window
# ---------------------------------------------------------------------------


def test_lgbm_only_switch_trains_on_full_window_and_saves_version(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_rows = 420
    n_feat = len(TSDN_FEATURE_NAMES)
    X = rng.normal(size=(n_rows, n_feat)).astype(np.float32)
    y = np.zeros(n_rows, dtype=np.int64)
    y[70::5] = LABEL_STRIKE_BUY
    y[72::5] = LABEL_STRIKE_SELL
    t_bars = np.full(n_rows, 20.0, dtype=np.float32)

    ens = DragonflyEnsemble(window_len=64, use_transformer=False)
    stats = ens.fit(X, y, t_bars, epochs=1)

    expected_windows = n_rows - 64 + 1
    assert stats["use_transformer"] is False
    assert stats["features_version"] == FEATURES_VERSION
    assert stats["nn_train_windows"] == 0
    assert stats["lgb_train_windows"] == expected_windows
    assert stats["stacking_purge_bars"] == 0
    assert ens.use_transformer is False
    assert ens.nn_weight == 0.0

    # Save & reload cleanly with version stamp
    ens.save(tmp_path, "XAUUSD", metadata={"test": True})
    reloaded = DragonflyEnsemble.load(tmp_path, "XAUUSD")
    assert reloaded.use_transformer is False
    assert reloaded.features_version == FEATURES_VERSION

    pred = reloaded.predict_batch(X[-80:])
    assert pred["probs"].shape == (80, 3)
    assert np.all(np.isfinite(pred["probs"]))


# ---------------------------------------------------------------------------
# Item 7 (Phase 2 Decisions #2a-2g): Unified Simulator Labels & Cost Isolation
# ---------------------------------------------------------------------------


def test_labeler_exact_parity_with_step_trade_exit_and_backtester_on_1000_entries() -> None:
    """Prove vectorized labeler == direct step_trade_exit == run_real_price_backtest on 1,000 random entries."""
    rng = np.random.default_rng(2026)
    n_bars = 4500
    base = datetime(2026, 6, 8, 6, 0, tzinfo=timezone.utc)  # Monday morning UTC, spans 3 daily breaks
    times = [base + timedelta(minutes=i) for i in range(n_bars)]
    closes = 3300.0 + np.cumsum(rng.normal(0.0, 1.4, size=n_bars))
    opens = np.concatenate(([closes[0]], closes[:-1] + rng.normal(0.0, 0.35, size=n_bars - 1)))
    # Inject occasional sharp gaps so gap-through stop fills are also tested across both paths
    gap_bars = rng.choice(np.arange(100, n_bars - 100), size=20, replace=False)
    for gb in gap_bars:
        opens[gb] += rng.choice([-12.0, 12.0])
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.9, 0.5, size=n_bars))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.9, 0.5, size=n_bars))
    spreads = np.full(n_bars, 0.24, dtype=np.float64)

    cdf = pd.DataFrame(
        {
            "time": pd.to_datetime(times, utc=True),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "ask_open": opens + spreads,
            "ask_high": highs + spreads,
            "ask_low": lows + spreads,
            "ask_close": closes + spreads,
            "volume": np.full(n_bars, 100.0),
        }
    )
    fdf = compute_tsdn_features(cdf, cost_config=DEFAULT_COST_CONFIG)

    # 1. Exact parity: vectorized baseline labeler vs direct step_trade_exit loop across ALL valid bars
    ds_vec = build_simulator_labels(cdf, fdf, r_min=DEFAULT_R_MIN, use_vectorized=True)
    ds_exact = build_simulator_labels(cdf, fdf, r_min=DEFAULT_R_MIN, use_vectorized=False)

    assert np.array_equal(ds_vec.valid_mask, ds_exact.valid_mask)
    assert np.allclose(ds_vec.buy_net_r, ds_exact.buy_net_r, atol=1e-12, rtol=0.0)
    assert np.allclose(ds_vec.sell_net_r, ds_exact.sell_net_r, atol=1e-12, rtol=0.0)
    assert np.array_equal(ds_vec.buy_exit_bars, ds_exact.buy_exit_bars)
    assert np.array_equal(ds_vec.sell_exit_bars, ds_exact.sell_exit_bars)
    assert np.array_equal(ds_vec.buy_exit_tags, ds_exact.buy_exit_tags)
    assert np.array_equal(ds_vec.sell_exit_tags, ds_exact.sell_exit_tags)
    assert np.array_equal(ds_vec.buy_labels, ds_exact.buy_labels)
    assert np.array_equal(ds_vec.sell_labels, ds_exact.sell_labels)
    assert np.array_equal(ds_vec.labels, ds_exact.labels)

    # 2. Exact parity: labeler net_r == backtester pnl_r on 1,000 random valid entries (500 BUY + 500 SELL)
    valid_idxs = np.flatnonzero(ds_vec.valid_mask)
    assert len(valid_idxs) >= 1000
    sampled = rng.choice(valid_idxs, size=1000, replace=False)

    # Evaluate each sampled entry in isolation on its local [idx : idx + max_bars + 2] window through backtester
    max_b = BASELINE_EXIT_CONFIG.max_bars
    for k, idx in enumerate(sampled):
        ii = int(idx)
        is_buy = (k % 2 == 0)
        sl_end = min(n_bars, ii + max_b + 2)
        sub_c = cdf.iloc[ii:sl_end].reset_index(drop=True)
        sub_f = fdf.iloc[ii:sl_end].reset_index(drop=True)
        act = np.zeros(len(sub_c), dtype=np.int64)
        act[0] = LABEL_STRIKE_BUY if is_buy else LABEL_STRIKE_SELL
        bt = run_real_price_backtest(
            sub_c, sub_f, act, exit_config=BASELINE_EXIT_CONFIG, cost_config=DEFAULT_COST_CONFIG
        )
        assert bt.trades_taken == 1
        rec = bt.trade_records[0]
        exp_r = float(ds_vec.buy_net_r[ii] if is_buy else ds_vec.sell_net_r[ii])
        exp_ex = int(ds_vec.buy_exit_bars[ii] if is_buy else ds_vec.sell_exit_bars[ii]) - ii
        exp_tag = str(ds_vec.buy_exit_tags[ii] if is_buy else ds_vec.sell_exit_tags[ii])
        assert rec["pnl_r"] == pytest.approx(exp_r, abs=1e-12)
        assert rec["exit_bar"] == exp_ex
        assert rec["exit_tag"] == exp_tag


def test_labeler_independent_sides_and_calendar_mask_exclusion() -> None:
    """Verify independent BUY/SELL labels, 3-class tie-break, and weight-0 exclusion of calendar-masked bars."""
    # Start right before a daily break (20:30 UTC -> 20:55 UTC break) so early bars are calendar-masked
    start_utc = datetime(2026, 6, 10, 20, 30, tzinfo=timezone.utc)
    n_bars = 120
    # Flat during break window, then strong rally after reopen+cooldown
    bars = [(3000.0 + 0.02 * i, 3000.3 + 0.02 * i, 2999.7 + 0.02 * i, 3000.0 + 0.02 * i) for i in range(25)]
    # Jump to reopen 22:00 UTC (18:00 EDT)
    times = [start_utc + timedelta(minutes=i) for i in range(25)]
    reopen_utc = datetime(2026, 6, 10, 22, 0, tzinfo=timezone.utc)
    for k in range(n_bars - 25):
        times.append(reopen_utc + timedelta(minutes=k))
        px = 3000.0 + 0.6 * k
        bars.append((px, px + 0.8, px - 0.2, px + 0.5))

    cdf = pd.DataFrame(
        {
            "time": pd.to_datetime(times, utc=True),
            "open": [b[0] for b in bars],
            "high": [b[1] for b in bars],
            "low": [b[2] for b in bars],
            "close": [b[3] for b in bars],
            "ask_open": [b[0] + 0.24 for b in bars],
            "ask_high": [b[1] + 0.24 for b in bars],
            "ask_low": [b[2] + 0.24 for b in bars],
            "ask_close": [b[3] + 0.24 for b in bars],
            "volume": [100.0] * len(bars),
        }
    )
    fdf = pd.DataFrame({"m5_atr_14": [4.0] * len(bars), "atr_14": [4.0] * len(bars)})

    ds = build_simulator_labels(cdf, fdf, r_min=0.50, exit_config=ExitConfig(max_bars=20))
    # Pre-break bars (0..24) and 15-min reopen cooldown bars (25..39) MUST be masked (valid_mask=False)
    assert not np.any(ds.valid_mask[:40])
    assert np.all(ds.buy_exit_tags[:40] == "MASKED")
    # Post-cooldown strong rally bars (40..99) are valid, BUY wins (+TP >= 0.5R), SELL loses (SL < 0)
    assert np.all(ds.valid_mask[40:95])
    assert np.all(ds.buy_labels[40:95] == 1)
    assert np.all(ds.sell_labels[40:95] == 0)
    assert np.all(ds.labels[40:95] == LABEL_STRIKE_BUY)


def test_cost_stress_multipliers_affect_fills_only_never_features_gate_or_labels() -> None:
    """Item 2e: Labels/features/Open-Gate use 1.0x ONLY; 1.5x/2.0x apply strictly to fills in backtester."""
    base = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc)
    n_bars = 400
    rng = np.random.default_rng(123)
    closes = 3300.0 + np.cumsum(rng.normal(0.0, 1.5, size=n_bars))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + 1.2
    lows = np.minimum(opens, closes) - 1.2
    cdf = pd.DataFrame(
        {
            "time": pd.to_datetime([base + timedelta(minutes=i) for i in range(n_bars)], utc=True),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "ask_open": opens + 0.16,
            "ask_high": highs + 0.16,
            "ask_low": lows + 0.16,
            "ask_close": closes + 0.16,
            "volume": [100.0] * n_bars,
        }
    )
    fdf_1x = compute_tsdn_features(cdf, cost_config=DEFAULT_COST_CONFIG)

    # 1. Labeling MUST reject cost_multiplier != 1.0
    with pytest.raises(ValueError, match="1.0x costs ONLY"):
        build_simulator_labels(cdf, fdf_1x, cost_config=CostConfig(cost_multiplier=1.5))

    # 2. Same 1.0x features & actions evaluated at 1.0x, 1.5x, 2.0x fill costs -> strictly higher avg_cost_r
    gate = compute_meta_candidates(fdf_1x, symbol="XAUUSD") != 0
    actions = np.zeros(n_bars, dtype=np.int64)
    last_i = -100
    for idx in range(40, n_bars - 60):
        if gate[idx] and (idx - last_i) >= 55:
            actions[idx] = LABEL_STRIKE_BUY
            last_i = idx

    bt_1x = run_real_price_backtest(cdf, fdf_1x, actions, cost_config=CostConfig(cost_multiplier=1.0))
    bt_15x = run_real_price_backtest(cdf, fdf_1x, actions, cost_config=CostConfig(cost_multiplier=1.5))
    bt_2x = run_real_price_backtest(cdf, fdf_1x, actions, cost_config=CostConfig(cost_multiplier=2.0))

    assert bt_1x.trades_taken >= 2
    assert bt_1x.trades_taken == bt_15x.trades_taken == bt_2x.trades_taken
    assert [r["signal_bar"] for r in bt_1x.trade_records] == [r["signal_bar"] for r in bt_2x.trade_records]
    assert bt_1x.avg_cost_r < bt_15x.avg_cost_r < bt_2x.avg_cost_r
    assert bt_2x.expectancy_r <= bt_1x.expectancy_r + 1e-9


def test_dst_aware_rollover_cost_window_summer_and_winter() -> None:
    """Cost-only DST fix: mins_before_close < 60 OR mins_since_reopen < 60 (America/New_York)."""
    times = [
        # Summer EDT (UTC-4): daily close 16:55 EDT = 20:55 UTC, reopen 18:00 EDT = 22:00 UTC
        datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc),   # 10:00 EDT -> normal ($0.24)
        datetime(2026, 6, 10, 20, 30, tzinfo=timezone.utc),  # 16:30 EDT (25m before close) -> rollover ($0.32)
        datetime(2026, 6, 10, 22, 15, tzinfo=timezone.utc),  # 18:15 EDT (15m after reopen) -> rollover ($0.32)
        datetime(2026, 6, 10, 23, 15, tzinfo=timezone.utc),  # 19:15 EDT (75m after reopen) -> normal ($0.24)
        # Winter EST (UTC-5): daily close 16:55 EST = 21:55 UTC, reopen 18:00 EST = 23:00 UTC
        datetime(2026, 2, 11, 20, 30, tzinfo=timezone.utc),  # 15:30 EST (85m before close) -> normal ($0.24)
        datetime(2026, 2, 11, 21, 30, tzinfo=timezone.utc),  # 16:30 EST (25m before close) -> rollover ($0.32)
        datetime(2026, 2, 11, 23, 15, tzinfo=timezone.utc),  # 18:15 EST (15m after reopen) -> rollover ($0.32)
        datetime(2026, 2, 12, 0, 15, tzinfo=timezone.utc),   # 19:15 EST (75m after reopen) -> normal ($0.24)
    ]
    n = len(times)
    raw = pd.DataFrame(
        {
            "time": pd.to_datetime(times, utc=True),
            "open": [3300.0] * n,
            "high": [3301.0] * n,
            "low": [3299.0] * n,
            "close": [3300.0] * n,
            "ask_open": [3300.16] * n,
            "ask_high": [3301.16] * n,
            "ask_low": [3299.16] * n,
            "ask_close": [3300.16] * n,
            "volume": [100.0] * n,
        }
    )
    expected = [0.24, 0.32, 0.32, 0.24, 0.24, 0.32, 0.32, 0.24]
    floored = apply_cost_floor(raw, DEFAULT_COST_CONFIG)
    arr = compute_effective_spread_array(raw, DEFAULT_COST_CONFIG)
    assert floored["effective_spread"].tolist() == pytest.approx(expected)
    assert arr.tolist() == pytest.approx(expected)
    # Idempotency check
    floored2 = apply_cost_floor(floored, DEFAULT_COST_CONFIG)
    assert floored2["effective_spread"].tolist() == pytest.approx(expected)


