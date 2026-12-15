"""Single Shared Transaction-Cost Model (`apply_cost_floor`) for Features, Open-Gate, Labeling & Exit Simulator.

Ensures historical bars from the cheap-spread era (2024-09 -> 2026-01 flat $0.16) NEVER train or backtest
on tighter spreads than current live Exness XAUUSD execution costs:
  - Normal hours:   max(recorded_spread, $0.24) * cost_multiplier
  - Rollover hours (21:00-23:00 UTC): max(recorded_spread, $0.32) * cost_multiplier
  - Slippage:       0.02 * M5_ATR_14 * cost_multiplier
  - Sensitivity multipliers: 1.0x (base), 1.5x (stress), 2.0x (severe stress)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostConfig:
    """Shared cost-floor & slippage configuration used identically across the entire ML pipeline."""

    min_spread_normal: float = 0.24
    min_spread_rollover: float = 0.32
    rollover_hours_utc: tuple[int, ...] = (21, 22)
    slippage_atr_frac: float = 0.02
    cost_multiplier: float = 1.0


DEFAULT_COST_CONFIG = CostConfig()


def compute_effective_spread_array(
    candles_df: pd.DataFrame,
    config: CostConfig | None = None,
) -> np.ndarray:
    """Return per-bar effective spread array respecting normal/rollover floors and cost_multiplier."""
    cfg = config or DEFAULT_COST_CONFIG
    n = len(candles_df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    bid_close = candles_df["close"].to_numpy(dtype=np.float64)
    if "ask_close" in candles_df.columns:
        raw_ask_close = candles_df["ask_close"].to_numpy(dtype=np.float64)
        recorded_spread = np.maximum(0.0, raw_ask_close - bid_close)
    else:
        recorded_spread = np.zeros(n, dtype=np.float64)

    if "time" in candles_df.columns:
        hours = pd.to_datetime(candles_df["time"], utc=True).dt.hour.to_numpy(dtype=np.int64)
        is_rollover = np.isin(hours, np.asarray(cfg.rollover_hours_utc, dtype=np.int64))
    else:
        is_rollover = np.zeros(n, dtype=bool)

    floor = np.where(is_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    return np.maximum(recorded_spread, floor) * float(cfg.cost_multiplier)


def apply_cost_floor(
    candles_df: pd.DataFrame,
    config: CostConfig | None = None,
) -> pd.DataFrame:
    """Return a copy of `candles_df` with Ask OHLC & `effective_spread` adjusted to the shared cost floor.

    Idempotent when called again with the same `CostConfig` (`cost_multiplier=1.0`) because
    `recorded_spread` is preserved in the `recorded_spread` column when already present.
    """
    cfg = config or DEFAULT_COST_CONFIG
    out = candles_df.copy()
    if out.empty:
        out["effective_spread"] = pd.Series(dtype=np.float64)
        return out

    bid_open = out["open"].to_numpy(dtype=np.float64)
    bid_high = out["high"].to_numpy(dtype=np.float64)
    bid_low = out["low"].to_numpy(dtype=np.float64)
    bid_close = out["close"].to_numpy(dtype=np.float64)

    if "recorded_spread" in out.columns:
        recorded_spread = np.maximum(0.0, out["recorded_spread"].to_numpy(dtype=np.float64))
    elif "ask_close" in out.columns:
        recorded_spread = np.maximum(0.0, out["ask_close"].to_numpy(dtype=np.float64) - bid_close)
    else:
        recorded_spread = np.zeros(len(out), dtype=np.float64)

    if "time" in out.columns:
        hours = pd.to_datetime(out["time"], utc=True).dt.hour.to_numpy(dtype=np.int64)
        is_rollover = np.isin(hours, np.asarray(cfg.rollover_hours_utc, dtype=np.int64))
    else:
        is_rollover = np.zeros(len(out), dtype=bool)

    floor = np.where(is_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    eff_spread = np.maximum(recorded_spread, floor) * float(cfg.cost_multiplier)

    out["recorded_spread"] = recorded_spread
    out["effective_spread"] = eff_spread
    out["ask_open"] = bid_open + eff_spread
    out["ask_high"] = bid_high + eff_spread
    out["ask_low"] = bid_low + eff_spread
    out["ask_close"] = bid_close + eff_spread
    return out


def compute_slippage(atr: float, config: CostConfig | None = None) -> float:
    """Compute adversarial execution slippage in price units (`0.02 * M5_ATR * cost_multiplier`)."""
    cfg = config or DEFAULT_COST_CONFIG
    return max(0.0, float(atr)) * float(cfg.slippage_atr_frac) * float(cfg.cost_multiplier)
