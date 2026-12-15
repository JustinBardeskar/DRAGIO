"""Frozen Causal Raw OHLC+Tick-Volume Feature Builder (`ml_dragonfly/raw_ohlc_features.py`) for Variant V18.

STRICTLY FROZEN with the Transformer Experiment Line Pre-Registration commit.
Do NOT modify formulas after commit.

Exact 5-channel price-level-invariant causal formulas on resampled M15 Bid OHLC + Exness tick volume:
  - `tf_atr_14`: causal 14-bar Wilder EMA ATR on Bid OHLC (`max(tf_atr_14, 1e-6)`).
  - `prev_close`: `close.shift(1)` filled at bar 0 with `open[0]` (strictly causal).
  1. `r_gap     = clip((open - prev_close) / tf_atr_14, -6.0, 6.0)`
  2. `r_ho      = clip((high - open) / tf_atr_14, 0.0, 6.0)`
  3. `r_lo      = clip((low - open) / tf_atr_14, -6.0, 0.0)`
  4. `r_co      = clip((close - open) / tf_atr_14, -6.0, 6.0)`
  5. `log_vol_z = clip((lv - ema20(lv)) / max(ewm_std20(lv), 1e-4), -6.0, 6.0)`
     where `lv = log1p(max(tick_volume, 0.0))`, `ema20 = ewm(span=20, adjust=False).mean()`,
     and `ewm_std20 = ewm(span=20, adjust=False).std().fillna(1.0)`.

Volume note: Exness XAUUSD CFD `/candles` returns integer broker tick volume (quote counts per M1 bar,
summed causally into M15 bars), not centralized exchange contract volume.

Guarantees:
  - Shares exact M15 bar resampling, `tf_atr_14`, `m5_atr_14`, `spread_gate_pass`, `bar_masked`,
    and `force_flat` metadata from frozen `ml_dragonfly/htf_features.py`.
  - Exact truncation invariance: all 5 channels at bar `t` are bit-identical when all M1 bars
    strictly after `t + bar_minutes` are removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG
from ml_dragonfly.htf_features import TimeframeName, build_htf_dataset

RAW_OHLC_FEATURES: list[str] = [
    "r_gap",
    "r_ho",
    "r_lo",
    "r_co",
    "log_vol_z",
]


def build_raw_ohlc_features(
    m1_df: pd.DataFrame,
    tf_name: TimeframeName = "M15",
    *,
    cost_config_1x: CostConfig = DEFAULT_COST_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causally resampled TF Bid/Ask candles & frozen 5-channel Raw OHLC+Tick-Volume features.

    Returns `(tf_candles_df, raw_features_df)` aligned row-for-row with `build_htf_dataset`.
    Includes execution/gating metadata columns (`tf_atr_14`, `m5_atr_14`, `effective_spread_1x`,
    `spread_gate_pass`, `is_partial`, `calendar_masked`, `bar_masked`, `force_flat`) directly
    copied from `build_htf_dataset` for exact parity across V13-V18.
    """
    tf_df, htf_feat_df = build_htf_dataset(m1_df, tf_name, cost_config_1x=cost_config_1x)
    n = len(tf_df)
    if n == 0:
        return tf_df, pd.DataFrame(columns=RAW_OHLC_FEATURES)

    o = tf_df["open"].to_numpy(dtype=np.float64)
    h = tf_df["high"].to_numpy(dtype=np.float64)
    l = tf_df["low"].to_numpy(dtype=np.float64)
    c = tf_df["close"].to_numpy(dtype=np.float64)
    v = np.maximum(tf_df["volume"].to_numpy(dtype=np.float64), 0.0)
    atr_safe = np.maximum(htf_feat_df["tf_atr_14"].to_numpy(dtype=np.float64), 1e-6)

    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = o[0]
    if n > 1:
        prev_c[1:] = c[:-1]

    r_gap = np.clip((o - prev_c) / atr_safe, -6.0, 6.0)
    r_ho = np.clip((h - o) / atr_safe, 0.0, 6.0)
    r_lo = np.clip((l - o) / atr_safe, -6.0, 0.0)
    r_co = np.clip((c - o) / atr_safe, -6.0, 6.0)

    lv = pd.Series(np.log1p(v))
    lv_ema = lv.ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64)
    lv_std = lv.ewm(span=20, adjust=False).std().fillna(1.0).to_numpy(dtype=np.float64)
    log_vol_z = np.clip((lv.to_numpy(dtype=np.float64) - lv_ema) / np.maximum(lv_std, 1e-4), -6.0, 6.0)

    raw_feat_df = pd.DataFrame(
        {
            "time": tf_df["time"],
            "close_time": tf_df["close_time"],
            "r_gap": r_gap,
            "r_ho": r_ho,
            "r_lo": r_lo,
            "r_co": r_co,
            "log_vol_z": log_vol_z,
            # Exact execution/gating metadata shared with htf_features.py
            "tf_atr_14": htf_feat_df["tf_atr_14"],
            "m5_atr_14": htf_feat_df["m5_atr_14"],
            "effective_spread_1x": htf_feat_df["effective_spread_1x"],
            "spread_gate_pass": htf_feat_df["spread_gate_pass"],
            "is_partial": htf_feat_df["is_partial"],
            "calendar_masked": htf_feat_df["calendar_masked"],
            "bar_masked": htf_feat_df["bar_masked"],
            "force_flat": htf_feat_df["force_flat"],
        }
    )
    return tf_df, raw_feat_df
