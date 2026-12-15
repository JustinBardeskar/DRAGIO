"""Frozen Causal Higher-Timeframe Resampler & Feature Engine (`ml_dragonfly/htf_features.py`) for Stage 3.2.

STRICTLY FROZEN with the Stage 3.2 Pre-Registration commit. Do NOT modify features after commit.

Guarantees:
  - Causal OHLCV resampling (`label='left', closed='left'`): bar stamped `t` aggregates M1 bars
    in `[t, t + bar_min)`, closing at `close_time = t + bar_min`.
  - Partial-bar masking: `is_partial = (m1_count < bar_min)` is masked out of training & entries.
  - Completed Higher-TF bars ONLY: `M5 -> H1`, `M15 -> H1`, `H1 -> H4` joined strictly via
    backward `merge_asof` on `htf_close_time <= tf_close_time`.
  - Slippage basis alignment: `m5_atr_14` joined strictly via backward `merge_asof` on
    `m5_close_time <= tf_close_time` (completed M5 bars only).
  - Exact truncation invariance: features at bar `t` are identical when all M1 data strictly
    after `t + bar_min` is removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ml_dragonfly.cost_model import CostConfig, DEFAULT_COST_CONFIG, apply_cost_floor
from ml_dragonfly.market_schedule import NY_TZ, compute_calendar_schedule_arrays

TimeframeName = Literal["M5", "M15", "H1"]

B0_HTF_FEATURES: list[str] = [
    "tf_ha_body_ratio",
    "tf_ema9_21_spread",
    "tf_rsi14_norm",
    "tf_vwap_dist_atr",
    "tf_efficiency",
    "htf_ema_trend",
]

B_SHALLOW_EXTRA_FEATURES: list[str] = [
    "tf_ha_wick_conviction",
    "tf_atr_ratio",
    "tf_range_pos",
    "session_sin",
]

B_SHALLOW_HTF_FEATURES: list[str] = B0_HTF_FEATURES + B_SHALLOW_EXTRA_FEATURES


@dataclass(frozen=True)
class TimeframeSpec:
    name: TimeframeName
    pandas_rule: str
    bar_minutes: int
    htf_rule: str
    htf_minutes: int
    max_bars: int
    purge_bars: int
    train_months: int
    val_months: int
    min_val_trades: int


STAGE32_TIMEFRAME_SPECS: dict[TimeframeName, TimeframeSpec] = {
    "M5": TimeframeSpec(
        name="M5",
        pandas_rule="5min",
        bar_minutes=5,
        htf_rule="1h",
        htf_minutes=60,
        max_bars=36,
        purge_bars=40,
        train_months=6,
        val_months=1,
        min_val_trades=20,
    ),
    "M15": TimeframeSpec(
        name="M15",
        pandas_rule="15min",
        bar_minutes=15,
        htf_rule="1h",
        htf_minutes=60,
        max_bars=16,
        purge_bars=20,
        train_months=12,
        val_months=3,
        min_val_trades=30,
    ),
    "H1": TimeframeSpec(
        name="H1",
        pandas_rule="1h",
        bar_minutes=60,
        htf_rule="4h",
        htf_minutes=240,
        max_bars=4,
        purge_bars=6,
        train_months=12,
        val_months=3,
        min_val_trades=20,
    ),
}


def _resample_m1_ohlcv(m1_df: pd.DataFrame, rule: str, bar_minutes: int) -> pd.DataFrame:
    """Causally resample M1 Bid/Ask DataFrame to `(rule, bar_minutes)` with exact `m1_count` & `close_time`."""
    if m1_df.empty:
        return pd.DataFrame(
            columns=[
                "time", "close_time", "open", "high", "low", "close",
                "ask_open", "ask_high", "ask_low", "ask_close", "volume", "m1_count", "is_partial",
            ]
        )
    work = m1_df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time").set_index("time")

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "ask_open": "first",
        "ask_high": "max",
        "ask_low": "min",
        "ask_close": "last",
        "volume": "sum",
    }
    res = work.resample(rule, label="left", closed="left").agg(agg)
    cnt = work["close"].resample(rule, label="left", closed="left").count().rename("m1_count")
    res = res.join(cnt).dropna(subset=["open", "close"]).reset_index()
    res["m1_count"] = res["m1_count"].astype(np.int64)
    res["is_partial"] = res["m1_count"] < int(bar_minutes)
    res["close_time"] = res["time"] + pd.Timedelta(minutes=int(bar_minutes))
    return res


def _wilder_atr14(df: pd.DataFrame) -> np.ndarray:
    """Strictly causal 14-bar Wilder EMA ATR on Bid OHLC."""
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    if len(c) == 0:
        return np.empty(0, dtype=np.float64)
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy(dtype=np.float64)


def _compute_heikin_ashi(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal recursive Heikin Ashi OHLC on Bid prices."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    n = len(c)
    ha_c = 0.25 * (o + h + l + c)
    ha_o = np.empty(n, dtype=np.float64)
    if n > 0:
        ha_o[0] = 0.5 * (o[0] + c[0])
        for i in range(1, n):
            ha_o[i] = 0.5 * (ha_o[i - 1] + ha_c[i - 1])
    ha_h = np.maximum(h, np.maximum(ha_o, ha_c))
    ha_l = np.minimum(l, np.minimum(ha_o, ha_c))
    return ha_o, ha_h, ha_l, ha_c


def _compute_ny_session_vwap(df: pd.DataFrame) -> np.ndarray:
    """Causal intraday VWAP resetting daily at 18:00 America/New_York (CME Gold trading-day reopen, DST-aware)."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    tp = (
        df["high"].to_numpy(dtype=np.float64)
        + df["low"].to_numpy(dtype=np.float64)
        + df["close"].to_numpy(dtype=np.float64)
    ) / 3.0
    vol = np.maximum(df["volume"].to_numpy(dtype=np.float64), 1.0)

    # Shift America/New_York time forward by +6 hours so 18:00 ET becomes 00:00 of the new trading day!
    ts_ny = pd.to_datetime(df["time"], utc=True).dt.tz_convert(NY_TZ)
    session_day = (ts_ny + pd.Timedelta(hours=6)).dt.date.to_numpy()

    vwap = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    prev_day = None
    for i in range(n):
        d = session_day[i]
        if d != prev_day:
            cum_pv = 0.0
            cum_v = 0.0
            prev_day = d
        cum_pv += tp[i] * vol[i]
        cum_v += vol[i]
        vwap[i] = cum_pv / cum_v
    return vwap


def build_htf_dataset(
    m1_df: pd.DataFrame,
    tf_name: TimeframeName,
    *,
    cost_config_1x: CostConfig = DEFAULT_COST_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causally resampled TF Bid/Ask candles & frozen 10-feature DataFrame from M1 data.

    Always uses `cost_multiplier == 1.0` for features & spread gate (stress multipliers apply to fills only).
    Returns `(tf_candles_df, tf_features_df)` aligned row-for-row.
    """
    if abs(float(cost_config_1x.cost_multiplier) - 1.0) > 1e-9:
        raise ValueError("Feature & gate computation MUST use 1.0x costs ONLY.")

    spec = STAGE32_TIMEFRAME_SPECS[tf_name]
    tf_df = _resample_m1_ohlcv(m1_df, spec.pandas_rule, spec.bar_minutes)
    n = len(tf_df)
    if n == 0:
        return tf_df, pd.DataFrame(columns=B_SHALLOW_HTF_FEATURES)

    # 1. Own TF ATR-14 (for SL = 1.30x TF_ATR, TP = 2.40x TF_ATR, and feature normalization)
    tf_atr = _wilder_atr14(tf_df)

    # 2. Completed M5 ATR-14 (strictly causal slippage basis = 0.02 * m5_atr_14)
    if tf_name == "M5":
        m5_atr = tf_atr.copy()
    else:
        m5_df = _resample_m1_ohlcv(m1_df, "5min", 5)
        m5_ref = pd.DataFrame(
            {"close_time": m5_df["close_time"], "m5_atr_14": _wilder_atr14(m5_df)}
        ).sort_values("close_time")
        joined_m5 = pd.merge_asof(
            tf_df[["close_time"]].sort_values("close_time"),
            m5_ref,
            on="close_time",
            direction="backward",
        )
        m5_atr = joined_m5["m5_atr_14"].to_numpy(dtype=np.float64)
        # Fill any very early leading NaN strictly from TF ATR scaled down (causal: bar 0 only)
        nan_m5 = np.isnan(m5_atr)
        if np.any(nan_m5):
            m5_atr[nan_m5] = tf_atr[nan_m5]

    # 3. Completed Higher-TF EMA trend (`M5 -> H1`, `M15 -> H1`, `H1 -> H4`, completed bars ONLY!)
    htf_df = _resample_m1_ohlcv(m1_df, spec.htf_rule, spec.htf_minutes)
    htf_c = pd.Series(htf_df["close"].to_numpy(dtype=np.float64))
    htf_atr = np.maximum(_wilder_atr14(htf_df), 1e-6)
    htf_ema9 = htf_c.ewm(span=9, adjust=False).mean().to_numpy(dtype=np.float64)
    htf_ema21 = htf_c.ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
    htf_trend_vals = np.clip((htf_ema9 - htf_ema21) / htf_atr, -6.0, 6.0)
    htf_ref = pd.DataFrame(
        {"close_time": htf_df["close_time"], "htf_ema_trend": htf_trend_vals}
    ).sort_values("close_time")
    joined_htf = pd.merge_asof(
        tf_df[["close_time"]].sort_values("close_time"),
        htf_ref,
        on="close_time",
        direction="backward",
    )
    htf_ema_trend = np.nan_to_num(joined_htf["htf_ema_trend"].to_numpy(dtype=np.float64), nan=0.0)

    # 4. Own TF frozen features (100% causal, zero future knowledge)
    close_arr = tf_df["close"].to_numpy(dtype=np.float64)
    high_arr = tf_df["high"].to_numpy(dtype=np.float64)
    low_arr = tf_df["low"].to_numpy(dtype=np.float64)
    close_s = pd.Series(close_arr)
    atr_safe = np.maximum(tf_atr, 1e-6)

    # (a) Heikin Ashi body ratio & wick conviction + direction (for Baseline A)
    ha_o, ha_h, ha_l, ha_c = _compute_heikin_ashi(tf_df)
    ha_rng = np.maximum(ha_h - ha_l, 1e-6)
    tf_ha_body_ratio = np.clip((ha_c - ha_o) / ha_rng, -1.0, 1.0)
    bull_ha = ha_c >= ha_o
    tf_ha_wick_conviction = np.where(
        bull_ha,
        1.0 - (ha_o - ha_l) / ha_rng,
        -(1.0 - (ha_h - ha_o) / ha_rng),
    )
    tf_ha_wick_conviction = np.clip(tf_ha_wick_conviction, -1.0, 1.0)
    ha_dir = np.where(ha_c > ha_o, 1.0, np.where(ha_c < ha_o, -1.0, 0.0))

    # (b) EMA(9) - EMA(21) normalized by TF ATR-14
    ema9 = close_s.ewm(span=9, adjust=False).mean().to_numpy(dtype=np.float64)
    ema21 = close_s.ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
    tf_ema9_21_spread = np.clip((ema9 - ema21) / atr_safe, -6.0, 6.0)

    # (c) Wilder RSI-14 normalized to [-1, 1]
    diff_c = close_s.diff().fillna(0.0)
    gain = diff_c.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-diff_c.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).to_numpy(dtype=np.float64)
    tf_rsi14_norm = np.clip((rsi14 - 50.0) / 50.0, -1.0, 1.0)

    # (d) NY 18:00 session VWAP distance in TF ATR units
    vwap = _compute_ny_session_vwap(tf_df)
    tf_vwap_dist_atr = np.clip((close_arr - vwap) / atr_safe, -6.0, 6.0)

    # (e) Kaufman Efficiency Ratio over 10 TF bars
    abs_step = np.abs(np.diff(close_arr, prepend=close_arr[0]))
    path_10 = pd.Series(abs_step).rolling(window=10, min_periods=10).sum().to_numpy(dtype=np.float64)
    net_10 = np.abs(close_arr - pd.Series(close_arr).shift(10).to_numpy(dtype=np.float64))
    tf_efficiency = np.where(
        np.isfinite(path_10) & (path_10 > 1e-9),
        np.clip(net_10 / np.maximum(path_10, 1e-9), 0.0, 1.0),
        0.0,
    )

    # (f) Volatility ratio: TF ATR-14 / EMA-50(TF ATR-14)
    atr_ema50 = pd.Series(tf_atr).ewm(span=50, adjust=False).mean().to_numpy(dtype=np.float64)
    tf_atr_ratio = np.clip(tf_atr / np.maximum(atr_ema50, 1e-6), 0.2, 4.0)

    # (g) 20-bar TF range position in [-1, 1]
    roll_hi = pd.Series(high_arr).rolling(window=20, min_periods=1).max().to_numpy(dtype=np.float64)
    roll_lo = pd.Series(low_arr).rolling(window=20, min_periods=1).min().to_numpy(dtype=np.float64)
    tf_range_pos = np.clip(2.0 * (close_arr - roll_lo) / np.maximum(roll_hi - roll_lo, 1e-6) - 1.0, -1.0, 1.0)

    # (h) Session sine at bar close_time UTC
    ct_utc = pd.to_datetime(tf_df["close_time"], utc=True)
    hour_frac = ct_utc.dt.hour.to_numpy(dtype=np.float64) + ct_utc.dt.minute.to_numpy(dtype=np.float64) / 60.0
    session_sin = np.sin(2.0 * np.pi * hour_frac / 24.0)

    # 5. DST-aware 1.0x spread gate & calendar + partial mask
    priced_1x = apply_cost_floor(tf_df, cost_config_1x)
    eff_spread_1x = priced_1x["effective_spread"].to_numpy(dtype=np.float64)
    spread_gate_pass = (eff_spread_1x / atr_safe) <= 0.22

    sched = compute_calendar_schedule_arrays(
        tf_df["close_time"], reopen_cooldown_minutes=15, flat_buffer_minutes=5
    )
    h_min = spec.max_bars * spec.bar_minutes
    calendar_masked = (
        sched["in_reopen_cooldown"]
        | sched["force_flat"]
        | (sched["mins_until_break"] <= float(h_min + 5))
    )
    is_partial = tf_df["is_partial"].to_numpy(dtype=bool)
    bar_masked = is_partial | calendar_masked

    feat_df = pd.DataFrame(
        {
            "time": tf_df["time"],
            "close_time": tf_df["close_time"],
            "tf_ha_body_ratio": tf_ha_body_ratio,
            "tf_ema9_21_spread": tf_ema9_21_spread,
            "tf_rsi14_norm": tf_rsi14_norm,
            "tf_vwap_dist_atr": tf_vwap_dist_atr,
            "tf_efficiency": tf_efficiency,
            "htf_ema_trend": htf_ema_trend,
            "tf_ha_wick_conviction": tf_ha_wick_conviction,
            "tf_atr_ratio": tf_atr_ratio,
            "tf_range_pos": tf_range_pos,
            "session_sin": session_sin,
            # Execution & gating metadata (causal, 1.0x cost floor)
            "tf_atr_14": tf_atr,
            "m5_atr_14": m5_atr,
            "ha_dir": ha_dir,
            "effective_spread_1x": eff_spread_1x,
            "spread_gate_pass": spread_gate_pass,
            "is_partial": is_partial,
            "calendar_masked": calendar_masked,
            "bar_masked": bar_masked,
            "force_flat": sched["force_flat"],
        }
    )
    return tf_df, feat_df
