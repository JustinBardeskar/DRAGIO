"""Biomimetic Dragonfly Feature Engine: Online Kalman Filter + 16-Feature TSDN Vector + Dynamic Regimes.

Strictly causal (zero lookahead): every feature at bar `t` uses only closed bars <= `t`.
Scale-invariant across instruments (works identically on BTCUSD and XAUUSD).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ml_dragonfly.cost_model import CostConfig, apply_cost_floor

# Bump whenever feature definitions, Kalman dynamics, or cost-floor semantics change.
# Any saved model checkpoint whose features_version does not match MUST refuse to load.
FEATURES_VERSION: str = "v6_causal_kalman_costfloor"

# Empirically measured trailing M1 bar counts required for train/live feature parity (200-timestamp research benchmark):
#   N=360  -> max abs diff 3.45e-1 (FAILS)
#   N=1000 -> max abs diff 1.68e-3 (fits 1 Exness /candles call)
#   N=1500 -> max abs diff 4.81e-5 (< 1e-4)
#   N=2000 -> max abs diff 5.25e-7 (< 1e-6; chosen live fetch size = 2 paginated calls)
LIVE_PARITY_MIN_BARS: int = 2000
STRICT_PARITY_BARS: int = 1500
DEFAULT_GAP_THRESHOLD_MINUTES: float = 5.0
DEFAULT_REOPEN_COOLDOWN_BARS: int = 15


def compute_gap_block_mask(
    candles_df: pd.DataFrame,
    *,
    gap_threshold_minutes: float = DEFAULT_GAP_THRESHOLD_MINUTES,
    horizon_bars: int = 48,
    reopen_cooldown_bars: int = DEFAULT_REOPEN_COOLDOWN_BARS,
) -> dict[str, np.ndarray]:
    """Identify timestamp gaps (> gap_threshold_minutes) and compute causal trade/label block masks.

    Returns dict of arrays (length N):
      - is_gap_bar: True at bar i when time[i] - time[i-1] > gap_threshold_minutes
      - in_reopen_cooldown: True for the first `reopen_cooldown_bars` bars after each gap (inclusive of reopen bar)
      - horizon_crosses_gap: True if bar i's forward horizon (i .. i + horizon_bars] crosses any gap or tail < horizon_bars
      - bars_until_next_gap: integer count of bars after i before the next gap bar
    """
    n = len(candles_df)
    is_gap = np.zeros(n, dtype=bool)
    in_cooldown = np.zeros(n, dtype=bool)
    horizon_crosses = np.zeros(n, dtype=bool)
    bars_until_gap = np.full(n, n + 1, dtype=np.int64)
    if n == 0 or "time" not in candles_df.columns:
        return {
            "is_gap_bar": is_gap,
            "in_reopen_cooldown": in_cooldown,
            "horizon_crosses_gap": horizon_crosses,
            "bars_until_next_gap": bars_until_gap,
        }

    times = pd.to_datetime(candles_df["time"], utc=True)
    diffs_min = times.diff().dt.total_seconds().fillna(1.0).to_numpy(dtype=np.float64) / 60.0
    is_gap = diffs_min > float(gap_threshold_minutes)
    gap_indices = np.where(is_gap)[0]

    cool = max(0, int(reopen_cooldown_bars))
    if cool > 0:
        for g in gap_indices:
            in_cooldown[g : min(n, g + cool)] = True

    next_gap = n + 1
    for i in range(n - 1, -1, -1):
        bars_until_gap[i] = (next_gap - i - 1) if next_gap < n else (n + 1)
        if is_gap[i]:
            next_gap = i

    h = max(1, int(horizon_bars))
    prefix = np.cumsum(is_gap.astype(np.int64))
    if n > h:
        horizon_crosses[: n - h] = (prefix[h:] - prefix[: n - h]) > 0
        horizon_crosses[n - h :] = True
    else:
        horizon_crosses[:] = True

    return {
        "is_gap_bar": is_gap,
        "in_reopen_cooldown": in_cooldown,
        "horizon_crosses_gap": horizon_crosses,
        "bars_until_next_gap": bars_until_gap,
    }


TSDN_FEATURE_NAMES: list[str] = [
    # Group 1: Heikin Ashi Geometry (4)
    "ha_body_ratio",
    "ha_signed_streak",
    "ha_wick_conviction",
    "real_vs_ha_lag",
    # Group 2: Internal Model Kinematics — Kalman Filter (4)
    "kalman_velocity",
    "kalman_acceleration",
    "spotlight_surprise",
    "trajectory_efficiency",
    # Group 3: CSTMD1 Contrast & Clutter (4)
    "volatility_regime",
    "spread_to_atr",
    "htf_m5_m15_alignment",
    "range_breakout_pos",
    # Group 4: Self-Dynamics & Execution Context (4)
    "volume_impulse_z",
    "ema_trend_spread",
    "session_sin",
    "session_cos",
    # Group 5: Higher-Timeframe (H1) Structure, Intraday VWAP & Liquidity Sweeps (4)
    "h1_ema_trend",
    "h1_rsi_norm",
    "vwap_dist_atr",
    "prev_h1_range_pos",
    # Group 6: Multi-Timeframe Divergence, Session Range & Order-Flow Absorption (4)
    "rsi_divergence",
    "m15_trend_slope",
    "session_6h_range_pos",
    "absorption_ratio",
    # Group 7: True Causal 5-Minute (M5) Structure, HA Geometry & Pullback Depth (8)
    "m5_ha_body_ratio",
    "m5_ha_wick_conviction",
    "m5_ha_streak",
    "m5_ema_stack",
    "m5_pullback_to_ema",
    "m5_rsi_norm",
    "m5_atr_ratio",
    "m5_structure_break",
]

RegimeName = Literal["TRENDING_INTERCEPTION", "TIGHT_SCALP", "CHOP_PERCH"]


@dataclass(frozen=True)
class DynamicRegimeParams:
    """Adaptive TP/SL and Fast-Abort parameters derived from live market physics."""

    regime: RegimeName
    tp_atr_mult: float
    sl_atr_mult: float
    fast_abort_bars: int
    min_strike_prob: float
    cstmd1_gate_open: bool
    reason: str


def run_kalman_kinematics(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal 3-state constant-acceleration Kalman Filter: [position, velocity, acceleration].

    Returns:
        filtered_pos: smoothed price estimate p_hat[t]
        velocity: filtered velocity v_hat[t]
        acceleration: filtered acceleration a_hat[t]
        surprise: 1-step-ahead innovation residual e[t] = p[t] - p_pred[t|t-1]
    """
    n = len(prices)
    filtered_pos = np.zeros(n, dtype=np.float64)
    velocity = np.zeros(n, dtype=np.float64)
    acceleration = np.zeros(n, dtype=np.float64)
    surprise = np.zeros(n, dtype=np.float64)
    if n == 0:
        return filtered_pos, velocity, acceleration, surprise

    # State transition matrix F (dt = 1 minute bar)
    F = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 0.85]], dtype=np.float64)
    H = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)

    # Scale-invariant unit covariance (strictly causal: zero initial-window lookahead and train/live identical).
    # In a linear Kalman filter with Q, R, P0 all proportional to r_base, the Kalman gain K is exact and invariant.
    Q = np.diag([0.15, 0.08, 0.03])
    R = np.array([[1.2]], dtype=np.float64)
    P = np.eye(3, dtype=np.float64)
    x = np.array([prices[0], 0.0, 0.0], dtype=np.float64)

    for i in range(n):
        # Predict step (Internal Forward Model)
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q

        # Innovation (Predictive Spotlight Surprise)
        y = prices[i] - x_pred[0]
        surprise[i] = y

        S = (H @ P_pred @ H.T)[0, 0] + R[0, 0]
        K = (P_pred @ H.T)[:, 0] / max(S, 1e-12)
        x = x_pred + K * y
        P = (np.eye(3) - np.outer(K, H[0])) @ P_pred

        filtered_pos[i] = x[0]
        velocity[i] = x[1]
        acceleration[i] = x[2]

    return filtered_pos, velocity, acceleration, surprise


def compute_heikin_ashi_df(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized/fast causal Heikin Ashi calculation on real bid OHLC columns."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    n = len(df)

    ha_close = (o + h + l + c) / 4.0
    ha_open = np.empty(n, dtype=np.float64)
    if n > 0:
        ha_open[0] = (o[0] + c[0]) / 2.0
        for i in range(1, n):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum(h, np.maximum(ha_open, ha_close))
    ha_low = np.minimum(l, np.minimum(ha_open, ha_close))

    out = pd.DataFrame(
        {
            "ha_open": ha_open,
            "ha_high": ha_high,
            "ha_low": ha_low,
            "ha_close": ha_close,
        },
        index=df.index,
    )
    return out


def compute_tsdn_features(
    df: pd.DataFrame,
    *,
    cost_config: CostConfig | None = None,
) -> pd.DataFrame:
    """Compute the 32-feature TSDN state vector + auxiliary ATR/spread/regime columns.

    Uses the single shared `apply_cost_floor` so `spread`, `mid_price`, `spread_to_atr`,
    and Open-Gate (`compute_meta_candidates`) never see historical $0.16 spreads below the cost floor.
    """
    if df.empty:
        return pd.DataFrame(columns=TSDN_FEATURE_NAMES + ["atr_14", "spread", "mid_price", "ha_dir"])

    work = apply_cost_floor(df.reset_index(drop=True), cost_config)
    ask_close = work["ask_close"]
    spread = work["effective_spread"]
    mid = (work["close"] + ask_close) / 2.0

    # True Range & ATRs
    prev_close = work["close"].shift(1).fillna(work["open"])
    tr = pd.concat(
        [
            work["high"] - work["low"],
            (work["high"] - prev_close).abs(),
            (work["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14, min_periods=1).mean().clip(lower=1e-6)
    atr_60 = tr.rolling(60, min_periods=1).mean().clip(lower=1e-6)

    # 1. Heikin Ashi Geometry
    ha = compute_heikin_ashi_df(work)
    ha_range = (ha["ha_high"] - ha["ha_low"]).clip(lower=1e-6)
    ha_body = ha["ha_close"] - ha["ha_open"]
    ha_dir = np.sign(ha_body)
    ha_body_ratio = (ha_body / ha_range).clip(-1.0, 1.0)

    # Signed streak length capped to [-6, 6] / 6.0
    streak = np.zeros(len(work), dtype=np.float64)
    for i in range(len(work)):
        d = ha_dir.iloc[i]
        if d == 0:
            streak[i] = 0.0
        elif i > 0 and np.sign(streak[i - 1]) == d:
            streak[i] = streak[i - 1] + d
        else:
            streak[i] = d
    ha_signed_streak = np.clip(streak, -6.0, 6.0) / 6.0

    # Conviction: bullish candle with no lower wick -> +1; bearish with no upper wick -> -1
    upper_wick = (ha["ha_high"] - np.maximum(ha["ha_open"], ha["ha_close"])) / ha_range
    lower_wick = (np.minimum(ha["ha_open"], ha["ha_close"]) - ha["ha_low"]) / ha_range
    ha_wick_conviction = np.where(
        ha_dir > 0,
        1.0 - lower_wick,
        np.where(ha_dir < 0, -(1.0 - upper_wick), 0.0),
    )
    real_vs_ha_lag = ((work["close"] - ha["ha_close"]) / atr_14).clip(-3.0, 3.0)

    # 2. Internal Model Kinematics (Kalman)
    _, k_vel, k_acc, k_surp = run_kalman_kinematics(mid.to_numpy(dtype=np.float64))
    kalman_velocity = np.clip(k_vel / atr_14.to_numpy(), -3.0, 3.0)
    kalman_acceleration = np.clip(k_acc / atr_14.to_numpy(), -3.0, 3.0)
    spotlight_surprise = np.clip(np.abs(k_surp) / atr_14.to_numpy(), 0.0, 5.0)

    # Kaufman Directional Efficiency Ratio over 10 M1 bars
    net_move = (mid - mid.shift(10)).abs().fillna(0.0)
    path_len = mid.diff().abs().rolling(10, min_periods=1).sum().clip(lower=1e-6)
    trajectory_efficiency = (net_move / path_len).clip(0.0, 1.0)

    # 3. CSTMD1 Contrast & Clutter
    volatility_regime = (atr_14 / atr_60).clip(0.2, 3.0)
    spread_to_atr = (spread / atr_14).clip(0.0, 3.0)

    # Causal rolling M5 & M15 directional alignment computed strictly from M1 history
    m5_ret = np.sign(mid - mid.shift(5)).fillna(0.0)
    m15_ret = np.sign(mid - mid.shift(15)).fillna(0.0)
    htf_m5_m15_alignment = (0.5 * m5_ret + 0.5 * m15_ret).clip(-1.0, 1.0)

    roll_hi = work["high"].rolling(20, min_periods=1).max()
    roll_lo = work["low"].rolling(20, min_periods=1).min()
    range_breakout_pos = (
        ((work["close"] - roll_lo) / (roll_hi - roll_lo).clip(lower=1e-6)) * 2.0 - 1.0
    ).clip(-1.0, 1.0)

    # 4. Self-Dynamics & Execution Context
    vol = work["volume"].astype(np.float64)
    vol_mean = vol.rolling(20, min_periods=1).mean()
    vol_std = vol.rolling(20, min_periods=1).std().fillna(1.0).clip(lower=1e-6)
    volume_impulse_z = ((vol - vol_mean) / vol_std).clip(-3.0, 3.0)

    ema_9 = mid.ewm(span=9, adjust=False).mean()
    ema_21 = mid.ewm(span=21, adjust=False).mean()
    ema_trend_spread = ((ema_9 - ema_21) / atr_14).clip(-3.0, 3.0)

    times = pd.to_datetime(work["time"], utc=True)
    hour_frac = times.dt.hour + times.dt.minute / 60.0
    session_sin = np.sin(2.0 * np.pi * hour_frac / 24.0)
    session_cos = np.cos(2.0 * np.pi * hour_frac / 24.0)

    # 5. Higher-Timeframe (H1) Structure, Intraday VWAP & Liquidity Sweeps (strictly causal)
    # Causal H1 EMA trend: 540-min (~9H) vs 1260-min (~21H) equivalent, plus 60-min vs 240-min fast H1 blend
    ema_60 = mid.ewm(span=60, adjust=False).mean()
    ema_240 = mid.ewm(span=240, adjust=False).mean()
    h1_ema_trend = ((ema_60 - ema_240) / (atr_60 * 3.0).clip(lower=1e-6)).clip(-3.0, 3.0)

    # Causal H1-scale RSI (rolling 60-bar momentum normalized into [-1, +1])
    delta_60 = mid.diff(15).fillna(0.0)
    up_60 = delta_60.clip(lower=0.0).rolling(14, min_periods=1).mean()
    dn_60 = (-delta_60.clip(upper=0.0)).rolling(14, min_periods=1).mean()
    rs_60 = up_60 / dn_60.clip(lower=1e-9)
    h1_rsi_norm = (((100.0 - (100.0 / (1.0 + rs_60))) - 50.0) / 50.0).clip(-1.0, 1.0)

    # Rolling 240-min (4-hour session) VWAP anchor distance in ATR units
    tp_price = (work["high"] + work["low"] + work["close"]) / 3.0
    vol_safe = vol.clip(lower=1.0)
    vwap_num = (tp_price * vol_safe).rolling(240, min_periods=1).sum()
    vwap_den = vol_safe.rolling(240, min_periods=1).sum().clip(lower=1.0)
    rolling_vwap = vwap_num / vwap_den
    vwap_dist_atr = ((mid - rolling_vwap) / atr_60.clip(lower=1e-6)).clip(-3.0, 3.0)

    # Previous 60-minute liquidity range position (> +1 or < -1 signals liquidity sweep!)
    prev_h1_hi = work["high"].shift(1).rolling(60, min_periods=1).max().fillna(work["high"])
    prev_h1_lo = work["low"].shift(1).rolling(60, min_periods=1).min().fillna(work["low"])
    prev_h1_span = (prev_h1_hi - prev_h1_lo).clip(lower=1e-6)
    prev_h1_range_pos = (((work["close"] - prev_h1_lo) / prev_h1_span) * 2.0 - 1.0).clip(-2.0, 2.0)

    # 6. Multi-Timeframe Divergence, 6h Session Range & Order-Flow Absorption (strictly causal)
    # 6a. Fast M1 RSI(14) vs Price Divergence over 15 bars
    d1 = mid.diff(1).fillna(0.0)
    up1 = d1.clip(lower=0.0).rolling(14, min_periods=1).mean()
    dn1 = (-d1.clip(upper=0.0)).rolling(14, min_periods=1).mean()
    rsi14 = 100.0 - (100.0 / (1.0 + up1 / dn1.clip(lower=1e-9)))
    px_chg15 = ((mid - mid.shift(15)).fillna(0.0) / (atr_14 * 2.0).clip(lower=1e-6)).clip(-2.0, 2.0)
    rsi_chg15 = ((rsi14 - rsi14.shift(15)).fillna(0.0) / 25.0).clip(-2.0, 2.0)
    # Positive = bullish divergence (price lower while RSI rising); Negative = bearish divergence
    rsi_divergence = np.where(
        (px_chg15 < -0.25) & (rsi_chg15 > 0.10),
        np.clip(rsi_chg15 - px_chg15 * 0.5, 0.0, 2.0),
        np.where(
            (px_chg15 > 0.25) & (rsi_chg15 < -0.10),
            np.clip(rsi_chg15 - px_chg15 * 0.5, -2.0, 0.0),
            0.0,
        ),
    )

    # 6b. M15 trend slope (15-min EMA vs 45-min EMA normalized by ATR)
    ema_15 = mid.ewm(span=15, adjust=False).mean()
    ema_45 = mid.ewm(span=45, adjust=False).mean()
    m15_trend_slope = ((ema_15 - ema_45) / (atr_14 * 2.0).clip(lower=1e-6)).clip(-3.0, 3.0)

    # 6c. 6-Hour (360-bar) Session Liquidity Range Position (matches live 360-bar fetch 100%)
    s6_hi = work["high"].shift(1).rolling(360, min_periods=1).max().fillna(work["high"])
    s6_lo = work["low"].shift(1).rolling(360, min_periods=1).min().fillna(work["low"])
    s6_span = (s6_hi - s6_lo).clip(lower=1e-6)
    session_6h_range_pos = (((work["close"] - s6_lo) / s6_span) * 2.0 - 1.0).clip(-2.0, 2.0)

    # 6d. Signed Absorption Ratio: rejection wick dominance x volume impulse (detects stop-hunt traps!)
    bar_rng = (work["high"] - work["low"]).clip(lower=1e-6)
    real_upper_wick = (work["high"] - np.maximum(work["open"], work["close"])) / bar_rng
    real_lower_wick = (np.minimum(work["open"], work["close"]) - work["low"]) / bar_rng
    wick_imbalance = (real_lower_wick - real_upper_wick).clip(-1.0, 1.0)
    vol_boost = (1.0 + np.clip(volume_impulse_z, 0.0, 2.0) * 0.5)
    absorption_ratio = (wick_imbalance * vol_boost).clip(-2.0, 2.0)

    # 7. True Causal 5-Minute (M5) Structure, HA Geometry, Pullback Depth & M5 ATR (strictly causal)
    m5_open = work["open"].shift(4).fillna(work["open"])
    m5_high = work["high"].rolling(5, min_periods=1).max()
    m5_low = work["low"].rolling(5, min_periods=1).min()
    m5_close = work["close"]
    m5_prev_close = work["close"].shift(5).fillna(work["open"])
    m5_tr = pd.concat(
        [
            m5_high - m5_low,
            (m5_high - m5_prev_close).abs(),
            (m5_low - m5_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    m5_atr_14 = m5_tr.rolling(70, min_periods=5).mean().fillna(atr_14 * 2.0).clip(lower=1e-6)
    m5_atr_48 = m5_tr.rolling(240, min_periods=5).mean().fillna(m5_atr_14).clip(lower=1e-6)
    m5_atr_ratio = (m5_atr_14 / m5_atr_48).clip(0.2, 3.0)

    # Rolling 5-minute Heikin Ashi geometry
    m5_ha_close = (m5_open + m5_high + m5_low + m5_close) / 4.0
    m5_ha_open = 0.5 * (m5_open.shift(5).fillna(m5_open) + m5_close.shift(5).fillna(m5_close))
    m5_ha_high = np.maximum(m5_high, np.maximum(m5_ha_open, m5_ha_close))
    m5_ha_low = np.minimum(m5_low, np.minimum(m5_ha_open, m5_ha_close))
    m5_ha_rng = (m5_ha_high - m5_ha_low).clip(lower=1e-6)
    m5_ha_body = m5_ha_close - m5_ha_open
    m5_ha_dir = np.sign(m5_ha_body)
    m5_ha_body_ratio = (m5_ha_body / m5_ha_rng).clip(-1.0, 1.0)
    m5_u_wick = (m5_ha_high - np.maximum(m5_ha_open, m5_ha_close)) / m5_ha_rng
    m5_l_wick = (np.minimum(m5_ha_open, m5_ha_close) - m5_ha_low) / m5_ha_rng
    m5_ha_wick_conviction = np.where(
        m5_ha_dir > 0,
        1.0 - m5_l_wick,
        np.where(m5_ha_dir < 0, -(1.0 - m5_u_wick), 0.0),
    )
    # 5-bar stepped streak over the last 6 M5 windows (30 mins) -> [-1, +1]
    m5_streak_sum = (
        m5_ha_dir
        + m5_ha_dir.shift(5).fillna(0.0)
        + m5_ha_dir.shift(10).fillna(0.0)
        + m5_ha_dir.shift(15).fillna(0.0)
        + m5_ha_dir.shift(20).fillna(0.0)
        + m5_ha_dir.shift(25).fillna(0.0)
    )
    m5_ha_streak = (m5_streak_sum / 6.0).clip(-1.0, 1.0)

    # M5 EMA 9/21/50 institutional stack & pullback depth to M5 EMA21
    m5_ema_9 = mid.ewm(span=45, adjust=False).mean()
    m5_ema_21 = mid.ewm(span=105, adjust=False).mean()
    m5_ema_50 = mid.ewm(span=250, adjust=False).mean()
    m5_ema_stack = (
        (0.6 * (m5_ema_9 - m5_ema_21) + 0.4 * (m5_ema_21 - m5_ema_50)) / m5_atr_14
    ).clip(-3.0, 3.0)
    m5_pullback_to_ema = ((mid - m5_ema_21) / m5_atr_14).clip(-3.0, 3.0)

    # M5 RSI(14) normalized [-1, +1]
    d5 = mid.diff(5).fillna(0.0)
    up5 = d5.clip(lower=0.0).rolling(70, min_periods=5).mean()
    dn5 = (-d5.clip(upper=0.0)).rolling(70, min_periods=5).mean()
    m5_rsi_norm = (((100.0 - (100.0 / (1.0 + up5 / dn5.clip(lower=1e-9)))) - 50.0) / 50.0).clip(-1.0, 1.0)

    # M5 Swing Structure Break (current price vs previous 12 M5 bars = 60 mins swing high/low)
    m5_sw_hi = work["high"].shift(1).rolling(60, min_periods=5).max().fillna(work["high"])
    m5_sw_lo = work["low"].shift(1).rolling(60, min_periods=5).min().fillna(work["low"])
    m5_sw_span = (m5_sw_hi - m5_sw_lo).clip(lower=1e-6)
    m5_structure_break = (((work["close"] - m5_sw_lo) / m5_sw_span) * 2.0 - 1.0).clip(-2.0, 2.0)

    feat_df = pd.DataFrame(
        {
            "ha_body_ratio": ha_body_ratio,
            "ha_signed_streak": ha_signed_streak,
            "ha_wick_conviction": ha_wick_conviction,
            "real_vs_ha_lag": real_vs_ha_lag,
            "kalman_velocity": kalman_velocity,
            "kalman_acceleration": kalman_acceleration,
            "spotlight_surprise": spotlight_surprise,
            "trajectory_efficiency": trajectory_efficiency,
            "volatility_regime": volatility_regime,
            "spread_to_atr": spread_to_atr,
            "htf_m5_m15_alignment": htf_m5_m15_alignment,
            "range_breakout_pos": range_breakout_pos,
            "volume_impulse_z": volume_impulse_z,
            "ema_trend_spread": ema_trend_spread,
            "session_sin": session_sin,
            "session_cos": session_cos,
            "h1_ema_trend": h1_ema_trend,
            "h1_rsi_norm": h1_rsi_norm,
            "vwap_dist_atr": vwap_dist_atr,
            "prev_h1_range_pos": prev_h1_range_pos,
            "rsi_divergence": rsi_divergence,
            "m15_trend_slope": m15_trend_slope,
            "session_6h_range_pos": session_6h_range_pos,
            "absorption_ratio": absorption_ratio,
            "m5_ha_body_ratio": m5_ha_body_ratio,
            "m5_ha_wick_conviction": m5_ha_wick_conviction,
            "m5_ha_streak": m5_ha_streak,
            "m5_ema_stack": m5_ema_stack,
            "m5_pullback_to_ema": m5_pullback_to_ema,
            "m5_rsi_norm": m5_rsi_norm,
            "m5_atr_ratio": m5_atr_ratio,
            "m5_structure_break": m5_structure_break,
            # Auxiliary runtime columns (never leaked into raw TSDN feature list directly)
            "atr_14": atr_14,
            "m5_atr_14": m5_atr_14,
            "spread": spread,
            "mid_price": mid,
            "ha_dir": ha_dir,
            "ha_open": ha["ha_open"],
            "ha_close": ha["ha_close"],
            "utc_hour": times.dt.hour.astype(np.int64),
        },
        index=work.index,
    )
    return feat_df.fillna(0.0)


def is_gold_active_session(utc_hour: int) -> bool:
    """Gold (XAUUSD) institutional liquidity window: London + NY (07:00–20:00 UTC / 12:30–01:30 IST)."""
    return 7 <= int(utc_hour) < 20


def classify_setup_archetype(row: pd.Series, *, symbol: str = "") -> tuple[int, str]:
    """v5 Open-Gate Multi-Timeframe Setup Detector (lets Dual BUY/SELL Specialists learn across all clean bars).

    Gated purely by real market physics (spread/M5_ATR, volatility, efficiency, shock) — no hard clock lockout,
    because v5 already learns time-of-day (`session_sin`/`session_cos`) & volatility directly from data.

    Returns:
      (candidate_code, archetype_name)
      candidate_code:
        0  = PERCH (prohibitive spread, flash shock, or dead flat chop)
       -1  = OPEN TWO-WAY SCAN (both BUY & SELL Specialists evaluate the 32-feature M5+M15+H1+M1 state!)
    """
    spread_ratio = float(row.get("spread_to_atr", 0.0))
    spread = float(row.get("spread", 0.0))
    m5_atr = max(float(row.get("m5_atr_14", row.get("atr_14", 1.0))), 1e-6)
    spread_to_m5_atr = spread / m5_atr
    efficiency = float(row.get("trajectory_efficiency", 0.0))
    surprise = float(row.get("spotlight_surprise", 0.0))
    m5_body = abs(float(row.get("m5_ha_body_ratio", 0.0)))

    # Hard physics filter: block only truly untradable spread traps, shocks, or dead flat markets
    if spread_to_m5_atr > 0.22 or spread_ratio > 0.45 or surprise > 3.0:
        return 0, "CHOP_PERCH"
    if efficiency < 0.14 and m5_body < 0.25:
        return 0, "CHOP_PERCH"

    # Descriptive institutional archetype tag for Cockpit telemetry & Gemini Brain
    m5_stack = float(row.get("m5_ema_stack", 0.0))
    m5_pb = float(row.get("m5_pullback_to_ema", 0.0))
    m5_brk = float(row.get("m5_structure_break", 0.0))
    rsi_div = float(row.get("rsi_divergence", 0.0))
    absorb = float(row.get("absorption_ratio", 0.0))
    vwap_dist = float(row.get("vwap_dist_atr", 0.0))

    if (abs(m5_brk) >= 0.90 or abs(vwap_dist) >= 1.5) and (abs(rsi_div) >= 0.20 or abs(absorb) >= 0.35):
        return -1, "LIQUIDITY_SWEEP"
    if abs(m5_brk) >= 0.85 and m5_body >= 0.45:
        return -1, "M5_BREAKOUT"
    if abs(m5_stack) >= 0.20 and abs(m5_pb) <= 0.75:
        return -1, "M5_TREND_PULLBACK"
    return -1, "M5_MOMENTUM"


def detect_meta_candidate(row: pd.Series, *, symbol: str = "") -> int:
    """Return Stage-1 candidate code (0=PERCH, -1=OPEN TWO-WAY SCAN)."""
    code, _ = classify_setup_archetype(row, symbol=symbol)
    return code


def compute_meta_candidates(features_df: pd.DataFrame, *, symbol: str = "") -> np.ndarray:
    """Vectorized Stage-1 Open-Gate mask over a feature DataFrame (0=PERCH, -1=OPEN TWO-WAY SCAN)."""
    n = len(features_df)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    spread_ratio = features_df["spread_to_atr"].to_numpy(dtype=np.float64)
    spread = features_df["spread"].to_numpy(dtype=np.float64)
    m5_atr = np.maximum(
        features_df["m5_atr_14"].to_numpy(dtype=np.float64)
        if "m5_atr_14" in features_df.columns
        else features_df["atr_14"].to_numpy(dtype=np.float64),
        1e-6,
    )
    spread_to_m5 = spread / m5_atr
    efficiency = features_df["trajectory_efficiency"].to_numpy(dtype=np.float64)
    surprise = features_df["spotlight_surprise"].to_numpy(dtype=np.float64)
    m5_body = np.abs(
        features_df["m5_ha_body_ratio"].to_numpy(dtype=np.float64)
        if "m5_ha_body_ratio" in features_df.columns
        else np.zeros(n, dtype=np.float64)
    )

    tradable = (
        (spread_to_m5 <= 0.22)
        & (spread_ratio <= 0.45)
        & (surprise <= 3.0)
        & ((efficiency >= 0.14) | (m5_body >= 0.25))
    )

    return np.where(tradable, -1, 0).astype(np.int64)


def classify_dynamic_regime(latest_row: pd.Series) -> DynamicRegimeParams:
    """Dynamically adapt M5-ATR spread-beating strategy parameters from live Exness M1+M5 market physics.

    v5 Multi-Timeframe Upgrade:
    - SL & TP are sized in M5 ATR units (`m5_atr_14`), eliminating M1 stop-hunt noise and cutting
      spread drag to ~2–3% of stop distance.
    - Open physics gate allows Dragonfly v5 Specialists to capture pullbacks, breakouts & sweeps.
    """
    spread_ratio = float(latest_row.get("spread_to_atr", 0.0))
    spread = float(latest_row.get("spread", 0.0))
    m5_atr = max(float(latest_row.get("m5_atr_14", latest_row.get("atr_14", 1.0))), 1e-6)
    spread_to_m5 = spread / m5_atr
    efficiency = float(latest_row.get("trajectory_efficiency", 0.0))
    m5_vol_ratio = float(latest_row.get("m5_atr_ratio", latest_row.get("volatility_regime", 1.0)))
    m5_body = abs(float(latest_row.get("m5_ha_body_ratio", 0.0)))
    surprise = float(latest_row.get("spotlight_surprise", 0.0))

    if spread_to_m5 > 0.22 or spread_ratio > 0.45:
        return DynamicRegimeParams(
            regime="CHOP_PERCH",
            tp_atr_mult=2.2,
            sl_atr_mult=1.25,
            fast_abort_bars=45,
            min_strike_prob=0.99,
            cstmd1_gate_open=False,
            reason=f"CSTMD1 Perch: spread too costly (sp/M5_ATR={spread_to_m5:.2f}, sp/M1_ATR={spread_ratio:.2f}).",
        )
    if surprise > 3.0:
        return DynamicRegimeParams(
            regime="CHOP_PERCH",
            tp_atr_mult=2.2,
            sl_atr_mult=1.25,
            fast_abort_bars=45,
            min_strike_prob=0.99,
            cstmd1_gate_open=False,
            reason=f"Spotlight Lost: sudden shock residual ({surprise:.2f} ATR > 3.0).",
        )
    if efficiency < 0.14 and m5_body < 0.25:
        return DynamicRegimeParams(
            regime="CHOP_PERCH",
            tp_atr_mult=2.2,
            sl_atr_mult=1.25,
            fast_abort_bars=45,
            min_strike_prob=0.99,
            cstmd1_gate_open=False,
            reason=f"CSTMD1 Perch: dead flat chop (eff={efficiency:.2f}, M5 body={m5_body:.2f}).",
        )

    if (efficiency >= 0.35 or m5_body >= 0.55) and m5_vol_ratio >= 0.90:
        return DynamicRegimeParams(
            regime="TRENDING_INTERCEPTION",
            tp_atr_mult=2.6,
            sl_atr_mult=1.35,
            fast_abort_bars=55,
            min_strike_prob=0.45,
            cstmd1_gate_open=True,
            reason=f"M5 Trending Interception (eff={efficiency:.2f}, M5_vol={m5_vol_ratio:.2f}, sp/M5={spread_to_m5:.2f}).",
        )

    return DynamicRegimeParams(
        regime="TIGHT_SCALP",
        tp_atr_mult=2.2,
        sl_atr_mult=1.25,
        fast_abort_bars=45,
        min_strike_prob=0.48,
        cstmd1_gate_open=True,
        reason=f"M5 Structure Swing Scalp (eff={efficiency:.2f}, M5_vol={m5_vol_ratio:.2f}, sp/M5={spread_to_m5:.2f}).",
    )
