"""Single Shared Transaction-Cost Model (`apply_cost_floor`) for Features, Open-Gate, Labeling & Exit Simulator.

Ensures historical bars from the cheap-spread era (2024-09 -> 2026-01 flat $0.16) NEVER train or backtest
on tighter spreads than current live Exness XAUUSD execution costs:
  - Normal hours:   max(recorded_spread, $0.24) * cost_multiplier
  - Rollover hours (DST-aware America/New_York calendar: mins_before_close < 60 OR mins_since_reopen < 60):
                    max(recorded_spread, $0.32) * cost_multiplier
    Automatically aligns with 15:55–19:00 ET in BOTH Summer EDT (19:55–23:00 UTC) and Winter EST (20:55–00:00 UTC),
    catching the expensive Winter 23:00–00:00 UTC reopen spike that fixed UTC 21–23 missed.
  - Slippage:       0.02 * TF_ATR_14 * cost_multiplier
  - Sensitivity multipliers: 1.0x (base), 1.5x (stress), 2.0x (severe stress) — applied to FILLS ONLY.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml_dragonfly.market_schedule import (
    compute_calendar_schedule_arrays,
    minutes_until_scheduled_break,
)

PricingVersion = Literal["v1", "v2"]

V2_PRICE_EPS: float = 1e-12

VALID_PRICING_VERSIONS: tuple[str, ...] = ("v1", "v2")
UNSUPPORTED_INTRABAR_STATUSES: frozenset[str] = frozenset(
    {"ambiguous_mixed_floor", "unsupported_stress_intrabar"}
)
REQUIRED_V2_HTF_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "open_quote_time",
    "close_quote_time",
    "open_quote_provenance",
    "close_quote_provenance",
)
OPEN_GAP_EXIT_TAGS: frozenset[str] = frozenset(
    {"GAP_STOP_LOSS", "GAP_BREAKEVEN_PROTECT", "GAP_TRAILING_PROFIT"}
)
CLOSE_TIME_EXIT_TAGS: frozenset[str] = frozenset(
    {"TIME_EXIT", "FLAT_BEFORE_BREAK", "END_OF_DATA", "MOMENTUM_PROFIT_LOCK"}
)
INTRABAR_EXIT_TAGS: frozenset[str] = frozenset(
    {"STOP_LOSS", "TAKE_PROFIT", "BREAKEVEN_PROTECT", "TRAILING_PROFIT"}
)


class AmbiguousTargetError(RuntimeError):
    """Typed error raised in pricing_v2 when a SELL TP lies in the OHLC-unresolved [L, U) interval."""

    def __init__(
        self,
        *,
        path: str,
        bar_idx: int,
        tp: float,
        lower_bound: float,
        upper_bound: float,
        decision_time: Any = None,
        fill_time: Any = None,
        bar_time: Any = None,
    ) -> None:
        self.path = str(path)
        self.bar_idx = int(bar_idx)
        self.tp = float(tp)
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        self.decision_time = decision_time
        self.fill_time = fill_time
        self.bar_time = bar_time
        super().__init__(
            f"AmbiguousTargetError[{self.path}]: SELL TP={self.tp:.8f} lies in unresolved "
            f"adjusted ask_low interval [L={self.lower_bound:.8f}, U={self.upper_bound:.8f}) "
            f"at bar_idx={self.bar_idx} (decision_time={decision_time}, fill_time={fill_time}, bar_time={bar_time})."
        )


class ContinuityError(ValueError):
    """Typed error raised in pricing_v2 when an active trade hits an unresolved data gap or coverage defect.

    Subclasses `ValueError` for backward compatibility with callers/tests catching `ValueError`,
    while exposing structured metadata identifying the exact path, defect reason, bar index,
    and timestamps of the first unresolved gap.
    """

    def __init__(
        self,
        message: str,
        *,
        path: str,
        reason: str,
        bar_idx: int | None = None,
        expected_time: Any = None,
        actual_time: Any = None,
        decision_time: Any = None,
        fill_time: Any = None,
        first_gap_time: Any = None,
    ) -> None:
        self.path = str(path)
        self.reason = str(reason)
        self.bar_idx = None if bar_idx is None else int(bar_idx)
        self.expected_time = expected_time
        self.actual_time = actual_time
        self.decision_time = decision_time
        self.fill_time = fill_time
        self.first_gap_time = first_gap_time if first_gap_time is not None else expected_time
        super().__init__(message)


def resolve_v2_require_observed(
    pricing_version: PricingVersion,
    require_observed_quotes: bool | None,
) -> bool:
    """Default `require_observed_quotes=True` for v2 without changing v1 defaults."""
    if require_observed_quotes is None:
        return pricing_version == "v2"
    return bool(require_observed_quotes)


def assert_v2_htf_input_contract(tf_df: pd.DataFrame, *, path: str) -> None:
    """Reject legacy HTF frames lacking paired quote provenance columns in pricing_v2."""
    missing = [c for c in REQUIRED_V2_HTF_PROVENANCE_COLUMNS if c not in tf_df.columns]
    if missing:
        raise ValueError(
            f"pricing_v2[{path}]: legacy HTF frame rejected — missing paired quote provenance columns "
            f"{missing}. Resample with `resample_m1_ohlcv_v2` before calling pricing_v2 HTF entry points."
        )
    if "time" not in tf_df.columns or "close_time" not in tf_df.columns:
        raise ValueError(
            f"pricing_v2[{path}]: HTF frame must include 'time' and 'close_time' columns."
        )


def validate_v2_fill_bar_continuity(
    *,
    bar_times: pd.Series | None,
    bar_close_times: pd.Series | None,
    open_quote_times: pd.Series | None,
    signal_idx: int,
    fill_idx: int,
    bar_minutes: int,
    path: str,
    open_quote_duplicates: np.ndarray | None = None,
) -> None:
    """Verify the expected next-bar fill bucket exists and supplies opening quotes at the expected open time.

    Distinguishes scheduled session gaps from missing open-session data.
    Does NOT inspect future `is_partial`, final M1 row, or closing quote (non-retroactive).
    """
    if bar_times is None:
        return
    if fill_idx < 0 or fill_idx >= len(bar_times):
        raise ContinuityError(
            f"pricing_v2[{path}]: fill_idx={fill_idx} out of range for signal_idx={signal_idx}.",
            path=path,
            reason="fill_out_of_range",
            bar_idx=fill_idx,
            decision_time=bar_times.iloc[signal_idx] if 0 <= signal_idx < len(bar_times) else None,
        )

    dec_ts = pd.Timestamp(bar_times.iloc[signal_idx])
    if bar_close_times is not None:
        expected_fill = pd.Timestamp(bar_close_times.iloc[signal_idx])
    else:
        expected_fill = dec_ts + pd.Timedelta(minutes=int(bar_minutes))

    actual_fill = pd.Timestamp(bar_times.iloc[fill_idx])
    if actual_fill != expected_fill:
        mins_left = minutes_until_scheduled_break(expected_fill.to_pydatetime())
        if mins_left <= 0.0:
            raise ContinuityError(
                f"pricing_v2[{path}]: scheduled session gap at expected fill time {expected_fill} "
                f"(signal_idx={signal_idx}, fill_idx={fill_idx} jumped to {actual_fill}).",
                path=path,
                reason="scheduled_session_gap",
                bar_idx=fill_idx,
                expected_time=expected_fill,
                actual_time=actual_fill,
                decision_time=dec_ts,
                fill_time=actual_fill,
                first_gap_time=expected_fill,
            )
        raise ContinuityError(
            f"pricing_v2[{path}]: missing fill bucket at expected fill time {expected_fill} during open session "
            f"(signal_idx={signal_idx}, fill_idx={fill_idx} jumped to {actual_fill}).",
            path=path,
            reason="missing_open_session_bar",
            bar_idx=fill_idx,
            expected_time=expected_fill,
            actual_time=actual_fill,
            decision_time=dec_ts,
            fill_time=actual_fill,
            first_gap_time=expected_fill,
        )

    if open_quote_times is not None:
        actual_oq = pd.Timestamp(open_quote_times.iloc[fill_idx])
        if pd.isna(actual_oq) or actual_oq != expected_fill:
            raise ContinuityError(
                f"pricing_v2[{path}]: fill bar {fill_idx} opening quote timestamp {actual_oq} != "
                f"expected fill time {expected_fill} (missing opening M1 row — refusing backdated quote).",
                path=path,
                reason="backdated_open_quote",
                bar_idx=fill_idx,
                expected_time=expected_fill,
                actual_time=actual_oq,
                decision_time=dec_ts,
                fill_time=actual_fill,
                first_gap_time=expected_fill,
            )

    if open_quote_duplicates is not None and bool(open_quote_duplicates[fill_idx]):
        raise ContinuityError(
            f"pricing_v2[{path}]: fill bar {fill_idx} has duplicate opening M1 timestamp at {expected_fill}.",
            path=path,
            reason="duplicate_open_quote",
            bar_idx=fill_idx,
            expected_time=expected_fill,
            actual_time=expected_fill,
            decision_time=dec_ts,
            fill_time=actual_fill,
            first_gap_time=expected_fill,
        )


def validate_v2_holding_bar_continuity(
    *,
    bar_times: pd.Series | None,
    bar_close_times: pd.Series | None,
    open_quote_times: pd.Series | None,
    prev_bar_idx: int,
    curr_bar_idx: int,
    bar_minutes: int,
    path: str,
    decision_time: Any = None,
    fill_time: Any = None,
    open_quote_duplicates: np.ndarray | None = None,
) -> None:
    """Verify exact bar-to-bar timestamp continuity for an active trade BEFORE reading bar `curr_bar_idx`.

    Distinguishes scheduled session closures from missing open-session data, and rejects
    missing or duplicated opening quotes on subsequent holding bars.
    """
    if bar_times is None:
        return
    if curr_bar_idx < 0 or curr_bar_idx >= len(bar_times):
        raise ContinuityError(
            f"pricing_v2[{path}]: holding bar_idx={curr_bar_idx} out of range.",
            path=path,
            reason="holding_bar_out_of_range",
            bar_idx=curr_bar_idx,
            decision_time=decision_time,
            fill_time=fill_time,
        )

    if bar_close_times is not None:
        expected_ts = pd.Timestamp(bar_close_times.iloc[prev_bar_idx])
    else:
        expected_ts = pd.Timestamp(bar_times.iloc[prev_bar_idx]) + pd.Timedelta(minutes=int(bar_minutes))

    actual_ts = pd.Timestamp(bar_times.iloc[curr_bar_idx])
    if actual_ts != expected_ts:
        mins_left = minutes_until_scheduled_break(expected_ts.to_pydatetime())
        if mins_left <= 0.0:
            raise ContinuityError(
                f"pricing_v2[{path}]: scheduled session gap while holding trade at expected bar {expected_ts} "
                f"(prev_idx={prev_bar_idx}, curr_idx={curr_bar_idx} jumped to {actual_ts}).",
                path=path,
                reason="scheduled_session_gap",
                bar_idx=curr_bar_idx,
                expected_time=expected_ts,
                actual_time=actual_ts,
                decision_time=decision_time,
                fill_time=fill_time,
                first_gap_time=expected_ts,
            )
        raise ContinuityError(
            f"pricing_v2[{path}]: missing holding bar at expected time {expected_ts} during open session "
            f"(prev_idx={prev_bar_idx}, curr_idx={curr_bar_idx} jumped to {actual_ts}).",
            path=path,
            reason="missing_open_session_bar",
            bar_idx=curr_bar_idx,
            expected_time=expected_ts,
            actual_time=actual_ts,
            decision_time=decision_time,
            fill_time=fill_time,
            first_gap_time=expected_ts,
        )

    if open_quote_times is not None:
        actual_oq = pd.Timestamp(open_quote_times.iloc[curr_bar_idx])
        if pd.isna(actual_oq) or actual_oq != expected_ts:
            raise ContinuityError(
                f"pricing_v2[{path}]: holding bar {curr_bar_idx} opening quote timestamp {actual_oq} != "
                f"expected bar open {expected_ts} (missing opening M1 row during holding period).",
                path=path,
                reason="missing_open_minute",
                bar_idx=curr_bar_idx,
                expected_time=expected_ts,
                actual_time=actual_oq,
                decision_time=decision_time,
                fill_time=fill_time,
                first_gap_time=expected_ts,
            )

    if open_quote_duplicates is not None and bool(open_quote_duplicates[curr_bar_idx]):
        raise ContinuityError(
            f"pricing_v2[{path}]: holding bar {curr_bar_idx} has duplicate opening M1 timestamp at {expected_ts}.",
            path=path,
            reason="duplicate_open_quote",
            bar_idx=curr_bar_idx,
            expected_time=expected_ts,
            actual_time=expected_ts,
            decision_time=decision_time,
            fill_time=fill_time,
            first_gap_time=expected_ts,
        )


def is_v2_bar_incomplete(
    *,
    bar_idx: int,
    bucket_coverage_status: np.ndarray | None,
    is_partial: np.ndarray | None,
    bar_close_times: pd.Series | None,
    close_quote_times: pd.Series | None,
) -> bool:
    """Return True if bar `bar_idx` is incomplete or has any UTC minute-grid coverage defect."""
    if bucket_coverage_status is not None:
        st = str(bucket_coverage_status[bar_idx])
        if st != "complete":
            return True
    if is_partial is not None and bool(is_partial[bar_idx]):
        return True
    if bar_close_times is not None and close_quote_times is not None:
        c_ts = pd.Timestamp(bar_close_times.iloc[bar_idx])
        cq_ts = pd.Timestamp(close_quote_times.iloc[bar_idx])
        if pd.isna(cq_ts) or (c_ts - cq_ts) > pd.Timedelta(minutes=1):
            return True
    return False


def evaluate_v2_sell_tp_bound(
    *,
    tp: float,
    lower_bound: float,
    upper_bound: float,
    intrabar_status: str,
    path: str,
    bar_idx: int,
    decision_time: Any = None,
    fill_time: Any = None,
    bar_time: Any = None,
    eps: float = 0.0,
) -> str:
    """Shared pricing_v2 SELL TP strict bounded decision rule (`NO_HIT` | `HIT` | raises).

    Strict stored-bounds comparison policy (ZERO epsilon subtraction from `U` or `L`):
      - Unsupported mixed-floor / stress bars -> `NotImplementedError`.
      - Non-finite or inconsistent bounds (`L > U`) -> `ValueError`.
      - `tp < L` -> `"NO_HIT"` (definite miss).
      - `tp >= U` -> `"HIT"` (definite hit).
      - Every other value (`L <= tp < U`, non-empty iff `L < U`) -> raises `AmbiguousTargetError`.
    """
    _ = eps  # preserved in signature for backward compatibility; comparisons are strictly exact
    if intrabar_status in UNSUPPORTED_INTRABAR_STATUSES:
        raise NotImplementedError(
            f"pricing_v2[{path}]: SELL intrabar TP check at bar {bar_idx} is unsupported "
            f"(intrabar_ask_status={intrabar_status!r}); OHLC lacks simultaneous intrabar bid/ask pairs."
        )
    if not (np.isfinite(tp) and np.isfinite(lower_bound) and np.isfinite(upper_bound)):
        raise ValueError(
            f"pricing_v2[{path}]: missing/invalid ask_low bounds at bar {bar_idx} "
            f"(L={lower_bound!r}, U={upper_bound!r}, status={intrabar_status!r})."
        )
    if lower_bound > upper_bound:
        raise ValueError(
            f"pricing_v2[{path}]: inconsistent ask_low bounds at bar {bar_idx} "
            f"(L={lower_bound:.16g} > U={upper_bound:.16g})."
        )

    if tp < lower_bound:
        return "NO_HIT"

    if tp >= upper_bound:
        return "HIT"

    raise AmbiguousTargetError(
        path=path,
        bar_idx=bar_idx,
        tp=tp,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        decision_time=decision_time,
        fill_time=fill_time,
        bar_time=bar_time,
    )


def evaluate_v2_sell_tp_bounds_vectorized(
    *,
    tp: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    intrabar_status: np.ndarray,
    bar_indices: np.ndarray,
    signal_indices: np.ndarray,
    bar_times: pd.Series | None,
    path: str,
    eps: float = V2_PRICE_EPS,
) -> np.ndarray:
    """Vectorized counterpart of `evaluate_v2_sell_tp_bound` using the exact same precision policy."""
    k = len(tp)
    if k == 0:
        return np.zeros(0, dtype=bool)

    hits = np.zeros(k, dtype=bool)
    for idx in range(k):
        bi = int(bar_indices[idx])
        si = int(signal_indices[idx])
        dec_t = bar_times.iloc[si] if bar_times is not None else None
        fill_t = bar_times.iloc[si + 1] if (bar_times is not None and si + 1 < len(bar_times)) else None
        bar_t = bar_times.iloc[bi] if bar_times is not None else None
        res = evaluate_v2_sell_tp_bound(
            tp=float(tp[idx]),
            lower_bound=float(lower_bound[idx]),
            upper_bound=float(upper_bound[idx]),
            intrabar_status=str(intrabar_status[idx]),
            path=path,
            bar_idx=bi,
            decision_time=dec_t,
            fill_time=fill_t,
            bar_time=bar_t,
            eps=eps,
        )
        hits[idx] = res == "HIT"
    return hits


def _validate_pricing_version(pricing_version: str) -> PricingVersion:
    if pricing_version not in VALID_PRICING_VERSIONS:
        raise ValueError(
            f"Unsupported pricing_version={pricing_version!r}; expected one of {VALID_PRICING_VERSIONS}."
        )
    return pricing_version  # type: ignore[return-value]


@dataclass(frozen=True)
class CostConfig:
    """Shared cost-floor & slippage configuration used identically across the entire ML pipeline."""

    min_spread_normal: float = 0.24
    min_spread_rollover: float = 0.32
    rollover_before_close_minutes: float = 60.0
    rollover_after_reopen_minutes: float = 60.0
    slippage_atr_frac: float = 0.02
    cost_multiplier: float = 1.0


DEFAULT_COST_CONFIG = CostConfig()


def _compute_dst_rollover_mask(
    candles_df: pd.DataFrame,
    cfg: CostConfig,
) -> np.ndarray:
    """DST-aware America/New_York rollover window: `mins_before_close < 60 OR mins_since_reopen < 60`."""
    n = len(candles_df)
    if n == 0 or "time" not in candles_df.columns:
        return np.zeros(n, dtype=bool)
    sched = compute_calendar_schedule_arrays(candles_df["time"])
    mins_before_close = sched["mins_until_break"]
    mins_since_reopen = sched["mins_since_reopen"]
    return (mins_before_close < float(cfg.rollover_before_close_minutes)) | (
        (mins_since_reopen >= 0.0) & (mins_since_reopen < float(cfg.rollover_after_reopen_minutes))
    )


def compute_effective_spread_array(
    candles_df: pd.DataFrame,
    config: CostConfig | None = None,
) -> np.ndarray:
    """Return per-bar effective spread array respecting DST-aware normal/rollover floors & cost_multiplier."""
    cfg = config or DEFAULT_COST_CONFIG
    n = len(candles_df)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    bid_close = candles_df["close"].to_numpy(dtype=np.float64)
    if "recorded_spread" in candles_df.columns:
        recorded_spread = np.maximum(0.0, candles_df["recorded_spread"].to_numpy(dtype=np.float64))
    elif "ask_close" in candles_df.columns:
        raw_ask_close = candles_df["ask_close"].to_numpy(dtype=np.float64)
        recorded_spread = np.maximum(0.0, raw_ask_close - bid_close)
    else:
        recorded_spread = np.zeros(n, dtype=np.float64)

    is_rollover = _compute_dst_rollover_mask(candles_df, cfg)
    floor = np.where(is_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    return np.maximum(recorded_spread, floor) * float(cfg.cost_multiplier)


def _compute_dst_rollover_mask_v2(
    times_utc: pd.Series,
    cfg: CostConfig,
) -> np.ndarray:
    """Half-open DST-aware NY rollover windows for quote event times in pricing_v2.

    Pre-close rollover:  `[close - rollover_before_close_minutes, close]` (`mins_until_break <= 60.0`)
    Post-reopen rollover: `[reopen, reopen + rollover_after_reopen_minutes)` (`0 <= mins_since_reopen < 60.0`)

    Because `[open, close)` bars evaluate opening quotes at `t_open` and closing quotes at
    `t_close_quote < close_time` (e.g. `close_time - 1us`), a rollover boundary starting
    exactly at `close_time` applies to ZERO quotes inside `[open, close)`, while a rollover
    ending exactly at `close_time` applies to ALL quotes inside `[open, close)`.
    """
    n = len(times_utc)
    if n == 0:
        return np.zeros(n, dtype=bool)
    sched = compute_calendar_schedule_arrays(times_utc)
    mins_before_close = sched["mins_until_break"]
    mins_since_reopen = sched["mins_since_reopen"]
    return (mins_before_close <= float(cfg.rollover_before_close_minutes)) | (
        (mins_since_reopen >= 0.0) & (mins_since_reopen < float(cfg.rollover_after_reopen_minutes))
    )


def _infer_bar_minutes(times_utc: pd.Series, explicit_bar_minutes: int | None) -> int:
    if explicit_bar_minutes is not None:
        if int(explicit_bar_minutes) <= 0:
            raise ValueError(f"bar_minutes must be positive, got {explicit_bar_minutes!r}")
        return int(explicit_bar_minutes)
    if len(times_utc) >= 2:
        diffs = times_utc.diff().dropna().dt.total_seconds() / 60.0
        pos = diffs[diffs > 0.0]
        if len(pos) > 0:
            return max(1, int(round(float(pos.median()))))
    return 1


def _classify_endpoint_quotes(
    bid: np.ndarray,
    raw_ask: np.ndarray,
    explicit_prov: np.ndarray | None,
    *,
    legacy_close_spread: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(recorded_spread, provenance)` for one bar endpoint (open or close).

    Provenance tags:
      - `"observed"`: finite paired bid/ask with `ask > bid` (never assigned to bid-as-ask fallback)
      - `"synthetic"`: explicitly flagged synthetic ask quote
      - `"unknown"`: finite `ask == bid` (e.g., indistinguishable from collector bid-as-ask fallback)
      - `"missing"`: NaN/non-finite bid or ask
      - `"invalid"`: crossed quote (`ask < bid`)
    """
    n = len(bid)
    rec_spread = np.full(n, np.nan, dtype=np.float64)
    prov = np.full(n, "missing", dtype=object)

    for i in range(n):
        b = bid[i]
        if not np.isfinite(b):
            prov[i] = "missing"
            continue

        if legacy_close_spread is not None:
            ls = legacy_close_spread[i]
            if not np.isfinite(ls):
                if explicit_prov is not None and str(explicit_prov[i]) == "invalid":
                    prov[i] = "invalid"
                else:
                    prov[i] = "missing"
                continue
            if ls < -1e-12:
                prov[i] = "invalid"
                continue
            ls_clean = max(0.0, float(ls))
            rec_spread[i] = ls_clean
            if explicit_prov is not None and str(explicit_prov[i]) in ("observed", "synthetic", "unknown"):
                p_in = str(explicit_prov[i])
                prov[i] = "unknown" if (p_in == "observed" and ls_clean <= 1e-12) else p_in
            else:
                prov[i] = "observed" if ls_clean > 1e-12 else "unknown"
            continue

        a = raw_ask[i]
        if not np.isfinite(a):
            prov[i] = "missing"
            continue
        diff = float(a - b)
        if diff < -1e-12:
            prov[i] = "invalid"
            continue
        diff_clean = max(0.0, diff)
        rec_spread[i] = diff_clean

        if explicit_prov is not None:
            p_in = str(explicit_prov[i])
            if p_in in ("missing", "invalid"):
                prov[i] = p_in
                rec_spread[i] = np.nan
            elif p_in in ("synthetic", "unknown"):
                prov[i] = p_in
            elif p_in == "observed":
                # Never label an exact bid==ask fallback as observed
                prov[i] = "observed" if diff_clean > 1e-12 else "unknown"
            else:
                prov[i] = "observed" if diff_clean > 1e-12 else "unknown"
        else:
            prov[i] = "observed" if diff_clean > 1e-12 else "unknown"

    return rec_spread, prov


def apply_cost_floor_v2(
    candles_df: pd.DataFrame,
    config: CostConfig | None = None,
    *,
    bar_minutes: int | None = None,
    require_observed_quotes: bool = True,
) -> pd.DataFrame:
    """Explicit offline causal `pricing_v2` cost-floor & provenance-preserving pricing.

    Guarantees:
      - Opening ask (`ask_open`) depends ONLY on the bar's own opening `(open, raw_ask_open)` pair
        and its opening quote event timestamp (`open_quote_time`, else `time`). Closing prices NEVER
        influence `ask_open` or `effective_open_spread`.
      - Closing ask (`ask_close`) is computed independently from `(close, raw_ask_close)` (or legacy
        closing-only `recorded_spread` on raw frames) and its closing quote event timestamp
        (`close_quote_time`, else `close_time - 1us` for `[open, close)` bars).
      - Rejects ambiguous already-priced inputs (e.g., v1-priced frames with `effective_spread`
        and no `raw_ask_open`) rather than silently reusing clobbered quotes.
      - Preserves raw quote provenance (`raw_ask_open`, `raw_ask_close`, `raw_ask_high`, `raw_ask_low`,
        `open_quote_provenance`, `close_quote_provenance`) so `v2(v2(raw)) == v2(raw)` and
        `v2(v2(raw, 1x), 2x) == v2(raw, 2x)`.
      - Never infers simultaneous spreads from `ask_high - bid_high` or `ask_low - bid_low`, and
        never applies `max(open_floor, close_floor)` to an entire mixed-floor bar as though observed.
      - Explicitly sets `effective_spread = effective_close_spread` (`effective_spread_basis = "close"`)
        for close-bar consumers while exposing `effective_open_spread` and `effective_close_spread`.
    """
    cfg = config or DEFAULT_COST_CONFIG
    out = candles_df.copy()
    if out.empty:
        for col in (
            "effective_open_spread",
            "effective_close_spread",
            "effective_spread",
            "recorded_open_spread",
            "recorded_close_spread",
            "recorded_spread",
            "raw_ask_open",
            "raw_ask_high",
            "raw_ask_low",
            "raw_ask_close",
            "open_floor",
            "close_floor",
            "ask_high_min_bound",
            "ask_high_max_bound",
            "ask_low_lower",
            "ask_low_upper",
            "ask_low_min_bound",
            "ask_low_max_bound",
        ):
            out[col] = pd.Series(dtype=np.float64)
        out["open_quote_provenance"] = pd.Series(dtype=object)
        out["close_quote_provenance"] = pd.Series(dtype=object)
        out["open_quote_valid"] = pd.Series(dtype=bool)
        out["close_quote_valid"] = pd.Series(dtype=bool)
        out["is_mixed_floor_bar"] = pd.Series(dtype=bool)
        out["intrabar_ask_status"] = pd.Series(dtype=object)
        out["effective_spread_basis"] = pd.Series(dtype=object)
        out["pricing_version"] = pd.Series(dtype=object)
        return out

    # 1. Detect already-priced inputs and reject ambiguous v1-priced frames
    has_pv = "pricing_version" in out.columns
    is_repricing_v2 = False
    if has_pv:
        pv_vals = set(out["pricing_version"].astype(str).unique().tolist())
        if pv_vals != {"v2"}:
            raise ValueError(
                f"Ambiguous already-priced input with pricing_version={sorted(pv_vals)!r}; "
                "cannot recover raw opening quotes in pricing_v2."
            )
        if "raw_ask_open" not in out.columns:
            raise ValueError(
                "Ambiguous already-priced v2 input missing 'raw_ask_open'; raw opening quotes cannot be recovered."
            )
        is_repricing_v2 = True
    elif "effective_spread" in out.columns and "raw_ask_open" not in out.columns:
        raise ValueError(
            "Ambiguous already-priced input: 'effective_spread' is present without 'raw_ask_open' "
            "(likely produced by v1 apply_cost_floor, which overwrote raw ask_open)."
        )

    n = len(out)
    bid_open = out["open"].to_numpy(dtype=np.float64)
    bid_high = out["high"].to_numpy(dtype=np.float64)
    bid_low = out["low"].to_numpy(dtype=np.float64)
    bid_close = out["close"].to_numpy(dtype=np.float64)

    # 2. Recover raw quote arrays (never read legacy recorded_spread for opening!)
    if "raw_ask_open" in out.columns:
        raw_ask_open = out["raw_ask_open"].to_numpy(dtype=np.float64)
    elif "ask_open" in out.columns:
        raw_ask_open = out["ask_open"].to_numpy(dtype=np.float64)
    else:
        raw_ask_open = np.full(n, np.nan, dtype=np.float64)

    if "raw_ask_high" in out.columns:
        raw_ask_high = out["raw_ask_high"].to_numpy(dtype=np.float64)
    elif "ask_high" in out.columns:
        raw_ask_high = out["ask_high"].to_numpy(dtype=np.float64)
    else:
        raw_ask_high = np.full(n, np.nan, dtype=np.float64)

    if "raw_ask_low" in out.columns:
        raw_ask_low = out["raw_ask_low"].to_numpy(dtype=np.float64)
    elif "ask_low" in out.columns:
        raw_ask_low = out["ask_low"].to_numpy(dtype=np.float64)
    else:
        raw_ask_low = np.full(n, np.nan, dtype=np.float64)

    if "raw_ask_close" in out.columns:
        raw_ask_close = out["raw_ask_close"].to_numpy(dtype=np.float64)
    elif "ask_close" in out.columns:
        raw_ask_close = out["ask_close"].to_numpy(dtype=np.float64)
    else:
        raw_ask_close = np.full(n, np.nan, dtype=np.float64)

    open_prov_in = out["open_quote_provenance"].to_numpy(dtype=object) if "open_quote_provenance" in out.columns else None
    close_prov_in = out["close_quote_provenance"].to_numpy(dtype=object) if "close_quote_provenance" in out.columns else None

    # Legacy `recorded_spread` is strictly CLOSING-ONLY metadata (never opening provenance).
    if is_repricing_v2 and "recorded_close_spread" in out.columns:
        legacy_close_sp = out["recorded_close_spread"].to_numpy(dtype=np.float64)
    elif (not is_repricing_v2) and ("recorded_spread" in out.columns):
        legacy_close_sp = out["recorded_spread"].to_numpy(dtype=np.float64)
    else:
        legacy_close_sp = None

    rec_open_spread, open_prov = _classify_endpoint_quotes(
        bid_open, raw_ask_open, open_prov_in, legacy_close_spread=None
    )
    rec_close_spread, close_prov = _classify_endpoint_quotes(
        bid_close, raw_ask_close, close_prov_in, legacy_close_spread=legacy_close_sp
    )

    # 3. Separate quote event timestamps from bar availability time (`close_time`)
    if "open_quote_time" in out.columns:
        t_open_quote = pd.to_datetime(out["open_quote_time"], utc=True)
    elif "time" in out.columns:
        t_open_quote = pd.to_datetime(out["time"], utc=True)
    else:
        t_open_quote = None

    if "close_quote_time" in out.columns:
        t_close_quote = pd.to_datetime(out["close_quote_time"], utc=True)
    elif "close_time" in out.columns:
        # For [open, close) bars, close_time is bar availability; last quote occurred strictly before it.
        t_close_quote = pd.to_datetime(out["close_time"], utc=True) - pd.Timedelta(microseconds=1)
    elif "time" in out.columns:
        t_open_series = pd.to_datetime(out["time"], utc=True)
        inferred_min = _infer_bar_minutes(t_open_series, bar_minutes)
        t_close_quote = t_open_series + pd.Timedelta(minutes=inferred_min) - pd.Timedelta(microseconds=1)
    else:
        t_close_quote = None

    if t_open_quote is not None:
        is_open_rollover = _compute_dst_rollover_mask_v2(t_open_quote, cfg)
    else:
        is_open_rollover = np.zeros(n, dtype=bool)

    if t_close_quote is not None:
        is_close_rollover = _compute_dst_rollover_mask_v2(t_close_quote, cfg)
    else:
        is_close_rollover = np.zeros(n, dtype=bool)

    open_floor = np.where(is_open_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    close_floor = np.where(is_close_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    mult = float(cfg.cost_multiplier)

    # 4. Compute independent opening and closing effective spreads & priced asks
    if require_observed_quotes:
        open_valid = open_prov == "observed"
        close_valid = close_prov == "observed"
    else:
        open_valid = np.isin(open_prov, ["observed", "synthetic", "unknown"])
        close_valid = np.isin(close_prov, ["observed", "synthetic", "unknown"])

    eff_open_spread = np.where(
        open_valid & np.isfinite(rec_open_spread),
        np.maximum(rec_open_spread, open_floor) * mult,
        np.nan,
    )
    eff_close_spread = np.where(
        close_valid & np.isfinite(rec_close_spread),
        np.maximum(rec_close_spread, close_floor) * mult,
        np.nan,
    )
    priced_ask_open = np.where(np.isfinite(eff_open_spread), bid_open + eff_open_spread, np.nan)
    priced_ask_close = np.where(np.isfinite(eff_close_spread), bid_close + eff_close_spread, np.nan)

    # 5. Intrabar ask extrema: NEVER infer spread from ask_high - bid_high or ask_low - bid_low;
    #    NEVER apply max(open_floor, close_floor) to an entire mixed-floor bar as though observed!
    is_mixed_floor = np.abs(open_floor - close_floor) > 1e-12
    min_floor = np.minimum(open_floor, close_floor)
    max_floor = np.maximum(open_floor, close_floor)

    ask_high_out = np.full(n, np.nan, dtype=np.float64)
    ask_low_out = np.full(n, np.nan, dtype=np.float64)
    ask_high_min_bound = np.full(n, np.nan, dtype=np.float64)
    ask_high_max_bound = np.full(n, np.nan, dtype=np.float64)
    ask_low_lower = np.full(n, np.nan, dtype=np.float64)
    ask_low_upper = np.full(n, np.nan, dtype=np.float64)
    ask_low_min_bound = np.full(n, np.nan, dtype=np.float64)
    ask_low_max_bound = np.full(n, np.nan, dtype=np.float64)
    intrabar_status = np.full(n, "missing_or_invalid", dtype=object)

    is_stress = abs(mult - 1.0) > 1e-9

    for i in range(n):
        rh = raw_ask_high[i]
        rl = raw_ask_low[i]
        bh = bid_high[i]
        bl = bid_low[i]
        bo = bid_open[i]
        bc = bid_close[i]
        rao = raw_ask_open[i]
        rac = raw_ask_close[i]
        if (
            not (np.isfinite(rh) and np.isfinite(rl) and np.isfinite(bh) and np.isfinite(bl))
            or bh < bl - V2_PRICE_EPS
            or rh < bh - V2_PRICE_EPS
            or rl < bl - V2_PRICE_EPS
            or rh < rl - V2_PRICE_EPS
            or (np.isfinite(bo) and (bo < bl - V2_PRICE_EPS or bo > bh + V2_PRICE_EPS))
            or (np.isfinite(bc) and (bc < bl - V2_PRICE_EPS or bc > bh + V2_PRICE_EPS))
            or (np.isfinite(rao) and (rao < rl - V2_PRICE_EPS or rao > rh + V2_PRICE_EPS))
            or (np.isfinite(rac) and (rac < rl - V2_PRICE_EPS or rac > rh + V2_PRICE_EPS))
        ):
            intrabar_status[i] = "missing_or_invalid"
            continue

        # Lower/upper deterministic bounds (explicitly NEVER presented as observed when modified)
        ao_i = priced_ask_open[i]
        ac_i = priced_ask_close[i]
        hi_lo_b = max(rh, bh + min_floor[i] * mult)
        hi_hi_b = max(rh, bh + max_floor[i] * mult)
        if np.isfinite(ao_i):
            hi_lo_b = max(hi_lo_b, ao_i)
            hi_hi_b = max(hi_hi_b, ao_i)
        if np.isfinite(ac_i):
            hi_lo_b = max(hi_lo_b, ac_i)
            hi_hi_b = max(hi_hi_b, ac_i)

        lo_lo_b = max(rl, bl + min_floor[i] * mult)
        lo_hi_b = max(rl, bl + max_floor[i] * mult)

        ask_high_min_bound[i] = hi_lo_b
        ask_high_max_bound[i] = hi_hi_b
        ask_low_min_bound[i] = lo_lo_b
        ask_low_max_bound[i] = lo_hi_b

        if is_stress:
            # OHLC bars lack simultaneous intrabar (bid, ask) pairs needed to scale intrabar spreads by mult.
            # Leave ask_high/ask_low explicitly NaN & unsupported rather than inventing a tick path.
            intrabar_status[i] = "unsupported_stress_intrabar"
            continue

        if is_mixed_floor[i]:
            # Rollover boundary crossed inside the bar: only unambiguous if EVERY tick exceeded max_floor
            # (guaranteed iff raw_ask_low >= bid_high + max_floor and raw_ask_high >= bid_high + max_floor).
            raw_guaranteed_above_both = (
                (rh >= hi_hi_b - V2_PRICE_EPS)
                and (rl >= bh + max_floor[i] - V2_PRICE_EPS)
                and (rh > bh + V2_PRICE_EPS)
                and (rl > bl + V2_PRICE_EPS)
            )
            if raw_guaranteed_above_both:
                ask_high_out[i] = rh
                ask_low_out[i] = rl
                ask_low_lower[i] = rl
                ask_low_upper[i] = rl
                ask_low_min_bound[i] = rl
                ask_low_max_bound[i] = rl
                intrabar_status[i] = "observed_exact"
            else:
                # Ambiguous across open_floor vs close_floor: expose bounds only, do not fabricate a unique path.
                intrabar_status[i] = "ambiguous_mixed_floor"
            continue

        # Uniform floor at 1.0x (f = open_floor[i] == close_floor[i]):
        #   - ask_high is EXACT: max_t max(a_t, b_t + f) == max(raw_ask_high, bid_high + f).
        #   - ask_low is BOUNDED on [L, U]:
        #       L = max(raw_ask_low, bid_low + f)
        #       U = min(valid adjusted endpoint asks, max(raw_ask_low, min(bid_high, raw_ask_low) + f))
        #     Applied to EVERY valid uniform-floor 1x bar (never treating L as exact unless L == U).
        f_i = min_floor[i]
        lower_i = max(rl, bl + f_i)
        interior_upper_i = max(rl, min(bh, rl) + f_i)
        upper_cands = [interior_upper_i]
        if open_valid[i] and np.isfinite(ao_i):
            upper_cands.append(ao_i)
        if close_valid[i] and np.isfinite(ac_i):
            upper_cands.append(ac_i)
        upper_i = min(upper_cands)

        if lower_i > upper_i + V2_PRICE_EPS:
            intrabar_status[i] = "missing_or_invalid"
            continue
        if lower_i > upper_i:
            # Tiny float64 rounding inversion within V2_PRICE_EPS when algebraically equal
            upper_i = lower_i

        ask_high_out[i] = hi_lo_b
        ask_low_lower[i] = lower_i
        ask_low_upper[i] = upper_i
        ask_low_min_bound[i] = lower_i
        ask_low_max_bound[i] = upper_i

        if upper_i == lower_i:
            # Strictly exact adjusted ask_low (zero interval width: L == U)
            ask_low_out[i] = lower_i
            raw_untouched = (
                abs(hi_lo_b - rh) <= V2_PRICE_EPS
                and abs(lower_i - rl) <= V2_PRICE_EPS
                and (rh > bh + V2_PRICE_EPS)
                and (rl > bl + V2_PRICE_EPS)
            )
            intrabar_status[i] = "observed_exact" if raw_untouched else "floor_exact"
        else:
            # Strict positive width U > L (even sub-epsilon): NEVER expose finite scalar ask_low or *_exact!
            ask_low_out[i] = np.nan
            floor_lifted = (hi_lo_b > rh + V2_PRICE_EPS) or (lower_i > rl + V2_PRICE_EPS)
            intrabar_status[i] = "floor_bounded" if floor_lifted else "bounded_ask_low"

    out["raw_ask_open"] = raw_ask_open
    out["raw_ask_high"] = raw_ask_high
    out["raw_ask_low"] = raw_ask_low
    out["raw_ask_close"] = raw_ask_close
    out["recorded_open_spread"] = rec_open_spread
    out["recorded_close_spread"] = rec_close_spread
    out["recorded_spread"] = rec_close_spread  # explicit closing-only legacy alias
    out["open_quote_provenance"] = open_prov
    out["close_quote_provenance"] = close_prov
    out["open_quote_valid"] = open_valid
    out["close_quote_valid"] = close_valid
    out["open_floor"] = open_floor
    out["close_floor"] = close_floor
    out["is_mixed_floor_bar"] = is_mixed_floor
    out["effective_open_spread"] = eff_open_spread
    out["effective_close_spread"] = eff_close_spread
    out["effective_spread"] = eff_close_spread  # explicit close-bar semantics for existing consumers
    out["effective_spread_basis"] = "close"
    out["ask_open"] = priced_ask_open
    out["ask_high"] = ask_high_out
    out["ask_low"] = ask_low_out
    out["ask_close"] = priced_ask_close
    out["ask_high_min_bound"] = ask_high_min_bound
    out["ask_high_max_bound"] = ask_high_max_bound
    out["ask_low_lower"] = ask_low_lower
    out["ask_low_upper"] = ask_low_upper
    out["ask_low_min_bound"] = ask_low_min_bound
    out["ask_low_max_bound"] = ask_low_max_bound
    out["intrabar_ask_status"] = intrabar_status
    if t_open_quote is not None:
        out["open_quote_time"] = t_open_quote
    if t_close_quote is not None:
        out["close_quote_time"] = t_close_quote

    # Price verified-prefix sub-bars ONLY for incomplete HTF rows that carry prefix evidence
    if (
        "prefix_open" in out.columns
        and "verified_prefix_m1_count" in out.columns
        and "bucket_coverage_status" in out.columns
    ):
        p_ao = np.full(n, np.nan, dtype=np.float64)
        p_ah = np.full(n, np.nan, dtype=np.float64)
        p_al = np.full(n, np.nan, dtype=np.float64)
        p_al_lo = np.full(n, np.nan, dtype=np.float64)
        p_al_hi = np.full(n, np.nan, dtype=np.float64)
        p_st = np.full(n, "missing_or_invalid", dtype=object)
        p_op = np.full(n, "missing", dtype=object)

        inc_mask = (
            (out["bucket_coverage_status"].astype(str).to_numpy() != "complete")
            & (out["verified_prefix_m1_count"].to_numpy(dtype=np.int64) > 0)
        )
        inc_idxs = np.flatnonzero(inc_mask)
        if len(inc_idxs) > 0:
            sub = pd.DataFrame(
                {
                    "time": pd.to_datetime(out["time"].iloc[inc_idxs], utc=True).to_numpy(),
                    "open_quote_time": pd.to_datetime(out["open_quote_time"].iloc[inc_idxs], utc=True).to_numpy(),
                    "close_quote_time": pd.to_datetime(out["prefix_close_quote_time"].iloc[inc_idxs], utc=True).to_numpy(),
                    "open": out["prefix_open"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "high": out["prefix_high"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "low": out["prefix_low"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "close": out["prefix_close"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "ask_open": out["prefix_ask_open"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "ask_high": out["prefix_ask_high"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "ask_low": out["prefix_ask_low"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "ask_close": out["prefix_ask_close"].iloc[inc_idxs].to_numpy(dtype=np.float64),
                    "open_quote_provenance": out["prefix_open_quote_provenance"].iloc[inc_idxs].to_numpy(dtype=object),
                    "close_quote_provenance": out["prefix_close_quote_provenance"].iloc[inc_idxs].to_numpy(dtype=object),
                }
            )
            p_sub = apply_cost_floor_v2(
                sub,
                cfg,
                bar_minutes=bar_minutes,
                require_observed_quotes=require_observed_quotes,
            )
            p_ao[inc_idxs] = p_sub["ask_open"].to_numpy(dtype=np.float64)
            p_ah[inc_idxs] = p_sub["ask_high"].to_numpy(dtype=np.float64)
            p_al[inc_idxs] = p_sub["ask_low"].to_numpy(dtype=np.float64)
            p_al_lo[inc_idxs] = p_sub["ask_low_lower"].to_numpy(dtype=np.float64)
            p_al_hi[inc_idxs] = p_sub["ask_low_upper"].to_numpy(dtype=np.float64)
            p_st[inc_idxs] = p_sub["intrabar_ask_status"].to_numpy(dtype=object)
            p_op[inc_idxs] = p_sub["open_quote_provenance"].to_numpy(dtype=object)

        out["prefix_priced_ask_open"] = p_ao
        out["prefix_priced_ask_high"] = p_ah
        out["prefix_priced_ask_low"] = p_al
        out["prefix_priced_ask_low_lower"] = p_al_lo
        out["prefix_priced_ask_low_upper"] = p_al_hi
        out["prefix_intrabar_ask_status"] = p_st
        out["prefix_priced_open_quote_provenance"] = p_op

    out["pricing_version"] = "v2"
    return out


def apply_cost_floor(
    candles_df: pd.DataFrame,
    config: CostConfig | None = None,
    *,
    pricing_version: PricingVersion = "v1",
    bar_minutes: int | None = None,
    require_observed_quotes: bool | None = None,
) -> pd.DataFrame:
    """Return a copy of `candles_df` with Ask OHLC & `effective_spread` adjusted to the shared DST-aware cost floor.

    Default `pricing_version="v1"` preserves exact historical Stage 3.1 / 3.2 and runtime behavior.
    Pass `pricing_version="v2"` explicitly for offline causal pricing (`apply_cost_floor_v2`),
    which defaults `require_observed_quotes=True`.
    """
    pv = _validate_pricing_version(pricing_version)
    if pv == "v2":
        return apply_cost_floor_v2(
            candles_df,
            config,
            bar_minutes=bar_minutes,
            require_observed_quotes=resolve_v2_require_observed(pv, require_observed_quotes),
        )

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

    is_rollover = _compute_dst_rollover_mask(out, cfg)
    floor = np.where(is_rollover, float(cfg.min_spread_rollover), float(cfg.min_spread_normal))
    eff_spread = np.maximum(recorded_spread, floor) * float(cfg.cost_multiplier)

    out["recorded_spread"] = recorded_spread
    out["effective_spread"] = eff_spread
    out["ask_open"] = bid_open + eff_spread
    out["ask_high"] = bid_high + eff_spread
    out["ask_low"] = bid_low + eff_spread
    out["ask_close"] = bid_close + eff_spread
    return out


def resample_m1_ohlcv_v2(
    m1_df: pd.DataFrame,
    rule: str,
    bar_minutes: int,
) -> pd.DataFrame:
    """Offline paired-boundary HTF resampler for `pricing_v2` with exact UTC minute-grid verification.

    Unlike pandas `.resample(...).agg({"open": "first", "ask_open": "first"})` (which skips NaNs
    independently per column and can pair row-0 bid with row-1 ask), this resampler:
      - Strictly takes `(open, ask_open)` from `iloc[0]` and `(close, ask_close)` from `iloc[-1]`
        without silent deduplication or forward-filling.
      - Compares source timestamps against the exact expected UTC minute grid
        `[b_ts + m*1min for m in range(bar_minutes)]` to detect missing, duplicate, and off-grid rows
        even when row counts or unique timestamp counts equal `bar_minutes`.
      - Distinguishes `complete`, `verified_prefix_missing_tail`, and `interior_gap`, and retains
        prefix-only OHLC/ask aggregates (`prefix_*`) strictly from the verified contiguous prefix
        before the first coverage defect (`first_gap_time`).
    """
    cols = [
        "time",
        "close_time",
        "open_quote_time",
        "close_quote_time",
        "open",
        "high",
        "low",
        "close",
        "ask_open",
        "ask_high",
        "ask_low",
        "ask_close",
        "volume",
        "m1_count",
        "expected_m1_count",
        "on_grid_unique_m1_count",
        "missing_m1_count",
        "has_duplicate_timestamps",
        "has_offgrid_timestamps",
        "open_quote_duplicate",
        "verified_prefix_m1_count",
        "first_gap_time",
        "bucket_coverage_status",
        "is_partial",
        "open_quote_provenance",
        "close_quote_provenance",
        "prefix_open",
        "prefix_high",
        "prefix_low",
        "prefix_close",
        "prefix_ask_open",
        "prefix_ask_high",
        "prefix_ask_low",
        "prefix_ask_close",
        "prefix_close_quote_time",
        "prefix_open_quote_provenance",
        "prefix_close_quote_provenance",
    ]
    if m1_df.empty:
        return pd.DataFrame(columns=cols)

    work = m1_df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    work = work.sort_values("time", kind="mergesort").reset_index(drop=True)
    bucket_start = work["time"].dt.floor(rule)

    has_open_prov = "open_quote_provenance" in work.columns
    has_close_prov = "close_quote_provenance" in work.columns
    has_ask_open = "ask_open" in work.columns
    has_ask_high = "ask_high" in work.columns
    has_ask_low = "ask_low" in work.columns
    has_ask_close = "ask_close" in work.columns

    bar_min_int = int(bar_minutes)
    one_min = pd.Timedelta(minutes=1)
    one_us = pd.Timedelta(microseconds=1)

    rows: list[dict[str, object]] = []
    for b_ts, grp in work.groupby(bucket_start, sort=True):
        if grp.empty:
            continue
        first_row = grp.iloc[0]
        last_row = grp.iloc[-1]

        bo = float(first_row["open"]) if pd.notna(first_row["open"]) else np.nan
        bc = float(last_row["close"]) if pd.notna(last_row["close"]) else np.nan
        if not (np.isfinite(bo) and np.isfinite(bc)):
            continue

        ao = float(first_row["ask_open"]) if (has_ask_open and pd.notna(first_row["ask_open"])) else np.nan
        ac = float(last_row["ask_close"]) if (has_ask_close and pd.notna(last_row["ask_close"])) else np.nan

        if has_ask_high:
            ah_vals = grp["ask_high"].to_numpy(dtype=np.float64)
            ah = float(np.max(ah_vals)) if np.all(np.isfinite(ah_vals)) else np.nan
        else:
            ah = np.nan

        if has_ask_low:
            al_vals = grp["ask_low"].to_numpy(dtype=np.float64)
            al = float(np.min(al_vals)) if np.all(np.isfinite(al_vals)) else np.nan
        else:
            al = np.nan

        open_p_in = np.array([first_row["open_quote_provenance"]], dtype=object) if has_open_prov else None
        close_p_in = np.array([last_row["close_quote_provenance"]], dtype=object) if has_close_prov else None
        _, open_p_arr = _classify_endpoint_quotes(
            np.array([bo], dtype=np.float64), np.array([ao], dtype=np.float64), open_p_in
        )
        _, close_p_arr = _classify_endpoint_quotes(
            np.array([bc], dtype=np.float64), np.array([ac], dtype=np.float64), close_p_in
        )

        # Exact expected UTC minute grid verification (NO silent deduplication or forward-fill)
        b_ts_utc = pd.Timestamp(b_ts)
        expected_grid = [b_ts_utc + pd.Timedelta(minutes=m) for m in range(bar_min_int)]
        grid_set = set(expected_grid)
        grp_times = [pd.Timestamp(t) for t in grp["time"].tolist()]
        has_dup = len(grp_times) != len(set(grp_times))
        has_offgrid = any(t not in grid_set for t in grp_times)
        on_grid_unique = len({t for t in grp_times if t in grid_set})
        missing_cnt = bar_min_int - on_grid_unique
        open_q_dup = sum(1 for t in grp_times if t == b_ts_utc) > 1

        # Walk expected grid minutes 0..B-1 to find the verified contiguous prefix BEFORE the first defect
        prefix_pos: list[int] = []
        first_gap_ts: pd.Timestamp | Any = pd.NaT
        b_o_arr = grp["open"].to_numpy(dtype=np.float64)
        b_h_arr = grp["high"].to_numpy(dtype=np.float64)
        b_l_arr = grp["low"].to_numpy(dtype=np.float64)
        b_c_arr = grp["close"].to_numpy(dtype=np.float64)

        row_ptr = 0
        n_grp = len(grp_times)
        for g_m in expected_grid:
            g_next = g_m + one_min
            win_idxs: list[int] = []
            while row_ptr < n_grp and grp_times[row_ptr] < g_next:
                if grp_times[row_ptr] >= g_m:
                    win_idxs.append(row_ptr)
                row_ptr += 1

            if len(win_idxs) == 1 and grp_times[win_idxs[0]] == g_m:
                r_i = win_idxs[0]
                if (
                    np.isfinite(b_o_arr[r_i])
                    and np.isfinite(b_h_arr[r_i])
                    and np.isfinite(b_l_arr[r_i])
                    and np.isfinite(b_c_arr[r_i])
                ):
                    prefix_pos.append(r_i)
                    continue
                first_gap_ts = g_m
                break

            # Identify exact timestamp of the first defect in [g_m, g_next)
            exact_hits = [idx for idx in win_idxs if grp_times[idx] == g_m]
            offgrid_hits = [grp_times[idx] for idx in win_idxs if grp_times[idx] != g_m]
            if len(exact_hits) == 0:
                first_gap_ts = g_m
            elif len(exact_hits) > 1:
                first_gap_ts = g_m
            elif offgrid_hits:
                first_gap_ts = min(offgrid_hits)
            else:
                first_gap_ts = g_m
            break

        prefix_cnt = len(prefix_pos)
        is_exact_complete = (
            prefix_cnt == bar_min_int
            and n_grp == bar_min_int
            and (not has_dup)
            and (not has_offgrid)
            and (missing_cnt == 0)
        )
        if is_exact_complete:
            cov_status = "complete"
            is_partial_bar = False
            first_gap_ts = pd.NaT
        else:
            is_partial_bar = True
            if prefix_cnt > 0 and n_grp == prefix_cnt and (not has_dup) and (not has_offgrid):
                cov_status = "verified_prefix_missing_tail"
            else:
                cov_status = "interior_gap"

        # Prefix-only raw OHLC & ask aggregates (strictly rows BEFORE first_gap_ts; NEVER post-gap prices!)
        if prefix_cnt > 0:
            p_grp = grp.iloc[prefix_pos]
            p_first = p_grp.iloc[0]
            p_last = p_grp.iloc[-1]
            p_bo = float(p_first["open"])
            p_bh = float(p_grp["high"].max())
            p_bl = float(p_grp["low"].min())
            p_bc = float(p_last["close"])
            p_ao = float(p_first["ask_open"]) if (has_ask_open and pd.notna(p_first["ask_open"])) else np.nan
            p_ac = float(p_last["ask_close"]) if (has_ask_close and pd.notna(p_last["ask_close"])) else np.nan
            if has_ask_high:
                p_ah_vals = p_grp["ask_high"].to_numpy(dtype=np.float64)
                p_ah = float(np.max(p_ah_vals)) if np.all(np.isfinite(p_ah_vals)) else np.nan
            else:
                p_ah = np.nan
            if has_ask_low:
                p_al_vals = p_grp["ask_low"].to_numpy(dtype=np.float64)
                p_al = float(np.min(p_al_vals)) if np.all(np.isfinite(p_al_vals)) else np.nan
            else:
                p_al = np.nan
            p_open_in = np.array([p_first["open_quote_provenance"]], dtype=object) if has_open_prov else None
            p_close_in = np.array([p_last["close_quote_provenance"]], dtype=object) if has_close_prov else None
            _, p_open_p = _classify_endpoint_quotes(np.array([p_bo]), np.array([p_ao]), p_open_in)
            _, p_close_p = _classify_endpoint_quotes(np.array([p_bc]), np.array([p_ac]), p_close_in)
            p_open_prov_s = str(p_open_p[0])
            p_close_prov_s = str(p_close_p[0])
            p_close_q_ts: Any = pd.Timestamp(p_last["time"]) + one_min - one_us
        else:
            p_bo = p_bh = p_bl = p_bc = np.nan
            p_ao = p_ah = p_al = p_ac = np.nan
            p_open_prov_s = "missing"
            p_close_prov_s = "missing"
            p_close_q_ts = pd.NaT

        # Quote event times vs bar availability time:
        #   - Opening quote comes from first_row's open timestamp (`first_row["time"]`).
        #   - Closing quote occurred inside `[last_row["time"], last_row["time"] + 1min)`.
        open_q_ts = pd.Timestamp(first_row["time"])
        close_q_ts = pd.Timestamp(last_row["time"]) + one_min - one_us
        m1_cnt = int(grp["close"].notna().sum())

        rows.append(
            {
                "time": b_ts_utc,
                "close_time": b_ts_utc + pd.Timedelta(minutes=bar_min_int),
                "open_quote_time": open_q_ts,
                "close_quote_time": close_q_ts,
                "open": bo,
                "high": float(grp["high"].max()),
                "low": float(grp["low"].min()),
                "close": bc,
                "ask_open": ao,
                "ask_high": ah,
                "ask_low": al,
                "ask_close": ac,
                "volume": float(grp["volume"].sum()),
                "m1_count": m1_cnt,
                "expected_m1_count": bar_min_int,
                "on_grid_unique_m1_count": int(on_grid_unique),
                "missing_m1_count": int(missing_cnt),
                "has_duplicate_timestamps": bool(has_dup),
                "has_offgrid_timestamps": bool(has_offgrid),
                "open_quote_duplicate": bool(open_q_dup),
                "verified_prefix_m1_count": int(prefix_cnt),
                "first_gap_time": first_gap_ts,
                "bucket_coverage_status": cov_status,
                "is_partial": bool(is_partial_bar),
                "open_quote_provenance": str(open_p_arr[0]),
                "close_quote_provenance": str(close_p_arr[0]),
                "prefix_open": p_bo,
                "prefix_high": p_bh,
                "prefix_low": p_bl,
                "prefix_close": p_bc,
                "prefix_ask_open": p_ao,
                "prefix_ask_high": p_ah,
                "prefix_ask_low": p_al,
                "prefix_ask_close": p_ac,
                "prefix_close_quote_time": p_close_q_ts,
                "prefix_open_quote_provenance": p_open_prov_s,
                "prefix_close_quote_provenance": p_close_prov_s,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    res = pd.DataFrame(rows)
    res["m1_count"] = res["m1_count"].astype(np.int64)
    res["expected_m1_count"] = res["expected_m1_count"].astype(np.int64)
    res["on_grid_unique_m1_count"] = res["on_grid_unique_m1_count"].astype(np.int64)
    res["missing_m1_count"] = res["missing_m1_count"].astype(np.int64)
    res["verified_prefix_m1_count"] = res["verified_prefix_m1_count"].astype(np.int64)
    res["has_duplicate_timestamps"] = res["has_duplicate_timestamps"].astype(bool)
    res["has_offgrid_timestamps"] = res["has_offgrid_timestamps"].astype(bool)
    res["open_quote_duplicate"] = res["open_quote_duplicate"].astype(bool)
    res["is_partial"] = res["is_partial"].astype(bool)
    return res


def compute_trade_diagnostic_cost_r_v2(
    *,
    exit_tag: str,
    entry_open_spread: float,
    exit_open_spread: float,
    exit_close_spread: float,
    entry_slip: float,
    exit_slip: float,
    risk_dist: float,
) -> tuple[float, str]:
    """Compute diagnostic `cost_r` (STRICTLY SEPARATE from `net_r`) and `exit_spread_status` for pricing_v2.

    - Entry uses `entry_open_spread`.
    - Opening-gap exits (`GAP_*`) use `exit_open_spread` (`"observed_open"`).
    - Close-time exits (`TIME_EXIT`, `FLAT_BEFORE_BREAK`, `END_OF_DATA`, `MOMENTUM_PROFIT_LOCK`)
      use `exit_close_spread` (`"observed_close"` if finite, else `"unknown"` with `cost_r = nan`).
    - Intrabar exits (`STOP_LOSS`, `TAKE_PROFIT`, `BREAKEVEN_PROTECT`, `TRAILING_PROFIT`) have
      unobserved simultaneous intrabar spread -> returns `(nan, "unknown_intrabar")`.
    """
    rd = max(float(risk_dist), 1e-12)
    if not np.isfinite(entry_open_spread):
        return float("nan"), "unknown_entry"

    tag = str(exit_tag or "")
    if tag in OPEN_GAP_EXIT_TAGS:
        if not np.isfinite(exit_open_spread):
            return float("nan"), "unknown_open_exit"
        cost_r = (0.5 * float(entry_open_spread) + 0.5 * float(exit_open_spread) + float(entry_slip) + float(exit_slip)) / rd
        return float(cost_r), "observed_open"

    if tag in CLOSE_TIME_EXIT_TAGS:
        if not np.isfinite(exit_close_spread):
            return float("nan"), "unknown_close_exit"
        cost_r = (0.5 * float(entry_open_spread) + 0.5 * float(exit_close_spread) + float(entry_slip) + float(exit_slip)) / rd
        return float(cost_r), "observed_close"

    if tag in INTRABAR_EXIT_TAGS:
        return float("nan"), "unknown_intrabar"

    return float("nan"), "unknown"


def validate_v2_bar_quotes_for_step(
    *,
    side: str,
    bar_idx: int,
    bid_open: float,
    bid_high: float,
    bid_low: float,
    bid_close: float,
    ask_open: float,
    ask_high: float,
    ask_low: float,
    ask_close: float,
    stop_loss: float,
    take_profit: float,
    force_flat_now: bool,
    is_time_exit_bar: bool,
    intrabar_status: str,
    open_provenance: str,
    close_provenance: str,
    require_observed_quotes: bool,
    ask_low_lower: float | None = None,
    ask_low_upper: float | None = None,
    path: str = "scalar_step",
    decision_time: Any = None,
    fill_time: Any = None,
    bar_time: Any = None,
    bar_close_time: Any = None,
    close_quote_time: Any = None,
) -> float:
    """Validate that quotes actually consumed by `step_trade_exit` on bar `bar_idx` are valid and supported.

    Returns the resolved `ask_low` value to pass into `BarSnapshot`:
      - For BUY: returns `ask_low` (or `bid_low` if `ask_low` is NaN, since BUY never uses `ask_low`).
      - For SELL: preserves gap-stop and intrabar stop-loss priority FIRST; then runs the shared
        bounded TP decision rule `evaluate_v2_sell_tp_bound(tp, L, U)`:
          * `TP < L - eps` -> returns `lower_bound` (strictly > TP, guaranteeing NO_HIT)
          * `TP >= U - eps` -> returns `upper_bound` (<= TP, guaranteeing HIT at limit TP)
          * `L <= TP < U` -> raises `AmbiguousTargetError` (never silently converted to hit/miss/NaN)
      - Validates closing quotes ONLY when a close-time exit (`FLAT_BEFORE_BREAK` / `TIME_EXIT`) is reached.
    """
    if not (np.isfinite(bid_open) and np.isfinite(bid_high) and np.isfinite(bid_low) and np.isfinite(bid_close)):
        raise ValueError(f"pricing_v2[{path}]: non-finite bid OHLC at bar {bar_idx}.")

    if side == "BUY":
        buy_sl_or_tp = (
            (stop_loss > 0.0 and (bid_open <= stop_loss or bid_low <= stop_loss))
            or (take_profit > 0.0 and bid_high >= take_profit)
        )
        if (not buy_sl_or_tp) and (force_flat_now or is_time_exit_bar) and bar_close_time is not None and close_quote_time is not None:
            if (pd.Timestamp(bar_close_time) - pd.Timestamp(close_quote_time)) > pd.Timedelta(minutes=1):
                raise ContinuityError(
                    f"pricing_v2[{path}]: BUY close-time exit at bar {bar_idx} missing final M1 bar "
                    f"(close_quote_time={close_quote_time}, close_time={bar_close_time}).",
                    path=path,
                    reason="missing_final_bar",
                    bar_idx=bar_idx,
                    expected_time=bar_close_time,
                    actual_time=close_quote_time,
                    decision_time=decision_time,
                    fill_time=fill_time,
                    first_gap_time=close_quote_time,
                )
        return float(ask_low) if np.isfinite(ask_low) else float(bid_low)

    # SELL exits consume ask quotes causally in priority order:
    # 1. Opening gap-stop (`ask_open >= stop_loss`)
    if stop_loss > 0.0:
        if not np.isfinite(ask_open) or (require_observed_quotes and open_provenance != "observed"):
            raise ValueError(
                f"pricing_v2[{path}]: invalid or unverified ask_open at bar {bar_idx} "
                f"(ask_open={ask_open!r}, provenance={open_provenance!r}) for SELL stop check."
            )
        if ask_open >= stop_loss:
            # Gap-stop triggers at bar open; intrabar extrema & closing ask are NOT consumed!
            return float(ask_low) if np.isfinite(ask_low) else float(ask_open)

    # 2. Intrabar SL (`ask_high >= stop_loss`) — exact at 1x uniform floor; priority BEFORE TP
    need_intrabar_sl = stop_loss > 0.0
    need_intrabar_tp = take_profit > 0.0
    if need_intrabar_sl and not np.isfinite(ask_high):
        if intrabar_status in UNSUPPORTED_INTRABAR_STATUSES:
            raise NotImplementedError(
                f"pricing_v2[{path}]: SELL intrabar stop check at bar {bar_idx} is unsupported "
                f"(intrabar_ask_status={intrabar_status!r}); OHLC lacks simultaneous intrabar bid/ask pairs."
            )
        raise ValueError(
            f"pricing_v2[{path}]: missing/invalid ask_high at bar {bar_idx} (status={intrabar_status!r}) for SELL stop check."
        )
    if need_intrabar_sl and ask_high >= stop_loss:
        # Stop-loss takes priority over TP; do not raise on TP ambiguity when SL already triggered!
        return float(ask_low) if np.isfinite(ask_low) else float(ask_high)

    # 3. Intrabar TP (`L <= TP < U` raises AmbiguousTargetError; `TP >= U` hits; `TP < L` misses)
    resolved_ask_low = float(ask_low)
    if need_intrabar_tp:
        lo_b = float(ask_low_lower) if ask_low_lower is not None else float(ask_low)
        hi_b = float(ask_low_upper) if ask_low_upper is not None else float(ask_low)
        tp_dec = evaluate_v2_sell_tp_bound(
            tp=float(take_profit),
            lower_bound=lo_b,
            upper_bound=hi_b,
            intrabar_status=intrabar_status,
            path=path,
            bar_idx=bar_idx,
            decision_time=decision_time,
            fill_time=fill_time,
            bar_time=bar_time,
        )
        if tp_dec == "HIT":
            # Guaranteed hit (`TP >= U`): ensure step_trade_exit sees bar.ask_low <= st.take_profit
            return min(hi_b, float(take_profit))
        # Guaranteed miss (`TP < L`): lo_b > take_profit already holds strictly
        resolved_ask_low = lo_b

    # 4. Close-time exits (`FLAT_BEFORE_BREAK` or `TIME_EXIT`) — validate closing quote ONLY when reached!
    if force_flat_now or is_time_exit_bar:
        if bar_close_time is not None and close_quote_time is not None:
            if (pd.Timestamp(bar_close_time) - pd.Timestamp(close_quote_time)) > pd.Timedelta(minutes=1):
                raise ContinuityError(
                    f"pricing_v2[{path}]: SELL close-time exit at bar {bar_idx} missing final M1 bar "
                    f"(close_quote_time={close_quote_time}, close_time={bar_close_time}).",
                    path=path,
                    reason="missing_final_bar",
                    bar_idx=bar_idx,
                    expected_time=bar_close_time,
                    actual_time=close_quote_time,
                    decision_time=decision_time,
                    fill_time=fill_time,
                    first_gap_time=close_quote_time,
                )
        if not np.isfinite(ask_close) or (require_observed_quotes and close_provenance != "observed"):
            raise ValueError(
                f"pricing_v2[{path}]: invalid or unverified ask_close at bar {bar_idx} "
                f"(ask_close={ask_close!r}, provenance={close_provenance!r}) for SELL close-time exit."
            )

    return resolved_ask_low


@dataclass(frozen=True)
class V2CoverageBundle:
    """Optional UTC minute-grid coverage and verified-prefix arrays extracted from a priced v2 frame."""

    bar_incomplete: np.ndarray
    bucket_coverage_status: np.ndarray | None
    open_quote_duplicates: np.ndarray | None
    verified_prefix_m1_count: np.ndarray | None
    first_gap_times: pd.Series | None
    prefix_open: np.ndarray | None
    prefix_high: np.ndarray | None
    prefix_low: np.ndarray | None
    prefix_close: np.ndarray | None
    prefix_ask_open: np.ndarray | None
    prefix_ask_high: np.ndarray | None
    prefix_ask_low: np.ndarray | None
    prefix_ask_low_lower: np.ndarray | None
    prefix_ask_low_upper: np.ndarray | None
    prefix_intrabar_status: np.ndarray | None
    prefix_open_prov: np.ndarray | None


def extract_v2_coverage_bundle(
    priced: pd.DataFrame,
    *,
    bar_close_times: pd.Series | None,
    close_quote_times: pd.Series | None,
) -> V2CoverageBundle:
    """Extract UTC-grid coverage flags and priced prefix-only arrays for incomplete-bar handling."""
    n = len(priced)
    cov_st = priced["bucket_coverage_status"].astype(str).to_numpy(dtype=object) if "bucket_coverage_status" in priced.columns else None
    is_part = priced["is_partial"].to_numpy(dtype=bool) if "is_partial" in priced.columns else None
    oq_dup = priced["open_quote_duplicate"].to_numpy(dtype=bool) if "open_quote_duplicate" in priced.columns else None
    pref_cnt = priced["verified_prefix_m1_count"].to_numpy(dtype=np.int64) if "verified_prefix_m1_count" in priced.columns else None
    first_gaps = pd.to_datetime(priced["first_gap_time"], utc=True) if "first_gap_time" in priced.columns else None

    bar_inc = np.zeros(n, dtype=bool)
    if cov_st is not None:
        bar_inc |= cov_st != "complete"
    if is_part is not None:
        bar_inc |= is_part
    if bar_close_times is not None and close_quote_times is not None and n > 0:
        deltas = bar_close_times - close_quote_times
        bar_inc |= close_quote_times.isna().to_numpy() | (deltas > pd.Timedelta(minutes=1)).to_numpy()

    has_prefix_priced = (
        "prefix_open" in priced.columns
        and "prefix_priced_ask_open" in priced.columns
        and "prefix_priced_ask_low_lower" in priced.columns
    )
    return V2CoverageBundle(
        bar_incomplete=bar_inc,
        bucket_coverage_status=cov_st,
        open_quote_duplicates=oq_dup,
        verified_prefix_m1_count=pref_cnt,
        first_gap_times=first_gaps,
        prefix_open=priced["prefix_open"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_high=priced["prefix_high"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_low=priced["prefix_low"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_close=priced["prefix_close"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_ask_open=priced["prefix_priced_ask_open"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_ask_high=priced["prefix_priced_ask_high"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_ask_low=priced["prefix_priced_ask_low"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_ask_low_lower=priced["prefix_priced_ask_low_lower"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_ask_low_upper=priced["prefix_priced_ask_low_upper"].to_numpy(dtype=np.float64) if has_prefix_priced else None,
        prefix_intrabar_status=priced["prefix_intrabar_ask_status"].to_numpy(dtype=object) if has_prefix_priced else None,
        prefix_open_prov=priced["prefix_priced_open_quote_provenance"].to_numpy(dtype=object) if has_prefix_priced else None,
    )


def raise_v2_incomplete_bar_continuity_error(
    *,
    bundle: V2CoverageBundle,
    bar_idx: int,
    path: str,
    decision_time: Any = None,
    fill_time: Any = None,
    bar_time: Any = None,
    bar_close_time: Any = None,
    close_quote_time: Any = None,
    force_flat_now: bool = False,
    is_time_exit_bar: bool = False,
    missing_prefix_evidence: bool = False,
) -> None:
    """Raise a structured `ContinuityError` when a trade remains unresolved at an incomplete bar's first gap."""
    gap_ts: Any = None
    if bundle.first_gap_times is not None:
        g = bundle.first_gap_times.iloc[bar_idx]
        if pd.notna(g):
            gap_ts = pd.Timestamp(g)
    if gap_ts is None:
        gap_ts = close_quote_time if close_quote_time is not None else bar_time

    cov_st = str(bundle.bucket_coverage_status[bar_idx]) if bundle.bucket_coverage_status is not None else "unknown_partial"
    if missing_prefix_evidence:
        if force_flat_now or is_time_exit_bar:
            raise ContinuityError(
                f"pricing_v2[{path}]: incomplete bar {bar_idx} missing final M1 bar and verified prefix evidence "
                f"(status={cov_st!r}, close_quote_time={close_quote_time}, close_time={bar_close_time}).",
                path=path,
                reason="missing_prefix_evidence",
                bar_idx=bar_idx,
                expected_time=bar_close_time or bar_time,
                actual_time=close_quote_time,
                decision_time=decision_time,
                fill_time=fill_time,
                first_gap_time=gap_ts,
            )
        raise ContinuityError(
            f"pricing_v2[{path}]: incomplete bar {bar_idx} lacks verified prefix evidence — refusing to infer "
            f"ordering from aggregate OHLC (status={cov_st!r}, bar_time={bar_time}).",
            path=path,
            reason="missing_prefix_evidence",
            bar_idx=bar_idx,
            expected_time=bar_time,
            actual_time=close_quote_time,
            decision_time=decision_time,
            fill_time=fill_time,
            first_gap_time=gap_ts,
        )

    if cov_st == "verified_prefix_missing_tail" and (force_flat_now or is_time_exit_bar):
        raise ContinuityError(
            f"pricing_v2[{path}]: close-time exit at bar {bar_idx} missing final M1 bar "
            f"(first_gap_time={gap_ts}, close_quote_time={close_quote_time}, close_time={bar_close_time}).",
            path=path,
            reason="missing_final_bar",
            bar_idx=bar_idx,
            expected_time=gap_ts,
            actual_time=close_quote_time,
            decision_time=decision_time,
            fill_time=fill_time,
            first_gap_time=gap_ts,
        )

    reason = "missing_tail_unresolved" if cov_st == "verified_prefix_missing_tail" else "interior_or_coverage_gap"
    raise ContinuityError(
        f"pricing_v2[{path}]: active trade unresolved at bar {bar_idx} coverage defect "
        f"(status={cov_st!r}, first_gap_time={gap_ts}, bar_time={bar_time}).",
        path=path,
        reason=reason,
        bar_idx=bar_idx,
        expected_time=gap_ts,
        actual_time=close_quote_time,
        decision_time=decision_time,
        fill_time=fill_time,
        first_gap_time=gap_ts,
    )


def prepare_v2_incomplete_bar_step(
    *,
    bundle: V2CoverageBundle,
    side: str,
    bar_idx: int,
    bid_open: float,
    ask_open: float,
    open_provenance: str,
    stop_loss: float,
    take_profit: float,
    require_observed_quotes: bool,
    path: str,
    decision_time: Any = None,
    fill_time: Any = None,
    bar_time: Any = None,
    bar_close_time: Any = None,
    close_quote_time: Any = None,
    force_flat_now: bool = False,
    is_time_exit_bar: bool = False,
) -> tuple[str, float, float, float, float, float, float, float, float]:
    """Resolve safe quotes for an incomplete v2 bar strictly from its verified prefix (or open-only gap-SL).

    Returns `(mode, bid_open, bid_high, bid_low, bid_close, ask_open, ask_high, ask_low, ask_close)`
    where `mode` is `"PREFIX"` or `"OPEN_GAP_ONLY"`.
    Never uses full-bucket extrema containing post-gap prices. Raises `ContinuityError` immediately
    if the opening minute is duplicated, or if prefix evidence is absent/empty and no opening gap-stop
    triggered at `bar_time`.
    """
    if bundle.open_quote_duplicates is not None and bool(bundle.open_quote_duplicates[bar_idx]):
        raise ContinuityError(
            f"pricing_v2[{path}]: incomplete bar {bar_idx} has duplicate opening M1 timestamp at {bar_time}.",
            path=path,
            reason="duplicate_open_quote",
            bar_idx=bar_idx,
            expected_time=bar_time,
            actual_time=bar_time,
            decision_time=decision_time,
            fill_time=fill_time,
            first_gap_time=bar_time,
        )

    has_verified_prefix = (
        bundle.verified_prefix_m1_count is not None
        and int(bundle.verified_prefix_m1_count[bar_idx]) > 0
        and bundle.prefix_open is not None
        and np.isfinite(bundle.prefix_open[bar_idx])
    )
    if has_verified_prefix:
        assert bundle.prefix_open is not None
        assert bundle.prefix_high is not None
        assert bundle.prefix_low is not None
        assert bundle.prefix_close is not None
        assert bundle.prefix_ask_open is not None
        assert bundle.prefix_ask_high is not None
        assert bundle.prefix_ask_low is not None
        assert bundle.prefix_ask_low_lower is not None
        assert bundle.prefix_ask_low_upper is not None
        assert bundle.prefix_intrabar_status is not None
        assert bundle.prefix_open_prov is not None

        p_bo = float(bundle.prefix_open[bar_idx])
        p_bh = float(bundle.prefix_high[bar_idx])
        p_bl = float(bundle.prefix_low[bar_idx])
        p_bc = float(bundle.prefix_close[bar_idx])
        p_ao = float(bundle.prefix_ask_open[bar_idx])
        p_ah = float(bundle.prefix_ask_high[bar_idx])
        p_al = float(bundle.prefix_ask_low[bar_idx])
        p_al_lo = float(bundle.prefix_ask_low_lower[bar_idx])
        p_al_hi = float(bundle.prefix_ask_low_upper[bar_idx])
        p_st = str(bundle.prefix_intrabar_status[bar_idx])
        p_op = str(bundle.prefix_open_prov[bar_idx])

        eff_p_al = validate_v2_bar_quotes_for_step(
            side=side,
            bar_idx=bar_idx,
            bid_open=p_bo,
            bid_high=p_bh,
            bid_low=p_bl,
            bid_close=p_bc,
            ask_open=p_ao,
            ask_high=p_ah,
            ask_low=p_al,
            ask_close=p_ao,
            stop_loss=stop_loss,
            take_profit=take_profit,
            force_flat_now=False,
            is_time_exit_bar=False,
            intrabar_status=p_st,
            open_provenance=p_op,
            close_provenance="missing",
            require_observed_quotes=require_observed_quotes,
            ask_low_lower=p_al_lo,
            ask_low_upper=p_al_hi,
            path=path,
            decision_time=decision_time,
            fill_time=fill_time,
            bar_time=bar_time,
            bar_close_time=None,
            close_quote_time=None,
        )
        return ("PREFIX", p_bo, p_bh, p_bl, p_bc, p_ao, p_ah, eff_p_al, p_ao)

    # Prefix empty (e.g. defect in minute 0) or prefix evidence unavailable:
    # NEVER inspect full-bucket extrema; allow ONLY a valid opening gap-stop at bar_time.
    if not np.isfinite(bid_open):
        raise ValueError(f"pricing_v2[{path}]: non-finite bid_open at incomplete bar {bar_idx}.")

    if side == "BUY":
        if stop_loss > 0.0 and bid_open <= stop_loss:
            safe_a = float(ask_open) if np.isfinite(ask_open) else float(bid_open)
            return ("OPEN_GAP_ONLY", bid_open, bid_open, bid_open, bid_open, safe_a, safe_a, safe_a, safe_a)
    else:
        if stop_loss > 0.0:
            if not np.isfinite(ask_open) or (require_observed_quotes and open_provenance != "observed"):
                raise ValueError(
                    f"pricing_v2[{path}]: invalid or unverified ask_open at incomplete bar {bar_idx} "
                    f"(ask_open={ask_open!r}, provenance={open_provenance!r}) for SELL stop check."
                )
            if ask_open >= stop_loss:
                return ("OPEN_GAP_ONLY", bid_open, bid_open, bid_open, bid_open, ask_open, ask_open, ask_open, ask_open)

    raise_v2_incomplete_bar_continuity_error(
        bundle=bundle,
        bar_idx=bar_idx,
        path=path,
        decision_time=decision_time,
        fill_time=fill_time,
        bar_time=bar_time,
        bar_close_time=bar_close_time,
        close_quote_time=close_quote_time,
        force_flat_now=force_flat_now,
        is_time_exit_bar=is_time_exit_bar,
        missing_prefix_evidence=(bundle.prefix_open is None),
    )
    raise AssertionError("Unreachable")


def compute_slippage(atr: float, config: CostConfig | None = None) -> float:
    """Compute adversarial execution slippage in price units (`0.02 * TF_ATR * cost_multiplier`)."""
    cfg = config or DEFAULT_COST_CONFIG
    return max(0.0, float(atr)) * float(cfg.slippage_atr_frac) * float(cfg.cost_multiplier)
