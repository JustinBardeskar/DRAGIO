"""Paginated Exness M1 Bid/Ask historical candle downloader & integrity auditor (`python -m ml_dragonfly.data_collector`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import numpy as np
import pandas as pd

from ml_dragonfly.holdout_guard import assert_no_holdout_rows, assert_not_holdout_path
from trading_engine.brokers import ExnessApiError, ExnessDataAdapter
from trading_engine.config import Settings
from trading_engine.models import Candle, utc_now

logger = logging.getLogger(__name__)

CANDLE_COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "ask_open",
    "ask_high",
    "ask_low",
    "ask_close",
    "volume",
]


def _atomic_write_parquet(df: pd.DataFrame, target_path: Path) -> Path:
    """Write DataFrame to a temporary file in the same directory then atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, target_path)
    return target_path


def _assert_not_holdout_path(path: Path) -> None:
    """Prevent normal data loaders from reading anything inside data/holdout/."""
    parts = [p.lower() for p in path.resolve().parts]
    if "holdout" in parts:
        raise PermissionError(
            f"Refused to open locked holdout path via normal data loader: {path}. "
            "Use ml_dragonfly.final_holdout_test exclusively for the single Phase 5 evaluation."
        )


def candles_to_dataframe(candles: list[Candle]) -> pd.DataFrame:
    if not candles:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    rows = [
        {
            "time": c.open_time.astimezone(timezone.utc),
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "ask_open": c.ask_open if c.ask_open is not None else c.open,
            "ask_high": c.ask_high if c.ask_high is not None else c.high,
            "ask_low": c.ask_low if c.ask_low is not None else c.low,
            "ask_close": c.ask_close if c.ask_close is not None else c.close,
            "volume": c.volume,
        }
        for c in candles
        if c.is_closed
    ]
    if not rows:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)


def _raw_candles_to_rows(raw_candles: list[dict[str, Any]], *, now: datetime) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in raw_candles:
        ot = datetime.fromisoformat(raw["time"]).astimezone(timezone.utc)
        if (ot + timedelta(minutes=1)) > now:
            continue
        bid = raw["bid"]
        ask = raw.get("ask") or {}
        rows.append(
            {
                "time": ot,
                "open": float(bid["open"]),
                "high": float(bid["high"]),
                "low": float(bid["low"]),
                "close": float(bid["close"]),
                "ask_open": float(ask.get("open", bid["open"])),
                "ask_high": float(ask.get("high", bid["high"])),
                "ask_low": float(ask.get("low", bid["low"])),
                "ask_close": float(ask.get("close", bid["close"])),
                "volume": float(raw.get("volume", 0.0)),
            }
        )
    return rows


async def _signed_get_with_backoff(
    adapter: ExnessDataAdapter,
    access_point: str,
    path: str,
    *,
    max_attempts: int = 6,
) -> dict[str, Any]:
    """GET with exponential backoff on HTTP 429, 5xx, and transient transport/DNS errors."""
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return await adapter._signed_get(access_point, path)
        except ExnessApiError as exc:
            last_exc = exc
            if exc.status_code == 429 and attempt < max_attempts - 1:
                wait_s = max(2.0 * (2**attempt), float(exc.retry_after or 2.0))
                logger.warning("HTTP 429 rate limited; backing off %.1fs (attempt %d/%d)...", wait_s, attempt + 1, max_attempts)
                await asyncio.sleep(min(wait_s, 30.0))
                continue
            if exc.status_code is not None and 500 <= exc.status_code < 600 and attempt < max_attempts - 1:
                wait_s = min(2.0 * (2**attempt), 30.0)
                logger.warning("HTTP %d server error; backing off %.1fs (attempt %d/%d)...", exc.status_code, wait_s, attempt + 1, max_attempts)
                await asyncio.sleep(wait_s)
                continue
            raise
        except (httpx.TransportError, OSError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                wait_s = min(2.0 * (2**attempt), 30.0)
                logger.warning("Transient transport error (%s); backing off %.1fs (attempt %d/%d)...", exc, wait_s, attempt + 1, max_attempts)
                await asyncio.sleep(wait_s)
                continue
            raise
    assert last_exc is not None
    raise last_exc


async def fetch_exness_m1_range(
    adapter: ExnessDataAdapter,
    *,
    instrument: str,
    start_time: datetime,
    end_time: datetime,
    timeframe: str = "M1",
    spacing_seconds: float = 0.60,
    checkpoint_path: str | Path | None = None,
    checkpoint_every_requests: int = 25,
) -> pd.DataFrame:
    """Resumably download `[start_time, end_time)` M1 Bid/Ask candles walking forward at up to 1,000 bars/request.

    - Deduplicates on UTC timestamp at chunk boundaries.
    - Checkpoints atomically (temp file -> os.replace) if `checkpoint_path` is provided, enabling safe resume.
    - Never touches or overwrites `data/candles/XAUUSD_M1.parquet` unless explicitly passed as `checkpoint_path`.
    """
    start_utc = start_time.astimezone(timezone.utc)
    end_utc = end_time.astimezone(timezone.utc)
    if end_utc <= start_utc:
        raise ValueError("end_time must be strictly after start_time.")

    await adapter.get_limits()
    ap = await adapter.discover_access_point()
    chunk_size = min(int(adapter._max_candles_per_request), 1000)

    chunks: list[pd.DataFrame] = []
    cursor = start_utc
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt is not None and ckpt.exists():
        existing = pd.read_parquet(ckpt)
        if not existing.empty:
            existing["time"] = pd.to_datetime(existing["time"], utc=True)
            existing = existing[(existing["time"] >= start_utc) & (existing["time"] < end_utc)]
            existing = existing.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
            if not existing.empty:
                chunks.append(existing)
                cursor = existing["time"].iloc[-1].to_pydatetime().astimezone(timezone.utc) + timedelta(minutes=1)
                logger.info("Resuming %s %s download from %s (%d cached bars).", instrument, timeframe, cursor.isoformat(), len(existing))

    req_count = 0
    stagnant_rounds = 0
    total_rows_est = sum(len(c) for c in chunks)

    def _merge_chunks(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        df_m = pd.concat(parts, ignore_index=True)
        df_m["time"] = pd.to_datetime(df_m["time"], utc=True)
        df_m = df_m[(df_m["time"] >= start_utc) & (df_m["time"] < end_utc)]
        return df_m.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    while cursor < end_utc and stagnant_rounds < 4:
        q = urlencode(
            {
                "instrument": instrument.upper(),
                "timeframe": timeframe.upper(),
                "price_type": "both",
                "from": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "count": chunk_size,
            }
        )
        path = f"/v1/market-data/accounts/{adapter.account_id}/candles?{q}"
        data = await _signed_get_with_backoff(adapter, ap, path)
        req_count += 1

        now = utc_now()
        rows = _raw_candles_to_rows(data.get("candles", []), now=now)
        if not rows:
            stagnant_rounds += 1
            cursor = cursor + timedelta(hours=12)
            await asyncio.sleep(spacing_seconds)
            continue

        batch_df = pd.DataFrame(rows)
        batch_df["time"] = pd.to_datetime(batch_df["time"], utc=True)
        last_bar_time = batch_df["time"].max().to_pydatetime().astimezone(timezone.utc)
        in_range = batch_df[(batch_df["time"] >= start_utc) & (batch_df["time"] < end_utc)]

        if not in_range.empty:
            chunks.append(in_range)
            total_rows_est += len(in_range)
            stagnant_rounds = 0
        else:
            if last_bar_time >= end_utc:
                break
            stagnant_rounds += 1

        next_cursor = last_bar_time + timedelta(minutes=1)
        if next_cursor <= cursor:
            stagnant_rounds += 1
            cursor = cursor + timedelta(hours=1)
        else:
            cursor = next_cursor

        if ckpt is not None and req_count % checkpoint_every_requests == 0:
            merged = _merge_chunks(chunks)
            _atomic_write_parquet(merged, ckpt)
            chunks = [merged]
            total_rows_est = len(merged)
            logger.info(
                "[%s %s] req=%d cursor=%s saved_bars=%d",
                instrument,
                timeframe,
                req_count,
                cursor.strftime("%Y-%m-%d %H:%M"),
                total_rows_est,
            )

        if last_bar_time >= end_utc:
            break
        await asyncio.sleep(spacing_seconds)

    final_df = _merge_chunks(chunks)
    if ckpt is not None:
        _atomic_write_parquet(final_df, ckpt)
    return final_df


async def fetch_exness_m1_history(
    adapter: ExnessDataAdapter,
    *,
    instrument: str,
    bars_target: int = 5_000,
    timeframe: str = "M1",
    end_time: datetime | None = None,
    spacing_seconds: float = 0.60,
) -> pd.DataFrame:
    """Walk backwards using Exness negative `count` to collect historical M1 Bid/Ask candles."""
    await adapter.get_limits()
    ap = await adapter.discover_access_point()
    chunk_size = min(int(adapter._max_candles_per_request), 1000)
    cursor = (end_time or utc_now()).astimezone(timezone.utc)

    collected: dict[datetime, Candle] = {}
    stagnant_rounds = 0

    while len(collected) < bars_target and stagnant_rounds < 3:
        remaining = min(chunk_size, bars_target - len(collected))
        q = urlencode(
            {
                "instrument": instrument,
                "timeframe": timeframe,
                "price_type": "both",
                "from": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "count": -remaining,
            }
        )
        path = f"/v1/market-data/accounts/{adapter.account_id}/candles?{q}"

        try:
            data = await _signed_get_with_backoff(adapter, ap, path)
        except ExnessApiError as exc:
            if collected:
                logger.warning("Stopping early with %d collected candles: %s", len(collected), exc)
                break
            raise

        now = utc_now()
        batch: list[Candle] = []
        for raw in (data or {}).get("candles", []):
            ot = datetime.fromisoformat(raw["time"]).astimezone(timezone.utc)
            bid, ask = raw["bid"], raw.get("ask") or {}
            batch.append(
                Candle(
                    instrument=instrument,
                    timeframe=timeframe,
                    open_time=ot,
                    open=float(bid["open"]),
                    high=float(bid["high"]),
                    low=float(bid["low"]),
                    close=float(bid["close"]),
                    volume=float(raw.get("volume", 0.0)),
                    ask_open=float(ask.get("open", bid["open"])),
                    ask_high=float(ask.get("high", bid["high"])),
                    ask_low=float(ask.get("low", bid["low"])),
                    ask_close=float(ask.get("close", bid["close"])),
                    is_closed=(ot + timedelta(minutes=1)) <= now,
                )
            )

        before = len(collected)
        for c in batch:
            if c.is_closed:
                collected[c.open_time] = c

        if not batch or len(collected) == before:
            stagnant_rounds += 1
            cursor = cursor - timedelta(hours=6)
            continue

        stagnant_rounds = 0
        earliest = min(c.open_time for c in batch)
        cursor = earliest - timedelta(seconds=1)
        await asyncio.sleep(spacing_seconds)

    ordered = [collected[t] for t in sorted(collected.keys())]
    return candles_to_dataframe(ordered[-bars_target:])


def audit_candle_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Run full data integrity checks & monthly spread statistics on an M1 Bid/Ask DataFrame."""
    if df.empty:
        return {"rows": 0, "empty": True}

    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True)
    times = work["time"]

    dup_count = int(times.duplicated().sum())
    time_diffs_sec = times.diff().dt.total_seconds().iloc[1:].to_numpy(dtype=np.float64)
    strictly_monotonic = bool(len(time_diffs_sec) == 0 or np.all(time_diffs_sec > 0.0))

    o = work["open"].to_numpy(dtype=np.float64)
    h = work["high"].to_numpy(dtype=np.float64)
    l = work["low"].to_numpy(dtype=np.float64)
    c = work["close"].to_numpy(dtype=np.float64)
    ao = work["ask_open"].to_numpy(dtype=np.float64)
    ah = work["ask_high"].to_numpy(dtype=np.float64)
    al = work["ask_low"].to_numpy(dtype=np.float64)
    ac = work["ask_close"].to_numpy(dtype=np.float64)

    tol = 1e-9
    ask_lt_bid = int(np.sum((ao + tol < o) | (ah + tol < h) | (al + tol < l) | (ac + tol < c)))
    bad_bid_ohlc = int(np.sum((h + tol < l) | (h + tol < np.maximum(o, c)) | (l - tol > np.minimum(o, c))))
    bad_ask_ohlc = int(np.sum((ah + tol < al) | (ah + tol < np.maximum(ao, ac)) | (al - tol > np.minimum(ao, ac))))
    non_pos = int(np.sum((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) | (ao <= 0) | (ah <= 0) | (al <= 0) | (ac <= 0)))

    # Extreme bar-to-bar close jumps (> 1.0%)
    extreme_jumps: list[dict[str, Any]] = []
    if len(c) > 1:
        pct = np.abs(c[1:] / np.maximum(c[:-1], 1e-9) - 1.0)
        jump_idx = np.where(pct > 0.01)[0]
        for idx in jump_idx:
            extreme_jumps.append(
                {
                    "prev_time": times.iloc[int(idx)].isoformat(),
                    "time": times.iloc[int(idx) + 1].isoformat(),
                    "prev_close": round(float(c[idx]), 4),
                    "close": round(float(c[idx + 1]), 4),
                    "pct_change": round(float(pct[idx] * 100.0), 3),
                }
            )

    # Gaps > 5 minutes (separate weekend closes, standard daily 21:00-23:00 UTC maintenance breaks, and unexpected weekday gaps)
    gap_mins = time_diffs_sec / 60.0
    gap_idx = np.where(gap_mins > 5.0)[0]
    weekend_gaps_count = 0
    daily_rollover_breaks_count = 0
    weekday_gaps_gt_5m: list[dict[str, Any]] = []
    for idx in gap_idx:
        t0 = times.iloc[int(idx)]
        t1 = times.iloc[int(idx) + 1]
        mins = float(gap_mins[idx])
        # Weekend close: Fri evening -> Sun evening (>= 24h crossing Sat/Sun)
        is_weekend = (t0.weekday() == 4 and t1.weekday() in (6, 0) and mins >= 1200.0) or (
            t0.weekday() in (5, 6) and mins >= 60.0
        )
        if is_weekend:
            weekend_gaps_count += 1
            continue
        # Standard XAUUSD daily maintenance break (20:55-23:05 UTC, <= 125 min)
        is_daily_break = (t0.hour in (20, 21, 22) and t1.hour in (21, 22, 23) and 50.0 <= mins <= 125.0)
        if is_daily_break:
            daily_rollover_breaks_count += 1
        weekday_gaps_gt_5m.append(
            {
                "start": t0.isoformat(),
                "end": t1.isoformat(),
                "minutes": round(mins, 1),
                "is_daily_rollover_break": bool(is_daily_break),
            }
        )

    # Monthly bar counts & spread table
    work["month"] = times.dt.strftime("%Y-%m")
    work["spread"] = ac - c
    work["hour_utc"] = times.dt.hour
    monthly_rows: list[dict[str, Any]] = []
    for month, grp in work.groupby("month", sort=True):
        sp = grp["spread"].to_numpy(dtype=np.float64)
        roll = grp[(grp["hour_utc"] >= 21) & (grp["hour_utc"] < 23)]["spread"].to_numpy(dtype=np.float64)
        uniq = int(len(np.unique(np.round(sp, 4))))
        med = float(np.median(sp))
        monthly_rows.append(
            {
                "month": str(month),
                "bars": int(len(grp)),
                "spread_median": round(med, 4),
                "spread_p95": round(float(np.percentile(sp, 95)), 4),
                "spread_max": round(float(np.max(sp)), 4),
                "unique_spreads": uniq,
                "rollover_bars": int(len(roll)),
                "rollover_median": round(float(np.median(roll)), 4) if len(roll) > 0 else None,
                "constant_016_flag": bool(uniq == 1 and abs(med - 0.16) < 1e-4),
            }
        )

    unexpected_weekday_gaps = [g for g in weekday_gaps_gt_5m if not g["is_daily_rollover_break"]]
    return {
        "rows": int(len(work)),
        "start_utc": times.iloc[0].isoformat(),
        "end_utc": times.iloc[-1].isoformat(),
        "duplicate_timestamps": dup_count,
        "strictly_monotonic_utc": strictly_monotonic,
        "ask_lt_bid_bars": ask_lt_bid,
        "invalid_bid_ohlc_bars": bad_bid_ohlc,
        "invalid_ask_ohlc_bars": bad_ask_ohlc,
        "non_positive_price_bars": non_pos,
        "extreme_jumps_gt_1pct_count": len(extreme_jumps),
        "extreme_jumps_gt_1pct": extreme_jumps,
        "weekend_gaps_count": weekend_gaps_count,
        "daily_rollover_breaks_count": daily_rollover_breaks_count,
        "unexpected_weekday_gaps_gt_5m_count": len(unexpected_weekday_gaps),
        "unexpected_weekday_gaps_gt_5m": unexpected_weekday_gaps,
        "monthly_spread_table": monthly_rows,
    }


def save_candles_parquet(df: pd.DataFrame, symbol: str, timeframe: str = "M1", base_dir: str | Path = "data/candles") -> Path:
    out_dir = Path(base_dir)
    path = out_dir / f"{symbol.upper()}_{timeframe.upper()}.parquet"
    assert_not_holdout_path(path)
    if path.exists() and not df.empty:
        existing = pd.read_parquet(path)
        existing["time"] = pd.to_datetime(existing["time"], utc=True)
        df = (
            pd.concat([existing, df], ignore_index=True)
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
    return _atomic_write_parquet(df, path)


def load_candles_parquet(symbol: str, timeframe: str = "M1", base_dir: str | Path = "data/candles") -> pd.DataFrame:
    path = Path(base_dir) / f"{symbol.upper()}_{timeframe.upper()}.parquet"
    assert_not_holdout_path(path)
    if not path.exists():
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df = pd.read_parquet(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    assert_no_holdout_rows(df, symbol=symbol)
    return df


async def collect_to_disk(symbol: str, bars: int = 8000, timeframe: str = "M1") -> tuple[Path, int]:
    settings = Settings()
    if not settings.exness_configured:
        raise RuntimeError("Exness API credentials are not configured in .env.")
    async with ExnessDataAdapter(
        api_key=settings.exn_api_key,
        private_key_text=settings.resolve_exn_private_key(),
        account_id=settings.exn_account_id,
        discovery_base_url=settings.exn_discovery_base_url,
        user_agent=settings.exn_user_agent,
    ) as adapter:
        df = await fetch_exness_m1_history(adapter, instrument=symbol.upper(), bars_target=bars, timeframe=timeframe)
    path = save_candles_parquet(df, symbol=symbol, timeframe=timeframe)
    final_df = load_candles_parquet(symbol=symbol, timeframe=timeframe)
    return path, len(final_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Exness M1 Bid/Ask candles to Parquet.")
    parser.add_argument("--symbol", default="BTCUSD")
    parser.add_argument("--bars", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    path, total = asyncio.run(collect_to_disk(args.symbol, bars=args.bars))
    print(f"Saved {total} M1 Bid/Ask candles for {args.symbol} -> {path}")


if __name__ == "__main__":
    main()
