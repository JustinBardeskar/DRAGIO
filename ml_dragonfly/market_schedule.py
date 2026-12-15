"""Deterministic US-Eastern Calendar Schedule for XAUUSD (Zero Future Knowledge).

Replaces row-based "next gap in data" lookahead with a purely causal calendar rule
computed solely from the current UTC timestamp `t`, identical in backtester and live loop:
  - Daily Gold maintenance break: 16:55 -> 18:00 America/New_York (handles EDT & EST automatically).
  - Weekend close: Friday 16:55 -> Sunday 18:00 America/New_York.
  - US/CME Gold holidays: full closures (New Year's Day, Good Friday, Christmas Day) and
    early closes at 13:15 America/New_York (MLK, Presidents, Memorial, Juneteenth, July 4,
    Labor, Thanksgiving, Christmas Eve).
  - Unscheduled intraday outages are NOT predicted in advance; the exit simulator models
    them honestly via gap-through open fills.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
DAILY_CLOSE_NY = (16, 55)
DAILY_REOPEN_NY = (18, 0)
HOLIDAY_EARLY_CLOSE_NY = (13, 15)


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter algorithm (exact for all Gregorian years)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = ((h + el - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_weekday(d: date) -> date:
    """US market observance: Saturday holidays observed Friday, Sunday holidays observed Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=32)
def _year_holiday_map(year: int) -> dict[date, str]:
    """Return deterministic CME/US Gold holiday map: date -> 'CLOSED' | 'EARLY_CLOSE'."""
    good_friday = _easter_sunday(year) - timedelta(days=2)
    return {
        date(year, 1, 1): "CLOSED",
        good_friday: "CLOSED",
        date(year, 12, 25): "CLOSED",
        _nth_weekday(year, 1, 0, 3): "EARLY_CLOSE",          # MLK Day
        _nth_weekday(year, 2, 0, 3): "EARLY_CLOSE",          # Presidents Day
        _last_weekday(year, 5, 0): "EARLY_CLOSE",            # Memorial Day
        _observed_weekday(date(year, 6, 19)): "EARLY_CLOSE", # Juneteenth (observed)
        _observed_weekday(date(year, 7, 4)): "EARLY_CLOSE",  # Independence Day (observed)
        _nth_weekday(year, 9, 0, 1): "EARLY_CLOSE",          # Labor Day
        _nth_weekday(year, 11, 3, 4): "EARLY_CLOSE",         # Thanksgiving
        date(year, 12, 24): "EARLY_CLOSE",                   # Christmas Eve
    }


def scheduled_close_dt_ny(d: date) -> datetime | None:
    """Return scheduled close datetime in America/New_York for calendar date `d`, or None if non-session day."""
    wd = d.weekday()
    if wd in (5, 6):  # Saturday, Sunday (Sunday only opens at 18:00 ET, closes Monday)
        return None
    hol = _year_holiday_map(d.year).get(d)
    if hol == "CLOSED":
        return None
    hh, mm = HOLIDAY_EARLY_CLOSE_NY if hol == "EARLY_CLOSE" else DAILY_CLOSE_NY
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY_TZ)


def scheduled_reopen_dt_ny(d: date) -> datetime | None:
    """Return scheduled 18:00 ET reopen datetime for calendar date `d`, or None on Friday/Saturday."""
    wd = d.weekday()
    if wd in (4, 5):  # Friday evening & Saturday are closed until Sunday 18:00 ET
        return None
    # No evening reopen on Dec 24 / Dec 31 before full holiday closures (Dec 25 / Jan 1)
    tomorrow_hol = _year_holiday_map((d + timedelta(days=1)).year).get(d + timedelta(days=1))
    if tomorrow_hol == "CLOSED":
        return None
    return datetime(d.year, d.month, d.day, DAILY_REOPEN_NY[0], DAILY_REOPEN_NY[1], tzinfo=NY_TZ)


def minutes_until_scheduled_break(ts_utc: datetime) -> float:
    """Causal minutes from `ts_utc` until the next scheduled daily/weekend/holiday close (<=0 if closed)."""
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    ny_dt = ts_utc.astimezone(NY_TZ)
    d = ny_dt.date()
    wd = d.weekday()

    # Check if we are currently inside a closed window
    if wd == 5:  # Saturday
        return 0.0
    if wd == 6 and ny_dt.time() < time(DAILY_REOPEN_NY[0], DAILY_REOPEN_NY[1]):
        return 0.0

    hol_today = _year_holiday_map(d.year).get(d)
    if hol_today == "CLOSED":
        if ny_dt.time() < time(DAILY_REOPEN_NY[0], DAILY_REOPEN_NY[1]):
            return 0.0
        # After 18:00 ET on a weekday holiday (e.g. Jan 1 evening), next close is tomorrow
        for step in range(1, 5):
            nxt_close = scheduled_close_dt_ny(d + timedelta(days=step))
            if nxt_close is not None:
                return max(0.0, (nxt_close - ny_dt).total_seconds() / 60.0)
        return 0.0

    close_today = scheduled_close_dt_ny(d)
    if close_today is not None:
        if ny_dt <= close_today:
            return (close_today - ny_dt).total_seconds() / 60.0
        # After today's close: check if we are inside maintenance/weekend break or past 18:00 ET reopen
        reopen_today = scheduled_reopen_dt_ny(d)
        if reopen_today is None or ny_dt < reopen_today:
            return 0.0

    # Evening session (18:00 ET onward on Sun-Thu) -> find next session close
    for step in range(1, 5):
        nxt_close = scheduled_close_dt_ny(d + timedelta(days=step))
        if nxt_close is not None:
            return max(0.0, (nxt_close - ny_dt).total_seconds() / 60.0)
    return 0.0


def minutes_since_scheduled_reopen(ts_utc: datetime) -> float:
    """Causal minutes elapsed since the most recent scheduled 18:00 ET market reopen."""
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.replace(tzinfo=timezone.utc)
    ny_dt = ts_utc.astimezone(NY_TZ)
    d = ny_dt.date()
    for back in range(0, 5):
        cand_d = d - timedelta(days=back)
        reopen = scheduled_reopen_dt_ny(cand_d)
        if reopen is not None and reopen <= ny_dt:
            return (ny_dt - reopen).total_seconds() / 60.0
    return 9999.0


def is_in_scheduled_reopen_cooldown(ts_utc: datetime, cooldown_minutes: int = 15) -> bool:
    """True during the first `cooldown_minutes` after a scheduled 18:00 ET daily/weekend/holiday reopen."""
    if cooldown_minutes <= 0:
        return False
    elapsed = minutes_since_scheduled_reopen(ts_utc)
    return 0.0 <= elapsed < float(cooldown_minutes)


def should_force_flat_before_break(ts_utc: datetime, buffer_minutes: int = 5) -> bool:
    """True when `ts_utc` is within `buffer_minutes` of (or inside) a scheduled daily/weekend/holiday break."""
    return minutes_until_scheduled_break(ts_utc) <= float(buffer_minutes)


def compute_calendar_schedule_arrays(
    times_utc: pd.Series,
    *,
    reopen_cooldown_minutes: int = 15,
    flat_buffer_minutes: int = 5,
) -> dict[str, np.ndarray]:
    """Fast deterministic calendar schedule arrays for a UTC timestamp Series (zero future knowledge)."""
    n = len(times_utc)
    if n == 0:
        return {
            "mins_until_break": np.empty(0, dtype=np.float64),
            "mins_since_reopen": np.empty(0, dtype=np.float64),
            "in_reopen_cooldown": np.empty(0, dtype=bool),
            "force_flat": np.empty(0, dtype=bool),
        }

    ts_ny = pd.to_datetime(times_utc, utc=True).dt.tz_convert(NY_TZ)
    ts_utc_s = pd.to_datetime(times_utc, utc=True)
    sec_vals = (ts_utc_s - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)

    ny_dates = ts_ny.dt.date.to_numpy()
    mins_until = np.empty(n, dtype=np.float64)
    mins_since_reopen = np.empty(n, dtype=np.float64)

    # Precompute per-date close/reopen timestamps in UTC seconds (only ~850 unique dates across 2.5 years!)
    unique_dates = set(ny_dates)
    close_sec_map: dict[date, float | None] = {}
    reopen_sec_map: dict[date, float | None] = {}
    next_close_sec_map: dict[date, float] = {}
    prev_reopen_sec_map: dict[date, float] = {}

    for d in unique_dates:
        c_dt = scheduled_close_dt_ny(d)
        r_dt = scheduled_reopen_dt_ny(d)
        close_sec_map[d] = c_dt.timestamp() if c_dt is not None else None
        reopen_sec_map[d] = r_dt.timestamp() if r_dt is not None else None

        nxt_c = None
        for step in range(1, 6):
            nc = scheduled_close_dt_ny(d + timedelta(days=step))
            if nc is not None:
                nxt_c = nc.timestamp()
                break
        next_close_sec_map[d] = nxt_c if nxt_c is not None else 0.0

        prv_r = None
        for back in range(1, 6):
            pr = scheduled_reopen_dt_ny(d - timedelta(days=back))
            if pr is not None:
                prv_r = pr.timestamp()
                break
        prev_reopen_sec_map[d] = prv_r if prv_r is not None else 0.0

    for i in range(n):
        d = ny_dates[i]
        s = sec_vals[i]
        c_s = close_sec_map[d]
        r_s = reopen_sec_map[d]

        # Minutes until next scheduled break
        if c_s is not None and s <= c_s:
            mins_until[i] = (c_s - s) / 60.0
        elif r_s is not None and s >= r_s:
            mins_until[i] = max(0.0, (next_close_sec_map[d] - s) / 60.0)
        else:
            mins_until[i] = 0.0

        # Minutes since most recent scheduled reopen
        if r_s is not None and s >= r_s:
            mins_since_reopen[i] = (s - r_s) / 60.0
        else:
            pr_s = prev_reopen_sec_map[d]
            mins_since_reopen[i] = (s - pr_s) / 60.0 if pr_s > 0.0 else 9999.0

    in_cool = (mins_since_reopen >= 0.0) & (mins_since_reopen < float(reopen_cooldown_minutes))
    force_flat = mins_until <= float(flat_buffer_minutes)
    return {
        "mins_until_break": mins_until,
        "mins_since_reopen": mins_since_reopen,
        "in_reopen_cooldown": in_cool,
        "force_flat": force_flat,
    }
