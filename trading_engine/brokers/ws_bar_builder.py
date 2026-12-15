"""Real-time WebSocket M1 Bid/Ask Bar Aggregator (<50 ms bar-close emission)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from trading_engine.models import Candle, Tick


@dataclass
class _OpenBar:
    instrument: str
    open_time: datetime
    bid_open: float
    bid_high: float
    bid_low: float
    bid_close: float
    ask_open: float
    ask_high: float
    ask_low: float
    ask_close: float
    tick_count: int = 1


class LiveM1BarBuilder:
    """Aggregates streaming Exness Bid/Ask ticks into closed 1-minute (`M1`) candles."""

    def __init__(self, max_history: int = 300) -> None:
        self.max_history = max_history
        self._current: dict[str, _OpenBar] = {}
        self._closed: dict[str, list[Candle]] = {}

    @staticmethod
    def _minute_floor(ts: datetime) -> datetime:
        utc = ts.astimezone(timezone.utc)
        return utc.replace(second=0, microsecond=0)

    def seed_history(self, instrument: str, candles: list[Candle]) -> None:
        sym = instrument.upper()
        closed = [c for c in candles if c.is_closed and c.timeframe.upper() == "M1"]
        self._closed[sym] = closed[-self.max_history :]

    def get_closed_candles(self, instrument: str) -> list[Candle]:
        return list(self._closed.get(instrument.upper(), []))

    def ingest_tick(self, tick: Tick) -> Candle | None:
        """Feed one live tick; returns a newly CLOSED M1 `Candle` when the minute rolls over."""
        sym = tick.instrument.upper()
        bucket = self._minute_floor(tick.timestamp)
        cur = self._current.get(sym)

        if cur is None:
            self._current[sym] = _OpenBar(
                instrument=sym,
                open_time=bucket,
                bid_open=tick.bid,
                bid_high=tick.bid,
                bid_low=tick.bid,
                bid_close=tick.bid,
                ask_open=tick.ask,
                ask_high=tick.ask,
                ask_low=tick.ask,
                ask_close=tick.ask,
                tick_count=1,
            )
            return None

        if bucket < cur.open_time:
            # Out-of-order stale tick; ignore
            return None

        if bucket == cur.open_time:
            cur.bid_high = max(cur.bid_high, tick.bid)
            cur.bid_low = min(cur.bid_low, tick.bid)
            cur.bid_close = tick.bid
            cur.ask_high = max(cur.ask_high, tick.ask)
            cur.ask_low = min(cur.ask_low, tick.ask)
            cur.ask_close = tick.ask
            cur.tick_count += 1
            return None

        # Minute rolled over -> finalize previous M1 candle and start new bucket
        closed_candle = Candle(
            instrument=sym,
            timeframe="M1",
            open_time=cur.open_time,
            open=cur.bid_open,
            high=cur.bid_high,
            low=cur.bid_low,
            close=cur.bid_close,
            volume=float(cur.tick_count),
            ask_open=cur.ask_open,
            ask_high=cur.ask_high,
            ask_low=cur.ask_low,
            ask_close=cur.ask_close,
            is_closed=True,
        )
        hist = self._closed.setdefault(sym, [])
        hist.append(closed_candle)
        if len(hist) > self.max_history:
            del hist[: len(hist) - self.max_history]

        self._current[sym] = _OpenBar(
            instrument=sym,
            open_time=bucket,
            bid_open=tick.bid,
            bid_high=tick.bid,
            bid_low=tick.bid,
            bid_close=tick.bid,
            ask_open=tick.ask,
            ask_high=tick.ask,
            ask_low=tick.ask,
            ask_close=tick.ask,
            tick_count=1,
        )
        return closed_candle
