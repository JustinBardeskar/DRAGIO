"""Deterministic strategy interface, Heikin Ashi transformer, and placeholder strategy."""

from __future__ import annotations

from abc import ABC, abstractmethod

from trading_engine.models import (
    Candle,
    HeikinAshiCandle,
    InstrumentSpec,
    SignalDirection,
    TradeSignal,
    utc_now,
)


def compute_heikin_ashi(candles: list[Candle]) -> list[HeikinAshiCandle]:
    """Compute Heikin Ashi candles from chronologically ordered real candles.

    Retains each bar's underlying `real_candle` so order fills, stops, and P&L
    strictly use real market prices rather than averaged HA prices.
    """
    if not candles:
        return []

    result: list[HeikinAshiCandle] = []
    prev_ha_open: float | None = None
    prev_ha_close: float | None = None

    for candle in candles:
        ha_close = (candle.open + candle.high + candle.low + candle.close) / 4.0
        ha_open = (
            (candle.open + candle.close) / 2.0
            if prev_ha_open is None or prev_ha_close is None
            else (prev_ha_open + prev_ha_close) / 2.0
        )
        ha_high = max(candle.high, ha_open, ha_close)
        ha_low = min(candle.low, ha_open, ha_close)
        result.append(
            HeikinAshiCandle(
                open_time=candle.open_time,
                ha_open=ha_open,
                ha_high=ha_high,
                ha_low=ha_low,
                ha_close=ha_close,
                real_candle=candle,
            )
        )
        prev_ha_open, prev_ha_close = ha_open, ha_close

    return result


class Strategy(ABC):
    """Deterministic strategy contract evaluated strictly on closed candles."""

    name: str = "base"
    allowed_timeframes: tuple[str, ...] = ("M1",)

    def ensure_allowed_timeframe(
        self, closed_candles: list[Candle], spec: InstrumentSpec
    ) -> TradeSignal | None:
        """Guard that rejects any timeframe outside `allowed_timeframes` (currently M1 only)."""
        if not closed_candles:
            return None
        tf = closed_candles[-1].timeframe.upper()
        if tf not in self.allowed_timeframes:
            latest = closed_candles[-1]
            return TradeSignal(
                signal_id=f"{latest.instrument}:{tf}:{latest.open_time.isoformat()}:NO_TRADE",
                instrument=latest.instrument,
                timeframe=tf,
                direction=SignalDirection.NO_TRADE,
                candle_time=latest.open_time,
                reason=f"Entry module is locked to {self.allowed_timeframes} only (received {tf}).",
            )
        return None

    @abstractmethod
    def evaluate(
        self,
        closed_candles: list[Candle],
        ha_candles: list[HeikinAshiCandle],
        spec: InstrumentSpec,
    ) -> TradeSignal:
        """Return a deterministic TradeSignal using real prices for entry/stop."""


class PlaceholderStrategy(Strategy):
    """Safe default strategy — returns NO_TRADE until custom Heikin Ashi rules are added."""

    name = "placeholder_no_trade"
    allowed_timeframes: tuple[str, ...] = ("M1",)

    def evaluate(
        self,
        closed_candles: list[Candle],
        ha_candles: list[HeikinAshiCandle],
        spec: InstrumentSpec,
    ) -> TradeSignal:
        tf_guard = self.ensure_allowed_timeframe(closed_candles, spec)
        if tf_guard is not None:
            return tf_guard

        if closed_candles:
            latest = closed_candles[-1]
            candle_time, timeframe, instrument = latest.open_time, latest.timeframe, latest.instrument
        else:
            candle_time, timeframe, instrument = utc_now(), "M1", spec.instrument

        return TradeSignal(
            signal_id=f"{instrument}:{timeframe}:{candle_time.isoformat()}:NO_TRADE",
            instrument=instrument,
            timeframe=timeframe,
            direction=SignalDirection.NO_TRADE,
            candle_time=candle_time,
            reason="Placeholder M1 Heikin Ashi strategy active — entry/exit rules pending R&D.",
        )
