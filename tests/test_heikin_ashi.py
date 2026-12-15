"""Tests for deterministic Heikin Ashi computation and real-price preservation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from trading_engine.models import Candle
from trading_engine.strategy import compute_heikin_ashi


def test_heikin_ashi_formula_and_real_price_separation() -> None:
    t0 = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
    c1 = Candle(
        instrument="XAUUSD",
        timeframe="M5",
        open_time=t0,
        open=2600.0,
        high=2610.0,
        low=2595.0,
        close=2605.0,
        ask_close=2605.2,
    )
    c2 = Candle(
        instrument="XAUUSD",
        timeframe="M5",
        open_time=t0 + timedelta(minutes=5),
        open=2605.0,
        high=2620.0,
        low=2604.0,
        close=2619.0,
        ask_close=2619.2,
    )

    ha = compute_heikin_ashi([c1, c2])
    assert len(ha) == 2

    # Bar 1: ha_close = (2600+2610+2595+2605)/4 = 2602.5, ha_open = (2600+2605)/2 = 2602.5
    assert ha[0].ha_close == 2602.5
    assert ha[0].ha_open == 2602.5
    assert ha[0].ha_high == 2610.0
    assert ha[0].ha_low == 2595.0

    # Bar 2: ha_open = (2602.5 + 2602.5)/2 = 2602.5, ha_close = (2605+2620+2604+2619)/4 = 2612.0
    assert ha[1].ha_open == 2602.5
    assert ha[1].ha_close == 2612.0
    assert ha[1].is_bullish is True
    assert ha[1].ha_low == 2602.5  # min(2604, 2602.5, 2612.0)

    # Underlying real market prices stay intact (never overwritten by HA prices)
    assert ha[1].real_candle.close == 2619.0
    assert ha[1].real_candle.ask_close == 2619.2
    assert ha[1].real_candle.close != ha[1].ha_close
