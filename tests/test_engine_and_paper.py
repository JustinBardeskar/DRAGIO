"""Tests for TradingEngine duplicate-order prevention, placeholder strategy, and PaperBroker."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from trading_engine.brokers import MarketDataAdapter
from trading_engine.brokers import PaperBroker
from trading_engine.config import Settings
from trading_engine.runner import TradingEngine
from trading_engine.models import (
    AccountInfo,
    Candle,
    HeikinAshiCandle,
    InstrumentSpec,
    SignalDirection,
    Tick,
    TradeSignal,
)
from trading_engine.risk import RiskManager
from trading_engine.storage import SQLiteStore
from trading_engine.strategy import Strategy
from trading_engine.strategy import PlaceholderStrategy


class FakeMarketData(MarketDataAdapter):
    def __init__(self, candles: list[Candle], tick: Tick) -> None:
        self._candles = candles
        self._tick = tick

    async def get_account_info(self) -> AccountInfo:
        return AccountInfo(account_id="21000218232", is_demo=True)

    async def get_instruments(self, tradable_only: bool = True) -> list[str]:
        return ["XAUUSD"]

    async def get_instrument_spec(self, instrument: str) -> InstrumentSpec:
        return InstrumentSpec(
            instrument=instrument,
            contract_size=Decimal("100"),
            volume_min=Decimal("0.01"),
            volume_step=Decimal("0.01"),
        )

    async def get_candles(
        self, instrument: str, timeframe: str, count: int = 100, from_time: datetime | None = None
    ) -> list[Candle]:
        return self._candles

    async def get_latest_tick(self, instrument: str) -> Tick:
        return self._tick


class ConstantBuyStrategy(Strategy):
    name = "test_constant_buy"

    def evaluate(
        self, closed_candles: list[Candle], ha_candles: list[HeikinAshiCandle], spec: InstrumentSpec
    ) -> TradeSignal:
        last = closed_candles[-1]
        return TradeSignal(
            signal_id=f"{last.instrument}:{last.timeframe}:{last.open_time.isoformat()}:BUY",
            instrument=last.instrument,
            timeframe=last.timeframe,
            direction=SignalDirection.BUY,
            candle_time=last.open_time,
            entry_price=last.ask_close or last.close,
            stop_loss=(last.ask_close or last.close) - 5.0,
            take_profit=(last.ask_close or last.close) + 10.0,
            reason="Test constant BUY",
        )


def _sample_candles(timeframe: str = "M1", symbol: str = "BTCUSD") -> list[Candle]:
    t0 = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
    return [
        Candle(
            instrument=symbol,
            timeframe=timeframe,
            open_time=t0 + timedelta(minutes=i),
            open=47800.0 + i * 5,
            high=47810.0 + i * 5,
            low=47795.0 + i * 5,
            close=47805.0 + i * 5,
            ask_close=47805.5 + i * 5,
            is_closed=True,
        )
        for i in range(5)
    ]


@pytest.mark.asyncio
async def test_placeholder_strategy_never_opens_trade(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.db")
    broker = PaperBroker(store, initial_balance=10_000.0)
    tick = Tick(instrument="BTCUSD", bid=47825.0, ask=47825.5, timestamp=datetime.now(timezone.utc))
    engine = TradingEngine(
        settings=Settings(sqlite_db_path=str(tmp_path / "test.db"), symbol="BTCUSD", timeframe="M1"),
        store=store,
        market_data=FakeMarketData(_sample_candles("M1", "BTCUSD"), tick),
        broker=broker,
        strategy=PlaceholderStrategy(),
        risk_manager=RiskManager(),
    )
    res = await engine.step_once()
    assert res["status"] == "no_trade"
    assert broker.get_open_positions() == []


@pytest.mark.asyncio
async def test_entry_module_rejects_non_m1_timeframe(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "tf_lock.db")
    broker = PaperBroker(store, initial_balance=10_000.0)
    tick = Tick(instrument="BTCUSD", bid=47825.0, ask=47825.5, timestamp=datetime.now(timezone.utc))
    engine = TradingEngine(
        settings=Settings(sqlite_db_path=str(tmp_path / "tf_lock.db"), symbol="BTCUSD", timeframe="M5"),
        store=store,
        market_data=FakeMarketData(_sample_candles("M5", "BTCUSD"), tick),
        broker=broker,
        strategy=ConstantBuyStrategy(),
        risk_manager=RiskManager(),
    )
    res = await engine.step_once()
    assert res["status"] == "no_trade"
    assert broker.get_open_positions() == []


@pytest.mark.asyncio
async def test_duplicate_signal_never_places_two_orders(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "dup.db")
    broker = PaperBroker(store, initial_balance=10_000.0)
    tick = Tick(instrument="BTCUSD", bid=47825.0, ask=47825.5, timestamp=datetime.now(timezone.utc))
    md = FakeMarketData(_sample_candles("M1", "BTCUSD"), tick)
    engine = TradingEngine(
        settings=Settings(sqlite_db_path=str(tmp_path / "dup.db"), symbol="BTCUSD", timeframe="M1", max_open_trades=5),
        store=store,
        market_data=md,
        broker=broker,
        strategy=ConstantBuyStrategy(),
        risk_manager=RiskManager(max_open_trades=5),
    )

    first = await engine.step_once()
    assert first["status"] == "filled"
    assert len(broker.get_open_positions()) == 1
    assert first["entry_price"] == 47825.5  # Real Ask price

    # Second cycle with the exact same closed candle -> must reject duplicate signal
    second = await engine.step_once()
    assert second["status"] == "rejected"
    assert "Duplicate signal" in second["reason"]
    assert len(broker.get_open_positions()) == 1


@pytest.mark.asyncio
async def test_paper_broker_stop_loss_and_realized_pnl(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "pnl.db")
    broker = PaperBroker(store, initial_balance=10_000.0)
    entry_tick = Tick(instrument="XAUUSD", bid=2650.0, ask=2650.2, timestamp=datetime.now(timezone.utc))

    pos = broker.open_position(
        signal_id="sig-1",
        instrument="XAUUSD",
        direction=SignalDirection.BUY,
        lots=0.10,
        stop_loss=2645.2,
        take_profit=2660.2,
        current_tick=entry_tick,
    )
    assert pos.entry_price == 2650.2

    # Price hits take profit on real Bid
    tp_tick = Tick(instrument="XAUUSD", bid=2660.2, ask=2660.4, timestamp=datetime.now(timezone.utc))
    closed = broker.evaluate_exits(tp_tick, contract_size=100.0)
    assert len(closed) == 1
    assert closed[0].exit_reason == "take_profit"
    # (2660.2 - 2650.2) * 0.10 * 100 = +$100.00
    assert closed[0].realized_pnl == 100.0
    assert broker.get_balance() == 10_100.0
    assert broker.get_open_positions() == []
