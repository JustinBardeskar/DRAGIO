"""Swappable broker interfaces and local real-price PaperBroker."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime

from trading_engine.models import (
    AccountInfo,
    Candle,
    InstrumentSpec,
    Position,
    PositionStatus,
    SignalDirection,
    Tick,
    TradeRecord,
    utc_now,
)
from trading_engine.storage import SQLiteStore


class MarketDataAdapter(ABC):
    """Read-only market data & account metadata interface."""

    @abstractmethod
    async def get_account_info(self) -> AccountInfo: ...

    @abstractmethod
    async def get_instruments(self, tradable_only: bool = True) -> list[str]: ...

    @abstractmethod
    async def get_instrument_spec(self, instrument: str) -> InstrumentSpec: ...

    @abstractmethod
    async def get_candles(
        self,
        instrument: str,
        timeframe: str,
        count: int = 100,
        from_time: datetime | None = None,
    ) -> list[Candle]: ...

    @abstractmethod
    async def get_latest_tick(self, instrument: str) -> Tick: ...


class ExecutionBroker(ABC):
    """Order execution interface (PaperBroker locally; demo/live adapter swappable)."""

    @abstractmethod
    def get_balance(self) -> float: ...

    @abstractmethod
    def get_open_positions(self) -> list[Position]: ...

    @abstractmethod
    def open_position(
        self,
        *,
        signal_id: str,
        instrument: str,
        direction: SignalDirection,
        lots: float,
        stop_loss: float,
        take_profit: float | None,
        current_tick: Tick,
    ) -> Position: ...

    @abstractmethod
    def evaluate_exits(self, current_tick: Tick, contract_size: float) -> list[TradeRecord]: ...

    @abstractmethod
    def close_position(
        self,
        position_id: str,
        current_tick: Tick,
        contract_size: float,
        reason: str = "manual_close",
    ) -> TradeRecord: ...


class PaperBroker(ExecutionBroker):
    """Deterministic local paper broker simulating fills, stops, and P&L at real bid/ask prices."""

    def __init__(self, store: SQLiteStore, initial_balance: float = 10_000.0) -> None:
        self.store = store
        self.initial_balance = float(initial_balance)

    def get_balance(self) -> float:
        realized = sum(t.realized_pnl for t in self.store.list_trades(limit=100_000))
        return round(self.initial_balance + realized, 2)

    def get_open_positions(self) -> list[Position]:
        return self.store.list_positions(status=PositionStatus.OPEN)

    def open_position(
        self,
        *,
        signal_id: str,
        instrument: str,
        direction: SignalDirection,
        lots: float,
        stop_loss: float,
        take_profit: float | None,
        current_tick: Tick,
    ) -> Position:
        if direction not in (SignalDirection.BUY, SignalDirection.SELL):
            raise ValueError(f"Cannot open position with direction {direction}.")
        if lots <= 0:
            raise ValueError("Lot size must be positive.")
        if stop_loss is None or stop_loss <= 0:
            raise ValueError("Every order must have a valid positive stop_loss.")

        entry_price = current_tick.ask if direction == SignalDirection.BUY else current_tick.bid
        if direction == SignalDirection.BUY and stop_loss >= entry_price:
            raise ValueError(f"BUY stop_loss ({stop_loss}) must be below real ask ({entry_price}).")
        if direction == SignalDirection.SELL and stop_loss <= entry_price:
            raise ValueError(f"SELL stop_loss ({stop_loss}) must be above real bid ({entry_price}).")

        if any(p.signal_id == signal_id for p in self.store.list_positions(status=None)):
            raise ValueError(f"Duplicate order blocked: signal_id '{signal_id}' already exists.")

        position = Position(
            id=f"paper-{uuid.uuid4().hex[:12]}",
            signal_id=signal_id,
            instrument=instrument,
            direction=direction,
            lots=lots,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            opened_at=utc_now(),
            status=PositionStatus.OPEN,
        )
        self.store.save_position(position)
        return position

    def evaluate_exits(self, current_tick: Tick, contract_size: float) -> list[TradeRecord]:
        closed_trades: list[TradeRecord] = []
        for pos in self.get_open_positions():
            if pos.instrument != current_tick.instrument:
                continue
            exit_reason: str | None = None
            if pos.direction == SignalDirection.BUY:
                if current_tick.bid <= pos.stop_loss:
                    exit_reason = "stop_loss"
                elif pos.take_profit is not None and current_tick.bid >= pos.take_profit:
                    exit_reason = "take_profit"
            elif pos.direction == SignalDirection.SELL:
                if current_tick.ask >= pos.stop_loss:
                    exit_reason = "stop_loss"
                elif pos.take_profit is not None and current_tick.ask <= pos.take_profit:
                    exit_reason = "take_profit"

            if exit_reason is not None:
                closed_trades.append(
                    self.close_position(pos.id, current_tick, contract_size, reason=exit_reason)
                )
        return closed_trades

    def close_position(
        self,
        position_id: str,
        current_tick: Tick,
        contract_size: float,
        reason: str = "manual_close",
    ) -> TradeRecord:
        pos = next((p for p in self.get_open_positions() if p.id == position_id), None)
        if pos is None:
            raise ValueError(f"Open position '{position_id}' not found.")

        exit_price = current_tick.bid if pos.direction == SignalDirection.BUY else current_tick.ask
        price_diff = (
            exit_price - pos.entry_price
            if pos.direction == SignalDirection.BUY
            else pos.entry_price - exit_price
        )
        realized_pnl = round(price_diff * pos.lots * float(contract_size), 2)

        self.store.save_position(pos.model_copy(update={"status": PositionStatus.CLOSED}))
        trade = TradeRecord(
            id=f"trade-{uuid.uuid4().hex[:12]}",
            position_id=pos.id,
            signal_id=pos.signal_id,
            instrument=pos.instrument,
            direction=pos.direction,
            lots=pos.lots,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            realized_pnl=realized_pnl,
            exit_reason=reason,
            opened_at=pos.opened_at,
            closed_at=utc_now(),
        )
        self.store.save_trade(trade)
        return trade
