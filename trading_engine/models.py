"""Core domain models shared across broker adapters, strategy, risk, engine, agents, and API."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SignalDirection(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NO_TRADE = "NO_TRADE"


class AdviceAction(str, Enum):
    ALLOW = "ALLOW"
    REDUCE = "REDUCE"
    BLOCK = "BLOCK"


class PositionStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"


class EngineStatus(str, Enum):
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"


class Tick(BaseModel):
    """Real-time bid/ask quote."""

    instrument: str
    bid: float
    ask: float
    timestamp: datetime

    @property
    def spread(self) -> float:
        return round(self.ask - self.bid, 6)

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


class Candle(BaseModel):
    """Real market OHLCV candle (bid prices by default, plus optional ask OHLC)."""

    instrument: str
    timeframe: str
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    ask_open: float | None = None
    ask_high: float | None = None
    ask_low: float | None = None
    ask_close: float | None = None
    is_closed: bool = True

    @property
    def close_spread(self) -> float | None:
        if self.ask_close is None:
            return None
        return round(self.ask_close - self.close, 6)


class HeikinAshiCandle(BaseModel):
    """Heikin Ashi transformed candle used ONLY for signal generation.

    Always carries the underlying `real_candle` so order fills, stops, and P&L
    strictly use real market prices and never averaged HA prices.
    """

    open_time: datetime
    ha_open: float
    ha_high: float
    ha_low: float
    ha_close: float
    real_candle: Candle

    @property
    def is_bullish(self) -> bool:
        return self.ha_close > self.ha_open

    @property
    def is_bearish(self) -> bool:
        return self.ha_close < self.ha_open

    @property
    def body_size(self) -> float:
        return abs(self.ha_close - self.ha_open)

    @property
    def upper_wick(self) -> float:
        return self.ha_high - max(self.ha_open, self.ha_close)

    @property
    def lower_wick(self) -> float:
        return min(self.ha_open, self.ha_close) - self.ha_low


class InstrumentSpec(BaseModel):
    """Per-instrument contract & volume validation specs from the broker."""

    instrument: str
    contract_size: Decimal = Field(default=Decimal("100"))
    volume_min: Decimal = Field(default=Decimal("0.01"))
    volume_max: Decimal = Field(default=Decimal("100.00"))
    volume_step: Decimal = Field(default=Decimal("0.01"))
    point_digits: int = Field(default=2, ge=0, le=10)
    base_currency: str = "XAU"
    quote_currency: str = "USD"
    trade_mode: str = "enabled"


class AccountInfo(BaseModel):
    """Account metadata returned by the broker."""

    account_id: str
    account_name: str = ""
    account_type: str = ""
    is_demo: bool = False
    currency: str = "USD"
    leverage: str = ""
    balance: float = 0.0
    equity: float = 0.0
    trade_mode: str = "enabled"
    account_status: str = "active"


class TradeSignal(BaseModel):
    """Deterministic strategy output evaluated on a closed candle."""

    signal_id: str
    instrument: str
    timeframe: str
    direction: SignalDirection
    candle_time: datetime
    entry_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""

    @model_validator(mode="after")
    def validate_actionable_signal(self) -> "TradeSignal":
        if self.direction in (SignalDirection.BUY, SignalDirection.SELL):
            if self.entry_price is None or self.stop_loss is None:
                raise ValueError("Actionable BUY/SELL signals must define entry_price and stop_loss.")
            if self.direction == SignalDirection.BUY and self.stop_loss >= self.entry_price:
                raise ValueError("BUY signal stop_loss must be strictly below entry_price.")
            if self.direction == SignalDirection.SELL and self.stop_loss <= self.entry_price:
                raise ValueError("SELL signal stop_loss must be strictly above entry_price.")
        return self


class AdviceRecord(BaseModel):
    """Timestamped advisory output saved by LangGraph to SQLite.

    Safety invariant: Advice can ONLY allow (multiplier=1.0), reduce size
    (0 < multiplier < 1.0), or block (action=BLOCK, multiplier=0.0).
    It can NEVER open a trade or increase risk above 1.0x.
    """

    id: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    instrument: str
    action: AdviceAction = AdviceAction.ALLOW
    size_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    market_bias: str = "neutral"
    h1_bias: str = "neutral"
    news_risk: str = "low"
    trade_review: str = "no_recent_trades"
    recommended_risk_pct: float | None = Field(default=None, ge=0.0, le=5.0)
    summary: str = ""
    provider: str = "stub"
    thread_id: str = ""

    @model_validator(mode="after")
    def enforce_veto_invariants(self) -> "AdviceRecord":
        if self.action == AdviceAction.BLOCK:
            self.size_multiplier = 0.0
        elif self.action == AdviceAction.ALLOW:
            self.size_multiplier = 1.0
        elif self.action == AdviceAction.REDUCE:
            if not (0.0 < self.size_multiplier < 1.0):
                raise ValueError("REDUCE advice requires 0.0 < size_multiplier < 1.0.")
        return self

    def is_stale(self, now: datetime | None = None) -> bool:
        check_time = now or utc_now()
        return check_time >= self.expires_at


class RiskEvaluation(BaseModel):
    """Result of deterministic risk checks + lot sizing."""

    approved: bool
    reason: str
    lot_size: Decimal = Decimal("0")
    risk_amount: float = 0.0
    effective_risk_pct: float = 0.0
    effective_multiplier: float = 1.0
    advice_used_id: int | None = None
    advice_status: str = "none"


class Position(BaseModel):
    """Active or closed trading position."""

    id: str
    signal_id: str
    instrument: str
    direction: SignalDirection
    lots: float
    entry_price: float
    stop_loss: float
    take_profit: float | None = None
    opened_at: datetime = Field(default_factory=utc_now)
    status: PositionStatus = PositionStatus.OPEN


class TradeRecord(BaseModel):
    """Completed trade audit record."""

    id: str
    position_id: str
    signal_id: str
    instrument: str
    direction: SignalDirection
    lots: float
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float | None = None
    realized_pnl: float
    exit_reason: str
    opened_at: datetime
    closed_at: datetime = Field(default_factory=utc_now)


class DecisionRecord(BaseModel):
    """Structured audit entry for every engine decision and reason."""

    id: int | None = None
    created_at: datetime = Field(default_factory=utc_now)
    stage: str
    signal_id: str | None = None
    instrument: str
    outcome: str
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)
