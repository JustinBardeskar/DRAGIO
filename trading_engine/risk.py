"""Deterministic risk manager — owns lot sizing, limits, kill switch, and advice veto.

Safety invariants:
- No LLM call is ever made here.
- Advisory records can ONLY veto (BLOCK) or reduce lot size (0 < multiplier < 1).
- Stale advice is ignored so the trading engine never stalls if LangGraph/LLM is down.
- Lot sizes always round DOWN to `volume_step` and skip trades below `volume_min`.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, ROUND_FLOOR

from trading_engine.models import (
    AdviceAction,
    AdviceRecord,
    InstrumentSpec,
    Position,
    RiskEvaluation,
    SignalDirection,
    Tick,
    TradeSignal,
    utc_now,
)


class RiskManager:
    """Plain deterministic Python risk gatekeeper."""

    def __init__(
        self,
        *,
        risk_per_trade_pct: float = 1.0,
        min_risk_per_trade_pct: float = 0.5,
        max_risk_per_trade_pct: float = 2.0,
        max_daily_loss_pct: float = 3.0,
        max_open_trades: int = 1,
        max_spread_points: float = 0.80,
    ) -> None:
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.min_risk_per_trade_pct = float(min_risk_per_trade_pct)
        self.max_risk_per_trade_pct = float(max(max_risk_per_trade_pct, risk_per_trade_pct))
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.max_open_trades = int(max_open_trades)
        self.max_spread_points = float(max_spread_points)

    @staticmethod
    def calculate_lot_size(
        *,
        balance: float,
        risk_pct: float,
        entry_price: float,
        stop_loss: float,
        spec: InstrumentSpec,
        size_multiplier: float = 1.0,
    ) -> tuple[Decimal, float]:
        """Compute lot size = (balance * risk_pct% * multiplier) / (stop_distance * contract_size).

        Rounds DOWN to `spec.volume_step`, caps at `spec.volume_max`, and returns
        `Decimal("0")` if the result is below `spec.volume_min`.
        """
        if balance <= 0 or risk_pct <= 0 or size_multiplier <= 0:
            return Decimal("0"), 0.0

        # Advisory multiplier can never amplify risk above 1.0x
        safe_multiplier = min(1.0, max(0.0, size_multiplier))
        stop_distance = abs(Decimal(str(entry_price)) - Decimal(str(stop_loss)))
        if stop_distance <= 0 or spec.contract_size <= 0:
            return Decimal("0"), 0.0

        money_at_risk = (
            Decimal(str(balance))
            * (Decimal(str(risk_pct)) / Decimal("100"))
            * Decimal(str(safe_multiplier))
        )
        raw_lots = money_at_risk / (stop_distance * spec.contract_size)

        step = spec.volume_step if spec.volume_step > 0 else Decimal("0.01")
        steps = (raw_lots / step).to_integral_value(rounding=ROUND_FLOOR)
        floored_lots = steps * step

        if floored_lots < spec.volume_min:
            return Decimal("0"), float(round(money_at_risk, 4))

        if floored_lots > spec.volume_max:
            floored_lots = spec.volume_max

        return floored_lots, float(round(money_at_risk, 4))

    def evaluate_signal(
        self,
        signal: TradeSignal,
        *,
        balance: float,
        daily_realized_pnl: float,
        open_positions: list[Position],
        current_tick: Tick,
        spec: InstrumentSpec,
        kill_switch_active: bool,
        latest_advice: AdviceRecord | None,
        signal_already_processed: bool,
        now: datetime | None = None,
    ) -> RiskEvaluation:
        """Run all deterministic risk filters and return an auditable RiskEvaluation."""
        check_time = now or utc_now()

        if kill_switch_active:
            return RiskEvaluation(
                approved=False,
                reason="Kill switch is active — all new trades are blocked.",
            )

        if signal.direction == SignalDirection.NO_TRADE:
            return RiskEvaluation(
                approved=False,
                reason=signal.reason or "Strategy returned NO_TRADE.",
            )

        if signal_already_processed:
            return RiskEvaluation(
                approved=False,
                reason=f"Duplicate signal blocked: '{signal.signal_id}' already processed.",
            )

        if signal.stop_loss is None:
            return RiskEvaluation(
                approved=False,
                reason="Missing stop_loss — every order requires a stop loss.",
            )

        if len(open_positions) >= self.max_open_trades:
            return RiskEvaluation(
                approved=False,
                reason=f"Max open trades limit reached ({len(open_positions)}/{self.max_open_trades}).",
            )

        max_daily_loss_amount = balance * (self.max_daily_loss_pct / 100.0)
        if daily_realized_pnl <= -max_daily_loss_amount:
            return RiskEvaluation(
                approved=False,
                reason=(
                    f"Daily loss limit reached: realized P&L {daily_realized_pnl:.2f} "
                    f"<= -{max_daily_loss_amount:.2f} ({self.max_daily_loss_pct}%)."
                ),
            )

        if current_tick.spread > self.max_spread_points:
            return RiskEvaluation(
                approved=False,
                reason=(
                    f"Spread too wide: {current_tick.spread:.4f} > max {self.max_spread_points:.4f}."
                ),
            )

        # Evaluate real entry price vs stop loss direction
        real_entry = current_tick.ask if signal.direction == SignalDirection.BUY else current_tick.bid
        if signal.direction == SignalDirection.BUY and signal.stop_loss >= real_entry:
            return RiskEvaluation(
                approved=False,
                reason=f"Invalid BUY stop_loss ({signal.stop_loss}) >= real ask ({real_entry}).",
            )
        if signal.direction == SignalDirection.SELL and signal.stop_loss <= real_entry:
            return RiskEvaluation(
                approved=False,
                reason=f"Invalid SELL stop_loss ({signal.stop_loss}) <= real bid ({real_entry}).",
            )

        # Evaluate timestamped advisory record (veto, reduce, or bounded dynamic risk %)
        effective_multiplier = 1.0
        effective_risk_pct = self.risk_per_trade_pct
        advice_used_id: int | None = None
        advice_status = "none"

        if latest_advice is not None:
            if latest_advice.is_stale(check_time):
                advice_status = "stale_ignored"
            else:
                advice_used_id = latest_advice.id
                if latest_advice.action == AdviceAction.BLOCK:
                    return RiskEvaluation(
                        approved=False,
                        reason=f"Vetoed by advisory layer: {latest_advice.summary or latest_advice.news_risk}",
                        effective_risk_pct=0.0,
                        effective_multiplier=0.0,
                        advice_used_id=advice_used_id,
                        advice_status="blocked",
                    )
                if latest_advice.recommended_risk_pct is not None:
                    # Strictly clamp dynamic risk recommendation inside deterministic safety bounds
                    effective_risk_pct = max(
                        self.min_risk_per_trade_pct,
                        min(self.max_risk_per_trade_pct, float(latest_advice.recommended_risk_pct)),
                    )
                if latest_advice.action == AdviceAction.REDUCE:
                    effective_multiplier = min(1.0, max(0.0, latest_advice.size_multiplier))
                    # A REDUCE warning can never result in more risk than base_risk * multiplier
                    effective_risk_pct = min(effective_risk_pct, self.risk_per_trade_pct)
                    advice_status = "reduced"
                else:
                    effective_multiplier = 1.0
                    advice_status = "allowed"

        lots, risk_amount = self.calculate_lot_size(
            balance=balance,
            risk_pct=effective_risk_pct,
            entry_price=real_entry,
            stop_loss=signal.stop_loss,
            spec=spec,
            size_multiplier=effective_multiplier,
        )

        if lots < spec.volume_min or lots <= 0:
            return RiskEvaluation(
                approved=False,
                reason=(
                    f"Calculated lot size is below minimum lot ({spec.volume_min}) "
                    f"for risk={risk_amount:.2f} and stop distance={abs(real_entry - signal.stop_loss):.4f}."
                ),
                lot_size=Decimal("0"),
                risk_amount=risk_amount,
                effective_risk_pct=round(effective_risk_pct * effective_multiplier, 4),
                effective_multiplier=effective_multiplier,
                advice_used_id=advice_used_id,
                advice_status=advice_status,
            )

        return RiskEvaluation(
            approved=True,
            reason="Approved by deterministic risk checks.",
            lot_size=lots,
            risk_amount=risk_amount,
            effective_risk_pct=round(effective_risk_pct * effective_multiplier, 4),
            effective_multiplier=effective_multiplier,
            advice_used_id=advice_used_id,
            advice_status=advice_status,
        )
