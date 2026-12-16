"""Deterministic risk manager — owns lot sizing, limits, kill switch, and advice veto.

Safety invariants:
- No LLM call is ever made here.
- Advisory records can ONLY veto (BLOCK) or reduce lot size (0 < multiplier < 1).
- Stale advice is ignored so the trading engine never stalls if LangGraph/LLM is down.
- Lot sizes always round DOWN to `volume_step` and skip trades below `volume_min`.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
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
        max_quote_age_seconds: float | None = None,
        max_quote_future_seconds: float = 5.0,
    ) -> None:
        self.risk_per_trade_pct = float(risk_per_trade_pct)
        self.min_risk_per_trade_pct = float(min_risk_per_trade_pct)
        self.max_risk_per_trade_pct = float(max(max_risk_per_trade_pct, risk_per_trade_pct))
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.max_open_trades = int(max_open_trades)
        self.max_spread_points = float(max_spread_points)
        self.max_quote_age_seconds = (
            float(max_quote_age_seconds) if max_quote_age_seconds is not None else None
        )
        self.max_quote_future_seconds = float(max_quote_future_seconds)

    @staticmethod
    def validate_quote(
        tick: Tick | None,
        *,
        expected_instrument: str,
        now: datetime,
        max_age_seconds: float | None = None,
        max_future_seconds: float = 5.0,
    ) -> tuple[bool, str]:
        """Strictly validate a broker bid/ask quote for order approval.

        Rejects missing, instrument-mismatched, non-finite, non-positive, crossed,
        timezone-less, stale, or implausibly future-dated quotes.
        """
        if tick is None:
            return False, "Missing broker bid/ask quote — cannot approve order."

        exp_sym = (expected_instrument or "").strip().upper()
        got_sym = (tick.instrument or "").strip().upper()
        if not got_sym or got_sym != exp_sym:
            return (
                False,
                f"Quote instrument mismatch: quote={tick.instrument!r} != expected={expected_instrument!r}.",
            )

        bid = tick.bid
        ask = tick.ask
        if (
            isinstance(bid, bool)
            or isinstance(ask, bool)
            or not isinstance(bid, (int, float))
            or not isinstance(ask, (int, float))
            or not (math.isfinite(float(bid)) and math.isfinite(float(ask)))
        ):
            return False, f"Non-finite broker quote: bid={bid!r}, ask={ask!r}."

        bid_f = float(bid)
        ask_f = float(ask)
        if bid_f <= 0.0 or ask_f <= 0.0:
            return False, f"Non-positive broker quote: bid={bid_f}, ask={ask_f}."

        if ask_f < bid_f:
            return False, f"Crossed broker quote: ask ({ask_f}) < bid ({bid_f})."

        ts = tick.timestamp
        if not isinstance(ts, datetime) or ts.tzinfo is None:
            return False, "Invalid broker quote timestamp (missing timezone-aware event timestamp)."

        check_utc = now.astimezone(timezone.utc) if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        ts_utc = ts.astimezone(timezone.utc)
        age_sec = (check_utc - ts_utc).total_seconds()
        if age_sec < -float(max_future_seconds):
            return (
                False,
                f"Future-dated broker quote: timestamp is {-age_sec:.2f}s ahead of clock "
                f"(max skew {float(max_future_seconds):.2f}s).",
            )
        if max_age_seconds is not None and age_sec > float(max_age_seconds):
            return (
                False,
                f"Stale broker quote: age {age_sec:.2f}s > max {float(max_age_seconds):.2f}s.",
            )
        return True, "ok"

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
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
            for v in (balance, risk_pct, entry_price, stop_loss, size_multiplier)
        ):
            return Decimal("0"), 0.0
        if balance <= 0 or risk_pct <= 0 or size_multiplier <= 0 or entry_price <= 0 or stop_loss <= 0:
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
        current_tick: Tick | None,
        spec: InstrumentSpec,
        kill_switch_active: bool,
        latest_advice: AdviceRecord | None,
        signal_already_processed: bool,
        now: datetime | None = None,
        max_quote_age_seconds: float | None = None,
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

        if (
            isinstance(balance, bool)
            or not isinstance(balance, (int, float))
            or not math.isfinite(float(balance))
            or float(balance) <= 0.0
        ):
            return RiskEvaluation(
                approved=False,
                reason=f"Invalid account balance ({balance!r}) — cannot approve order.",
            )

        if (
            isinstance(daily_realized_pnl, bool)
            or not isinstance(daily_realized_pnl, (int, float))
            or not math.isfinite(float(daily_realized_pnl))
        ):
            return RiskEvaluation(
                approved=False,
                reason=f"Invalid daily_realized_pnl ({daily_realized_pnl!r}) — cannot approve order.",
            )

        if (
            signal.stop_loss is None
            or isinstance(signal.stop_loss, bool)
            or not math.isfinite(float(signal.stop_loss))
            or float(signal.stop_loss) <= 0.0
        ):
            return RiskEvaluation(
                approved=False,
                reason="Missing or invalid stop_loss — every order requires a finite positive stop loss.",
            )

        if len(open_positions) >= self.max_open_trades:
            return RiskEvaluation(
                approved=False,
                reason=f"Max open trades limit reached ({len(open_positions)}/{self.max_open_trades}).",
            )

        max_daily_loss_amount = float(balance) * (self.max_daily_loss_pct / 100.0)
        if float(daily_realized_pnl) <= -max_daily_loss_amount:
            return RiskEvaluation(
                approved=False,
                reason=(
                    f"Daily loss limit reached: realized P&L {daily_realized_pnl:.2f} "
                    f"<= -{max_daily_loss_amount:.2f} ({self.max_daily_loss_pct}%)."
                ),
            )

        eff_max_quote_age = (
            max_quote_age_seconds
            if max_quote_age_seconds is not None
            else self.max_quote_age_seconds
        )
        quote_ok, quote_reason = self.validate_quote(
            current_tick,
            expected_instrument=signal.instrument,
            now=check_time,
            max_age_seconds=eff_max_quote_age,
            max_future_seconds=self.max_quote_future_seconds,
        )
        if not quote_ok:
            return RiskEvaluation(approved=False, reason=quote_reason)
        assert current_tick is not None

        # Recalculate spread, real entry price, stop distance, and position size from the validated quote
        quote_spread = round(float(current_tick.ask) - float(current_tick.bid), 6)
        if quote_spread > self.max_spread_points:
            return RiskEvaluation(
                approved=False,
                reason=(
                    f"Spread too wide: {quote_spread:.4f} > max {self.max_spread_points:.4f}."
                ),
            )

        real_entry = float(current_tick.ask) if signal.direction == SignalDirection.BUY else float(current_tick.bid)
        if signal.direction == SignalDirection.BUY and float(signal.stop_loss) >= real_entry:
            return RiskEvaluation(
                approved=False,
                reason=f"Invalid BUY stop_loss ({signal.stop_loss}) >= real ask ({real_entry}).",
            )
        if signal.direction == SignalDirection.SELL and float(signal.stop_loss) <= real_entry:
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
