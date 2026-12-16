"""Server-side 24/7 Live Prediction & Optional Demo Auto-Trade Loop managed by FastAPI lifespan.

When 24/7 Predictions is ON (persisted in SQLite), continuously pulls live Exness M1 Bid/Ask
and H1 candles day and night, evaluates DragonflyTransformer + Experience Memory +
Counterfactuals + 6-node Gemini LangGraph Brain on every newly closed 1-minute bar.

When Auto-Trade Demo is ALSO toggled YES (persisted in SQLite, OFF by default):
- Passes any Dragonfly BUY/SELL strike + fresh LangGraph advice through the deterministic
  RiskManager (dynamic risk % clamped strictly inside [min_risk_pct, max_risk_pct],
  mandatory Stop Loss, max open trades, daily loss cap, duplicate guard, Kill Switch).
- Places the market order with Stop Loss & Take Profit on the verified Exness DEMO account.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from ml_dragonfly.cost_model import DEFAULT_COST_CONFIG
from ml_dragonfly.exit_simulator import BASELINE_EXIT_CONFIG, ExitConfig
from ml_dragonfly.features import LIVE_PARITY_MIN_BARS
from ml_dragonfly.online_learner import online_reinforce_specialists
from ml_dragonfly.profit_manager import (
    compute_dynamic_initial_tp,
    evaluate_open_trade_profit_action,
)
from ml_dragonfly.sl_autopsy import run_sl_autopsy
from trading_engine.models import (
    Candle,
    DecisionRecord,
    Position,
    SignalDirection,
    Tick,
    utc_now,
)
from trading_engine.risk import RiskManager

if TYPE_CHECKING:
    from backend.dependencies import AppContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidatedBrokerSnapshot:
    """Result of strictly validating a broker trading snapshot."""

    valid_for_entry: bool
    positions_list_valid: bool
    balance_equity_valid: bool
    reason: str
    balance: float | None = None
    equity: float | None = None
    open_positions: list[Position] = field(default_factory=list)
    raw_positions: list[dict[str, Any]] = field(default_factory=list)
    fetched_at: datetime | None = None


def _parse_strict_positive_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _parse_iso_utc_timestamp(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return None
        return raw.astimezone(timezone.utc)
    if isinstance(raw, str) and raw.strip():
        try:
            dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return None
        return dt.astimezone(timezone.utc)
    return None


def validate_broker_snapshot(
    snap: dict[str, Any] | None,
    *,
    fetched_at: datetime | None,
    fallback_sym: str,
    now: datetime | None = None,
    max_age_seconds: float = 30.0,
    max_future_seconds: float = 5.0,
    snap_error: str | None = None,
) -> ValidatedBrokerSnapshot:
    """Validate a broker trading snapshot for both entry approval and reconciliation.

    - Never substitutes `paper_initial_balance` or defaults missing equity to balance.
    - Explicitly distinguishes an empty `positions: []` list from missing or malformed data.
    - Rejects unavailable, stale, or implausibly future-dated snapshots.
    """
    check_now = (now or utc_now()).astimezone(timezone.utc)

    if snap_error:
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason=f"Broker snapshot fetch failed: {snap_error}",
            fetched_at=fetched_at,
        )

    if snap is None:
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason="Broker snapshot unavailable — new orders blocked.",
            fetched_at=fetched_at,
        )

    if not isinstance(snap, dict):
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason=f"Malformed broker snapshot ({type(snap).__name__}) — new orders blocked.",
            fetched_at=fetched_at,
        )

    # Freshness check on fetch timestamp (when provided) and optional broker-embedded timestamp
    if fetched_at is not None:
        if fetched_at.tzinfo is None:
            return ValidatedBrokerSnapshot(
                valid_for_entry=False,
                positions_list_valid=False,
                balance_equity_valid=False,
                reason="Broker snapshot fetch timestamp missing timezone.",
                fetched_at=fetched_at,
            )
        age_sec = (check_now - fetched_at.astimezone(timezone.utc)).total_seconds()
        if age_sec < -float(max_future_seconds):
            return ValidatedBrokerSnapshot(
                valid_for_entry=False,
                positions_list_valid=False,
                balance_equity_valid=False,
                reason=f"Broker snapshot timestamp is implausibly future-dated ({-age_sec:.2f}s ahead).",
                fetched_at=fetched_at,
            )
        if age_sec > float(max_age_seconds):
            return ValidatedBrokerSnapshot(
                valid_for_entry=False,
                positions_list_valid=False,
                balance_equity_valid=False,
                reason=f"Stale broker snapshot: age {age_sec:.2f}s > max {float(max_age_seconds):.2f}s.",
                fetched_at=fetched_at,
            )

    acct_raw = snap.get("account_state")
    ts_container = acct_raw if isinstance(acct_raw, dict) else snap
    for ts_key in ("timestamp", "updated_at", "server_time"):
        raw_ts = snap.get(ts_key) if ts_key in snap else (ts_container.get(ts_key) if isinstance(ts_container, dict) else None)
        if raw_ts is not None:
            parsed_ts = _parse_iso_utc_timestamp(raw_ts)
            if parsed_ts is None:
                return ValidatedBrokerSnapshot(
                    valid_for_entry=False,
                    positions_list_valid=False,
                    balance_equity_valid=False,
                    reason=f"Malformed broker snapshot timestamp ({ts_key}={raw_ts!r}).",
                    fetched_at=fetched_at,
                )
            b_age = (check_now - parsed_ts).total_seconds()
            if b_age < -float(max_future_seconds):
                return ValidatedBrokerSnapshot(
                    valid_for_entry=False,
                    positions_list_valid=False,
                    balance_equity_valid=False,
                    reason=f"Future-dated broker snapshot ({ts_key} is {-b_age:.2f}s ahead).",
                    fetched_at=fetched_at,
                )
            if b_age > float(max_age_seconds):
                return ValidatedBrokerSnapshot(
                    valid_for_entry=False,
                    positions_list_valid=False,
                    balance_equity_valid=False,
                    reason=f"Stale broker snapshot ({ts_key} age {b_age:.2f}s > max {float(max_age_seconds):.2f}s).",
                    fetched_at=fetched_at,
                )

    # Strict explicit positions list check (distinguish explicit [] from missing/null/malformed)
    if "positions" not in snap:
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason="Broker snapshot missing 'positions' field — refusing to assume zero open positions.",
            fetched_at=fetched_at,
        )
    raw_positions_val = snap["positions"]
    if not isinstance(raw_positions_val, list):
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason=f"Broker snapshot has malformed 'positions' field ({type(raw_positions_val).__name__}).",
            fetched_at=fetched_at,
        )
    if any(not isinstance(item, dict) for item in raw_positions_val):
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=False,
            balance_equity_valid=False,
            reason="Broker snapshot contains non-object item in 'positions' list.",
            fetched_at=fetched_at,
        )
    raw_positions_dicts: list[dict[str, Any]] = list(raw_positions_val)

    # Strict balance & equity validation (never fall back to paper_initial_balance or balance->equity)
    acct_obj = acct_raw if isinstance(acct_raw, dict) else snap
    bal = _parse_strict_positive_float(acct_obj.get("balance")) if isinstance(acct_obj, dict) else None
    eq = _parse_strict_positive_float(acct_obj.get("equity")) if isinstance(acct_obj, dict) else None
    bal_eq_ok = (bal is not None) and (eq is not None)
    if not bal_eq_ok:
        missing_parts = []
        if bal is None:
            missing_parts.append("balance")
        if eq is None:
            missing_parts.append("equity")
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=True,
            balance_equity_valid=False,
            reason=f"Broker snapshot lacks valid positive {' and '.join(missing_parts)} — new orders blocked.",
            balance=bal,
            equity=eq,
            raw_positions=raw_positions_dicts,
            fetched_at=fetched_at,
        )

    # Parse every position strictly for order-entry exposure checks
    parsed_positions: list[Position] = []
    malformed_pos_reason: str | None = None
    for idx, p in enumerate(raw_positions_dicts):
        direction = DragonflyLiveLoop._parse_position_direction(p)
        if direction is None:
            pid = p.get("position_id") or p.get("id") or f"idx-{idx}"
            malformed_pos_reason = f"Broker snapshot contains position #{pid} with missing/invalid direction."
            break
        vol = _parse_strict_positive_float(p.get("volume"))
        if vol is None:
            pid = p.get("position_id") or p.get("id") or f"idx-{idx}"
            malformed_pos_reason = f"Broker snapshot contains position #{pid} with missing/invalid volume."
            break
        entry_px = _parse_strict_positive_float(p.get("open_price") if p.get("open_price") is not None else p.get("price"))
        if entry_px is None:
            entry_px = 1.0
        try:
            sl_px = float(p.get("stop_loss_price") or 0.0)
            if not math.isfinite(sl_px):
                sl_px = 0.0
        except (TypeError, ValueError):
            sl_px = 0.0
        parsed_positions.append(
            Position(
                id=str(p.get("position_id") or p.get("id") or f"exn-{idx}"),
                signal_id=f"exn-open-{p.get('position_id') or idx}",
                instrument=str(p.get("instrument") or fallback_sym).upper(),
                direction=direction,
                lots=vol,
                entry_price=entry_px,
                stop_loss=sl_px,
            )
        )

    if malformed_pos_reason is not None:
        return ValidatedBrokerSnapshot(
            valid_for_entry=False,
            positions_list_valid=True,
            balance_equity_valid=True,
            reason=malformed_pos_reason,
            balance=bal,
            equity=eq,
            raw_positions=raw_positions_dicts,
            fetched_at=fetched_at,
        )

    return ValidatedBrokerSnapshot(
        valid_for_entry=True,
        positions_list_valid=True,
        balance_equity_valid=True,
        reason="ok",
        balance=bal,
        equity=eq,
        open_positions=parsed_positions,
        raw_positions=raw_positions_dicts,
        fetched_at=fetched_at,
    )


class DragonflyLiveLoop:
    """Async 24/7 live M1 prediction & optional Demo auto-trade runner inside FastAPI."""

    def __init__(self, ctx: "AppContext", poll_seconds: float = 15.0) -> None:
        self.ctx = ctx
        self.poll_seconds = poll_seconds
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

        self.runs_count: int = 0
        self.auto_trades_placed: int = 0
        self.last_run_at: str | None = None
        self.last_candle_time: dict[str, str] = {}
        self.last_error: str | None = None
        self.latest_payload: dict[str, Any] | None = None
        self.last_auto_trade: dict[str, Any] | None = None
        self.skipped_invalid_positions: dict[str, dict[str, Any]] = {}
        self.exit_config: ExitConfig = BASELINE_EXIT_CONFIG
        self.max_snapshot_age_seconds: float = 30.0
        self.max_quote_age_seconds: float = 15.0
        self.max_quote_future_seconds: float = 5.0
        self.protective_management_enabled: bool = True

    @staticmethod
    async def _fetch_recent_m1_candles(
        adapter: Any,
        sym: str,
        *,
        total_bars: int = LIVE_PARITY_MIN_BARS,
    ) -> list[Candle]:
        """Fetch trailing `total_bars` (default 2,000) M1 Bid/Ask candles via <=2 paginated Exness calls.

        Guarantees live EMA/VWAP/Kalman feature warmup matches training within parity tolerance
        without modifying `trading_engine/brokers/exness.py`.
        """
        per_call = min(1000, max(1, int(total_bars)))
        latest = await adapter.get_candles(sym, "M1", count=per_call, price_type="both")
        if not latest or len(latest) >= total_bars:
            return latest[-total_bars:] if len(latest) > total_bars else latest

        if not (hasattr(adapter, "_signed_get") and hasattr(adapter, "discover_access_point")):
            return latest

        by_time: dict[datetime, Candle] = {c.open_time: c for c in latest}
        earliest = min(by_time.keys())
        ap = await adapter.discover_access_point()
        max_extra_calls = max(1, (int(total_bars) - len(by_time) + 999) // 1000)
        now = utc_now()

        for _ in range(max_extra_calls):
            need = int(total_bars) - len(by_time)
            if need <= 0:
                break
            anchor = earliest - timedelta(minutes=1)
            q = urlencode(
                {
                    "instrument": sym,
                    "timeframe": "M1",
                    "price_type": "both",
                    "from": anchor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "count": -min(1000, need),
                }
            )
            data = await adapter._signed_get(ap, f"/v1/market-data/accounts/{adapter.account_id}/candles?{q}")
            raw_list = data.get("candles") or []
            if not raw_list:
                break
            added = 0
            for raw in raw_list:
                ot = datetime.fromisoformat(raw["time"]).astimezone(timezone.utc)
                if ot in by_time:
                    continue
                is_closed = (ot + timedelta(seconds=60)) <= now
                if "bid" in raw:
                    bid, ask = raw["bid"], raw.get("ask") or {}
                    by_time[ot] = Candle(
                        instrument=sym,
                        timeframe="M1",
                        open_time=ot,
                        open=float(bid["open"]),
                        high=float(bid["high"]),
                        low=float(bid["low"]),
                        close=float(bid["close"]),
                        volume=float(raw.get("volume", 0.0)),
                        ask_open=float(ask["open"]) if "open" in ask else None,
                        ask_high=float(ask["high"]) if "high" in ask else None,
                        ask_low=float(ask["low"]) if "low" in ask else None,
                        ask_close=float(ask["close"]) if "close" in ask else None,
                        is_closed=is_closed,
                    )
                else:
                    by_time[ot] = Candle(
                        instrument=sym,
                        timeframe="M1",
                        open_time=ot,
                        open=float(raw["open"]),
                        high=float(raw["high"]),
                        low=float(raw["low"]),
                        close=float(raw["close"]),
                        volume=float(raw.get("volume", 0.0)),
                        is_closed=is_closed,
                    )
                added += 1
            if added == 0:
                break
            earliest = min(by_time.keys())

        ordered = [by_time[k] for k in sorted(by_time.keys())]
        return ordered[-total_bars:] if len(ordered) > total_bars else ordered

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="dragonfly-live-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            self._task = None

    def wake(self) -> None:
        """Immediately wake the loop (e.g. right when user flips ON in UI)."""
        self._wake_event.set()

    def status_dict(self, symbol: str | None = None) -> dict[str, Any]:
        active_sym = self.ctx.store.get_live_prediction_symbol(self.ctx.settings.symbol)
        query_sym = (symbol or active_sym).upper()
        recent = self.ctx.store.list_dragonfly_predictions(instrument=query_sym, limit=25)
        return {
            "enabled": self.ctx.store.is_live_prediction_enabled(),
            "auto_trade_enabled": self.ctx.store.is_auto_trade_enabled(),
            "trading_mode": self.ctx.store.get_trading_mode(),
            "auto_trades_placed": self.auto_trades_placed,
            "last_auto_trade": self.last_auto_trade,
            "symbol": active_sym,
            "running_task": self._task is not None and not self._task.done(),
            "poll_seconds": self.poll_seconds,
            "runs_count": self.runs_count,
            "last_run_at": self.last_run_at,
            "last_candle_time": self.last_candle_time.get(query_sym),
            "last_error": self.last_error,
            "skipped_invalid_positions": list(self.skipped_invalid_positions.values()),
            "latest_prediction": self.latest_payload if (self.latest_payload or {}).get("instrument") == query_sym else None,
            "recent_predictions": recent,
        }

    def _record_skipped_invalid_position(self, raw_pos: dict[str, Any], *, source: str) -> None:
        """Surface any skipped invalid-direction position in status_dict() and logs so it cannot hide silently."""
        pid = str(raw_pos.get("position_id") or raw_pos.get("id") or "unknown")
        self.skipped_invalid_positions[pid] = {
            "position_id": pid,
            "instrument": str(raw_pos.get("instrument") or "").upper(),
            "direction": raw_pos.get("direction"),
            "side": raw_pos.get("side"),
            "source": source,
            "detected_at": utc_now().isoformat(),
        }

    @staticmethod
    def _parse_position_direction(raw_pos: dict[str, Any]) -> SignalDirection | None:
        """Strictly parse Exness position 'direction' (or 'side'). Never guess or default to BUY."""
        raw_val = raw_pos.get("direction")
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            raw_val = raw_pos.get("side")
        if isinstance(raw_val, str):
            norm = raw_val.strip().upper()
            if norm == "BUY":
                return SignalDirection.BUY
            if norm == "SELL":
                return SignalDirection.SELL
        pid = raw_pos.get("position_id") or raw_pos.get("id") or "unknown"
        logger.error(
            "Skipping Exness position %s due to missing or unrecognized direction/side (direction=%r, side=%r).",
            pid,
            raw_pos.get("direction"),
            raw_pos.get("side"),
        )
        return None

    @staticmethod
    def _parse_open_positions(snap: dict[str, Any] | None, fallback_sym: str) -> list[Position]:
        """Convert Exness snapshot['positions'] into domain Position objects for RiskManager."""
        raw_positions = (snap or {}).get("positions") or []
        parsed: list[Position] = []
        for idx, p in enumerate(raw_positions):
            if not isinstance(p, dict):
                continue
            direction = DragonflyLiveLoop._parse_position_direction(p)
            if direction is None:
                continue
            try:
                entry_px = float(p.get("open_price") or p.get("price") or 1.0)
                sl_px = float(p.get("stop_loss_price") or 0.0)
                lots = float(p.get("volume") or 0.01)
            except (TypeError, ValueError):
                entry_px, sl_px, lots = 1.0, 0.0, 0.01
            parsed.append(
                Position(
                    id=str(p.get("position_id") or p.get("id") or f"exn-{idx}"),
                    signal_id=f"exn-open-{p.get('position_id') or idx}",
                    instrument=str(p.get("instrument") or fallback_sym).upper(),
                    direction=direction,
                    lots=lots,
                    entry_price=entry_px,
                    stop_loss=sl_px,
                )
            )
        return parsed

    async def _fetch_verified_live_quote(
        self,
        adapter: Any,
        sym: str,
        *,
        now: datetime | None = None,
    ) -> tuple[Tick | None, str | None]:
        """Acquire and strictly validate a current broker bid/ask quote with its original event timestamp.

        Never falls back to closed candles, never replaces a missing ask with bid, and never stamps
        old prices with `utc_now()`.
        """
        if not hasattr(adapter, "get_current_quote"):
            return None, "No verified live broker quote source available on adapter — order blocked."
        try:
            raw_quote = await adapter.get_current_quote(sym)
        except Exception as exc:
            return None, f"Failed to fetch live broker quote: {exc}"

        if raw_quote is None:
            return None, f"No verified live broker bid/ask quote available for {sym} — order blocked."

        check_now = (now or utc_now()).astimezone(timezone.utc)
        if isinstance(raw_quote, dict):
            if "bid" not in raw_quote or raw_quote["bid"] is None:
                return None, "Missing bid in broker quote — order blocked."
            if "ask" not in raw_quote or raw_quote["ask"] is None:
                return None, "Missing ask in broker quote — refusing to substitute bid."
            if "timestamp" not in raw_quote or raw_quote["timestamp"] is None:
                return None, "Missing original event timestamp in broker quote — refusing to stamp utc_now()."
            parsed_ts = _parse_iso_utc_timestamp(raw_quote["timestamp"])
            if parsed_ts is None:
                return None, f"Invalid broker quote timestamp ({raw_quote['timestamp']!r})."
            try:
                bid_val = raw_quote["bid"]
                ask_val = raw_quote["ask"]
                if isinstance(bid_val, bool) or isinstance(ask_val, bool):
                    return None, f"Non-numeric boolean quote price (bid={bid_val!r}, ask={ask_val!r})."
                tick = Tick(
                    instrument=str(raw_quote.get("instrument") or ""),
                    bid=float(bid_val),
                    ask=float(ask_val),
                    timestamp=parsed_ts,
                )
            except (TypeError, ValueError) as exc:
                return None, f"Malformed broker quote payload: {exc}"
        elif isinstance(raw_quote, Tick):
            tick = raw_quote
        else:
            return None, f"Unsupported broker quote type ({type(raw_quote).__name__})."

        ok, reason = RiskManager.validate_quote(
            tick,
            expected_instrument=sym,
            now=check_now,
            max_age_seconds=self.max_quote_age_seconds,
            max_future_seconds=self.max_quote_future_seconds,
        )
        if not ok:
            return None, reason
        return tick, None

    def _log_blocked_auto_trade(
        self,
        *,
        sym: str,
        signal_id: str | None,
        direction: str | None,
        reason: str,
        status: str = "BLOCKED",
        enabled: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "enabled": enabled,
            "status": status,
            "reason": reason,
        }
        if signal_id is not None:
            result["signal_id"] = signal_id
        if direction is not None:
            result["direction"] = direction
        if extra:
            result.update(extra)
        self.ctx.store.log_decision(
            DecisionRecord(
                stage="auto_trade",
                signal_id=signal_id,
                instrument=sym,
                outcome=f"AUTO_TRADE_{status}",
                reason=reason,
                metadata=result,
            )
        )
        return result

    async def _maybe_execute_demo_auto_trade(
        self,
        *,
        adapter,
        sym: str,
        spec,
        closed_candles,
        report,
        advice,
        snap: dict[str, Any] | None,
        acct_balance: float | None = None,
        h1_candles: list[dict[str, Any]] | None = None,
        snap_fetched_at: datetime | None = None,
        snap_error: str | None = None,
    ) -> dict[str, Any]:
        """Execute an approved Dragonfly strike on Exness DEMO only when Auto-Trade is YES.

        Safety invariants:
          - Closed candles are for signal generation only; never builds order quotes from candles.
          - Never substitutes `paper_initial_balance` for missing/invalid broker snapshot balances.
          - Requires a verified live broker bid/ask quote and valid fresh broker snapshot.
          - Immediately before submission, rechecks Auto-Trade, kill switch, verified demo account
            identity, fresh snapshot, fresh quote, risk approval, and atomic duplicate prevention.
        """
        _ = (closed_candles, acct_balance)  # closed candles are signals-only; balance must come from validated snapshot

        if self.ctx.store.is_kill_switch_active():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=getattr(report.signal, "signal_id", None),
                direction=getattr(report.signal.direction, "value", None),
                reason="Kill Switch is active — new orders are blocked.",
                status="BLOCKED",
                enabled=False,
            )

        if not self.ctx.store.is_auto_trade_enabled():
            return {"enabled": False, "status": "DISABLED", "reason": "Auto-Trade toggle is set to NO."}

        sig = report.signal
        if sig.direction == SignalDirection.NO_TRADE:
            return {"enabled": True, "status": "STANDBY", "reason": "No strike signal (PERCH)."}

        if self.ctx.store.has_processed_signal(sig.signal_id):
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Duplicate signal blocked: '{sig.signal_id}' already processed.",
                status="SKIPPED",
            )

        # 1. Validate broker snapshot (balance, equity, explicit positions list, freshness)
        initial_snap = validate_broker_snapshot(
            snap,
            fetched_at=snap_fetched_at,
            fallback_sym=sym,
            max_age_seconds=self.max_snapshot_age_seconds,
            max_future_seconds=self.max_quote_future_seconds,
            snap_error=snap_error,
        )
        if not initial_snap.valid_for_entry or initial_snap.balance is None:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=initial_snap.reason,
                status="BLOCKED",
            )

        # 2. Acquire & validate a current broker bid/ask quote with its original event timestamp
        live_tick, quote_err = await self._fetch_verified_live_quote(adapter, sym)
        if live_tick is None:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=quote_err or "No verified live broker quote available — order blocked.",
                status="BLOCKED",
            )

        # Symbol-aware spread guard: Gold uses exact .env points; BTC uses ATR-proportional ceiling
        spread_cap = (
            self.ctx.settings.max_spread_points
            if "XAU" in sym
            else max(self.ctx.settings.max_spread_points, round(float(report.atr_14) * 0.65, 2))
        )
        trading_mode = "ADAPTIVE_SNIPER"
        entry_tier = str(getattr(report, "entry_tier", "SNIPER_STRIKE") or "SNIPER_STRIKE")
        mastery_info = getattr(report, "pattern_mastery", None) or {}
        eff_advice = advice
        if mastery_info and mastery_info.get("risk_pct") is not None:
            m_risk = float(mastery_info["risk_pct"])
            if m_risk <= 0.0:
                return self._log_blocked_auto_trade(
                    sym=sym,
                    signal_id=sig.signal_id,
                    direction=sig.direction.value,
                    reason=mastery_info.get("reason", "Pattern auto-muted by Mastery Engine."),
                    status="SKIPPED",
                )
            adv_risk = float(getattr(advice, "recommended_risk_pct", None) or self.ctx.settings.risk_per_trade_pct)
            if entry_tier == "LEARNING_PROBE":
                blended_risk = min(0.50, m_risk, adv_risk)
            else:
                blended_risk = (
                    min(max(adv_risk, m_risk), self.ctx.settings.max_risk_per_trade_pct)
                    if m_risk >= 1.0
                    else min(adv_risk, m_risk)
                )
            eff_advice = advice.model_copy(update={"recommended_risk_pct": round(blended_risk, 2)})

        rm = RiskManager(
            risk_per_trade_pct=self.ctx.settings.risk_per_trade_pct,
            min_risk_per_trade_pct=min(self.ctx.settings.min_risk_per_trade_pct, 0.25),
            max_risk_per_trade_pct=self.ctx.settings.max_risk_per_trade_pct,
            max_daily_loss_pct=self.ctx.settings.max_daily_loss_pct,
            max_open_trades=self.ctx.settings.max_open_trades,
            max_spread_points=spread_cap,
            max_quote_age_seconds=self.max_quote_age_seconds,
            max_quote_future_seconds=self.max_quote_future_seconds,
        )

        evaluation = rm.evaluate_signal(
            sig,
            balance=initial_snap.balance,
            daily_realized_pnl=self.ctx.store.get_daily_realized_pnl(),
            open_positions=initial_snap.open_positions,
            current_tick=live_tick,
            spec=spec,
            kill_switch_active=self.ctx.store.is_kill_switch_active(),
            latest_advice=eff_advice,
            signal_already_processed=self.ctx.store.has_processed_signal(sig.signal_id),
        )

        if not evaluation.approved:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=evaluation.reason,
                status="BLOCKED",
                extra={
                    "effective_risk_pct": evaluation.effective_risk_pct,
                    "advice_status": evaluation.advice_status,
                },
            )

        # ======================================================================
        # IMMEDIATE PRE-SUBMISSION RECHECK GATE (earlier approval NEVER overrides a later stop!)
        # ======================================================================
        if self.ctx.store.is_kill_switch_active():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Kill Switch activated before order submission — order blocked.",
                status="BLOCKED",
                enabled=False,
            )
        if not self.ctx.store.is_auto_trade_enabled():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Auto-Trade was disabled before order submission.",
                status="BLOCKED",
                enabled=False,
            )

        # Re-verify literal demo boolean + matching configured account_id directly with broker
        if not hasattr(adapter, "verify_demo_account"):
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Broker adapter lacks verify_demo_account() — refusing unverified order submission.",
                status="BLOCKED",
            )
        try:
            await adapter.verify_demo_account(force_refresh=True)
        except Exception as exc:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Pre-submission demo account verification failed: {exc}",
                status="BLOCKED",
            )

        # Re-check Kill Switch & Auto-Trade after async account check (Kill Switch takes precedence)
        if self.ctx.store.is_kill_switch_active():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Kill Switch activated before order submission — order blocked.",
                status="BLOCKED",
                enabled=False,
            )
        if not self.ctx.store.is_auto_trade_enabled():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Auto-Trade was disabled before order submission.",
                status="BLOCKED",
                enabled=False,
            )

        # Re-fetch & re-validate fresh broker snapshot right before submission
        try:
            fresh_snap_raw = await adapter.get_trading_snapshot()
            fresh_snap_ts = utc_now()
            fresh_snap_err = None
        except Exception as exc:
            fresh_snap_raw = None
            fresh_snap_ts = None
            fresh_snap_err = str(exc)

        fresh_snap = validate_broker_snapshot(
            fresh_snap_raw,
            fetched_at=fresh_snap_ts,
            fallback_sym=sym,
            max_age_seconds=self.max_snapshot_age_seconds,
            max_future_seconds=self.max_quote_future_seconds,
            snap_error=fresh_snap_err,
        )
        if not fresh_snap.valid_for_entry or fresh_snap.balance is None:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Pre-submission snapshot check failed: {fresh_snap.reason}",
                status="BLOCKED",
            )

        # Re-fetch & re-validate fresh broker quote right before submission
        fresh_tick, fresh_q_err = await self._fetch_verified_live_quote(adapter, sym)
        if fresh_tick is None:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Pre-submission quote check failed: {fresh_q_err}",
                status="BLOCKED",
            )

        # Re-evaluate deterministic risk (recalculating spread, stop distance, and lot size from fresh quote!)
        fresh_eval = rm.evaluate_signal(
            sig,
            balance=fresh_snap.balance,
            daily_realized_pnl=self.ctx.store.get_daily_realized_pnl(),
            open_positions=fresh_snap.open_positions,
            current_tick=fresh_tick,
            spec=spec,
            kill_switch_active=self.ctx.store.is_kill_switch_active(),
            latest_advice=eff_advice,
            signal_already_processed=self.ctx.store.has_processed_signal(sig.signal_id),
        )
        if not fresh_eval.approved:
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Pre-submission risk recheck failed: {fresh_eval.reason}",
                status="BLOCKED",
                extra={
                    "effective_risk_pct": fresh_eval.effective_risk_pct,
                    "advice_status": fresh_eval.advice_status,
                },
            )

        # Final synchronous stop-flag check right after last await (Kill Switch takes precedence)
        if self.ctx.store.is_kill_switch_active():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Kill Switch activated before order submission — order blocked.",
                status="BLOCKED",
                enabled=False,
            )
        if not self.ctx.store.is_auto_trade_enabled():
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason="Auto-Trade was disabled before order submission.",
                status="BLOCKED",
                enabled=False,
            )

        # Mark processed atomically right before network order call to prevent any duplicate order
        if not self.ctx.store.mark_signal_processed(sig.signal_id, sym):
            return self._log_blocked_auto_trade(
                sym=sym,
                signal_id=sig.signal_id,
                direction=sig.direction.value,
                reason=f"Duplicate signal blocked: '{sig.signal_id}' already processed.",
                status="SKIPPED",
            )

        evaluation = fresh_eval
        live_tick = fresh_tick
        snap_balance_at_open = fresh_snap.balance

        try:
            # Part 1: Optional Dynamic Initial TP (OFF in BASELINE_EXIT_CONFIG; uses fixed sig.take_profit)
            adj_probs = report.adjusted_probs or {}
            lead_conf = float(
                adj_probs.get("STRIKE_BUY", 0.0)
                if sig.direction == SignalDirection.BUY
                else adj_probs.get("STRIKE_SELL", 0.0)
            )
            entry_ref = float(live_tick.ask if sig.direction == SignalDirection.BUY else live_tick.bid)
            if self.exit_config.use_dynamic_initial_tp:
                dyn_tp_info = compute_dynamic_initial_tp(
                    direction=sig.direction.value,
                    entry_price=entry_ref,
                    stop_loss=float(sig.stop_loss),
                    atr_14=float(report.atr_14),
                    regime_name=report.regime.regime,
                    confidence=lead_conf,
                    h1_bias=str(getattr(advice, "h1_bias", "neutral")),
                    news_risk=str(getattr(advice, "news_risk", "low")),
                    h1_candles=h1_candles,
                    point_digits=spec.point_digits,
                )
                final_tp = dyn_tp_info.get("take_profit") or sig.take_profit
            else:
                final_tp = sig.take_profit
                risk_dist = abs(entry_ref - float(sig.stop_loss or entry_ref))
                fixed_rr = (
                    round(abs(float(final_tp) - entry_ref) / risk_dist, 2)
                    if final_tp is not None and risk_dist > 1e-9
                    else 0.0
                )
                dyn_tp_info = {
                    "take_profit": final_tp,
                    "target_rr": fixed_rr,
                    "base_rr": fixed_rr,
                    "clamped_by": None,
                    "reason": "Baseline fixed TP (use_dynamic_initial_tp=False).",
                }

            clean_idem = f"auto-{hashlib.sha256(sig.signal_id.encode('utf-8')).hexdigest()[:20]}"
            order_res = await adapter.open_demo_position(
                instrument=sym,
                side=sig.direction.value.lower(),
                volume=evaluation.lot_size,
                stop_loss_price=sig.stop_loss,
                take_profit_price=final_tp,
                idempotency_key=clean_idem,
                wait_for_result=True,
            )
            placed = {
                "enabled": True,
                "status": "PLACED",
                "timestamp": utc_now().isoformat(),
                "signal_id": sig.signal_id,
                "instrument": sym,
                "direction": sig.direction.value,
                "lots": float(evaluation.lot_size),
                "entry_quote": {
                    "bid": live_tick.bid,
                    "ask": live_tick.ask,
                    "spread": round(live_tick.ask - live_tick.bid, 6),
                    "timestamp": live_tick.timestamp.isoformat(),
                },
                "risk_pct": evaluation.effective_risk_pct,
                "risk_amount": evaluation.risk_amount,
                "stop_loss": sig.stop_loss,
                "take_profit": final_tp,
                "dynamic_tp": dyn_tp_info,
                "exness_request": order_res.get("request"),
                "exness_operation": order_res.get("operation"),
                "reason": (
                    f"Auto-placed DEMO {sig.direction.value} {evaluation.lot_size} lots {sym} "
                    f"(risk {evaluation.effective_risk_pct:.2f}% / ${evaluation.risk_amount:.2f}, "
                    f"SL={sig.stop_loss}, Dynamic TP={final_tp} [1:{dyn_tp_info.get('target_rr', 2.0):.2f}])."
                ),
            }
            self.auto_trades_placed += 1
            self.last_auto_trade = placed
            # Fetch real Exness numeric position_id right after open so close & dynamic TP tracking match 1-to-1
            real_pos_id = ""
            try:
                post_snap = await adapter.get_trading_snapshot()
                if isinstance(post_snap, dict) and isinstance(post_snap.get("positions"), list):
                    for p in post_snap["positions"]:
                        if isinstance(p, dict) and str(p.get("instrument", "")).upper() == sym:
                            real_pos_id = str(p.get("position_id") or p.get("id") or "")
                            if real_pos_id:
                                break
            except Exception:
                real_pos_id = ""
            op = order_res.get("operation") or {}
            pos_key = real_pos_id or str(op.get("position_id") or op.get("order_id") or sig.signal_id)
            bp = getattr(report, "active_strategy_blueprint", None) or {}
            self.ctx.store.save_tracked_demo_trade(
                pos_key,
                sym,
                {
                    "position_id": pos_key,
                    "instrument": sym,
                    "regime": report.regime.regime,
                    "setup_archetype": str(bp.get("setup_archetype") or "M5_MOMENTUM"),
                    "trading_mode": trading_mode,
                    "side": sig.direction.value,
                    "entry_price": float(entry_ref),
                    "stop_loss": float(sig.stop_loss or 0.0),
                    "take_profit": float(final_tp or 0.0),
                    "opened_at": utc_now().isoformat(),
                    "max_bars": int(self.exit_config.max_bars),
                    "atr_14": float(report.atr_14),
                    "balance_at_open": float(snap_balance_at_open),
                    "risk_amount": float(evaluation.risk_amount),
                    "partial_tp_taken": False,
                    "breakeven_armed": False,
                    "trailing_stop_price": None,
                    "peak_r": 0.0,
                    "tsdn_features": dict(report.tsdn_features),
                    "tsdn_latent": list(report.tsdn_latent),
                    "h1_bias": str(getattr(advice, "h1_bias", "neutral")),
                    "spotlight_surprise": float(report.spotlight_surprise),
                },
            )
            self.ctx.store.add_activity_event(
                instrument=sym,
                phase="AUTO_TRADE",
                title=f"Auto-Placed DEMO {sig.direction.value} ({evaluation.lot_size} lots · TP 1:{dyn_tp_info.get('target_rr', 2.0):.2f})",
                detail=f"{placed['reason']} {dyn_tp_info.get('reason', '')}",
                status="success",
                meta={"signal_id": sig.signal_id, "lots": float(evaluation.lot_size), "dynamic_tp": dyn_tp_info},
            )
            self.ctx.store.log_decision(
                DecisionRecord(
                    stage="auto_trade",
                    signal_id=sig.signal_id,
                    instrument=sym,
                    outcome="AUTO_TRADE_PLACED",
                    reason=placed["reason"],
                    metadata=placed,
                )
            )
            logger.info(placed["reason"])
            return placed
        except Exception as exc:
            err_res = {
                "enabled": True,
                "status": "ERROR",
                "signal_id": sig.signal_id,
                "direction": sig.direction.value,
                "reason": f"Exness Demo auto-order failed: {exc}",
            }
            self.ctx.store.log_decision(
                DecisionRecord(
                    stage="auto_trade",
                    signal_id=sig.signal_id,
                    instrument=sym,
                    outcome="AUTO_TRADE_ERROR",
                    reason=err_res["reason"],
                    metadata=err_res,
                )
            )
            logger.warning("Auto-trade Exness order error (%s): %s", sym, exc)
            return err_res

    async def _reconcile_closed_demo_trades(
        self,
        *,
        sym: str,
        snap: dict[str, Any] | None,
        closed_candles,
        snap_fetched_at: datetime | None = None,
    ) -> None:
        """Automatically track open Exness Demo trades & run SL Autopsy the instant any trade hits Stop Loss.

        Never treats an unavailable, stale, missing-positions, or malformed snapshot as proof
        that a tracked position closed, and never falls back to `paper_initial_balance`.
        """
        validated = validate_broker_snapshot(
            snap,
            fetched_at=snap_fetched_at,
            fallback_sym=sym,
            max_age_seconds=self.max_snapshot_age_seconds,
            max_future_seconds=self.max_quote_future_seconds,
        )
        if not validated.positions_list_valid:
            logger.warning(
                "Skipping demo position reconciliation for %s: %s",
                sym,
                validated.reason,
            )
            return

        # 1. Auto-register any open Exness Demo position for this symbol (even manually opened trades!)
        live_positions = [
            p for p in validated.raw_positions
            if str(p.get("instrument", "")).upper() == sym
        ]
        tracked_list = self.ctx.store.list_tracked_demo_trades(sym)
        tracked_by_id = {str(t["position_id"]): t for t in tracked_list}

        live_bal = float(validated.balance) if validated.balance_equity_valid and validated.balance is not None else 0.0

        open_ids: set[str] = set()
        for p in live_positions:
            pid = str(p.get("position_id") or p.get("id") or "")
            if not pid:
                continue
            open_ids.add(pid)
            if pid not in tracked_by_id:
                last_rep = self.ctx.dragonfly.last_report
                latest_adv = self.ctx.store.get_latest_advice(sym)
                parsed_dir = self._parse_position_direction(p)
                if parsed_dir is None:
                    self._record_skipped_invalid_position(p, source="reconcile_open")
                    continue
                parsed_side = parsed_dir.value
                self.ctx.store.save_tracked_demo_trade(
                    pid,
                    sym,
                    {
                        "position_id": pid,
                        "instrument": sym,
                        "regime": last_rep.regime.regime if (last_rep and last_rep.instrument == sym) else "TIGHT_SCALP",
                        "side": parsed_side,
                        "entry_price": float(p.get("open_price") or p.get("price") or closed_candles[-1].close),
                        "stop_loss": float(p.get("stop_loss_price") or 0.0),
                        "take_profit": float(p.get("take_profit_price") or 0.0),
                        "balance_at_open": live_bal,
                        "tsdn_features": dict(last_rep.tsdn_features) if (last_rep and last_rep.instrument == sym) else {},
                        "tsdn_latent": list(last_rep.tsdn_latent) if (last_rep and last_rep.instrument == sym) else [0.0] * 16,
                        "h1_bias": latest_adv.h1_bias if latest_adv else "neutral",
                        "spotlight_surprise": float(last_rep.spotlight_surprise) if (last_rep and last_rep.instrument == sym) else 0.0,
                    },
                )

        # 2. Any tracked position missing from live Exness positions has closed -> grade TP vs SL automatically!
        closed_items = [t for pid, t in tracked_by_id.items() if pid not in open_ids]
        if not closed_items:
            return

        live_bal_now = live_bal
        recent_bars = closed_candles[-8:]
        post_dicts = [
            {"open": c.open, "high": c.high, "low": c.low, "close": c.close}
            for c in recent_bars
        ]

        for info in closed_items:
            pid_closed = str(info["position_id"])
            self.ctx.store.delete_tracked_demo_trade(pid_closed)
            parsed_closed_dir = self._parse_position_direction(info)
            if parsed_closed_dir is None:
                self._record_skipped_invalid_position(info, source="reconcile_close")
                self.ctx.store.log_decision(
                    DecisionRecord(
                        stage="reconcile_close",
                        instrument=sym,
                        outcome="SKIPPED_INVALID_DIRECTION",
                        reason=f"Removed closed tracked position #{pid_closed} with missing/invalid side ({info.get('side')!r}).",
                        metadata={"position_id": pid_closed, "side": info.get("side")},
                    )
                )
                continue
            side = parsed_closed_dir.value
            entry_px = float(info["entry_price"])
            sl_px = float(info["stop_loss"])
            tp_px = float(info["take_profit"])
            bal_open = float(info.get("balance_at_open") or 0.0)
            risk_amt = float(info.get("risk_amount") or 0.0)
            last_close = float(recent_bars[-1].close) if recent_bars else entry_px

            # Ground-truth P&L from actual Exness account balance change ONLY when both open & close
            # came from real Exness snapshots and the resulting R is physically plausible (|R| <= 6.0)
            realized_usd = round(live_bal_now - bal_open, 2) if (bal_open > 0 and live_bal_now > 0) else 0.0
            cand_r = (realized_usd / risk_amt) if risk_amt > 0 else (1.0 if realized_usd > 0 else -1.0)
            if bal_open > 0 and live_bal_now > 0 and abs(realized_usd) >= 0.05 and abs(cand_r) <= 6.0:
                outcome = "TP_HIT" if realized_usd > 0 else "SL_HIT"
                pnl_r = round(cand_r, 2)
                exit_px = tp_px if (outcome == "TP_HIT" and tp_px > 0) else (sl_px if (outcome == "SL_HIT" and sl_px > 0) else last_close)
            else:
                hit_sl = False
                hit_tp = False
                if side == "BUY":
                    hit_sl = sl_px > 0 and any(float(c.low) <= sl_px for c in recent_bars)
                    hit_tp = tp_px > 0 and any(float(c.high) >= tp_px for c in recent_bars)
                else:
                    hit_sl = sl_px > 0 and any(float(c.high) >= sl_px for c in recent_bars)
                    hit_tp = tp_px > 0 and any(float(c.low) <= tp_px for c in recent_bars)

                if hit_sl and not hit_tp:
                    outcome, exit_px, pnl_r = "SL_HIT", sl_px, -1.0
                elif hit_tp and not hit_sl:
                    risk_d = max(abs(entry_px - sl_px), 1e-6)
                    outcome, exit_px, pnl_r = "TP_HIT", tp_px, round(abs(tp_px - entry_px) / risk_d, 2)
                else:
                    risk_d = max(abs(entry_px - sl_px), 1e-6) if sl_px > 0 else max(abs(last_close - entry_px), 1e-6)
                    signed = (last_close - entry_px) if side == "BUY" else (entry_px - last_close)
                    pnl_r = round(signed / risk_d, 2)
                    outcome = "TP_HIT" if pnl_r >= 0 else "SL_HIT"
                    exit_px = last_close

            self.ctx.memory.record_experience(
                instrument=sym,
                regime=info["regime"],
                side=side,
                outcome=outcome,
                pnl_r=pnl_r,
                realized_pnl=realized_usd,
                entry_price=entry_px,
                exit_price=exit_px,
                tsdn_vector=info.get("tsdn_latent") or [0.0] * 16,
                raw_features=list((info.get("tsdn_features") or {}).values()),
                source="live_trade",
                weight=1.0,
                notes=f"Auto-detected Exness Demo close ({outcome}, ${realized_usd:+.2f}, R={pnl_r:+.2f})",
            )

            archetype = str(info.get("setup_archetype") or "M5_MOMENTUM")
            mastery_upd = self.ctx.pattern_mastery.record_trade_outcome(
                instrument=sym,
                archetype=archetype,
                regime=info["regime"],
                side=side,
                outcome=outcome,
                pnl_r=pnl_r,
                is_shadow=False,
            )

            if outcome == "SL_HIT":
                await asyncio.to_thread(
                    run_sl_autopsy,
                    self.ctx.store,
                    instrument=sym,
                    regime=info["regime"],
                    side=side,
                    entry_price=entry_px,
                    sl_price=sl_px or exit_px,
                    pnl_r=pnl_r,
                    tsdn_features=info.get("tsdn_features"),
                    tsdn_vector=info.get("tsdn_latent"),
                    h1_bias=info.get("h1_bias", "neutral"),
                    spotlight_surprise=float(info.get("spotlight_surprise", 0.0)),
                    post_sl_candles=post_dicts,
                )
                self.ctx.store.add_activity_event(
                    instrument=sym,
                    phase="PATTERN_MASTERY",
                    title=f"Pattern {archetype}/{side} Score -> {mastery_upd['score']:.0f}/100 ({mastery_upd['tier']})",
                    detail=(
                        f"SL hit ({pnl_r:+.2f}R). Next trade risk scaled to {mastery_upd['risk_pct']:.2f}% "
                        f"({'AUTO-MUTED until shadow recovery!' if mastery_upd['auto_muted'] else '10m SL learning cooldown armed'})."
                    ),
                    status="warning",
                )
            else:
                self.ctx.store.add_activity_event(
                    instrument=sym,
                    phase="TP_LEARNED",
                    title=f"DEMO {side} Hit TP (+{pnl_r:.2f}R) · Score {mastery_upd['score']:.0f}/100 ({mastery_upd['tier']})",
                    detail=(
                        f"Closed in profit ({entry_px} -> {exit_px}). Pattern {archetype}/{side} strengthened: "
                        f"next risk tier = {mastery_upd['risk_pct']:.2f}%, confidence boost active."
                    ),
                    status="success",
                )

            # Automatic Online ML Specialist Reinforcement every 5 closed live trades (disabled during research)
            if self.ctx.settings.online_reinforce_enabled:
                mem_stats = self.ctx.memory.get_summary_stats(sym)
                live_total = int(mem_stats.get("live_experiences", 0))
                if live_total > 0 and live_total % 5 == 0:
                    try:
                        reinf = await asyncio.to_thread(
                            online_reinforce_specialists,
                            symbol=sym,
                            memory=self.ctx.memory,
                            model_dir=self.ctx.dragonfly.model_dir,
                        )
                        if reinf.get("accepted"):
                            self.ctx.dragonfly.reload_model(sym)
                            self.ctx.store.increment_online_reinforce_count()
                        self.ctx.store.add_activity_event(
                            instrument=sym,
                            phase="ONLINE_ML",
                            title=f"Online ML Reinforcement ({sym}): {reinf.get('status')}",
                            detail=(
                                f"Adapted LightGBM BUY/SELL Specialists from {reinf.get('live_samples_used', 0)} live/graded "
                                f"trades (TP={reinf.get('tp_samples', 0)}, SL={reinf.get('sl_samples', 0)})."
                            ),
                            status="success" if reinf.get("accepted") else "info",
                        )
                    except Exception as exc:
                        logger.warning("Online specialist reinforcement skipped for %s: %s", sym, exc)

    async def run_one_live_cycle(self, symbol: str, force: bool = False) -> dict[str, Any] | None:
        """Pull live Exness M1 + H1 candles, evaluate ML + Gemini Brain, and optionally auto-trade Demo."""
        if not self.ctx.settings.exness_configured:
            self.last_error = "Exness API credentials are not configured in .env."
            return None

        sym = symbol.strip().upper()
        adapter = self.ctx.get_exness_adapter()
        spec = await adapter.get_instrument_spec(sym)
        # Fetch 2,000 M1 bars (2 paginated Exness calls) for exact feature warmup parity with training
        candles = await self._fetch_recent_m1_candles(adapter, sym, total_bars=LIVE_PARITY_MIN_BARS)
        closed = [c for c in candles if c.is_closed]
        if not closed:
            return None

        latest_bar_iso = closed[-1].open_time.isoformat()
        if not force and self.last_candle_time.get(sym) == latest_bar_iso:
            return None

        # Fetch 1-Hour (H1) higher-timeframe bars + live Demo capital & open positions
        # NEVER fall back to paper_initial_balance for live/demo execution!
        h1_dicts: list[dict[str, Any]] = []
        acct_balance: float | None = None
        acct_equity: float | None = None
        snap: dict[str, Any] | None = None
        snap_fetched_at: datetime | None = None
        snap_error: str | None = None
        try:
            h1_candles = await adapter.get_candles(sym, self.ctx.settings.htf_timeframe, count=60)
            h1_dicts = [
                {
                    "open_time": c.open_time.isoformat(),
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                }
                for c in h1_candles
                if c.is_closed
            ]
        except Exception as exc:
            logger.debug("H1 candle fetch skipped (%s): %s", sym, exc)

        try:
            snap = await adapter.get_trading_snapshot()
            snap_fetched_at = utc_now()
            validated_snap = validate_broker_snapshot(
                snap,
                fetched_at=snap_fetched_at,
                fallback_sym=sym,
                max_age_seconds=self.max_snapshot_age_seconds,
                max_future_seconds=self.max_quote_future_seconds,
            )
            if validated_snap.balance_equity_valid:
                acct_balance = validated_snap.balance
                acct_equity = validated_snap.equity
        except Exception as exc:
            snap_error = str(exc)
            logger.debug("Demo snapshot fetch skipped: %s", exc)

        # Reconcile any tracked Exness Demo positions that closed (never closes on unavailable/malformed snapshot)
        await self._reconcile_closed_demo_trades(
            sym=sym,
            snap=snap,
            closed_candles=closed,
            snap_fetched_at=snap_fetched_at,
        )

        report = self.ctx.dragonfly.evaluate_detailed(closed, spec)
        bp = report.active_strategy_blueprint or {}
        self.ctx.store.add_activity_event(
            instrument=sym,
            phase="STRATEGY_BUILT",
            title=f"Live Strategy: {bp.get('strategy_name', report.regime.regime)}",
            detail=(
                f"M1 bar {latest_bar_iso[11:16]} UTC analyzed (64-bar Causal Transformer + Kalman). "
                f"Regime={report.regime.regime} | TP={bp.get('tp_atr_mult', report.regime.tp_atr_mult)}x / "
                f"SL={bp.get('sl_atr_mult', report.regime.sl_atr_mult)}x ATR | "
                f"Lead={bp.get('lead_direction', 'BUY')} ({bp.get('lead_confidence', 0):.2f} vs thr {bp.get('strike_threshold', 0.55):.2f}) | "
                f"SL Lessons active: {bp.get('active_sl_lessons', 0)}."
            ),
            status="warning" if bp.get("sl_guard_blocked") else "info",
            meta=bp,
        )
        if report.counterfactuals_evaluated > 0:
            self.ctx.store.add_activity_event(
                instrument=sym,
                phase="SHADOW_TEST",
                title=f"Graded {report.counterfactuals_evaluated} Live Shadow Strategy Test(s)",
                detail=f"Virtual setups tested against real Exness Bid/Ask candles and fed back into Experience Memory.",
                status="success",
            )

        payload: dict[str, Any] = report.to_dict()
        advice = await asyncio.to_thread(
            self.ctx.advisor.run_once,
            instrument=sym,
            timeframe="M1",
            recent_closes=[c.close for c in closed[-20:]],
            h1_candles=h1_dicts,
            account_balance=acct_balance,
            account_equity=acct_equity,
            dragonfly_candidate={
                "direction": report.signal.direction.value,
                "regime": {"name": report.regime.regime},
                "adjusted_probs": report.adjusted_probs,
                "spotlight_surprise": report.spotlight_surprise,
                "tsdn_features": report.tsdn_features,
                "experience_adjustment": report.experience_adjustment,
            },
        )
        trace = self.ctx.advisor.get_last_trace(sym)
        debate = next((s for s in trace if s.get("agent") == "bull_bear_debate"), None)
        debate_txt = (
            f" | Bull {debate.get('bull_score', 50)}% vs Bear {debate.get('bear_score', 50)}% ({debate.get('winner', 'CONTESTED')})"
            if debate
            else ""
        )
        self.ctx.store.add_activity_event(
            instrument=sym,
            phase="GEMINI_BRAIN",
            title=f"Gemini 7-Node Verdict: {advice.action.value} (H1 {advice.h1_bias.upper()} · Risk {advice.recommended_risk_pct or 1.0:.2f}%)",
            detail=f"News={advice.news_risk.upper()}{debate_txt} | Signal={report.signal.direction.value} — {report.signal.reason}",
            status="error" if advice.action.value == "BLOCK" else ("warning" if advice.action.value == "REDUCE" else "success"),
        )
        payload["langgraph_brain"] = {
            "advice": advice.model_dump(mode="json"),
            "step_trace": trace,
        }

        # Optional Demo Auto-Trade execution (strictly gated by YES/NO toggle + Risk Spine + pre-submit recheck)
        payload["auto_trade"] = await self._maybe_execute_demo_auto_trade(
            adapter=adapter,
            sym=sym,
            spec=spec,
            closed_candles=closed,
            report=report,
            advice=advice,
            snap=snap,
            acct_balance=acct_balance,
            h1_candles=h1_dicts,
            snap_fetched_at=snap_fetched_at,
            snap_error=snap_error,
        )

        self.ctx.store.save_dragonfly_prediction(payload)
        self.ctx.store.log_decision(
            DecisionRecord(
                stage="live_prediction",
                signal_id=report.signal.signal_id,
                instrument=sym,
                outcome=report.signal.direction.value,
                reason=report.signal.reason,
                metadata={
                    "regime": report.regime.regime,
                    "adjusted_probs": report.adjusted_probs,
                    "brain_action": advice.action.value,
                    "auto_trade_status": payload["auto_trade"].get("status"),
                },
            )
        )

        self.last_candle_time[sym] = latest_bar_iso
        self.last_run_at = utc_now().isoformat()
        self.runs_count += 1
        self.last_error = None
        self.latest_payload = payload
        return payload

    async def _manage_open_demo_profits(self, sym: str) -> None:
        """Part 2 Live Profit Manager: runs every 15s on open Exness Demo trades.

        Kept separate from new-entry blocking (Auto-Trade OFF / Kill Switch ON block new entries
        without disabling risk-reducing protective management of already-open tracked positions).
        """
        if not self.ctx.settings.exness_configured or not self.protective_management_enabled:
            return
        tracked = self.ctx.store.list_tracked_demo_trades(sym)
        if not tracked:
            return

        adapter = self.ctx.get_exness_adapter()
        try:
            snap = await adapter.get_trading_snapshot()
            snap_ts = utc_now()
            validated_snap = validate_broker_snapshot(
                snap,
                fetched_at=snap_ts,
                fallback_sym=sym,
                max_age_seconds=self.max_snapshot_age_seconds,
                max_future_seconds=self.max_quote_future_seconds,
            )
            if not validated_snap.positions_list_valid:
                return
            open_pos_map = {
                str(p.get("position_id") or p.get("id") or ""): p
                for p in validated_snap.raw_positions
                if str(p.get("instrument", "")).upper() == sym
            }
            if not open_pos_map:
                return
            spec = await adapter.get_instrument_spec(sym)
            live_tick, quote_err = await self._fetch_verified_live_quote(adapter, sym)
            if live_tick is None:
                logger.debug("Open-trade profit check skipped (%s): %s", sym, quote_err)
                return
            live_bid = float(live_tick.bid)
            live_ask = float(live_tick.ask)
        except Exception as exc:
            logger.debug("Open-trade profit check skipped (%s): %s", sym, exc)
            return

        last_rep = self.ctx.dragonfly.last_report
        live_feats = (last_rep.tsdn_features if (last_rep and last_rep.instrument == sym) else {}) or {}
        k_vel = float(live_feats.get("kalman_velocity", 0.0) or 0.0)
        ha_conv = float(live_feats.get("ha_wick_conviction", 0.0) or 0.0)
        live_atr = float(last_rep.atr_14) if (last_rep and last_rep.instrument == sym and last_rep.atr_14 > 0) else 0.0

        for info in tracked:
            pid = str(info["position_id"])
            pos = open_pos_map.get(pid)
            if not pos:
                continue
            try:
                open_lots = float(pos.get("volume") or 0.0)
            except (TypeError, ValueError):
                continue
            if open_lots <= 0:
                continue

            tracked_dir = self._parse_position_direction(info)
            if tracked_dir is None:
                self._record_skipped_invalid_position(info, source="profit_manager")
                continue
            atr_use = live_atr or float(info.get("atr_14") or 0.0)
            now_utc = utc_now()
            opened_raw = info.get("opened_at") or pos.get("open_time") or pos.get("created_at")
            bars_held = 0
            if isinstance(opened_raw, str) and opened_raw:
                try:
                    opened_dt = datetime.fromisoformat(opened_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
                    bars_held = max(0, int((now_utc - opened_dt).total_seconds() // 60))
                except ValueError:
                    bars_held = 0
            decision = evaluate_open_trade_profit_action(
                side=tracked_dir.value,
                entry_price=float(info.get("entry_price") or 0.0),
                stop_loss=float(info.get("stop_loss") or 0.0),
                take_profit=float(info.get("take_profit") or 0.0),
                open_lots=open_lots,
                live_bid=live_bid,
                live_ask=live_ask,
                atr_14=atr_use,
                volume_min=spec.volume_min,
                volume_step=spec.volume_step,
                partial_tp_taken=bool(info.get("partial_tp_taken", False)),
                breakeven_armed=bool(info.get("breakeven_armed", False)),
                trailing_stop_price=info.get("trailing_stop_price"),
                peak_r=float(info.get("peak_r") or 0.0),
                kalman_velocity=k_vel,
                ha_wick_conviction=ha_conv,
                bars_held=bars_held,
                max_bars=int(info.get("max_bars") or self.exit_config.max_bars),
                bar_time=now_utc,
                exit_config=self.exit_config,
                cost_config=DEFAULT_COST_CONFIG,
            )

            # Persist updated trailing/breakeven/peak state cleanly in SQLite
            updated_info = {
                **info,
                "partial_tp_taken": decision["partial_tp_taken"],
                "breakeven_armed": decision["breakeven_armed"],
                "trailing_stop_price": decision["trailing_stop_price"],
                "peak_r": decision["peak_r"],
            }

            if decision["action"] == "PARTIAL_CLOSE" and decision["close_volume"] > 0:
                try:
                    await adapter.close_demo_position(pid, volume=decision["close_volume"])
                    self.ctx.store.save_tracked_demo_trade(pid, sym, updated_info)
                    self.ctx.store.add_activity_event(
                        instrument=sym,
                        phase="DYNAMIC_TP",
                        title=f"1:1 Partial TP Taken ({decision['close_volume']} lots) + Breakeven Armed",
                        detail=decision["reason"],
                        status="success",
                        meta={"position_id": pid, **decision},
                    )
                    self.ctx.store.log_decision(
                        DecisionRecord(
                            stage="dynamic_tp",
                            instrument=sym,
                            outcome="PARTIAL_TP_1R",
                            reason=decision["reason"],
                            metadata={"position_id": pid, **decision},
                        )
                    )
                    logger.info("DYNAMIC_TP PARTIAL_CLOSE (%s #%s): %s", sym, pid, decision["reason"])
                except Exception as exc:
                    logger.warning("Dynamic partial TP failed (%s #%s): %s", sym, pid, exc)
            elif decision["action"] == "CLOSE_FULL":
                try:
                    await adapter.close_demo_position(pid)
                    self.ctx.store.save_tracked_demo_trade(pid, sym, updated_info)
                    self.ctx.store.add_activity_event(
                        instrument=sym,
                        phase="DYNAMIC_TP",
                        title=f"Dynamic Runner Exit ({decision['exit_tag']} · {decision['current_r']:+.2f}R)",
                        detail=decision["reason"],
                        status="success",
                        meta={"position_id": pid, **decision},
                    )
                    self.ctx.store.log_decision(
                        DecisionRecord(
                            stage="dynamic_tp",
                            instrument=sym,
                            outcome=str(decision["exit_tag"] or "DYNAMIC_CLOSE"),
                            reason=decision["reason"],
                            metadata={"position_id": pid, **decision},
                        )
                    )
                    logger.info("DYNAMIC_TP CLOSE_FULL (%s #%s): %s", sym, pid, decision["reason"])
                except Exception as exc:
                    logger.warning("Dynamic runner close failed (%s #%s): %s", sym, pid, exc)
            else:
                changed = (
                    updated_info["breakeven_armed"] != bool(info.get("breakeven_armed", False))
                    or updated_info["trailing_stop_price"] != info.get("trailing_stop_price")
                    or updated_info["peak_r"] > float(info.get("peak_r") or 0.0) + 0.05
                )
                if changed:
                    self.ctx.store.save_tracked_demo_trade(pid, sym, updated_info)
                if decision.get("exit_tag") == "BREAKEVEN_ARMED":
                    self.ctx.store.add_activity_event(
                        instrument=sym,
                        phase="DYNAMIC_TP",
                        title=f"1:1 Reached — Breakeven Protection Armed (+{decision['current_r']:.2f}R)",
                        detail=decision["reason"],
                        status="success",
                        meta={"position_id": pid, **decision},
                    )

    async def _run_loop(self) -> None:
        logger.info("24/7 DragonflyLiveLoop supervisor started.")
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if self.ctx.store.is_live_prediction_enabled():
                sym = self.ctx.store.get_live_prediction_symbol(self.ctx.settings.symbol)
                try:
                    # Protective position management stays decoupled from new-entry blocks
                    await self._manage_open_demo_profits(sym)
                    if not self.ctx.store.is_kill_switch_active():
                        await self.run_one_live_cycle(sym, force=False)
                except Exception as exc:
                    self.last_error = str(exc)
                    logger.warning("DragonflyLiveLoop cycle error (%s): %s", sym, exc)

            # Sleep until next poll interval OR immediate wake/stop
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                pass
        logger.info("24/7 DragonflyLiveLoop supervisor stopped.")
