"""Standalone deterministic trading engine with Dragonfly Fast-Abort, LangGraph Brain & Experience Memory."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from datetime import timedelta
from typing import Any

from ai_agent.workflow import AdvisoryService
from ml_dragonfly.memory import ExperienceMemory
from ml_dragonfly.strategy import DragonflySignalReport, DragonflyStrategy
from trading_engine.brokers import (
    ExecutionBroker,
    ExnessDataAdapter,
    MarketDataAdapter,
    PaperBroker,
)
from trading_engine.config import Settings
from trading_engine.models import DecisionRecord, EngineStatus, InstrumentSpec, SignalDirection, utc_now
from trading_engine.risk import RiskManager
from trading_engine.storage import SQLiteStore
from trading_engine.strategy import Strategy, compute_heikin_ashi

logger = logging.getLogger(__name__)


class TradingEngine:
    """Closed-loop M1 execution engine: Live Exness -> DragonflyNet -> LangGraph Brain -> Risk Spine -> Experience Memory."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: SQLiteStore,
        market_data: MarketDataAdapter,
        broker: ExecutionBroker,
        strategy: Strategy,
        risk_manager: RiskManager,
        memory: ExperienceMemory | None = None,
        advisory_service: AdvisoryService | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.market_data = market_data
        self.broker = broker
        self.strategy = strategy
        self.risk_manager = risk_manager
        self.memory = memory
        self.advisory_service = advisory_service
        self._spec_cache: InstrumentSpec | None = None
        # Track open-position Dragonfly context for Fast-Abort & TP/SL Experience Memory feedback
        self._position_context: dict[str, dict[str, Any]] = {}

    async def get_instrument_spec(self) -> InstrumentSpec:
        if self._spec_cache is None:
            self._spec_cache = await self.market_data.get_instrument_spec(self.settings.symbol)
        return self._spec_cache

    def _record_trade_feedback(self, trade, pos_ctx: dict[str, Any] | None) -> None:
        """Feed every closed trade outcome (TP_HIT / SL_HIT / FAST_ABORT) back into Experience Memory."""
        if self.memory is None or not pos_ctx:
            return
        outcome_map = {
            "take_profit": "TP_HIT",
            "stop_loss": "SL_HIT",
            "fast_abort": "FAST_ABORT",
        }
        outcome = outcome_map.get(trade.exit_reason, trade.exit_reason.upper())
        risk_dist = max(abs(trade.entry_price - trade.stop_loss), 1e-6)
        pnl_r = (
            (trade.exit_price - trade.entry_price) / risk_dist
            if trade.direction == SignalDirection.BUY
            else (trade.entry_price - trade.exit_price) / risk_dist
        )
        self.memory.record_experience(
            instrument=trade.instrument,
            regime=str(pos_ctx.get("regime", "TIGHT_SCALP")),
            side=trade.direction.value,
            outcome=outcome,
            pnl_r=pnl_r,
            realized_pnl=trade.realized_pnl,
            entry_price=trade.entry_price,
            exit_price=trade.exit_price,
            tsdn_vector=list(pos_ctx.get("tsdn_latent") or [0.0] * 16),
            raw_features=list(pos_ctx.get("raw_features") or []),
            source="live_trade",
            weight=1.0,
            notes=f"Auto-recorded from closed trade {trade.id} ({outcome})",
        )

    async def step_once(self) -> dict[str, Any]:
        symbol = self.settings.symbol
        self.store.set_engine_heartbeat()

        spec = await self.get_instrument_spec()
        tick = await self.market_data.get_latest_tick(symbol)

        # 1a. Standard SL/TP exit checks at real Bid/Ask prices
        closed_trades = self.broker.evaluate_exits(tick, float(spec.contract_size))

        # 1b. Dragonfly Fast-Abort check: exit early if trade stalls past expected intercept window
        now = utc_now()
        for pos in list(self.broker.get_open_positions()):
            ctx = self._position_context.get(pos.id)
            if ctx and pos.instrument == symbol:
                abort_bars = int(ctx.get("abort_bars", 6))
                if (now - pos.opened_at) >= timedelta(minutes=abort_bars):
                    aborted = self.broker.close_position(
                        pos.id, tick, float(spec.contract_size), reason="fast_abort"
                    )
                    closed_trades.append(aborted)

        for trade in closed_trades:
            pos_ctx = self._position_context.pop(trade.position_id, None)
            self._record_trade_feedback(trade, pos_ctx)
            self.store.log_decision(
                DecisionRecord(
                    stage="exit",
                    signal_id=trade.signal_id,
                    instrument=trade.instrument,
                    outcome=f"CLOSED_{trade.exit_reason.upper()}",
                    reason=f"Closed {trade.direction.value} {trade.lots} lots @ {trade.exit_price} (PnL: {trade.realized_pnl:+.2f})",
                    metadata={"trade_id": trade.id, "realized_pnl": trade.realized_pnl},
                )
            )

        # 2. Fetch live closed M1 candles from Exness
        raw_candles = await self.market_data.get_candles(
            instrument=symbol, timeframe=self.settings.timeframe, count=self.settings.candle_lookback
        )
        closed_candles = [c for c in raw_candles if c.is_closed]
        if not closed_candles:
            self.store.log_decision(
                DecisionRecord(
                    stage="market_data", instrument=symbol, outcome="SKIPPED", reason="No closed candles available."
                )
            )
            return {"status": "no_closed_candles", "closed_trades": len(closed_trades)}

        ha_candles = compute_heikin_ashi(closed_candles)
        tf_guard = self.strategy.ensure_allowed_timeframe(closed_candles, spec)

        df_report: DragonflySignalReport | None = None
        if tf_guard is not None:
            signal_out = tf_guard
        elif isinstance(self.strategy, DragonflyStrategy):
            df_report = self.strategy.evaluate_detailed(closed_candles, spec)
            signal_out = df_report.signal
        else:
            signal_out = self.strategy.evaluate(closed_candles, ha_candles, spec)

        if signal_out.direction == SignalDirection.NO_TRADE:
            self.store.log_decision(
                DecisionRecord(
                    stage="strategy",
                    signal_id=signal_out.signal_id,
                    instrument=symbol,
                    outcome="NO_TRADE",
                    reason=signal_out.reason,
                    metadata={"strategy": self.strategy.name},
                )
            )
            return {"status": "no_trade", "signal_id": signal_out.signal_id, "closed_trades": len(closed_trades)}

        # 3. Invoke LangGraph Logical Brain when available so the AI agent logically approves/reduces/rejects
        latest_advice = self.store.get_latest_advice(symbol)
        if self.advisory_service is not None:
            candidate_brief = (
                {
                    "direction": signal_out.direction.value,
                    "regime": {"name": df_report.regime.regime},
                    "adjusted_probs": df_report.adjusted_probs,
                    "spotlight_surprise": df_report.spotlight_surprise,
                    "tsdn_features": df_report.tsdn_features,
                    "experience_adjustment": df_report.experience_adjustment,
                }
                if df_report is not None
                else {"direction": signal_out.direction.value}
            )
            h1_dicts: list[dict[str, Any]] = []
            try:
                h1_bars = await self.market_data.get_candles(
                    symbol, self.settings.htf_timeframe, count=60
                )
                h1_dicts = [
                    {
                        "open_time": c.open_time.isoformat(),
                        "open": c.open,
                        "high": c.high,
                        "low": c.low,
                        "close": c.close,
                    }
                    for c in h1_bars
                    if c.is_closed
                ]
            except Exception:
                h1_dicts = []
            bal = self.broker.get_balance()
            latest_advice = self.advisory_service.run_once(
                instrument=symbol,
                timeframe=self.settings.timeframe,
                recent_closes=[c.close for c in closed_candles[-20:]],
                h1_candles=h1_dicts,
                account_balance=bal,
                account_equity=bal,
                dragonfly_candidate=candidate_brief,
            )

        # 4. Hard deterministic Risk Spine
        evaluation = self.risk_manager.evaluate_signal(
            signal_out,
            balance=self.broker.get_balance(),
            daily_realized_pnl=self.store.get_daily_realized_pnl(),
            open_positions=self.broker.get_open_positions(),
            current_tick=tick,
            spec=spec,
            kill_switch_active=self.store.is_kill_switch_active(),
            latest_advice=latest_advice,
            signal_already_processed=self.store.has_processed_signal(signal_out.signal_id),
        )
        if not evaluation.approved:
            # Record rejected candidate as a counterfactual so Dragonfly learns from skipped setups too
            if (
                self.memory is not None
                and df_report is not None
                and signal_out.entry_price is not None
                and signal_out.stop_loss is not None
                and signal_out.take_profit is not None
            ):
                self.memory.record_counterfactual(
                    candle_time=signal_out.candle_time,
                    instrument=symbol,
                    regime=df_report.regime.regime,
                    side=signal_out.direction.value,
                    entry_price=signal_out.entry_price,
                    tp_price=signal_out.take_profit,
                    sl_price=signal_out.stop_loss,
                    abort_bars=df_report.expected_abort_bars,
                    skip_reason=f"rejected:{evaluation.advice_status}",
                    tsdn_vector=df_report.tsdn_latent,
                    raw_features=list(df_report.tsdn_features.values()),
                )
            self.store.log_decision(
                DecisionRecord(
                    stage="risk",
                    signal_id=signal_out.signal_id,
                    instrument=symbol,
                    outcome="REJECTED",
                    reason=evaluation.reason,
                    metadata={"advice_status": evaluation.advice_status, "spread": tick.spread},
                )
            )
            return {"status": "rejected", "signal_id": signal_out.signal_id, "reason": evaluation.reason}

        if not self.store.mark_signal_processed(signal_out.signal_id, symbol):
            return {"status": "duplicate_blocked", "signal_id": signal_out.signal_id}

        position = self.broker.open_position(
            signal_id=signal_out.signal_id,
            instrument=symbol,
            direction=signal_out.direction,
            lots=float(evaluation.lot_size),
            stop_loss=float(signal_out.stop_loss),
            take_profit=signal_out.take_profit,
            current_tick=tick,
        )
        if df_report is not None:
            self._position_context[position.id] = {
                "regime": df_report.regime.regime,
                "abort_bars": df_report.expected_abort_bars,
                "tsdn_latent": df_report.tsdn_latent,
                "raw_features": list(df_report.tsdn_features.values()),
            }
        self.store.log_decision(
            DecisionRecord(
                stage="execution",
                signal_id=signal_out.signal_id,
                instrument=symbol,
                outcome="ORDER_FILLED",
                reason=f"Opened {position.direction.value} {position.lots} lots {symbol} @ {position.entry_price}",
                metadata={"position_id": position.id, "risk_amount": evaluation.risk_amount},
            )
        )
        return {"status": "filled", "position_id": position.id, "lots": position.lots, "entry_price": position.entry_price}

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        logger.info("Trading engine loop started for %s (%s)", self.settings.symbol, self.settings.timeframe)
        while not stop_event.is_set():
            if self.store.get_engine_status() == EngineStatus.RUNNING:
                try:
                    logger.info("Engine cycle: %s", await self.step_once())
                except Exception as exc:
                    logger.exception("Engine cycle error: %s", exc)
                    self.store.log_decision(
                        DecisionRecord(stage="engine", instrument=self.settings.symbol, outcome="ERROR", reason=str(exc))
                    )
            else:
                self.store.set_engine_heartbeat()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.settings.engine_poll_seconds)
            except asyncio.TimeoutError:
                pass


async def _cli_main() -> None:
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if not settings.exness_configured:
        logging.error("Exness credentials missing in .env.")
        sys.exit(1)

    store = SQLiteStore(settings.sqlite_db_path)
    memory = ExperienceMemory(settings.sqlite_db_path)
    advisory = AdvisoryService(
        store,
        advice_expiry_minutes=settings.advice_expiry_minutes,
        provider=settings.advisory_provider,
        htf_timeframe=settings.htf_timeframe,
        news_cache_minutes=settings.news_cache_minutes,
        min_risk_pct=settings.min_risk_per_trade_pct,
        base_risk_pct=settings.risk_per_trade_pct,
        max_risk_pct=settings.max_risk_per_trade_pct,
        max_daily_loss_pct=settings.max_daily_loss_pct,
    )
    stop_event = asyncio.Event()
    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, lambda *_: stop_event.set())
            except ValueError:
                pass

    async with ExnessDataAdapter(
        api_key=settings.exn_api_key,
        private_key_text=settings.resolve_exn_private_key(),
        account_id=settings.exn_account_id,
        discovery_base_url=settings.exn_discovery_base_url,
        user_agent=settings.exn_user_agent,
    ) as market_data:
        await market_data.get_limits()
        engine = TradingEngine(
            settings=settings,
            store=store,
            market_data=market_data,
            broker=PaperBroker(store, initial_balance=settings.paper_initial_balance),
            strategy=DragonflyStrategy(memory=memory),
            risk_manager=RiskManager(
                risk_per_trade_pct=settings.risk_per_trade_pct,
                min_risk_per_trade_pct=settings.min_risk_per_trade_pct,
                max_risk_per_trade_pct=settings.max_risk_per_trade_pct,
                max_daily_loss_pct=settings.max_daily_loss_pct,
                max_open_trades=settings.max_open_trades,
                max_spread_points=settings.max_spread_points,
            ),
            memory=memory,
            advisory_service=advisory,
        )
        await engine.run_forever(stop_event)


if __name__ == "__main__":
    asyncio.run(_cli_main())
