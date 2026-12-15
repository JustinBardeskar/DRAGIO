"""Standalone periodic LangGraph advisory worker process."""

from __future__ import annotations

import asyncio
import logging
import signal

from ai_agent.workflow import AdvisoryService
from trading_engine.brokers import ExnessDataAdapter
from trading_engine.config import Settings
from trading_engine.storage import SQLiteStore


async def run_worker() -> None:
    settings = Settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    store = SQLiteStore(settings.sqlite_db_path)
    advisor = AdvisoryService(
        store,
        advice_expiry_minutes=settings.advice_expiry_minutes,
        provider=settings.advisory_provider,
    )

    stop_event = asyncio.Event()

    def _handle_stop(*_: object) -> None:
        stop_event.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_stop)
            except ValueError:
                pass

    logging.info(
        "LangGraph AI Agent worker started (symbol=%s, interval=%.0fs, expiry=%dm)",
        settings.symbol,
        settings.advisory_interval_seconds,
        settings.advice_expiry_minutes,
    )

    while not stop_event.is_set():
        recent_closes: list[float] = []
        if settings.exness_configured:
            try:
                async with ExnessDataAdapter(
                    api_key=settings.exn_api_key,
                    private_key_text=settings.resolve_exn_private_key(),
                    account_id=settings.exn_account_id,
                    discovery_base_url=settings.exn_discovery_base_url,
                    user_agent=settings.exn_user_agent,
                ) as adapter:
                    candles = await adapter.get_candles(
                        settings.symbol, settings.timeframe, count=20
                    )
                    recent_closes = [c.close for c in candles if c.is_closed]
            except Exception as exc:
                logging.warning("Could not fetch recent candles for advisory run: %s", exc)

        advice = advisor.run_once(
            instrument=settings.symbol,
            timeframe=settings.timeframe,
            recent_closes=recent_closes,
        )
        logging.info(
            "LangGraph saved advice #%s: action=%s multiplier=%.2f expires=%s",
            advice.id,
            advice.action.value,
            advice.size_multiplier,
            advice.expires_at.isoformat(),
        )

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=settings.advisory_interval_seconds)
        except asyncio.TimeoutError:
            pass

    logging.info("LangGraph AI Agent worker stopped cleanly.")


if __name__ == "__main__":
    asyncio.run(run_worker())
