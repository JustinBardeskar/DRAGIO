"""Shared dependency container wiring FastAPI routes to trading_engine, ml_dragonfly, and ai_agent."""

from __future__ import annotations

import os

from fastapi import HTTPException

from ai_agent.workflow import AdvisoryService
from backend.live_predictor import DragonflyLiveLoop
from ml_dragonfly.memory import ExperienceMemory
from ml_dragonfly.pattern_mastery import PatternMasteryEngine
from ml_dragonfly.strategy import DragonflyStrategy
from trading_engine.brokers import ExnessDataAdapter, PaperBroker
from trading_engine.config import Settings
from trading_engine.storage import SQLiteStore


class AppContext:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: SQLiteStore | None = None,
        broker: PaperBroker | None = None,
        advisory_service: AdvisoryService | None = None,
        memory: ExperienceMemory | None = None,
        dragonfly: DragonflyStrategy | None = None,
    ) -> None:
        self.settings = settings or Settings()
        # Propagate .env Gemini settings to process env so LangGraph nodes see them cleanly
        if self.settings.gemini_api_key.strip():
            os.environ["GEMINI_API_KEY"] = self.settings.gemini_api_key.strip()
        if self.settings.gemini_model.strip():
            os.environ["GEMINI_MODEL"] = self.settings.gemini_model.strip()

        self.store = store or SQLiteStore(self.settings.sqlite_db_path)
        self.broker = broker or PaperBroker(
            self.store, initial_balance=self.settings.paper_initial_balance
        )
        self.advisor = advisory_service or AdvisoryService(
            self.store,
            advice_expiry_minutes=self.settings.advice_expiry_minutes,
            provider=self.settings.advisory_provider,
            htf_timeframe=self.settings.htf_timeframe,
            news_cache_minutes=self.settings.news_cache_minutes,
            min_risk_pct=self.settings.min_risk_per_trade_pct,
            base_risk_pct=self.settings.risk_per_trade_pct,
            max_risk_pct=self.settings.max_risk_per_trade_pct,
            max_daily_loss_pct=self.settings.max_daily_loss_pct,
        )
        self.memory = memory or ExperienceMemory(self.settings.sqlite_db_path)
        self.pattern_mastery = PatternMasteryEngine(self.store)
        self.dragonfly = dragonfly or DragonflyStrategy(
            memory=self.memory,
            store=self.store,
            pattern_mastery=self.pattern_mastery,
            allow_live_probe_entries=self.settings.allow_live_probe_entries,
        )
        self.live_loop = DragonflyLiveLoop(self, poll_seconds=15.0)
        self._exness_client: ExnessDataAdapter | None = None

    def get_exness_adapter(self) -> ExnessDataAdapter:
        if not self.settings.exness_configured:
            raise HTTPException(
                status_code=400,
                detail="Exness API credentials are not configured in .env.",
            )
        if self._exness_client is None:
            self._exness_client = ExnessDataAdapter(
                api_key=self.settings.exn_api_key,
                private_key_text=self.settings.resolve_exn_private_key(),
                account_id=self.settings.exn_account_id,
                discovery_base_url=self.settings.exn_discovery_base_url,
                user_agent=self.settings.exn_user_agent,
            )
        return self._exness_client

    @staticmethod
    def extract_balance_equity(snapshot: dict | None, fallback: float) -> tuple[float, float]:
        """Extract live Exness balance & equity from snapshot['account_state'] or top-level."""
        if not isinstance(snapshot, dict):
            return fallback, fallback
        acct = snapshot.get("account_state") if isinstance(snapshot.get("account_state"), dict) else snapshot
        try:
            bal = float(acct.get("balance", fallback) or fallback)
        except (TypeError, ValueError):
            bal = fallback
        try:
            eq = float(acct.get("equity", bal) or bal)
        except (TypeError, ValueError):
            eq = bal
        return bal, eq

    async def aclose(self) -> None:
        if self._exness_client is not None:
            await self._exness_client.aclose()
            self._exness_client = None
