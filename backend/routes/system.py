"""System health, status, engine control, kill switch, portfolio, and audit routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.dependencies import AppContext
from trading_engine import __version__
from trading_engine.models import EngineStatus, PositionStatus, utc_now


class KillSwitchRequest(BaseModel):
    active: bool
    reason: str = Field(default="", max_length=250)


def build_system_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(tags=["System, Control & Portfolio"])

    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "time_utc": utc_now().isoformat(),
            "exness_configured": ctx.settings.exness_configured,
            "mode": "paper",
        }

    @router.get("/status")
    def status() -> dict[str, Any]:
        latest_advice = ctx.store.get_latest_advice(ctx.settings.symbol)
        heartbeat = ctx.store.get_engine_heartbeat()
        return {
            "engine_status": ctx.store.get_engine_status().value,
            "engine_last_heartbeat": heartbeat.isoformat() if heartbeat else None,
            "kill_switch_active": ctx.store.is_kill_switch_active(),
            "kill_switch_reason": ctx.store.get_kill_switch_reason(),
            "symbol": ctx.settings.symbol,
            "timeframe": ctx.settings.timeframe,
            "mode": "paper",
            "exness_configured": ctx.settings.exness_configured,
            "balance": ctx.broker.get_balance(),
            "daily_realized_pnl": round(ctx.store.get_daily_realized_pnl(), 2),
            "open_positions_count": len(ctx.broker.get_open_positions()),
            "latest_advice_id": latest_advice.id if latest_advice else None,
            "latest_advice_action": latest_advice.action.value if latest_advice else None,
            "latest_advice_stale": latest_advice.is_stale() if latest_advice else True,
        }

    @router.post("/engine/start")
    def start_engine() -> dict[str, Any]:
        if ctx.store.is_kill_switch_active():
            raise HTTPException(
                status_code=409,
                detail="Cannot start engine while kill switch is active. Clear it first.",
            )
        return {"engine_status": ctx.store.set_engine_status(EngineStatus.RUNNING, reason="Started via API").value}

    @router.post("/engine/stop")
    def stop_engine() -> dict[str, Any]:
        return {"engine_status": ctx.store.set_engine_status(EngineStatus.STOPPED, reason="Stopped via API").value}

    @router.get("/kill-switch")
    def get_kill_switch() -> dict[str, Any]:
        return {"active": ctx.store.is_kill_switch_active(), "reason": ctx.store.get_kill_switch_reason()}

    @router.post("/kill-switch")
    def set_kill_switch(body: KillSwitchRequest) -> dict[str, Any]:
        active = ctx.store.set_kill_switch(body.active, reason=body.reason)
        if active:
            ctx.store.set_engine_status(EngineStatus.STOPPED, reason="Stopped automatically by kill switch")
        return {
            "active": active,
            "reason": ctx.store.get_kill_switch_reason(),
            "engine_status": ctx.store.get_engine_status().value,
        }

    @router.get("/positions")
    def list_positions(include_closed: bool = Query(default=False)) -> dict[str, Any]:
        positions = ctx.store.list_positions(status=None if include_closed else PositionStatus.OPEN)
        return {"count": len(positions), "positions": [p.model_dump(mode="json") for p in positions]}

    @router.get("/trades")
    def list_trades(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        trades = ctx.store.list_trades(limit=limit)
        return {
            "count": len(trades),
            "daily_realized_pnl": round(ctx.store.get_daily_realized_pnl(), 2),
            "trades": [t.model_dump(mode="json") for t in trades],
        }

    @router.get("/decisions")
    def list_decisions(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        decisions = ctx.store.list_decisions(limit=limit)
        return {"count": len(decisions), "decisions": [d.model_dump(mode="json") for d in decisions]}

    return router
