"""Exness Trading API routes — live market snapshots and demo-locked test order execution."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.dependencies import AppContext
from trading_engine.brokers import ExnessApiError
from trading_engine.models import DecisionRecord
from trading_engine.strategy import compute_heikin_ashi


class DemoOrderRequest(BaseModel):
    instrument: str = Field(default="XAUUSD", min_length=1, max_length=15)
    side: Literal["buy", "sell"]
    volume: float = Field(default=0.01, gt=0.0, le=50.0)
    stop_loss_price: float | None = Field(default=None, gt=0.0)
    take_profit_price: float | None = Field(default=None, gt=0.0)


class DemoCloseRequest(BaseModel):
    volume: float | None = Field(default=None, gt=0.0)


def build_exness_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(prefix="/exness", tags=["Exness Demo API"])

    @router.get("/test")
    async def test_exness_connection() -> dict[str, Any]:
        adapter = ctx.get_exness_adapter()
        try:
            access_point = await adapter.discover_access_point()
            account = await adapter.get_account_info()
            gold_symbol = await adapter.find_gold_symbol(preferred=ctx.settings.symbol)
            spec = await adapter.get_instrument_spec(gold_symbol) if gold_symbol else None
            candles = (
                await adapter.get_candles(gold_symbol, ctx.settings.timeframe, count=5)
                if gold_symbol
                else []
            )
            return {
                "connected": True,
                "access_point": access_point,
                "account": account.model_dump(mode="json"),
                "gold_symbol": gold_symbol,
                "instrument_spec": spec.model_dump(mode="json") if spec else None,
                "recent_candles_count": len(candles),
                "latest_candle": candles[-1].model_dump(mode="json") if candles else None,
            }
        except (ExnessApiError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.get("/snapshot")
    async def exness_live_snapshot(
        instrument: str | None = Query(default=None),
        timeframe: str | None = Query(default=None),
        candle_count: int = Query(default=25, ge=5, le=200),
    ) -> dict[str, Any]:
        adapter = ctx.get_exness_adapter()
        sym = (instrument or ctx.settings.symbol).strip().upper()
        tf = (timeframe or ctx.settings.timeframe).strip().upper()
        try:
            account = await adapter.get_account_info()
            spec = await adapter.get_instrument_spec(sym)
            candles = await adapter.get_candles(sym, tf, count=candle_count)
            ha_bars = compute_heikin_ashi(candles)
            snapshot: dict[str, Any] = {}
            snapshot_error: str | None = None
            try:
                snapshot = await adapter.get_trading_snapshot()
            except ExnessApiError as snap_exc:
                snapshot_error = str(snap_exc)

            latest_candle = candles[-1] if candles else None
            return {
                "account": account.model_dump(mode="json"),
                "instrument_spec": spec.model_dump(mode="json"),
                "snapshot": snapshot,
                "snapshot_error": snapshot_error,
                "latest_quote": (
                    {
                        "instrument": sym,
                        "bid": latest_candle.close,
                        "ask": latest_candle.ask_close,
                        "spread": latest_candle.close_spread,
                        "time": latest_candle.open_time.isoformat(),
                    }
                    if latest_candle
                    else None
                ),
                "candles": [
                    {
                        "time": ha.open_time.isoformat(),
                        "open": ha.real_candle.open,
                        "high": ha.real_candle.high,
                        "low": ha.real_candle.low,
                        "close": ha.real_candle.close,
                        "ask_close": ha.real_candle.ask_close,
                        "ha_open": round(ha.ha_open, spec.point_digits),
                        "ha_high": round(ha.ha_high, spec.point_digits),
                        "ha_low": round(ha.ha_low, spec.point_digits),
                        "ha_close": round(ha.ha_close, spec.point_digits),
                        "is_closed": ha.real_candle.is_closed,
                    }
                    for ha in ha_bars
                ],
            }
        except (ExnessApiError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.post("/demo/order")
    async def place_exness_demo_order(body: DemoOrderRequest) -> dict[str, Any]:
        if ctx.store.is_kill_switch_active():
            raise HTTPException(
                status_code=409,
                detail="Kill switch is active — orders are blocked until cleared.",
            )
        adapter = ctx.get_exness_adapter()
        sym = body.instrument.strip().upper()
        try:
            # Explicitly verify literal demo boolean + matching configured account_id on every manual entry
            await adapter.verify_demo_account(force_refresh=True)
            if ctx.store.is_kill_switch_active():
                raise HTTPException(
                    status_code=409,
                    detail="Kill switch was activated before order submission — order blocked.",
                )
            result = await adapter.open_demo_position(
                instrument=sym,
                side=body.side,
                volume=body.volume,
                stop_loss_price=body.stop_loss_price,
                take_profit_price=body.take_profit_price,
                wait_for_result=True,
            )
            op = result.get("operation") or {}
            op_status = op.get("status") or result.get("ack", {}).get("status", "accepted")
            ctx.store.log_decision(
                DecisionRecord(
                    stage="exness_demo_order",
                    instrument=sym,
                    outcome=f"{body.side.upper()}_{str(op_status).upper()}",
                    reason=f"Manual demo {body.side.upper()} {body.volume} {sym} -> {op_status}",
                    metadata=result,
                )
            )
            return result
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ExnessApiError, ValueError, FileNotFoundError) as exc:
            ctx.store.log_decision(
                DecisionRecord(
                    stage="exness_demo_order",
                    instrument=sym,
                    outcome=f"{body.side.upper()}_ERROR",
                    reason=str(exc),
                )
            )
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.post("/demo/close/{position_id}")
    async def close_exness_demo_position(
        position_id: str, body: DemoCloseRequest | None = None
    ) -> dict[str, Any]:
        adapter = ctx.get_exness_adapter()
        req = body or DemoCloseRequest()
        try:
            await adapter.verify_demo_account(force_refresh=True)
            result = await adapter.close_demo_position(
                position_id,
                volume=req.volume,
                wait_for_result=True,
            )
            op = result.get("operation") or {}
            op_status = op.get("status") or result.get("ack", {}).get("status", "accepted")
            ctx.store.log_decision(
                DecisionRecord(
                    stage="exness_demo_close",
                    instrument=ctx.settings.symbol,
                    outcome=f"CLOSE_{str(op_status).upper()}",
                    reason=f"Close demo position #{position_id} -> {op_status}",
                    metadata=result,
                )
            )
            return result
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (ExnessApiError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return router
