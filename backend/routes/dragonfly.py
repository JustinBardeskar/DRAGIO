"""Dragonfly Biomimetic ML API routes — live M1 inference, Experience Memory, & Walk-Forward Training."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ai_agent.agents.strategy_doctor import diagnose_strategy
from backend.dependencies import AppContext
from backend.live_predictor import DragonflyLiveLoop
from ml_dragonfly.data_collector import (
    fetch_exness_m1_history,
    load_candles_parquet,
    save_candles_parquet,
)
from ml_dragonfly.features import LIVE_PARITY_MIN_BARS
from ml_dragonfly.online_learner import online_reinforce_specialists
from ml_dragonfly.sl_autopsy import run_sl_autopsy
from ml_dragonfly.trainer import train_and_evaluate_walk_forward
from trading_engine.brokers import ExnessApiError
from trading_engine.models import DecisionRecord


class DragonflyPredictRequest(BaseModel):
    symbol: str | None = None
    run_logical_brain: bool = True
    news_headlines: list[str] = Field(default_factory=list)


class DragonflyTrainRequest(BaseModel):
    symbol: str | None = None
    bars: int = Field(default=3000, ge=400, le=20000)
    epochs: int = Field(default=12, ge=3, le=50)
    refresh_from_exness: bool = True
    force_promote: bool = False


class ExperienceFeedbackRequest(BaseModel):
    symbol: str
    regime: str = "TIGHT_SCALP"
    side: Literal["BUY", "SELL"]
    outcome: Literal["TP_HIT", "SL_HIT", "FAST_ABORT"]
    pnl_r: float
    entry_price: float
    exit_price: float
    realized_pnl: float = 0.0
    tsdn_vector: list[float] = Field(default_factory=lambda: [0.0] * 16)
    tsdn_features: dict[str, float] = Field(default_factory=dict)
    h1_bias: str = "neutral"
    spotlight_surprise: float = 0.0
    notes: str = ""


class SlAutopsyRequest(BaseModel):
    symbol: str | None = None
    regime: str | None = None
    side: Literal["BUY", "SELL"] | None = None
    entry_price: float | None = None
    sl_price: float | None = None
    tsdn_features: dict[str, float] = Field(default_factory=dict)
    tsdn_vector: list[float] = Field(default_factory=list)
    h1_bias: str | None = None
    spotlight_surprise: float | None = None


class LiveLoopToggleRequest(BaseModel):
    enabled: bool
    symbol: str | None = None
    reason: str = ""


class AutoTradeToggleRequest(BaseModel):
    enabled: bool
    reason: str = ""


class TradingModeRequest(BaseModel):
    mode: Literal["ADAPTIVE_SNIPER", "SNIPER", "TRY_AND_LEARN"] = "ADAPTIVE_SNIPER"
    reason: str = ""


class ReinforceRequest(BaseModel):
    symbol: str | None = None
    live_weight: float = Field(default=4.0, ge=1.0, le=10.0)


class DiagnoseRequest(BaseModel):
    symbol: str | None = None
    auto_retrain_if_drift: bool = False


def build_dragonfly_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(prefix="/dragonfly", tags=["Dragonfly Biomimetic ML"])

    @router.get("/status")
    def dragonfly_status(symbol: str | None = Query(default=None)) -> dict[str, Any]:
        sym = (symbol or ctx.settings.symbol).strip().upper()
        meta_path = Path(ctx.dragonfly.model_dir) / f"{sym}_M1_meta.json"
        model_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        cached_df = load_candles_parquet(sym, "M1")
        return {
            "symbol": sym,
            "timeframe": "M1",
            "model_ready": ctx.dragonfly.get_model(sym) is not None,
            "model_metadata": model_meta,
            "cached_m1_candles": len(cached_df),
            "memory_stats": ctx.memory.get_summary_stats(sym),
            "live_loop_enabled": ctx.store.is_live_prediction_enabled(),
            "live_loop_symbol": ctx.store.get_live_prediction_symbol(ctx.settings.symbol),
            "auto_trade_enabled": ctx.store.is_auto_trade_enabled(),
            "trading_mode": ctx.store.get_trading_mode(),
        }

    @router.get("/live-loop")
    def get_live_loop(symbol: str | None = Query(default=None)) -> dict[str, Any]:
        """Inspect 24/7 server-side live prediction loop status & recent saved M1 predictions."""
        return ctx.live_loop.status_dict(symbol=symbol)

    @router.post("/live-loop")
    async def toggle_live_loop(body: LiveLoopToggleRequest) -> dict[str, Any]:
        """Turn the 24/7 server-side live prediction loop ON or OFF (persisted in SQLite)."""
        if body.enabled and ctx.store.is_kill_switch_active():
            raise HTTPException(
                status_code=409,
                detail="Cannot enable 24/7 live predictions while Kill Switch is active.",
            )
        target_sym = (body.symbol or ctx.store.get_live_prediction_symbol(ctx.settings.symbol)).strip().upper()
        ctx.store.set_live_prediction(body.enabled, symbol=target_sym, reason=body.reason)
        if body.enabled:
            ctx.live_loop.start()
            ctx.live_loop.wake()
        return ctx.live_loop.status_dict(symbol=target_sym)

    @router.post("/auto-trade")
    async def toggle_auto_trade(body: AutoTradeToggleRequest) -> dict[str, Any]:
        """Toggle automatic Exness Demo trade placement YES (True) or NO (False)."""
        if body.enabled and ctx.store.is_kill_switch_active():
            raise HTTPException(
                status_code=409,
                detail="Cannot enable Auto-Trade while Kill Switch is active.",
            )
        ctx.store.set_auto_trade(body.enabled, reason=body.reason)
        if body.enabled and ctx.store.is_live_prediction_enabled():
            ctx.live_loop.wake()
        return ctx.live_loop.status_dict()

    @router.get("/trading-mode")
    def get_trading_mode() -> dict[str, Any]:
        """Return unified trading mode ('ADAPTIVE_SNIPER')."""
        mode = ctx.store.get_trading_mode()
        return {
            "mode": mode,
            "available_modes": ["ADAPTIVE_SNIPER"],
            "description": (
                "Unified Adaptive Sniper: practices silently ($0 risk) on 0.22–0.33 setups, takes small learning probes (<=0.50%) on aligned 0.34–0.51 setups, fires full Sniper strikes (>=0.52) scaled 0.50%->2.00% by Live Pattern Mastery, auto-mutes weak patterns (<25), and self-reinforces every 5 closed trades."
            ),
        }

    @router.post("/trading-mode")
    async def set_trading_mode(body: TradingModeRequest) -> dict[str, Any]:
        """Switch trading mode between SNIPER and TRY_AND_LEARN (persisted in SQLite)."""
        mode = ctx.store.set_trading_mode(body.mode, reason=body.reason)
        if ctx.store.is_live_prediction_enabled():
            ctx.live_loop.wake()
        return {
            "mode": mode,
            "live_loop": ctx.live_loop.status_dict(),
        }

    @router.get("/pattern-mastery")
    def get_pattern_mastery(symbol: str | None = Query(default=None)) -> dict[str, Any]:
        """Return Live Pattern Mastery Scoreboard (0-100 scores, risk tiers, auto-muted traps & online ML updates)."""
        sym = symbol.strip().upper() if symbol else None
        items = ctx.pattern_mastery.get_scoreboard(instrument=sym)
        last_sl = ctx.store.get_last_sl_time(sym) if sym else None
        return {
            "symbol": sym,
            "trading_mode": ctx.store.get_trading_mode(),
            "online_reinforce_count": ctx.store.get_online_reinforce_count(),
            "last_sl_at": last_sl.isoformat() if last_sl else None,
            "count": len(items),
            "items": items,
        }

    @router.post("/reinforce")
    async def run_online_reinforcement(body: ReinforceRequest | None = None) -> dict[str, Any]:
        """Fine-tune LightGBM BUY/SELL Specialists in ~4s from live TP/SL Experience Memory."""
        if not ctx.settings.online_reinforce_enabled:
            raise HTTPException(
                status_code=409,
                detail="Online reinforcement is disabled during research (online_reinforce_enabled=False).",
            )
        req = body or ReinforceRequest()
        sym = (req.symbol or ctx.settings.symbol).strip().upper()
        try:
            res = await asyncio.to_thread(
                online_reinforce_specialists,
                symbol=sym,
                memory=ctx.memory,
                model_dir=ctx.dragonfly.model_dir,
                live_weight=req.live_weight,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if res.get("accepted"):
            ctx.dragonfly.reload_model(sym)
            ctx.store.increment_online_reinforce_count()
        return res

    @router.post("/predict")
    async def dragonfly_live_predict(body: DragonflyPredictRequest | None = None) -> dict[str, Any]:
        """Pull live Exness M1 Bid/Ask candles -> DragonflyNet -> Experience Memory -> LangGraph Logical Brain."""
        req = body or DragonflyPredictRequest()
        sym = (req.symbol or ctx.settings.symbol).strip().upper()
        adapter = ctx.get_exness_adapter()
        try:
            spec = await adapter.get_instrument_spec(sym)
            # Fetch 2,000 M1 bars (2 paginated Exness calls) for exact feature warmup parity with training
            candles = await DragonflyLiveLoop._fetch_recent_m1_candles(adapter, sym, total_bars=LIVE_PARITY_MIN_BARS)
            closed = [c for c in candles if c.is_closed]
            report = ctx.dragonfly.evaluate_detailed(closed, spec)
            result: dict[str, Any] = report.to_dict()

            if req.run_logical_brain:
                h1_dicts: list[dict[str, Any]] = []
                acct_balance = ctx.settings.paper_initial_balance
                acct_equity = acct_balance
                try:
                    h1_candles = await adapter.get_candles(sym, ctx.settings.htf_timeframe, count=60)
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
                except Exception:
                    h1_dicts = []
                try:
                    snap = await adapter.get_trading_snapshot()
                    acct_balance, acct_equity = ctx.extract_balance_equity(snap, acct_balance)
                except Exception:
                    pass

                advice = await asyncio.to_thread(
                    ctx.advisor.run_once,
                    instrument=sym,
                    timeframe="M1",
                    recent_closes=[c.close for c in closed[-20:]],
                    h1_candles=h1_dicts,
                    news_headlines=req.news_headlines,
                    account_balance=acct_balance,
                    account_equity=acct_equity,
                    enable_gemini_summary=True,
                    dragonfly_candidate={
                        "direction": report.signal.direction.value,
                        "regime": {"name": report.regime.regime},
                        "adjusted_probs": report.adjusted_probs,
                        "spotlight_surprise": report.spotlight_surprise,
                        "tsdn_features": report.tsdn_features,
                        "experience_adjustment": report.experience_adjustment,
                    },
                )
                result["langgraph_brain"] = {
                    "advice": advice.model_dump(mode="json"),
                    "step_trace": ctx.advisor.get_last_trace(sym),
                }

            ctx.store.save_dragonfly_prediction(result)
            bp = result.get("active_strategy_blueprint") or {}
            ctx.store.add_activity_event(
                instrument=sym,
                phase="STRATEGY_BUILT",
                title=f"Manual Scan: {bp.get('strategy_name', report.regime.regime)}",
                detail=(
                    f"Signal={report.signal.direction.value} | TP={bp.get('tp_atr_mult')}x / SL={bp.get('sl_atr_mult')}x ATR | "
                    f"Lead={bp.get('lead_direction')} ({bp.get('lead_confidence', 0):.2f} vs {bp.get('strike_threshold', 0.55):.2f}) | "
                    f"{report.signal.reason}"
                ),
                status="success" if report.signal.direction.value != "NO_TRADE" else "info",
                meta=bp,
            )
            ctx.store.log_decision(
                DecisionRecord(
                    stage="dragonfly_ml",
                    signal_id=report.signal.signal_id,
                    instrument=sym,
                    outcome=report.signal.direction.value,
                    reason=report.signal.reason,
                    metadata={
                        "regime": report.regime.regime,
                        "adjusted_probs": report.adjusted_probs,
                        "mem_delta": report.experience_adjustment.get("delta", 0.0),
                    },
                )
            )
            return result
        except (ExnessApiError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @router.get("/experiences")
    def list_experiences(
        symbol: str | None = Query(default=None), limit: int = Query(default=40, ge=1, le=200)
    ) -> dict[str, Any]:
        sym = symbol.strip().upper() if symbol else None
        return {
            "stats": ctx.memory.get_summary_stats(sym),
            "items": ctx.memory.list_experiences(sym, limit=limit),
        }

    @router.get("/activity")
    def get_live_activity(
        symbol: str | None = Query(default=None), limit: int = Query(default=25, ge=1, le=100)
    ) -> dict[str, Any]:
        """Return live Dragonfly brain activity feed, active dynamic strategy, and shadow tests."""
        sym = (symbol or ctx.store.get_live_prediction_symbol(ctx.settings.symbol)).strip().upper()
        latest_pred = ctx.live_loop.latest_payload
        if latest_pred and latest_pred.get("instrument") != sym:
            latest_pred = None
        last_rep = ctx.dragonfly.last_report
        active_strategy = (
            (latest_pred or {}).get("active_strategy_blueprint")
            or (last_rep.active_strategy_blueprint if (last_rep and last_rep.instrument == sym) else None)
        )
        return {
            "symbol": sym,
            "live_loop_enabled": ctx.store.is_live_prediction_enabled(),
            "auto_trade_enabled": ctx.store.is_auto_trade_enabled(),
            "last_run_at": ctx.live_loop.last_run_at,
            "runs_count": ctx.live_loop.runs_count,
            "active_strategy": active_strategy,
            "events": ctx.store.list_activity_events(instrument=sym, limit=limit),
            "counterfactuals": ctx.memory.list_counterfactuals(instrument=sym, limit=12),
        }

    @router.get("/sl-lessons")
    def list_sl_lessons(
        symbol: str | None = Query(default=None), limit: int = Query(default=30, ge=1, le=100)
    ) -> dict[str, Any]:
        """Return permanently stored SL post-mortem studies and active prevention rules."""
        sym = symbol.strip().upper() if symbol else None
        items = ctx.store.list_sl_lessons(instrument=sym, active_only=True, limit=limit)
        return {
            "symbol": sym,
            "count": len(items),
            "total_prevented": sum(int(x.get("times_prevented", 0)) for x in items),
            "items": items,
        }

    @router.post("/sl-autopsy")
    async def trigger_sl_autopsy(body: SlAutopsyRequest | None = None) -> dict[str, Any]:
        """Forensically study a Stop-Loss hit (latest SL or live snapshot) and save a permanent prevention rule."""
        req = body or SlAutopsyRequest()
        sym = (req.symbol or ctx.settings.symbol).strip().upper()
        latest_rep = ctx.dragonfly.last_report
        latest_adv = ctx.store.get_latest_advice(sym)

        regime = req.regime or (latest_rep.regime.regime if latest_rep and latest_rep.instrument == sym else "TIGHT_SCALP")
        side = req.side or (
            ("BUY" if (latest_rep.adjusted_probs.get("STRIKE_BUY", 0) >= latest_rep.adjusted_probs.get("STRIKE_SELL", 0)) else "SELL")
            if latest_rep and latest_rep.instrument == sym
            else "BUY"
        )
        feats = req.tsdn_features or (dict(latest_rep.tsdn_features) if latest_rep and latest_rep.instrument == sym else {})
        vec = req.tsdn_vector or (list(latest_rep.tsdn_latent) if latest_rep and latest_rep.instrument == sym else [0.0] * 16)
        h1_bias = req.h1_bias or (latest_adv.h1_bias if latest_adv else "neutral")
        surprise = (
            req.spotlight_surprise
            if req.spotlight_surprise is not None
            else (float(latest_rep.spotlight_surprise) if latest_rep and latest_rep.instrument == sym else 0.0)
        )
        entry_px = req.entry_price
        sl_px = req.sl_price
        if entry_px is None or sl_px is None:
            # Pull from most recent SL experience if available, else current ATR estimate
            recent_exps = ctx.memory.list_experiences(sym, limit=25)
            sl_exps = [e for e in recent_exps if e.get("outcome") in ("SL_HIT", "CF_SL_HIT")]
            if sl_exps:
                entry_px = entry_px if entry_px is not None else float(sl_exps[0]["entry_price"])
                sl_px = sl_px if sl_px is not None else float(sl_exps[0]["exit_price"])
                side = req.side or str(sl_exps[0]["side"]).upper()
                regime = req.regime or str(sl_exps[0]["regime"])
            else:
                base_px = 47500.0 if "BTC" in sym else 3700.0
                atr = float(latest_rep.atr_14) if (latest_rep and latest_rep.atr_14 > 0) else (25.0 if "BTC" in sym else 2.0)
                entry_px = entry_px if entry_px is not None else base_px
                sl_px = sl_px if sl_px is not None else (entry_px - atr if side == "BUY" else entry_px + atr)

        lesson = await asyncio.to_thread(
            run_sl_autopsy,
            ctx.store,
            instrument=sym,
            regime=regime,
            side=side,
            entry_price=float(entry_px),
            sl_price=float(sl_px),
            pnl_r=-1.0,
            tsdn_features=feats,
            tsdn_vector=vec,
            h1_bias=h1_bias,
            spotlight_surprise=float(surprise),
        )
        return {"lesson": lesson}

    @router.post("/feedback")
    async def record_experience_feedback(body: ExperienceFeedbackRequest) -> dict[str, Any]:
        """Record a closed TP_HIT / SL_HIT / FAST_ABORT outcome; auto-runs SL Autopsy on SL_HIT."""
        exp_id = ctx.memory.record_experience(
            instrument=body.symbol,
            regime=body.regime,
            side=body.side,
            outcome=body.outcome,
            pnl_r=body.pnl_r,
            realized_pnl=body.realized_pnl,
            entry_price=body.entry_price,
            exit_price=body.exit_price,
            tsdn_vector=body.tsdn_vector,
            raw_features=list(body.tsdn_features.values()) if body.tsdn_features else None,
            source="live_trade",
            weight=1.0,
            notes=body.notes,
        )
        sl_lesson = None
        if body.outcome == "SL_HIT":
            latest_adv = ctx.store.get_latest_advice(body.symbol.upper())
            sl_lesson = await asyncio.to_thread(
                run_sl_autopsy,
                ctx.store,
                instrument=body.symbol,
                regime=body.regime,
                side=body.side,
                entry_price=body.entry_price,
                sl_price=body.exit_price,
                pnl_r=body.pnl_r,
                tsdn_features=body.tsdn_features,
                tsdn_vector=body.tsdn_vector,
                h1_bias=body.h1_bias if body.h1_bias != "neutral" else (latest_adv.h1_bias if latest_adv else "neutral"),
                spotlight_surprise=body.spotlight_surprise,
            )
        else:
            ctx.store.add_activity_event(
                instrument=body.symbol,
                phase="TP_LEARNED",
                title=f"Take Profit Logged (+{body.pnl_r:.2f}R) — Confidence Reinforced",
                detail=f"{body.symbol} {body.side} ({body.regime}) hit TP. Saved to Experience Memory.",
                status="success",
            )
        return {
            "experience_id": exp_id,
            "sl_lesson": sl_lesson,
            "stats": ctx.memory.get_summary_stats(body.symbol),
        }

    @router.post("/train")
    async def train_dragonfly(body: DragonflyTrainRequest | None = None) -> dict[str, Any]:
        """Download fresh Exness M1 Bid/Ask candles & run Purged Walk-Forward Training + Promotion Gate."""
        req = body or DragonflyTrainRequest()
        sym = (req.symbol or ctx.settings.symbol).strip().upper()

        if req.refresh_from_exness:
            adapter = ctx.get_exness_adapter()
            try:
                fresh = await fetch_exness_m1_history(adapter, instrument=sym, bars_target=req.bars, timeframe="M1")
                save_candles_parquet(fresh, sym, "M1")
            except (ExnessApiError, ValueError) as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

        df = load_candles_parquet(sym, "M1")
        if len(df) < 300:
            raise HTTPException(
                status_code=400,
                detail=f"Not enough M1 candles cached for {sym} ({len(df)} < 300).",
            )

        report = train_and_evaluate_walk_forward(
            df,
            symbol=sym,
            model_dir=ctx.dragonfly.model_dir,
            epochs=req.epochs,
            force_promote=req.force_promote,
        )
        if report.get("promoted"):
            ctx.dragonfly.reload_model(sym)

        ctx.store.log_decision(
            DecisionRecord(
                stage="dragonfly_train",
                instrument=sym,
                outcome="PROMOTED" if report.get("promoted") else "SHADOW_KEPT_OLD",
                reason=(
                    f"Walk-forward OOS win={report['oos_metrics']['win_rate_pct']}% "
                    f"PF={report['oos_metrics']['profit_factor']} "
                    f"exp={report['oos_metrics']['expectancy_r']:+.3f}R"
                ),
                metadata=report,
            )
        )
        return report

    @router.get("/diagnosis")
    def get_diagnoses(
        symbol: str | None = Query(default=None), limit: int = Query(default=10, ge=1, le=50)
    ) -> dict[str, Any]:
        """Return latest saved Strategy Doctor diagnosis reports."""
        sym = (symbol or ctx.settings.symbol).strip().upper()
        history = ctx.store.list_diagnoses(instrument=sym, limit=limit)
        return {
            "symbol": sym,
            "latest": history[0] if history else None,
            "history": history,
        }

    @router.post("/diagnose")
    async def run_strategy_diagnosis(body: DiagnoseRequest | None = None) -> dict[str, Any]:
        """Run the Self-Diagnosing Brain (`strategy_doctor`) to detect drift & root causes."""
        req = body or DiagnoseRequest()
        sym = (req.symbol or ctx.settings.symbol).strip().upper()
        meta_path = Path(ctx.dragonfly.model_dir) / f"{sym}_M1_meta.json"
        model_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        experiences = ctx.memory.list_experiences(sym, limit=30)
        recent_preds = ctx.store.list_dragonfly_predictions(instrument=sym, limit=30)
        cached_df = load_candles_parquet(sym, "M1")

        report = diagnose_strategy(
            symbol=sym,
            experiences=experiences,
            recent_predictions=recent_preds,
            model_metadata=model_meta,
            recent_candles_df=cached_df.tail(500) if not cached_df.empty else None,
        )
        ctx.store.save_diagnosis(report)
        ctx.store.log_decision(
            DecisionRecord(
                stage="strategy_doctor",
                instrument=sym,
                outcome=f"HEALTH_{report['health_status']}",
                reason=report["summary"],
                metadata={
                    "root_causes": [c["code"] for c in report["root_causes"]],
                    "safe_adjustments": report["safe_adjustments"],
                },
            )
        )

        # Optional bounded auto-retrain when CONCEPT_DRIFT is detected
        if (
            req.auto_retrain_if_drift
            and report["safe_adjustments"].get("trigger_walk_forward_retrain")
            and len(cached_df) >= 300
        ):
            retrain_res = train_and_evaluate_walk_forward(
                cached_df, symbol=sym, model_dir=ctx.dragonfly.model_dir, epochs=10
            )
            if retrain_res.get("promoted"):
                ctx.dragonfly.reload_model(sym)
            report["auto_retrain_result"] = retrain_res

        return report

    return router
