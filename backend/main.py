"""FastAPI application factory and direct CLI entrypoint (`python -m backend.main`)."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_agent.workflow import AdvisoryService
from backend.dependencies import AppContext
from backend.routes.agent import build_agent_router
from backend.routes.dragonfly import build_dragonfly_router
from backend.routes.exness import build_exness_router
from backend.routes.system import build_system_router
from trading_engine import __version__
from trading_engine.brokers import PaperBroker
from trading_engine.config import Settings
from trading_engine.storage import SQLiteStore


def create_app(
    *,
    settings: Settings | None = None,
    store: SQLiteStore | None = None,
    broker: PaperBroker | None = None,
    advisory_service: AdvisoryService | None = None,
) -> FastAPI:
    ctx = AppContext(
        settings=settings,
        store=store,
        broker=broker,
        advisory_service=advisory_service,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        ctx.live_loop.start()
        yield
        await ctx.live_loop.stop()
        await ctx.aclose()

    app = FastAPI(
        title="DRAGIO — FastAPI Backend (Trading Engine + LangGraph AI Agent)",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(build_system_router(ctx))
    app.include_router(build_agent_router(ctx))
    app.include_router(build_dragonfly_router(ctx))
    app.include_router(build_exness_router(ctx))
    return app


app = create_app()


if __name__ == "__main__":
    cfg = Settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
        log_level=cfg.log_level.lower(),
    )
