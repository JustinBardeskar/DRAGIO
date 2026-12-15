"""Tests for the FastAPI control & monitoring endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from trading_engine.config import Settings
from trading_engine.storage import SQLiteStore


def test_api_lifecycle_and_persistent_kill_switch(tmp_path: Path) -> None:
    db_path = tmp_path / "api_test.db"
    settings = Settings(
        sqlite_db_path=str(db_path),
        exn_api_key="",
        exn_private_key="",
        exn_account_id="",
        exn_discovery_base_url="",
        gemini_api_key="",
        advisory_provider="stub",
    )
    app = create_app(settings=settings, store=SQLiteStore(db_path))
    client = TestClient(app)

    # Health & initial status
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["mode"] == "paper"

    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["engine_status"] == "STOPPED"
    assert r_status.json()["kill_switch_active"] is False

    # Start & stop engine
    assert client.post("/engine/start").json()["engine_status"] == "RUNNING"
    assert client.post("/engine/stop").json()["engine_status"] == "STOPPED"

    # Trigger LangGraph advice run & read it back + check graph topology & history
    r_graph = client.get("/agent/graph")
    assert r_graph.status_code == 200
    assert r_graph.json()["framework"] == "LangGraph"
    assert len(r_graph.json()["agents"]) == 7
    assert "bull_bear_debate" in r_graph.json()["topology"]["mermaid"]

    r_adv_run = client.post("/advice/run", json={"news_headlines": []})
    assert r_adv_run.status_code == 200
    assert r_adv_run.json()["advice"]["action"] == "ALLOW"
    assert len(r_adv_run.json()["step_trace"]) == 7

    r_adv = client.get("/advice")
    assert r_adv.status_code == 200
    assert r_adv.json()["is_stale"] is False

    r_hist = client.get("/advice/history")
    assert r_hist.status_code == 200
    assert r_hist.json()["count"] >= 1

    # Auto-trade YES/NO toggle (starts NO; Kill Switch forces NO & blocks YES)
    assert client.get("/dragonfly/live-loop").json()["auto_trade_enabled"] is False
    assert client.post("/dragonfly/auto-trade", json={"enabled": True}).json()["auto_trade_enabled"] is True
    assert client.post("/dragonfly/auto-trade", json={"enabled": False}).json()["auto_trade_enabled"] is False

    # Enable kill switch -> stops engine, forces auto-trade OFF & blocks restart (HTTP 409)
    client.post("/dragonfly/auto-trade", json={"enabled": True})
    client.post("/engine/start")
    r_ks = client.post("/kill-switch", json={"active": True, "reason": "Manual halt"})
    assert r_ks.status_code == 200
    assert r_ks.json()["active"] is True
    assert r_ks.json()["engine_status"] == "STOPPED"
    assert client.get("/dragonfly/live-loop").json()["auto_trade_enabled"] is False
    assert client.post("/dragonfly/auto-trade", json={"enabled": True}).status_code == 409

    assert client.post("/engine/start").status_code == 409

    # Simulate FastAPI server restart -> kill switch must stay ON
    restarted_app = create_app(settings=settings, store=SQLiteStore(db_path))
    restarted_client = TestClient(restarted_app)
    assert restarted_client.get("/kill-switch").json()["active"] is True
    assert restarted_client.post("/engine/start").status_code == 409

    # Positions, trades, decisions, unconfigured Exness guard, and disabled online reinforcement
    assert restarted_client.get("/positions").json()["count"] == 0
    assert restarted_client.get("/trades").json()["count"] == 0
    assert restarted_client.get("/decisions").json()["count"] >= 1
    assert restarted_client.get("/exness/test").status_code == 400
    r_reinf = restarted_client.post("/dragonfly/reinforce", json={"symbol": "XAUUSD"})
    assert r_reinf.status_code == 409
    assert "disabled" in r_reinf.json()["detail"].lower()
