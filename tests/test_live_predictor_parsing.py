"""Unit tests for strict Exness position direction/side parsing in backend.live_predictor."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

from backend.dependencies import AppContext
from backend.live_predictor import DragonflyLiveLoop
from trading_engine.config import Settings
from trading_engine.models import Candle, SignalDirection
from trading_engine.storage import SQLiteStore


def test_parse_open_positions_sell_via_direction() -> None:
    snap = {
        "positions": [
            {
                "position_id": "pos-sell-1",
                "instrument": "XAUUSD",
                "direction": "sell",
                "volume": 0.02,
                "open_price": 3700.5,
                "stop_loss_price": 3706.0,
            }
        ]
    }
    parsed = DragonflyLiveLoop._parse_open_positions(snap, "XAUUSD")
    assert len(parsed) == 1
    assert parsed[0].id == "pos-sell-1"
    assert parsed[0].direction == SignalDirection.SELL
    assert parsed[0].lots == 0.02
    assert parsed[0].entry_price == 3700.5
    assert parsed[0].stop_loss == 3706.0


def test_parse_open_positions_buy_via_direction_and_side_fallback() -> None:
    snap = {
        "positions": [
            {
                "position_id": "pos-buy-1",
                "instrument": "XAUUSD",
                "direction": "buy",
                "volume": 0.01,
                "open_price": 3690.0,
                "stop_loss_price": 3684.0,
            },
            {
                "position_id": "pos-sell-2",
                "instrument": "XAUUSD",
                "side": "SELL",
                "volume": 0.03,
                "open_price": 3710.0,
                "stop_loss_price": 3715.0,
            },
        ]
    }
    parsed = DragonflyLiveLoop._parse_open_positions(snap, "XAUUSD")
    assert len(parsed) == 2
    assert parsed[0].direction == SignalDirection.BUY
    assert parsed[1].direction == SignalDirection.SELL


def test_parse_open_positions_missing_key_skips_and_logs_error(caplog) -> None:
    snap = {
        "positions": [
            {
                "position_id": "pos-missing-1",
                "instrument": "XAUUSD",
                "volume": 0.01,
                "open_price": 3700.0,
                "stop_loss_price": 3695.0,
            }
        ]
    }
    with caplog.at_level(logging.ERROR, logger="backend.live_predictor"):
        parsed = DragonflyLiveLoop._parse_open_positions(snap, "XAUUSD")
    assert parsed == []
    assert any("pos-missing-1" in rec.message for rec in caplog.records)


def test_parse_open_positions_unknown_value_skips_and_logs_error(caplog) -> None:
    snap = {
        "positions": [
            {
                "position_id": "pos-unknown-1",
                "instrument": "XAUUSD",
                "direction": "long",
                "volume": 0.01,
                "open_price": 3700.0,
            },
            {
                "position_id": "pos-empty-2",
                "instrument": "XAUUSD",
                "direction": "   ",
                "side": "UNKNOWN",
                "volume": 0.01,
                "open_price": 3700.0,
            },
            {
                "position_id": "pos-valid-sell",
                "instrument": "XAUUSD",
                "direction": "SELL",
                "volume": 0.02,
                "open_price": 3705.0,
                "stop_loss_price": 3710.0,
            },
        ]
    }
    with caplog.at_level(logging.ERROR, logger="backend.live_predictor"):
        parsed = DragonflyLiveLoop._parse_open_positions(snap, "XAUUSD")
    assert len(parsed) == 1
    assert parsed[0].id == "pos-valid-sell"
    assert parsed[0].direction == SignalDirection.SELL
    assert any("pos-unknown-1" in rec.message for rec in caplog.records)
    assert any("pos-empty-2" in rec.message for rec in caplog.records)


def test_skipped_invalid_direction_surfaced_in_status_and_evicted_on_close(tmp_path: Path, caplog) -> None:
    db_path = tmp_path / "reconcile_invalid.db"
    settings = Settings(
        sqlite_db_path=str(db_path),
        symbol="XAUUSD",
        advisory_provider="stub",
        gemini_api_key="",
        exn_api_key="",
        exn_private_key="",
        exn_account_id="",
        exn_discovery_base_url="",
    )
    ctx = AppContext(settings=settings, store=SQLiteStore(db_path))
    loop = ctx.live_loop

    # Pre-seed a corrupted tracked trade with invalid side so we prove it cannot stay open forever
    ctx.store.save_tracked_demo_trade(
        "pos-corrupt-close",
        "XAUUSD",
        {
            "position_id": "pos-corrupt-close",
            "instrument": "XAUUSD",
            "regime": "TIGHT_SCALP",
            "side": "BOGUS",
            "entry_price": 3700.0,
            "stop_loss": 3695.0,
            "take_profit": 3710.0,
        },
    )

    candle = Candle(
        instrument="XAUUSD",
        timeframe="M1",
        open_time=datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc),
        open=3700.0,
        high=3702.0,
        low=3699.0,
        close=3701.0,
        ask_open=3700.2,
        ask_high=3702.2,
        ask_low=3699.2,
        ask_close=3701.2,
        volume=10.0,
        is_closed=True,
    )

    # Snapshot has one open position with invalid direction AND pos-corrupt-close is now closed (absent)
    snap = {
        "account_state": {"balance": 5000.0, "equity": 5000.0},
        "positions": [
            {
                "position_id": "pos-bad-open",
                "instrument": "XAUUSD",
                "direction": "sideways",
                "volume": 0.01,
                "open_price": 3700.0,
            }
        ],
    }

    with caplog.at_level(logging.ERROR, logger="backend.live_predictor"):
        asyncio.run(loop._reconcile_closed_demo_trades(sym="XAUUSD", snap=snap, closed_candles=[candle]))

    # Corrupted closed trade was evicted from tracked_demo_trades (not stuck open forever)
    assert ctx.store.list_tracked_demo_trades("XAUUSD") == []
    # Both invalid open & closed positions are visibly surfaced in status_dict()
    status = loop.status_dict("XAUUSD")
    skipped_ids = {item["position_id"]: item["source"] for item in status["skipped_invalid_positions"]}
    assert skipped_ids["pos-bad-open"] == "reconcile_open"
    assert skipped_ids["pos-corrupt-close"] == "reconcile_close"
    # No fabricated experience was recorded
    assert ctx.memory.get_summary_stats("XAUUSD")["live_experiences"] == 0
