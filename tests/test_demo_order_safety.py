"""Isolated Demo Order Safety Regression Tests (Fake Broker + Temporary SQLite Storage).

Verifies all demo order-entry safety invariants with ZERO real credentials, ZERO network calls,
and ZERO access to real DBs, datasets, or holdout:
  1. ExnessDataAdapter strict literal `is_demo is True` + explicit matching `account_id`
     (rejects False, strings, numbers, null, missing fields, mismatches; never reuses across accounts).
  2. Manual order-entry route (`POST /exness/demo/order`) enforces demo verification + kill switch.
  3. Snapshot validation in `DragonflyLiveLoop`: no `paper_initial_balance` fallback; failed/stale/
     incomplete snapshots allow prediction but block new orders; explicit `positions: []` vs
     missing/malformed; unavailable/malformed snapshots NEVER trigger false position closure.
  4. Live broker bid/ask quote validation (`RiskManager` + `DragonflyLiveLoop`): closed candles for
     signals only; rejects missing, non-finite, non-positive, crossed, stale, future-dated, and
     mismatched quotes; never replaces missing ask with bid or stamps `utc_now()`; recalculates
     spread, stop distance, and lot size from the validated live quote.
  5. Immediate pre-submission recheck: Kill Switch, Auto-Trade OFF, account identity, fresh snapshot,
     fresh quote, and risk re-approval between evaluation and submission block with ZERO submissions.
  6. Protective position management remains decoupled from blocking new entries.
  7. Happy-path BUY and SELL submit exactly once; replaying the same signal submits zero additional orders.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import HTTPException

import ml_dragonfly.holdout_guard as holdout_guard_mod
from backend.dependencies import AppContext
from backend.live_predictor import DragonflyLiveLoop, validate_broker_snapshot
from backend.routes.exness import DemoOrderRequest, build_exness_router
from ml_dragonfly.exit_simulator import ExitConfig
from trading_engine.brokers.exness import ExnessApiError, ExnessDataAdapter
from trading_engine.config import Settings
from trading_engine.models import (
    AccountInfo,
    AdviceAction,
    AdviceRecord,
    Candle,
    InstrumentSpec,
    SignalDirection,
    Tick,
    TradeSignal,
    utc_now,
)
from trading_engine.risk import RiskManager
from trading_engine.storage import SQLiteStore


@pytest.fixture(autouse=True)
def _demo_safety_hermetic_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Block network sockets, credentials, and repo data access for every test."""
    for env_key in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EXN_API_KEY",
        "EXN_PRIVATE_KEY",
        "EXN_PRIVATE_KEY_FILE",
        "EXN_ACCOUNT_ID",
        "EXN_DISCOVERY_BASE_URL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _deny_external_connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) and address else str(address)
        if host in ("127.0.0.1", "::1", "localhost"):
            return orig_connect(self, address)
        raise RuntimeError(f"Outbound network blocked in isolated test: {address!r}")

    def _deny_external_connect_ex(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) and address else str(address)
        if host in ("127.0.0.1", "::1", "localhost"):
            return orig_connect_ex(self, address)
        raise RuntimeError(f"Outbound network blocked in isolated test: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _deny_external_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny_external_connect_ex)
    monkeypatch.setattr(holdout_guard_mod, "DEFAULT_HOLDOUT_META_PATH", tmp_path / "nonexistent_holdout.json")
    monkeypatch.chdir(tmp_path)


def _generate_ed25519_hex() -> str:
    key = Ed25519PrivateKey.generate()
    seed = key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return (seed + pub).hex()


def _make_closed_candles(sym: str = "XAUUSD", close_px: float = 3000.0, n: int = 30) -> list[Candle]:
    base_t = (utc_now() - timedelta(minutes=n + 2)).replace(second=0, microsecond=0)
    return [
        Candle(
            instrument=sym,
            timeframe="M1",
            open_time=base_t + timedelta(minutes=i),
            open=close_px - 0.5,
            high=close_px + 0.8,
            low=close_px - 0.8,
            close=close_px,
            ask_open=close_px - 0.3,
            ask_high=close_px + 1.0,
            ask_low=close_px - 0.6,
            ask_close=close_px + 0.20,
            volume=50.0,
            is_closed=True,
        )
        for i in range(n)
    ]


def _make_report(
    *,
    signal_id: str,
    direction: SignalDirection = SignalDirection.BUY,
    sym: str = "XAUUSD",
    entry_price: float = 3000.0,
    stop_loss: float = 2995.0,
    take_profit: float = 3010.0,
) -> Any:
    sig = TradeSignal(
        signal_id=signal_id,
        instrument=sym,
        timeframe="M1",
        direction=direction,
        candle_time=utc_now() - timedelta(minutes=1),
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        reason="Fake deterministic strike",
    )
    regime = SimpleNamespace(regime="TIGHT_SCALP", tp_atr_mult=2.4, sl_atr_mult=1.3)
    return SimpleNamespace(
        instrument=sym,
        signal=sig,
        regime=regime,
        atr_14=2.0,
        adjusted_probs={"STRIKE_BUY": 0.72, "STRIKE_SELL": 0.12}
        if direction == SignalDirection.BUY
        else {"STRIKE_BUY": 0.12, "STRIKE_SELL": 0.72},
        spotlight_surprise=0.8,
        tsdn_features={"kalman_velocity": 0.1, "ha_wick_conviction": 0.5},
        tsdn_latent=[0.0] * 16,
        experience_adjustment=0.0,
        active_strategy_blueprint={"strategy_name": "TEST", "setup_archetype": "M5_MOMENTUM"},
        counterfactuals_evaluated=0,
        entry_tier="SNIPER_STRIKE",
        pattern_mastery={},
        to_dict=lambda: {
            "instrument": sym,
            "timestamp": utc_now().isoformat(),
            "signal": sig.model_dump(mode="json"),
            "regime": {"regime": "TIGHT_SCALP"},
        },
    )


def _make_advice(sym: str = "XAUUSD", action: AdviceAction = AdviceAction.ALLOW) -> AdviceRecord:
    now = utc_now()
    return AdviceRecord(
        id=1,
        created_at=now - timedelta(seconds=10),
        expires_at=now + timedelta(minutes=15),
        instrument=sym,
        action=action,
        size_multiplier=0.0 if action == AdviceAction.BLOCK else (0.5 if action == AdviceAction.REDUCE else 1.0),
        recommended_risk_pct=1.0,
        h1_bias="bullish",
        news_risk="low",
        summary="Test advice",
    )


class FakeBrokerAdapter:
    """Isolated in-memory broker adapter recording every open/close submission."""

    def __init__(
        self,
        *,
        account_id: str = "21000218232",
        demo_ok: bool = True,
        demo_error: Exception | None = None,
        snapshot: dict[str, Any] | None = None,
        snapshot_error: Exception | None = None,
        quote: Any = None,
        quote_error: Exception | None = None,
        spec: InstrumentSpec | None = None,
        candles: list[Candle] | None = None,
        on_verify_demo: Callable[[], None] | None = None,
        on_get_snapshot: Callable[[int], dict[str, Any] | None] | None = None,
        on_get_quote: Callable[[int], Any] | None = None,
    ) -> None:
        self.account_id = account_id
        self.demo_ok = demo_ok
        self.demo_error = demo_error
        self.snapshot = snapshot
        self.snapshot_error = snapshot_error
        self.quote = quote
        self.quote_error = quote_error
        self.spec = spec or InstrumentSpec(
            instrument="XAUUSD",
            contract_size=Decimal("100"),
            volume_min=Decimal("0.01"),
            volume_step=Decimal("0.01"),
            volume_max=Decimal("100.00"),
            point_digits=2,
        )
        self.candles = candles if candles is not None else _make_closed_candles()
        self.on_verify_demo = on_verify_demo
        self.on_get_snapshot = on_get_snapshot
        self.on_get_quote = on_get_quote

        self.verify_calls: int = 0
        self.snapshot_calls: int = 0
        self.quote_calls: int = 0
        self.open_submissions: list[dict[str, Any]] = []
        self.close_submissions: list[dict[str, Any]] = []

    async def verify_demo_account(self, *, force_refresh: bool = True) -> AccountInfo:
        _ = force_refresh
        self.verify_calls += 1
        if self.on_verify_demo is not None:
            self.on_verify_demo()
        if self.demo_error is not None:
            raise self.demo_error
        if not self.demo_ok:
            raise PermissionError(
                f"Blocked order mutation on account #{self.account_id}: non-demo account (is_demo is False)."
            )
        return AccountInfo(account_id=self.account_id, is_demo=True)

    async def get_instrument_spec(self, instrument: str) -> InstrumentSpec:
        return self.spec.model_copy(update={"instrument": instrument})

    async def get_candles(
        self, instrument: str, timeframe: str, count: int = 100, price_type: str = "both"
    ) -> list[Candle]:
        _ = (instrument, timeframe, count, price_type)
        return list(self.candles)

    async def get_trading_snapshot(self) -> dict[str, Any]:
        self.snapshot_calls += 1
        if self.on_get_snapshot is not None:
            out = self.on_get_snapshot(self.snapshot_calls)
            if out is None:
                raise ExnessApiError("Simulated snapshot failure")
            return out
        if self.snapshot_error is not None:
            raise self.snapshot_error
        if self.snapshot is None:
            raise ExnessApiError("Snapshot unavailable")
        return self.snapshot

    async def get_current_quote(self, instrument: str) -> Any:
        _ = instrument
        self.quote_calls += 1
        if self.on_get_quote is not None:
            return self.on_get_quote(self.quote_calls)
        if self.quote_error is not None:
            raise self.quote_error
        return self.quote

    async def open_demo_position(
        self,
        *,
        instrument: str,
        side: str,
        volume: float | Decimal,
        stop_loss_price: float | None = None,
        take_profit_price: float | None = None,
        idempotency_key: str | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        await self.verify_demo_account(force_refresh=True)
        rec = {
            "instrument": instrument,
            "side": side,
            "volume": Decimal(str(volume)),
            "stop_loss_price": stop_loss_price,
            "take_profit_price": take_profit_price,
            "idempotency_key": idempotency_key,
            "wait_for_result": wait_for_result,
        }
        self.open_submissions.append(rec)
        return {
            "request": {
                "instrument": instrument,
                "side": side,
                "volume": str(volume),
            },
            "ack": {"operation_id": f"op-{len(self.open_submissions)}", "status": "accepted"},
            "operation": {
                "operation_id": f"op-{len(self.open_submissions)}",
                "position_id": f"pos-{len(self.open_submissions)}",
                "status": "confirmed",
            },
        }

    async def close_demo_position(
        self,
        position_id: str,
        *,
        volume: float | Decimal | None = None,
        idempotency_key: str | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        await self.verify_demo_account(force_refresh=True)
        rec = {"position_id": position_id, "volume": volume, "idempotency_key": idempotency_key}
        self.close_submissions.append(rec)
        return {"position_id": position_id, "ack": {"status": "accepted"}, "operation": {"status": "confirmed"}}


def _make_isolated_ctx(
    tmp_path: Path,
    *,
    auto_trade: bool = True,
    kill_switch: bool = False,
    paper_initial_balance: float = 5000.0,
    max_spread_points: float = 0.80,
) -> AppContext:
    db_path = tmp_path / "safety_test.db"
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(db_path),
        symbol="XAUUSD",
        paper_initial_balance=paper_initial_balance,
        risk_per_trade_pct=1.0,
        min_risk_per_trade_pct=0.5,
        max_risk_per_trade_pct=2.0,
        max_daily_loss_pct=3.0,
        max_open_trades=1,
        max_spread_points=max_spread_points,
        advisory_provider="stub",
        gemini_api_key="",
        exn_api_key="fake-key",
        exn_private_key=_generate_ed25519_hex(),
        exn_account_id="21000218232",
        exn_discovery_base_url="https://gateway.exness.example",
    )
    store = SQLiteStore(db_path)
    store.set_auto_trade(auto_trade)
    if kill_switch:
        store.set_kill_switch(True, reason="Test kill switch")
    return AppContext(settings=settings, store=store)


# ==============================================================================
# 1. ExnessDataAdapter strict demo account verification (no bool default, no ID fallback, no cross-account reuse)
# ==============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("account_payload", "expected_substr"),
    [
        ({"account_id": "21000218232", "is_demo": False}, "non-demo account"),
        ({"account_id": "21000218232", "is_demo": "true"}, "non-boolean 'is_demo'"),
        ({"account_id": "21000218232", "is_demo": "True"}, "non-boolean 'is_demo'"),
        ({"account_id": "21000218232", "is_demo": 1}, "non-boolean 'is_demo'"),
        ({"account_id": "21000218232", "is_demo": 0}, "non-boolean 'is_demo'"),
        ({"account_id": "21000218232", "is_demo": None}, "null 'is_demo'"),
        ({"account_id": "21000218232"}, "missing 'is_demo'"),
        ({"is_demo": True}, "missing 'account_id'"),
        ({"account_id": None, "is_demo": True}, "null 'account_id'"),
        ({"account_id": "", "is_demo": True}, "empty 'account_id'"),
        ({"account_id": 21000218232, "is_demo": True}, "non-string 'account_id'"),
        ({"account_id": "99999999999", "is_demo": True}, "account_id mismatch"),
    ],
)
async def test_exness_adapter_rejects_invalid_demo_payloads_with_zero_posts(
    account_payload: dict[str, Any], expected_substr: str
) -> None:
    post_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        if request.url.path == "/v1/trading/access-point":
            return httpx.Response(200, json={"access_point": "https://ap-demo.exness.example"})
        if request.url.path.endswith("/account"):
            return httpx.Response(200, json=account_payload)
        if request.method == "POST" and request.url.path.endswith("/positions"):
            post_count += 1
            return httpx.Response(202, json={"operation_id": "should-not-run"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with ExnessDataAdapter(
        api_key="exnsk-fake",
        private_key_text=_generate_ed25519_hex(),
        account_id="21000218232",
        discovery_base_url="https://gateway.exness.example",
        http_client=client,
    ) as adapter:
        with pytest.raises(PermissionError, match=expected_substr):
            await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01)
    await client.aclose()
    assert post_count == 0


@pytest.mark.asyncio
async def test_exness_adapter_never_reuses_verification_across_accounts_or_flips() -> None:
    post_accounts: list[str] = []
    account_modes = {"111111": True, "222222": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/trading/access-point":
            return httpx.Response(200, json={"access_point": "https://ap-demo.exness.example"})
        if request.url.path.endswith("/account"):
            aid = request.url.path.split("/accounts/")[1].split("/")[0]
            return httpx.Response(200, json={"account_id": aid, "is_demo": account_modes[aid]})
        if request.url.path.endswith("/conditions"):
            return httpx.Response(
                200,
                json={"instrument": "XAUUSD", "contract_size": "100", "volume_min": "0.01", "volume_step": "0.01", "volume_max": "100", "point_digits": 2},
            )
        if request.method == "POST" and request.url.path.endswith("/positions"):
            aid = request.url.path.split("/accounts/")[1].split("/")[0]
            post_accounts.append(aid)
            return httpx.Response(202, json={"operation_id": "op-1", "status": "accepted"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with ExnessDataAdapter(
        api_key="exnsk-fake",
        private_key_text=_generate_ed25519_hex(),
        account_id="111111",
        discovery_base_url="https://gateway.exness.example",
        http_client=client,
    ) as adapter:
        # 1. Verified demo account #111111 succeeds once
        await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01, wait_for_result=False)
        assert post_accounts == ["111111"]

        # 2. Switch configured account_id to non-demo #222222 -> MUST NOT reuse prior verification!
        adapter.account_id = "222222"
        with pytest.raises(PermissionError, match="non-demo account"):
            await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01, wait_for_result=False)
        assert post_accounts == ["111111"]

        # 3. Switch back to #111111 but broker now reports is_demo=False -> blocked on fresh check!
        adapter.account_id = "111111"
        account_modes["111111"] = False
        with pytest.raises(PermissionError, match="non-demo account"):
            await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01, wait_for_result=False)
        assert post_accounts == ["111111"]
    await client.aclose()


@pytest.mark.asyncio
async def test_exness_adapter_does_not_fabricate_live_quote_from_candles() -> None:
    bar_ts = (utc_now() - timedelta(minutes=2)).replace(second=0, microsecond=0)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/trading/access-point":
            return httpx.Response(200, json={"access_point": "https://ap-demo.exness.example"})
        if request.url.path.endswith("/candles"):
            return httpx.Response(
                200,
                json={
                    "candles": [
                        {
                            "time": bar_ts.isoformat(),
                            "bid": {"open": 3000.0, "high": 3001.0, "low": 2999.0, "close": 3000.5},
                            "ask": {},  # missing ask!
                            "volume": 10,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with ExnessDataAdapter(
        api_key="exnsk-fake",
        private_key_text=_generate_ed25519_hex(),
        account_id="21000218232",
        discovery_base_url="https://gateway.exness.example",
        http_client=client,
    ) as adapter:
        candles = await adapter.get_candles("XAUUSD", "M1", count=1)
        assert len(candles) == 1
        assert await adapter.get_current_quote("XAUUSD") is None
        with pytest.raises(ExnessApiError, match="No verified live bid/ask quote"):
            await adapter.get_latest_tick("XAUUSD")
    await client.aclose()


# ==============================================================================
# 2. Manual order-entry route (`POST /exness/demo/order`) enforces demo check & kill switch
# ==============================================================================


@pytest.mark.asyncio
async def test_manual_demo_order_route_blocks_non_demo_and_midflight_kill_switch(tmp_path: Path) -> None:
    ctx = _make_isolated_ctx(tmp_path, auto_trade=False, kill_switch=False)
    router = build_exness_router(ctx)
    place_route = next(r.endpoint for r in router.routes if getattr(r, "path", "").endswith("/demo/order"))

    # (a) Non-demo account -> 403 and ZERO submissions
    fake_live = FakeBrokerAdapter(demo_ok=False)
    ctx.get_exness_adapter = lambda: fake_live  # type: ignore[method-assign]
    with pytest.raises(HTTPException) as exc_live:
        await place_route(DemoOrderRequest(instrument="XAUUSD", side="buy", volume=0.01, stop_loss_price=2990.0))
    assert exc_live.value.status_code == 403
    assert "non-demo" in str(exc_live.value.detail)
    assert fake_live.open_submissions == []

    # (b) Kill switch activated DURING verify_demo_account -> 409 and ZERO submissions
    fake_race = FakeBrokerAdapter(
        demo_ok=True,
        on_verify_demo=lambda: ctx.store.set_kill_switch(True, reason="Activated mid-flight"),
    )
    ctx.get_exness_adapter = lambda: fake_race  # type: ignore[method-assign]
    with pytest.raises(HTTPException) as exc_ks:
        await place_route(DemoOrderRequest(instrument="XAUUSD", side="buy", volume=0.01, stop_loss_price=2990.0))
    assert exc_ks.value.status_code == 409
    assert "Kill switch" in str(exc_ks.value.detail)
    assert fake_race.open_submissions == []

    # (c) Clear kill switch + verified demo -> submits exact 1 order
    ctx.store.set_kill_switch(False, reason="Cleared")
    fake_ok = FakeBrokerAdapter(demo_ok=True)
    ctx.get_exness_adapter = lambda: fake_ok  # type: ignore[method-assign]
    res = await place_route(DemoOrderRequest(instrument="XAUUSD", side="sell", volume=0.02, stop_loss_price=3010.0))
    assert res["operation"]["status"] == "confirmed"
    assert len(fake_ok.open_submissions) == 1
    assert fake_ok.open_submissions[0]["side"] == "sell"


# ==============================================================================
# 3. Snapshot validation: allow prediction, block new orders, never use paper balance, never false-close
# ==============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_snap", "snap_err", "fetched_offset_sec", "expected_substr"),
    [
        (None, "HTTP 503 snapshot timeout", 0.0, "Broker snapshot fetch failed"),
        (None, None, 0.0, "Broker snapshot unavailable"),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": []}, None, 45.0, "Stale broker snapshot"),
        ({"account_state": {"equity": 5000.0}, "positions": []}, None, 0.0, "balance"),
        ({"account_state": {"balance": 5000.0}, "positions": []}, None, 0.0, "equity"),
        ({"account_state": {"balance": 0.0, "equity": 5000.0}, "positions": []}, None, 0.0, "balance"),
        ({"account_state": {"balance": float("nan"), "equity": 5000.0}, "positions": []}, None, 0.0, "balance"),
        ({"account_state": {"balance": 5000.0, "equity": -10.0}, "positions": []}, None, 0.0, "equity"),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}}, None, 0.0, "missing 'positions'"),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": None}, None, 0.0, "malformed 'positions'"),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": {}}, None, 0.0, "malformed 'positions'"),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": ["bad"]}, None, 0.0, "non-object item"),
        (
            {
                "account_state": {"balance": 5000.0, "equity": 5000.0},
                "positions": [{"position_id": "p1", "instrument": "XAUUSD", "direction": "sideways", "volume": 0.01}],
            },
            None,
            0.0,
            "missing/invalid direction",
        ),
    ],
)
async def test_bad_snapshots_block_orders_with_zero_submissions_and_no_paper_balance_fallback(
    tmp_path: Path,
    bad_snap: dict[str, Any] | None,
    snap_err: str | None,
    fetched_offset_sec: float,
    expected_substr: str,
) -> None:
    ctx = _make_isolated_ctx(tmp_path, auto_trade=True, paper_initial_balance=99999.0)
    now = utc_now()
    fake = FakeBrokerAdapter(
        snapshot=bad_snap,
        snapshot_error=ExnessApiError(snap_err) if snap_err else None,
        quote=Tick(instrument="XAUUSD", bid=2999.90, ask=3000.10, timestamp=now - timedelta(seconds=1)),
    )
    report = _make_report(signal_id="XAUUSD:M1:snap-test:BUY", direction=SignalDirection.BUY)
    res = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake,
        sym="XAUUSD",
        spec=fake.spec,
        closed_candles=_make_closed_candles(),
        report=report,
        advice=_make_advice(),
        snap=bad_snap,
        snap_fetched_at=now - timedelta(seconds=fetched_offset_sec) if bad_snap is not None else None,
        snap_error=snap_err,
    )
    assert res["status"] == "BLOCKED"
    assert expected_substr.lower() in res["reason"].lower()
    assert fake.open_submissions == []


@pytest.mark.asyncio
async def test_failed_snapshot_still_allows_prediction_and_never_falsely_closes_tracked_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _make_isolated_ctx(tmp_path, auto_trade=True, paper_initial_balance=12345.0)
    # Pre-seed an open tracked demo position
    ctx.store.save_tracked_demo_trade(
        "pos-open-777",
        "XAUUSD",
        {
            "position_id": "pos-open-777",
            "instrument": "XAUUSD",
            "regime": "TIGHT_SCALP",
            "side": "BUY",
            "entry_price": 2998.0,
            "stop_loss": 2993.0,
            "take_profit": 3008.0,
        },
    )

    fake = FakeBrokerAdapter(
        snapshot=None,
        snapshot_error=ExnessApiError("Simulated broker outage"),
        quote=Tick(instrument="XAUUSD", bid=2999.90, ask=3000.10, timestamp=utc_now() - timedelta(seconds=1)),
    )
    ctx.get_exness_adapter = lambda: fake  # type: ignore[method-assign]
    report = _make_report(signal_id="XAUUSD:M1:outage-pred:BUY", direction=SignalDirection.BUY)
    monkeypatch.setattr(ctx.dragonfly, "evaluate_detailed", lambda closed, spec: report)

    seen_advisor_balances: list[tuple[Any, Any]] = []
    orig_run_once = ctx.advisor.run_once

    def _spy_run_once(**kwargs: Any) -> AdviceRecord:
        seen_advisor_balances.append((kwargs.get("account_balance"), kwargs.get("account_equity")))
        return _make_advice()

    monkeypatch.setattr(ctx.advisor, "run_once", _spy_run_once)
    _ = orig_run_once

    payload = await ctx.live_loop.run_one_live_cycle("XAUUSD", force=True)
    # Prediction succeeded and was saved
    assert payload is not None
    assert payload["auto_trade"]["status"] == "BLOCKED"
    assert "snapshot fetch failed" in payload["auto_trade"]["reason"].lower()
    # Advisor NEVER received paper_initial_balance=12345.0
    assert seen_advisor_balances == [(None, None)]
    # ZERO order submissions
    assert fake.open_submissions == []
    # Tracked position MUST NOT be closed or deleted on unavailable snapshot!
    tracked = ctx.store.list_tracked_demo_trades("XAUUSD")
    assert len(tracked) == 1 and tracked[0]["position_id"] == "pos-open-777"
    assert ctx.memory.get_summary_stats("XAUUSD")["live_experiences"] == 0

    # Also test missing-'positions', malformed-'positions', and stale snapshots directly on reconciliation
    for bad_s, f_at in (
        (None, None),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}}, utc_now()),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": None}, utc_now()),
        ({"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": []}, utc_now() - timedelta(seconds=60)),
    ):
        await ctx.live_loop._reconcile_closed_demo_trades(
            sym="XAUUSD", snap=bad_s, closed_candles=_make_closed_candles(), snap_fetched_at=f_at
        )
    tracked_after = ctx.store.list_tracked_demo_trades("XAUUSD")
    assert len(tracked_after) == 1 and tracked_after[0]["position_id"] == "pos-open-777"


# ==============================================================================
# 4. Quote validation (missing/nonfinite/nonpositive/crossed/stale/future/mismatch) & recalculated sizing
# ==============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bad_quote", "expected_substr"),
    [
        (None, "No verified live broker bid/ask quote"),
        ({"instrument": "XAUUSD", "bid": 3000.0, "ask": None, "timestamp": utc_now().isoformat()}, "Missing ask"),
        ({"instrument": "XAUUSD", "bid": None, "ask": 3000.2, "timestamp": utc_now().isoformat()}, "Missing bid"),
        ({"instrument": "XAUUSD", "bid": 3000.0, "ask": 3000.2}, "Missing original event timestamp"),
        (Tick(instrument="XAUUSD", bid=float("nan"), ask=3000.2, timestamp=utc_now()), "Non-finite"),
        (Tick(instrument="XAUUSD", bid=3000.0, ask=float("inf"), timestamp=utc_now()), "Non-finite"),
        (Tick(instrument="XAUUSD", bid=0.0, ask=3000.2, timestamp=utc_now()), "Non-positive"),
        (Tick(instrument="XAUUSD", bid=-5.0, ask=3000.2, timestamp=utc_now()), "Non-positive"),
        (Tick(instrument="XAUUSD", bid=3000.5, ask=3000.2, timestamp=utc_now()), "Crossed broker quote"),
        (Tick(instrument="XAUUSD", bid=3000.0, ask=3000.2, timestamp=utc_now() - timedelta(seconds=30)), "Stale broker quote"),
        (Tick(instrument="XAUUSD", bid=3000.0, ask=3000.2, timestamp=utc_now() + timedelta(seconds=20)), "Future-dated broker quote"),
        (Tick(instrument="BTCUSD", bid=3000.0, ask=3000.2, timestamp=utc_now()), "Quote instrument mismatch"),
        (Tick(instrument="XAUUSD", bid=3000.0, ask=3001.5, timestamp=utc_now()), "Spread too wide"),
        (Tick(instrument="XAUUSD", bid=2994.0, ask=2994.2, timestamp=utc_now()), "Invalid BUY stop_loss"),
    ],
)
async def test_invalid_quotes_block_orders_with_specific_reason_and_zero_submissions(
    tmp_path: Path, bad_quote: Any, expected_substr: str
) -> None:
    ctx = _make_isolated_ctx(tmp_path, auto_trade=True, max_spread_points=0.80)
    now = utc_now()
    good_snap = {"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": []}
    fake = FakeBrokerAdapter(snapshot=good_snap, quote=bad_quote)
    report = _make_report(
        signal_id="XAUUSD:M1:bad-quote:BUY",
        direction=SignalDirection.BUY,
        entry_price=3000.0,
        stop_loss=2995.0,
        take_profit=3010.0,
    )
    res = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake,
        sym="XAUUSD",
        spec=fake.spec,
        closed_candles=_make_closed_candles(close_px=3000.0),
        report=report,
        advice=_make_advice(),
        snap=good_snap,
        snap_fetched_at=now,
    )
    assert res["status"] == "BLOCKED"
    assert expected_substr.lower() in res["reason"].lower()
    assert fake.open_submissions == []


@pytest.mark.asyncio
async def test_buy_and_sell_recalculate_sizing_from_live_quote_submit_once_and_block_replay(tmp_path: Path) -> None:
    """Closed candle close is 3000.0, while live broker quote moved to 3004.80/3005.00 (BUY) and
    2995.00/2995.20 (SELL). Assert lot size is recalculated from the live quote (NOT closed candle),
    submitted exactly once, and replaying the exact same signal_id submits zero additional orders.
    """
    ctx = _make_isolated_ctx(tmp_path, auto_trade=True, max_spread_points=0.80)
    now = utc_now()
    # Balance $2,000, risk 1% = $20; contract_size=100
    snap = {"account_state": {"balance": 2000.0, "equity": 2000.0}, "positions": []}

    # --- BUY ---
    # Closed candle close=3000.0, SL=2995.0 (5pt candle stop -> would be 0.04 lots).
    # Validated live quote ask=3005.0 (10pt live stop -> MUST be $20 / (10 * 100) = 0.02 lots!).
    buy_quote = Tick(instrument="XAUUSD", bid=3004.80, ask=3005.00, timestamp=now - timedelta(seconds=1))
    fake_buy = FakeBrokerAdapter(snapshot=snap, quote=buy_quote)
    buy_report = _make_report(
        signal_id="XAUUSD:M1:happy-buy-1:BUY",
        direction=SignalDirection.BUY,
        entry_price=3000.0,
        stop_loss=2995.0,
        take_profit=3015.0,
    )
    res_buy = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake_buy,
        sym="XAUUSD",
        spec=fake_buy.spec,
        closed_candles=_make_closed_candles(close_px=3000.0),
        report=buy_report,
        advice=_make_advice(),
        snap=snap,
        snap_fetched_at=now,
    )
    assert res_buy["status"] == "PLACED"
    assert len(fake_buy.open_submissions) == 1
    assert fake_buy.open_submissions[0]["side"] == "buy"
    assert fake_buy.open_submissions[0]["volume"] == Decimal("0.02")

    # Replay exact same BUY signal -> MUST NOT submit again!
    res_buy_replay = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake_buy,
        sym="XAUUSD",
        spec=fake_buy.spec,
        closed_candles=_make_closed_candles(close_px=3000.0),
        report=buy_report,
        advice=_make_advice(),
        snap=snap,
        snap_fetched_at=now,
    )
    assert res_buy_replay["status"] == "SKIPPED"
    assert "duplicate signal blocked" in res_buy_replay["reason"].lower()
    assert len(fake_buy.open_submissions) == 1

    # --- SELL ---
    # Closed candle close=3000.0, SL=3005.0 (5pt candle stop -> would be 0.04 lots).
    # Validated live quote bid=2995.00, ask=2995.20 (10pt live stop -> MUST be 0.02 lots!).
    sell_quote = Tick(instrument="XAUUSD", bid=2995.00, ask=2995.20, timestamp=now - timedelta(seconds=1))
    fake_sell = FakeBrokerAdapter(snapshot=snap, quote=sell_quote)
    sell_report = _make_report(
        signal_id="XAUUSD:M1:happy-sell-1:SELL",
        direction=SignalDirection.SELL,
        entry_price=3000.0,
        stop_loss=3005.0,
        take_profit=2985.0,
    )
    res_sell = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake_sell,
        sym="XAUUSD",
        spec=fake_sell.spec,
        closed_candles=_make_closed_candles(close_px=3000.0),
        report=sell_report,
        advice=_make_advice(),
        snap=snap,
        snap_fetched_at=now,
    )
    assert res_sell["status"] == "PLACED"
    assert len(fake_sell.open_submissions) == 1
    assert fake_sell.open_submissions[0]["side"] == "sell"
    assert fake_sell.open_submissions[0]["volume"] == Decimal("0.02")

    # Replay exact same SELL signal -> MUST NOT submit again!
    res_sell_replay = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake_sell,
        sym="XAUUSD",
        spec=fake_sell.spec,
        closed_candles=_make_closed_candles(close_px=3000.0),
        report=sell_report,
        advice=_make_advice(),
        snap=snap,
        snap_fetched_at=now,
    )
    assert res_sell_replay["status"] == "SKIPPED"
    assert "duplicate signal blocked" in res_sell_replay["reason"].lower()
    assert len(fake_sell.open_submissions) == 1


# ==============================================================================
# 5. Immediate pre-submission recheck (mid-flight Kill Switch, Auto-Trade OFF, non-demo, stale/drifted quote/snap)
# ==============================================================================


@pytest.mark.asyncio
async def test_kill_switch_activated_between_evaluation_and_submission_blocks_with_zero_orders(tmp_path: Path) -> None:
    ctx = _make_isolated_ctx(tmp_path, auto_trade=True, kill_switch=False)
    now = utc_now()
    snap = {"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": []}
    tick = Tick(instrument="XAUUSD", bid=2999.90, ask=3000.10, timestamp=now - timedelta(seconds=1))

    # Activate kill switch right after initial RiskManager evaluation (inside pre-submit verify_demo_account!)
    fake = FakeBrokerAdapter(
        snapshot=snap,
        quote=tick,
        on_verify_demo=lambda: ctx.store.set_kill_switch(True, reason="Emergency stop mid-flight"),
    )
    report = _make_report(signal_id="XAUUSD:M1:race-ks:BUY", direction=SignalDirection.BUY)
    res = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake,
        sym="XAUUSD",
        spec=fake.spec,
        closed_candles=_make_closed_candles(),
        report=report,
        advice=_make_advice(),
        snap=snap,
        snap_fetched_at=now,
    )
    assert res["status"] == "BLOCKED"
    assert "kill switch activated before order submission" in res["reason"].lower()
    assert fake.open_submissions == []


@pytest.mark.asyncio
async def test_auto_trade_disabled_or_quote_degraded_or_position_opened_midflight_blocks_zero_orders(
    tmp_path: Path,
) -> None:
    now = utc_now()
    snap = {"account_state": {"balance": 5000.0, "equity": 5000.0}, "positions": []}
    good_tick = Tick(instrument="XAUUSD", bid=2999.90, ask=3000.10, timestamp=now - timedelta(seconds=1))

    # (a) Auto-Trade toggled OFF between evaluation and submission
    ctx1 = _make_isolated_ctx(tmp_path / "c1", auto_trade=True)
    fake1 = FakeBrokerAdapter(
        snapshot=snap,
        quote=good_tick,
        on_verify_demo=lambda: ctx1.store.set_auto_trade(False),
    )
    res1 = await ctx1.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake1, sym="XAUUSD", spec=fake1.spec, closed_candles=_make_closed_candles(),
        report=_make_report(signal_id="sig-race-auto"), advice=_make_advice(), snap=snap, snap_fetched_at=now,
    )
    assert res1["status"] == "BLOCKED"
    assert "auto-trade was disabled before order submission" in res1["reason"].lower()
    assert fake1.open_submissions == []

    # (b) Quote turns stale between initial check (call 1) and pre-submission recheck (call 2)
    ctx2 = _make_isolated_ctx(tmp_path / "c2", auto_trade=True)
    stale_tick = Tick(instrument="XAUUSD", bid=2999.90, ask=3000.10, timestamp=now - timedelta(seconds=40))
    fake2 = FakeBrokerAdapter(
        snapshot=snap,
        on_get_quote=lambda n: good_tick if n == 1 else stale_tick,
    )
    res2 = await ctx2.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake2, sym="XAUUSD", spec=fake2.spec, closed_candles=_make_closed_candles(),
        report=_make_report(signal_id="sig-race-quote"), advice=_make_advice(), snap=snap, snap_fetched_at=now,
    )
    assert res2["status"] == "BLOCKED"
    assert "pre-submission quote check failed" in res2["reason"].lower()
    assert "stale broker quote" in res2["reason"].lower()
    assert fake2.open_submissions == []

    # (c) Another open position appears on fresh pre-submission snapshot -> max_open_trades blocks
    ctx3 = _make_isolated_ctx(tmp_path / "c3", auto_trade=True)
    snap_with_pos = {
        "account_state": {"balance": 5000.0, "equity": 5000.0},
        "positions": [{"position_id": "pos-new", "instrument": "XAUUSD", "direction": "BUY", "volume": 0.01, "open_price": 3000.0}],
    }
    fake3 = FakeBrokerAdapter(
        snapshot=snap_with_pos,
        quote=good_tick,
    )
    res3 = await ctx3.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake3, sym="XAUUSD", spec=fake3.spec, closed_candles=_make_closed_candles(),
        report=_make_report(signal_id="sig-race-pos"), advice=_make_advice(), snap=snap, snap_fetched_at=now,
    )
    assert res3["status"] == "BLOCKED"
    assert "max open trades limit reached" in res3["reason"].lower()
    assert fake3.open_submissions == []

    # (d) Demo verification fails at pre-submission recheck
    ctx4 = _make_isolated_ctx(tmp_path / "c4", auto_trade=True)
    fake4 = FakeBrokerAdapter(snapshot=snap, quote=good_tick, demo_ok=False)
    res4 = await ctx4.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake4, sym="XAUUSD", spec=fake4.spec, closed_candles=_make_closed_candles(),
        report=_make_report(signal_id="sig-race-demo"), advice=_make_advice(), snap=snap, snap_fetched_at=now,
    )
    assert res4["status"] == "BLOCKED"
    assert "demo account verification failed" in res4["reason"].lower()
    assert fake4.open_submissions == []


# ==============================================================================
# 6. Protective position management remains separate from blocking new entries
# ==============================================================================


@pytest.mark.asyncio
async def test_protective_position_management_still_runs_when_new_entries_are_blocked(tmp_path: Path) -> None:
    """With Auto-Trade OFF and Kill Switch ON, new entries are strictly blocked (0 opens),
    while risk-reducing protective management on an already-open tracked position can still close it.
    """
    ctx = _make_isolated_ctx(tmp_path, auto_trade=False, kill_switch=True)
    now = utc_now()
    ctx.live_loop.exit_config = ExitConfig(
        sl_atr_mult=1.3,
        tp_atr_mult=2.4,
        max_bars=48,
        use_partial_close=True,
        use_breakeven_lock=True,
        use_atr_trail=False,
        use_time_exit=True,
        use_flat_before_break=False,
        use_momentum_exit=False,
    )
    # Seed an existing open BUY trade at 3000 (SL=2995, risk=5) that is now at +1.2R (bid=3006.0)
    ctx.store.save_tracked_demo_trade(
        "pos-existing-1",
        "XAUUSD",
        {
            "position_id": "pos-existing-1",
            "instrument": "XAUUSD",
            "regime": "TIGHT_SCALP",
            "side": "BUY",
            "entry_price": 3000.0,
            "stop_loss": 2995.0,
            "take_profit": 3015.0,
            "opened_at": (now - timedelta(minutes=5)).isoformat(),
            "max_bars": 48,
            "atr_14": 2.0,
            "partial_tp_taken": False,
            "breakeven_armed": False,
            "trailing_stop_price": None,
            "peak_r": 0.0,
        },
    )
    snap_open = {
        "account_state": {"balance": 5000.0, "equity": 5060.0},
        "positions": [
            {
                "position_id": "pos-existing-1",
                "instrument": "XAUUSD",
                "direction": "BUY",
                "volume": 0.04,
                "open_price": 3000.0,
            }
        ],
    }
    tick_profit = Tick(instrument="XAUUSD", bid=3006.00, ask=3006.20, timestamp=now - timedelta(seconds=1))
    fake = FakeBrokerAdapter(snapshot=snap_open, quote=tick_profit)
    ctx.get_exness_adapter = lambda: fake  # type: ignore[method-assign]

    # New entry MUST remain blocked
    entry_res = await ctx.live_loop._maybe_execute_demo_auto_trade(
        adapter=fake, sym="XAUUSD", spec=fake.spec, closed_candles=_make_closed_candles(),
        report=_make_report(signal_id="sig-blocked-by-ks"), advice=_make_advice(), snap=snap_open, snap_fetched_at=now,
    )
    assert entry_res["status"] in ("DISABLED", "BLOCKED")
    assert fake.open_submissions == []

    # Protective risk-reducing partial close STILL executes independently!
    await ctx.live_loop._manage_open_demo_profits("XAUUSD")
    assert len(fake.close_submissions) == 1
    assert fake.close_submissions[0]["position_id"] == "pos-existing-1"
    assert fake.open_submissions == []
