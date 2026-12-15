"""Tests for Exness Ed25519 request signing and ExnessDataAdapter (mocked HTTP)."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trading_engine.brokers import ExnessDataAdapter
from trading_engine.brokers import (
    EMPTY_BODY_SHA256_B64URL,
    build_signed_headers,
    load_ed25519_private_key,
)


def _generate_test_keys() -> tuple[Ed25519PrivateKey, str, str]:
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
    hex_128 = (seed + pub).hex()
    pem_text = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    return key, hex_128, pem_text


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def test_load_both_128_hex_and_pkcs8_pem() -> None:
    orig_key, hex_128, pem_text = _generate_test_keys()
    k_hex = load_ed25519_private_key(hex_128)
    k_pem = load_ed25519_private_key(pem_text)

    expected_pub = orig_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    assert k_hex.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ) == expected_pub
    assert k_pem.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ) == expected_pub


def test_load_128_hex_rejects_mismatched_public_half() -> None:
    _, hex_128, _ = _generate_test_keys()
    corrupted = hex_128[:-2] + ("00" if hex_128[-2:] != "00" else "ff")
    with pytest.raises(ValueError, match="does not match"):
        load_ed25519_private_key(corrupted)


def test_signed_get_headers_match_exness_spec() -> None:
    key, _, _ = _generate_test_keys()
    path = "/v1/trading/access-point?account_id=21000218232"
    headers = build_signed_headers(
        api_key="exnsk-demo-key",
        private_key=key,
        method="GET",
        path_with_query=path,
        timestamp_ms=1773656070123,
    )

    assert headers["EXN-API-KEY"] == "exnsk-demo-key"
    assert "EXN-IDEMPOTENCY-KEY" in headers
    assert headers["EXN-IDEMPOTENCY-KEY"] == ""
    assert headers["EXN-TIMESTAMP"] == "1773656070123"
    assert headers["EXN-SIGN-VERSION"] == "1"
    assert "=" not in headers["EXN-DATA"]
    assert "=" not in headers["EXN-SIGN"]

    decoded_payload_bytes = _b64url_decode(headers["EXN-DATA"])
    payload = json.loads(decoded_payload_bytes.decode("utf-8"))
    assert payload == {
        "api_key": "exnsk-demo-key",
        "idempotency_key": "",
        "timestamp": 1773656070123,
        "sign_version": 1,
        "method": "GET",
        "path": path,
        "body_hash": EMPTY_BODY_SHA256_B64URL,
    }

    # Verify Ed25519 signature over the decoded payload bytes
    sig_bytes = _b64url_decode(headers["EXN-SIGN"])
    key.public_key().verify(sig_bytes, decoded_payload_bytes)


@pytest.mark.asyncio
async def test_exness_data_adapter_discovery_and_candles() -> None:
    key, hex_128, _ = _generate_test_keys()
    now = datetime.now(timezone.utc)
    closed_bar_time = (now - timedelta(minutes=15)).replace(second=0, microsecond=0)
    forming_bar_time = (now - timedelta(minutes=1)).replace(second=0, microsecond=0)

    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # Every request must carry valid EXN-* headers and signature
        raw_path = request.url.raw_path.decode("ascii")
        seen_paths.append(f"{request.url.host}{raw_path}")
        payload_bytes = _b64url_decode(request.headers["EXN-DATA"])
        sig_bytes = _b64url_decode(request.headers["EXN-SIGN"])
        key.public_key().verify(sig_bytes, payload_bytes)
        payload = json.loads(payload_bytes.decode("utf-8"))
        assert payload["path"] == raw_path
        assert request.headers["EXN-IDEMPOTENCY-KEY"] == ""

        if request.url.path == "/v1/trading/access-point":
            return httpx.Response(
                200,
                json={"access_point": "https://ap-demo.exness.example", "account_id": "21000218232"},
            )
        if request.url.path == "/v1/configuration/accounts/21000218232/account":
            return httpx.Response(
                200,
                json={
                    "account_id": "21000218232",
                    "account_name": "Ai Trading",
                    "account_type": "Standard",
                    "is_demo": True,
                    "settings": {
                        "currency": "USD",
                        "leverage": "1:2000",
                        "account_status": "active",
                        "trade_mode": "enabled",
                        "execution_mode": "market",
                    },
                },
            )
        if request.url.path == "/v1/configuration/accounts/21000218232/instruments":
            return httpx.Response(200, json={"instruments": ["EURUSD", "XAUUSD", "BTCUSD"]})
        if request.url.path == "/v1/configuration/accounts/21000218232/instruments/XAUUSD/conditions":
            return httpx.Response(
                200,
                json={
                    "instrument": "XAUUSD",
                    "contract_size": "100",
                    "volume_min": "0.01",
                    "volume_max": "100.00",
                    "volume_step": "0.01",
                    "point_digits": 2,
                    "base_currency": "XAU",
                    "quote_currency": "USD",
                },
            )
        if request.url.path == "/v1/market-data/accounts/21000218232/candles":
            return httpx.Response(
                200,
                json={
                    "candles": [
                        {
                            "time": closed_bar_time.isoformat(),
                            "bid": {"open": 2650.0, "high": 2655.0, "low": 2649.0, "close": 2654.0},
                            "ask": {"open": 2650.2, "high": 2655.2, "low": 2649.2, "close": 2654.2},
                            "volume": 320,
                        },
                        {
                            "time": forming_bar_time.isoformat(),
                            "bid": {"open": 2654.0, "high": 2656.0, "low": 2653.5, "close": 2655.5},
                            "ask": {"open": 2654.2, "high": 2656.2, "low": 2653.7, "close": 2655.7},
                            "volume": 45,
                        },
                    ]
                },
            )
        return httpx.Response(404, json={"error": "not_found"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with ExnessDataAdapter(
        api_key="exnsk-demo-key",
        private_key_text=hex_128,
        account_id="21000218232",
        discovery_base_url="https://gateway.exness.example",
        http_client=client,
    ) as adapter:
        ap = await adapter.discover_access_point()
        assert ap == "https://ap-demo.exness.example"

        acct = await adapter.get_account_info()
        assert acct.is_demo is True
        assert acct.account_id == "21000218232"

        gold = await adapter.find_gold_symbol()
        assert gold == "XAUUSD"

        spec = await adapter.get_instrument_spec("XAUUSD")
        assert str(spec.contract_size) == "100"
        assert str(spec.volume_min) == "0.01"

        candles = await adapter.get_candles("XAUUSD", "M5", count=2)
        assert len(candles) == 2
        assert candles[0].is_closed is True
        assert candles[1].is_closed is False
        assert candles[0].ask_close == 2654.2
        assert candles[0].close_spread == 0.2

    await client.aclose()
    # Discovery should be cached and called only once
    discovery_calls = [p for p in seen_paths if "/v1/trading/access-point" in p]
    assert len(discovery_calls) == 1


@pytest.mark.asyncio
async def test_demo_order_signing_and_live_account_hard_block() -> None:
    key, hex_128, _ = _generate_test_keys()

    def make_handler(is_demo: bool):
        def handler(request: httpx.Request) -> httpx.Response:
            payload_bytes = _b64url_decode(request.headers["EXN-DATA"])
            sig_bytes = _b64url_decode(request.headers["EXN-SIGN"])
            key.public_key().verify(sig_bytes, payload_bytes)

            if request.url.path == "/v1/trading/access-point":
                return httpx.Response(
                    200,
                    json={"access_point": "https://ap-demo.exness.example", "account_id": "21000218232"},
                )
            if request.url.path.endswith("/account"):
                return httpx.Response(
                    200,
                    json={
                        "account_id": "21000218232",
                        "is_demo": is_demo,
                        "settings": {"currency": "USD", "trade_mode": "enabled"},
                    },
                )
            if request.url.path.endswith("/conditions"):
                return httpx.Response(
                    200,
                    json={
                        "instrument": "XAUUSD",
                        "contract_size": "100",
                        "volume_min": "0.01",
                        "volume_step": "0.01",
                        "volume_max": "100",
                        "point_digits": 3,
                    },
                )
            if request.method == "POST" and request.url.path.endswith("/positions"):
                assert request.headers["EXN-IDEMPOTENCY-KEY"] != ""
                body = json.loads(request.content.decode("utf-8"))
                assert body == {"instrument": "XAUUSD", "side": "buy", "volume": "0.01"}
                return httpx.Response(
                    202,
                    json={"operation_id": "9901", "status": "accepted", "client_request_id": "req-1"},
                )
            if request.url.path.endswith("/operations/9901"):
                return httpx.Response(
                    200,
                    json={"operation_id": "9901", "status": "confirmed", "request_type": "open_position"},
                )
            return httpx.Response(404)

        return handler

    # 1. Demo account succeeds with signed POST + polled confirmation
    demo_client = httpx.AsyncClient(transport=httpx.MockTransport(make_handler(is_demo=True)))
    async with ExnessDataAdapter(
        api_key="exnsk-demo-key",
        private_key_text=hex_128,
        account_id="21000218232",
        discovery_base_url="https://gateway.exness.example",
        http_client=demo_client,
    ) as adapter:
        res = await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01)
        assert res["ack"]["operation_id"] == "9901"
        assert res["operation"]["status"] == "confirmed"
    await demo_client.aclose()

    # 2. Live/non-demo account is strictly blocked before any POST is ever sent
    live_client = httpx.AsyncClient(transport=httpx.MockTransport(make_handler(is_demo=False)))
    async with ExnessDataAdapter(
        api_key="exnsk-demo-key",
        private_key_text=hex_128,
        account_id="21000218232",
        discovery_base_url="https://gateway.exness.example",
        http_client=live_client,
    ) as adapter:
        with pytest.raises(PermissionError, match="non-demo"):
            await adapter.open_demo_position(instrument="XAUUSD", side="buy", volume=0.01)
    await live_client.aclose()
