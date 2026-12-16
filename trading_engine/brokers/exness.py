"""Official Exness Trading API client — Ed25519 signing, market data, and demo-locked execution."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import random
import re
import ssl
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode, urlparse

import httpx
import websockets
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

try:
    import truststore
except ImportError:  # pragma: no cover
    truststore = None  # type: ignore[assignment]

from trading_engine.brokers.paper import MarketDataAdapter
from trading_engine.models import AccountInfo, Candle, InstrumentSpec, Tick, utc_now

logger = logging.getLogger(__name__)

EMPTY_BODY_SHA256_B64URL = "47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU"
_HEX_128_RE = re.compile(r"^[0-9a-fA-F]{128}$")
_UINT64_RE = re.compile(r"^[1-9][0-9]*$")
_MAX_UINT64 = 18_446_744_073_709_551_615

TIMEFRAME_SECONDS: dict[str, int] = {
    "S1": 1, "S5": 5, "S15": 15,
    "M1": 60, "M3": 180, "M5": 300, "M10": 600, "M15": 900, "M30": 1800,
    "H1": 3600, "H2": 7200, "H4": 14400, "D1": 86400, "W1": 604800, "MN": 2592000,
}


def b64url_nopad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def load_ed25519_private_key(raw_key_text: str) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from Exness's 128-hex format or PKCS#8 PEM."""
    text = raw_key_text.strip()
    if not text:
        raise ValueError("Exness private key is empty.")

    if text.startswith("-----BEGIN PRIVATE KEY-----"):
        loaded = serialization.load_pem_private_key(text.encode("utf-8"), password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise ValueError("Expected an Ed25519 PKCS#8 private key.")
        return loaded

    if not _HEX_128_RE.match(text):
        raise ValueError("Expected 128 hex characters or an unencrypted PKCS#8 PEM private key.")

    raw_bytes = bytes.fromhex(text)
    key = Ed25519PrivateKey.from_private_bytes(raw_bytes[:32])
    derived_pub = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    if derived_pub != raw_bytes[32:]:
        raise ValueError("Exness private key public half does not match its 32-byte seed.")
    return key


def build_signed_headers(
    *,
    api_key: str,
    private_key: Ed25519PrivateKey,
    method: str,
    path_with_query: str,
    body: bytes = b"",
    idempotency_key: str | None = None,
    timestamp_ms: int | None = None,
    user_agent: str = "DragioGoldTrader/0.1",
) -> dict[str, str]:
    """Build signed EXN-* headers matching Exness EXN-SIGN-VERSION: 1."""
    upper_method = method.strip().upper()
    if not path_with_query.startswith("/"):
        raise ValueError("Signed path must start with '/'.")

    idem = "" if upper_method == "GET" else ((idempotency_key or "").strip() or str(uuid.uuid4()))
    ts = int(timestamp_ms if timestamp_ms is not None else time.time() * 1000)
    body_hash = EMPTY_BODY_SHA256_B64URL if not body else b64url_nopad(hashlib.sha256(body).digest())

    payload_bytes = json.dumps(
        {
            "api_key": api_key,
            "idempotency_key": idem,
            "timestamp": ts,
            "sign_version": 1,
            "method": upper_method,
            "path": path_with_query,
            "body_hash": body_hash,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    return {
        "User-Agent": user_agent,
        "EXN-API-KEY": api_key,
        "EXN-IDEMPOTENCY-KEY": idem,
        "EXN-TIMESTAMP": str(ts),
        "EXN-SIGN-VERSION": "1",
        "EXN-DATA": b64url_nopad(payload_bytes),
        "EXN-SIGN": b64url_nopad(private_key.sign(payload_bytes)),
    }


class ExnessApiError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.payload = payload


def validate_https_origin(url: str) -> str:
    parsed = urlparse(url.strip())
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Expected an HTTPS origin URL without credentials, path, query, or fragment.")
    return f"https://{parsed.netloc}"


def validate_uint64_id(value: str, label: str = "EXN_ACCOUNT_ID") -> str:
    cleaned = value.strip()
    if not _UINT64_RE.match(cleaned) or int(cleaned) > _MAX_UINT64:
        raise ValueError(f"{label} must be a positive uint64 decimal string.")
    return cleaned


def validate_demo_account_payload(
    data: Any,
    *,
    expected_account_id: str,
) -> tuple[str, bool, str | None]:
    """Strictly validate a broker account payload for demo-only order authorization.

    Requirements:
      - `data` must be a JSON object (`dict`).
      - `is_demo` must be present and literally Python `bool` `True` (rejects `False`,
        strings like `"true"`, numbers like `1`/`0`, `None`, and missing keys).
      - `account_id` must be explicitly present as a non-empty string matching
        `expected_account_id` (never substitutes the configured ID for a missing field).
    Returns `(parsed_account_id, is_verified_demo, rejection_reason)`.
    """
    if not isinstance(data, dict):
        return "", False, "malformed account response (expected JSON object)"

    if "account_id" not in data:
        return "", False, "missing 'account_id' field in broker account response"
    raw_id = data["account_id"]
    if raw_id is None:
        return "", False, "null 'account_id' field in broker account response"
    if isinstance(raw_id, bool) or not isinstance(raw_id, str):
        return (
            "",
            False,
            f"invalid non-string 'account_id' ({type(raw_id).__name__}: {raw_id!r}) in broker account response",
        )
    parsed_id = raw_id.strip()
    if not parsed_id:
        return "", False, "empty 'account_id' field in broker account response"
    if parsed_id != expected_account_id.strip():
        return (
            parsed_id,
            False,
            f"account_id mismatch (broker returned {parsed_id!r}, configured {expected_account_id!r})",
        )

    if "is_demo" not in data:
        return parsed_id, False, "missing 'is_demo' field in broker account response"
    raw_is_demo = data["is_demo"]
    if raw_is_demo is None:
        return parsed_id, False, "null 'is_demo' field in broker account response"
    if type(raw_is_demo) is not bool:
        return (
            parsed_id,
            False,
            f"invalid non-boolean 'is_demo' value ({type(raw_is_demo).__name__}: {raw_is_demo!r})",
        )
    if raw_is_demo is not True:
        return parsed_id, False, "non-demo account (is_demo is False)"

    return parsed_id, True, None


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int = 10, window_seconds: float = 1.0) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(0.1, window_seconds)
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    def update(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max(1, int(max_requests * 0.9))
        self.window_seconds = max(0.1, float(window_seconds))

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    return
                await asyncio.sleep(max(0.01, (self._timestamps[0] + self.window_seconds) - now + 0.02))


class ExnessDataAdapter(MarketDataAdapter):
    """Async Exness Official Trading API client (data + demo-locked test execution)."""

    def __init__(
        self,
        *,
        api_key: str,
        private_key_text: str,
        account_id: str,
        discovery_base_url: str,
        user_agent: str = "DragioGoldTrader/0.1",
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("EXN_API_KEY is required.")
        self.api_key = api_key.strip()
        self._private_key = load_ed25519_private_key(private_key_text)
        self.account_id = validate_uint64_id(account_id)
        self.discovery_base_url = validate_https_origin(discovery_base_url)
        self.user_agent = user_agent
        self._owns_client = http_client is None
        self._ssl_context: ssl.SSLContext = (
            truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            if truststore is not None
            else ssl.create_default_context()
        )
        self._client = http_client or httpx.AsyncClient(
            timeout=timeout_seconds, follow_redirects=False, verify=self._ssl_context
        )
        self._access_point: str | None = None
        self._access_point_account_id: str | None = None
        self._verified_demo_key: tuple[str, str, str] | None = None
        self._verified_account_info: AccountInfo | None = None
        self._clock_offset_ms: int = 0
        self._rate_limiter = SlidingWindowRateLimiter(max_requests=10, window_seconds=1.0)
        self._max_candles_per_request: int = 500
        self._last_ticks: dict[str, Tick] = {}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "ExnessDataAdapter":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @staticmethod
    def _safe_json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except Exception:
            return response.text[:500]

    def _update_clock_offset_from_response(self, response: httpx.Response) -> bool:
        """Calibrate local clock drift against Exness HTTP Date header (handles Windows/VPS skew)."""
        date_hdr = response.headers.get("Date")
        if not date_hdr:
            return False
        try:
            server_dt = parsedate_to_datetime(date_hdr).astimezone(timezone.utc)
            server_ms = int(server_dt.timestamp() * 1000) + 500  # midpoint of 1s Date resolution
            local_ms = int(time.time() * 1000)
            offset = server_ms - local_ms
            if abs(offset) >= 1000:
                self._clock_offset_ms = offset
                logger.info("Calibrated Exness server clock offset: %+d ms", offset)
                return True
        except Exception:
            pass
        return False

    def _current_timestamp_ms(self) -> int:
        return int(time.time() * 1000) + self._clock_offset_ms

    async def _signed_request(
        self,
        method: str,
        base_url: str,
        path_with_query: str,
        *,
        json_body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        _retry_clock: bool = True,
    ) -> dict[str, Any]:
        await self._rate_limiter.acquire()
        upper_method = method.strip().upper()
        body_bytes = (
            json.dumps(json_body, separators=(",", ":")).encode("utf-8")
            if json_body is not None
            else b""
        )
        headers = build_signed_headers(
            api_key=self.api_key,
            private_key=self._private_key,
            method=upper_method,
            path_with_query=path_with_query,
            body=body_bytes,
            idempotency_key=idempotency_key,
            timestamp_ms=self._current_timestamp_ms(),
            user_agent=self.user_agent,
        )
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        response = await self._client.request(
            upper_method,
            f"{base_url}{path_with_query}",
            headers=headers,
            content=body_bytes if body_bytes else None,
            follow_redirects=False,
        )
        self._update_clock_offset_from_response(response)

        if (
            response.status_code == 401
            and _retry_clock
            and "timestamp" in str(self._safe_json(response)).lower()
        ):
            return await self._signed_request(
                method,
                base_url,
                path_with_query,
                json_body=json_body,
                idempotency_key=idempotency_key,
                _retry_clock=False,
            )

        if 300 <= response.status_code < 400:
            raise ExnessApiError(
                f"Unexpected redirect (HTTP {response.status_code}) on signed Exness request.",
                status_code=response.status_code,
            )
        if response.status_code == 429:
            hdr = response.headers.get("Retry-After")
            raise ExnessApiError(
                "Exness API rate limit exceeded (HTTP 429).",
                status_code=429,
                retry_after=float(hdr) if hdr and hdr.isdigit() else None,
                payload=self._safe_json(response),
            )
        if response.status_code >= 400:
            payload = self._safe_json(response)
            raise ExnessApiError(
                f"Exness API request failed: HTTP {response.status_code} on {path_with_query} ({payload})",
                status_code=response.status_code,
                payload=payload,
            )

        data = self._safe_json(response)
        if not isinstance(data, dict):
            raise ExnessApiError(f"Expected JSON object from {path_with_query}.")
        return data

    async def _signed_get(self, base_url: str, path_with_query: str) -> dict[str, Any]:
        return await self._signed_request("GET", base_url, path_with_query)

    async def discover_access_point(self, force_refresh: bool = False) -> str:
        if (
            self._access_point
            and self._access_point_account_id == self.account_id
            and not force_refresh
        ):
            return self._access_point
        path = f"/v1/trading/access-point?{urlencode({'account_id': self.account_id})}"
        data = await self._signed_get(self.discovery_base_url, path)
        ap = data.get("access_point")
        if not isinstance(ap, str) or not ap:
            raise ExnessApiError("Discovery response missing 'access_point'.", payload=data)
        self._access_point = validate_https_origin(ap)
        self._access_point_account_id = self.account_id
        return self._access_point

    def _build_account_info_from_payload(self, data: dict[str, Any]) -> AccountInfo:
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        raw_id = data.get("account_id")
        parsed_id = raw_id.strip() if isinstance(raw_id, str) else ""
        raw_is_demo = data.get("is_demo")
        is_demo_literal = type(raw_is_demo) is bool and raw_is_demo is True
        return AccountInfo(
            account_id=parsed_id,
            account_name=str(data.get("account_name", "")),
            account_type=str(data.get("account_type", "")),
            is_demo=is_demo_literal,
            currency=str(settings.get("currency", "USD")),
            leverage=str(settings.get("leverage", "")),
            trade_mode=str(settings.get("trade_mode", "enabled")),
            account_status=str(settings.get("account_status", "active")),
        )

    async def verify_demo_account(self, *, force_refresh: bool = True) -> AccountInfo:
        """Verify directly with Exness that `self.account_id` is an explicitly confirmed DEMO account.

        Never reuses verification across accounts, origins, or access points; rejects `False`,
        strings, numbers, `None`, missing fields, and `account_id` mismatches.
        """
        expected_id = validate_uint64_id(self.account_id)
        ap = await self.discover_access_point(force_refresh=(self._access_point_account_id != expected_id))
        identity_key = (expected_id, self.discovery_base_url, ap)
        if not force_refresh and self._verified_demo_key == identity_key and self._verified_account_info is not None:
            return self._verified_account_info

        # Clear any prior verification before checking so failures never leave stale approval
        self._verified_demo_key = None
        self._verified_account_info = None
        data = await self._signed_get(ap, f"/v1/configuration/accounts/{expected_id}/account")
        _, ok, reason = validate_demo_account_payload(data, expected_account_id=expected_id)
        if not ok:
            raise PermissionError(
                f"Blocked order mutation on account #{expected_id}: {reason}. "
                "Only verified DEMO accounts matching the configured account_id are permitted."
            )
        info = self._build_account_info_from_payload(data)
        self._verified_demo_key = identity_key
        self._verified_account_info = info
        return info

    async def _assert_demo_account(self, *, force_refresh: bool = True) -> AccountInfo:
        return await self.verify_demo_account(force_refresh=force_refresh)

    async def get_limits(self) -> dict[str, Any]:
        ap = await self.discover_access_point()
        data = await self._signed_get(ap, f"/v1/configuration/accounts/{self.account_id}/limits")
        rest = (data.get("limits") or {}).get("rest") or {}
        if isinstance(rest.get("global_account_rate"), dict):
            gr = rest["global_account_rate"]
            self._rate_limiter.update(int(gr.get("limit", 10)), float(gr.get("window_seconds", 1)))
        for m in rest.get("methods", []):
            ml = m.get("limits") or {}
            if "max_candles_per_request" in ml:
                self._max_candles_per_request = int(ml["max_candles_per_request"])
        return data

    async def get_account_info(self) -> AccountInfo:
        ap = await self.discover_access_point()
        data = await self._signed_get(ap, f"/v1/configuration/accounts/{self.account_id}/account")
        return self._build_account_info_from_payload(data)

    async def get_instruments(self, tradable_only: bool = True) -> list[str]:
        ap = await self.discover_access_point()
        suffix = "?tradable_only=true" if tradable_only else ""
        data = await self._signed_get(ap, f"/v1/configuration/accounts/{self.account_id}/instruments{suffix}")
        return [str(s) for s in data.get("instruments", [])]

    async def find_gold_symbol(self, preferred: str = "XAUUSD") -> str | None:
        instruments = await self.get_instruments(tradable_only=True)
        if preferred in instruments:
            return preferred
        upper = {s.upper(): s for s in instruments}
        if preferred.upper() in upper:
            return upper[preferred.upper()]
        return next((s for s in instruments if s.upper().startswith("XAUUSD")), None)

    async def get_instrument_spec(self, instrument: str) -> InstrumentSpec:
        ap = await self.discover_access_point()
        data = await self._signed_get(
            ap, f"/v1/configuration/accounts/{self.account_id}/instruments/{instrument}/conditions"
        )
        return InstrumentSpec(
            instrument=str(data.get("instrument", instrument)),
            contract_size=Decimal(str(data.get("contract_size", "100"))),
            volume_min=Decimal(str(data.get("volume_min", "0.01"))),
            volume_max=Decimal(str(data.get("volume_max", "100.00"))),
            volume_step=Decimal(str(data.get("volume_step", "0.01"))),
            point_digits=int(data.get("point_digits", 2)),
            base_currency=str(data.get("base_currency", "XAU")),
            quote_currency=str(data.get("quote_currency", "USD")),
            trade_mode=str(data.get("trade_mode", "enabled")),
        )

    async def get_candles(
        self,
        instrument: str,
        timeframe: str,
        count: int = 100,
        from_time: datetime | None = None,
        price_type: str = "both",
    ) -> list[Candle]:
        tf = timeframe.upper()
        tf_sec = TIMEFRAME_SECONDS.get(tf)
        if tf_sec is None:
            raise ValueError(f"Unsupported Exness timeframe: {timeframe}")

        bounded = min(max(1, count), self._max_candles_per_request)
        now = utc_now()
        anchor, signed_count = (
            (now, -bounded) if from_time is None else (from_time.astimezone(timezone.utc), bounded)
        )
        query = urlencode(
            {
                "instrument": instrument,
                "timeframe": tf,
                "price_type": price_type,
                "from": anchor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "count": signed_count,
            }
        )
        ap = await self.discover_access_point()
        data = await self._signed_get(ap, f"/v1/market-data/accounts/{self.account_id}/candles?{query}")

        candles: list[Candle] = []
        for raw in data.get("candles", []):
            open_time = datetime.fromisoformat(raw["time"]).astimezone(timezone.utc)
            is_closed = (open_time + timedelta(seconds=tf_sec)) <= now
            if "bid" in raw:
                bid, ask = raw["bid"], raw.get("ask") or {}
                candles.append(
                    Candle(
                        instrument=instrument,
                        timeframe=tf,
                        open_time=open_time,
                        open=float(bid["open"]),
                        high=float(bid["high"]),
                        low=float(bid["low"]),
                        close=float(bid["close"]),
                        volume=float(raw.get("volume", 0.0)),
                        ask_open=float(ask["open"]) if "open" in ask else None,
                        ask_high=float(ask["high"]) if "high" in ask else None,
                        ask_low=float(ask["low"]) if "low" in ask else None,
                        ask_close=float(ask["close"]) if "close" in ask else None,
                        is_closed=is_closed,
                    )
                )
            else:
                candles.append(
                    Candle(
                        instrument=instrument,
                        timeframe=tf,
                        open_time=open_time,
                        open=float(raw["open"]),
                        high=float(raw["high"]),
                        low=float(raw["low"]),
                        close=float(raw["close"]),
                        volume=float(raw.get("volume", 0.0)),
                        is_closed=is_closed,
                    )
                )

        # Closed/historical candles are for signal generation only; never populate live tick cache
        # from candle closes or stamp candle prices with utc_now().
        return candles

    async def get_current_quote(self, instrument: str) -> Tick | None:
        """Return the latest verified live broker bid/ask tick (original event timestamp) or None.

        Never fabricates a quote from closed candles, never replaces a missing ask with bid,
        and never stamps old prices with `utc_now()`.
        """
        sym = instrument.strip().upper()
        tick = self._last_ticks.get(instrument) or self._last_ticks.get(sym)
        if tick is None:
            return None
        if (tick.instrument or "").strip().upper() != sym:
            return None
        return tick

    async def get_latest_tick(self, instrument: str) -> Tick:
        tick = await self.get_current_quote(instrument)
        if tick is None:
            raise ExnessApiError(f"No verified live bid/ask quote available for {instrument}.")
        return tick

    async def get_trading_snapshot(self) -> dict[str, Any]:
        ap = await self.discover_access_point()
        return await self._signed_get(ap, f"/v1/trading/accounts/{self.account_id}/snapshot")

    async def get_operation_status(self, operation_id: str) -> dict[str, Any]:
        ap = await self.discover_access_point()
        return await self._signed_get(
            ap, f"/v1/trading/accounts/{self.account_id}/operations/{operation_id}"
        )

    async def _poll_operation(
        self, operation_id: str, *, timeout_seconds: float = 6.0, poll_interval: float = 0.5
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        last: dict[str, Any] = {"operation_id": operation_id, "status": "pending"}
        while time.monotonic() < deadline:
            try:
                last = await self.get_operation_status(operation_id)
                if last.get("status") != "pending":
                    return last
            except ExnessApiError as exc:
                if exc.status_code != 404:
                    raise
            await asyncio.sleep(poll_interval)
        return last

    @staticmethod
    def _format_decimal_str(value: float | Decimal, digits: int) -> str:
        quant = Decimal(10) ** (-digits) if digits > 0 else Decimal(1)
        return format(Decimal(str(value)).quantize(quant), "f")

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
        """Place a market BUY or SELL order on a verified Exness DEMO account."""
        await self._assert_demo_account(force_refresh=True)
        side_lower = side.strip().lower()
        if side_lower not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'.")

        spec = await self.get_instrument_spec(instrument)
        vol_dec = Decimal(str(volume))
        if vol_dec <= 0:
            raise ValueError("volume must be positive.")

        vol_digits = max(0, -spec.volume_step.as_tuple().exponent)
        body: dict[str, Any] = {
            "instrument": instrument,
            "side": side_lower,
            "volume": self._format_decimal_str(vol_dec, vol_digits),
        }
        if stop_loss_price is not None and stop_loss_price > 0:
            body["stop_loss_price"] = self._format_decimal_str(stop_loss_price, spec.point_digits)
        if take_profit_price is not None and take_profit_price > 0:
            body["take_profit_price"] = self._format_decimal_str(take_profit_price, spec.point_digits)

        ap = await self.discover_access_point()
        ack = await self._signed_request(
            "POST",
            ap,
            f"/v1/trading/accounts/{self.account_id}/positions",
            json_body=body,
            idempotency_key=idempotency_key or f"demo-{uuid.uuid4().hex[:16]}",
        )
        op_id = ack.get("operation_id")
        operation = (
            await self._poll_operation(op_id)
            if wait_for_result and isinstance(op_id, str) and op_id
            else None
        )
        return {"request": body, "ack": ack, "operation": operation}

    async def close_demo_position(
        self,
        position_id: str,
        *,
        volume: float | Decimal | None = None,
        idempotency_key: str | None = None,
        wait_for_result: bool = True,
    ) -> dict[str, Any]:
        """Close an open position on a verified Exness DEMO account."""
        await self._assert_demo_account(force_refresh=True)
        pos_id = validate_uint64_id(str(position_id), label="position_id")
        ap = await self.discover_access_point()
        path = f"/v1/trading/accounts/{self.account_id}/positions/{pos_id}"
        if volume is not None and Decimal(str(volume)) > 0:
            path = f"{path}?{urlencode({'volume': format(Decimal(str(volume)), 'f')})}"

        ack = await self._signed_request(
            "DELETE",
            ap,
            path,
            idempotency_key=idempotency_key or f"close-{uuid.uuid4().hex[:16]}",
        )
        op_id = ack.get("operation_id")
        operation = (
            await self._poll_operation(op_id)
            if wait_for_result and isinstance(op_id, str) and op_id
            else None
        )
        return {"position_id": pos_id, "ack": ack, "operation": operation}

    async def stream_ticks(
        self,
        instruments: list[str],
        on_tick: Callable[[Tick], Awaitable[None] | None],
        stop_event: asyncio.Event,
        max_backoff_seconds: float = 30.0,
    ) -> None:
        ws_path = f"/v1/server-events/accounts/{self.account_id}/ws/ticks"
        backoff = 1.0
        while not stop_event.is_set():
            try:
                ap = await self.discover_access_point()
                ws_url = ap.replace("https://", "wss://", 1) + ws_path
                headers = build_signed_headers(
                    api_key=self.api_key,
                    private_key=self._private_key,
                    method="GET",
                    path_with_query=ws_path,
                    timestamp_ms=self._current_timestamp_ms(),
                    user_agent=self.user_agent,
                )
                async with websockets.connect(
                    ws_url,
                    additional_headers=headers,
                    ssl=self._ssl_context,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    backoff = 1.0
                    await ws.send(
                        json.dumps(
                            {
                                "id": f"ticks-{uuid.uuid4().hex[:8]}",
                                "subscribe": {
                                    "event": "ticks",
                                    "instruments": instruments,
                                    "send-last-ticks-on-subscribe": True,
                                },
                            }
                        )
                    )
                    while not stop_event.is_set():
                        try:
                            raw_msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            continue
                        data = json.loads(raw_msg)
                        if (
                            isinstance(data, dict)
                            and data.get("bid") is not None
                            and data.get("ask") is not None
                            and data.get("instrument")
                            and data.get("timestamp")
                        ):
                            try:
                                bid_v = float(data["bid"])
                                ask_v = float(data["ask"])
                                ts_v = datetime.fromisoformat(str(data["timestamp"]).replace("Z", "+00:00"))
                                if ts_v.tzinfo is None:
                                    continue
                                ts_v = ts_v.astimezone(timezone.utc)
                            except (TypeError, ValueError):
                                continue
                            if not (math.isfinite(bid_v) and math.isfinite(ask_v) and bid_v > 0.0 and ask_v >= bid_v):
                                continue
                            tick = Tick(
                                instrument=str(data["instrument"]).strip().upper(),
                                bid=bid_v,
                                ask=ask_v,
                                timestamp=ts_v,
                            )
                            self._last_ticks[tick.instrument] = tick
                            maybe = on_tick(tick)
                            if asyncio.iscoroutine(maybe):
                                await maybe
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if stop_event.is_set():
                    break
                sleep_for = min(max_backoff_seconds, backoff) + random.uniform(0.0, 0.5)
                logger.warning("Exness tick stream dropped (%s); reconnecting in %.1fs", exc, sleep_for)
                backoff = min(max_backoff_seconds, backoff * 2.0)
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)
                except asyncio.TimeoutError:
                    pass
