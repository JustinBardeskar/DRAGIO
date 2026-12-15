"""Official Google Gemini client helper for DRAGIO LangGraph nodes.

Uses the current `google-genai` SDK (`client.interactions.create`) with
`gemini-3.5-flash-lite` by default (fast, high-throughput) + automatic
single-attempt fallback chain if any model hits temporary 503 high demand.
Safely returns None when `GEMINI_API_KEY` is blank or offline so the
deterministic trading engine never stalls.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
)

_NEWS_CACHE_LOCK = threading.Lock()
_NEWS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def resolve_gemini_key(api_key: str | None = None) -> str:
    return (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()


def resolve_gemini_model(model: str | None = None) -> str:
    raw = (model if model is not None else os.getenv("GEMINI_MODEL", "")).strip()
    return raw or DEFAULT_GEMINI_MODEL


def is_gemini_configured(api_key: str | None = None) -> bool:
    return bool(resolve_gemini_key(api_key))


def _create_client(api_key: str, *, timeout_ms: int = 15_000):
    from google import genai

    return genai.Client(
        api_key=api_key,
        http_options={
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )


def _model_candidates(primary: str | None) -> list[str]:
    ordered: list[str] = []
    first = resolve_gemini_model(primary)
    for m in (first, *FALLBACK_GEMINI_MODELS):
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def _call_with_fallback(
    api_key: str,
    *,
    model: str | None = None,
    timeout_ms: int = 15_000,
    **interaction_kwargs: Any,
) -> tuple[str, str]:
    """Call Gemini Interactions API with fast single-attempt fallback across current models."""
    client = _create_client(api_key, timeout_ms=timeout_ms)
    last_exc: Exception | None = None
    for candidate_model in _model_candidates(model):
        try:
            interaction = client.interactions.create(
                model=candidate_model,
                store=False,
                **interaction_kwargs,
            )
            text = (interaction.output_text or "").strip()
            if text:
                return text, candidate_model
        except Exception as exc:
            last_exc = exc
            logger.debug("Gemini model %s unavailable (%s); trying fallback...", candidate_model, exc)
    if last_exc is not None:
        raise last_exc
    return "", resolve_gemini_model(model)


def generate_concise_text(
    prompt: str,
    *,
    system_instruction: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    max_chars: int = 260,
) -> str:
    """Run a fast, stateless Gemini Interactions call returning concise text."""
    key = resolve_gemini_key(api_key)
    if not key:
        return ""
    try:
        kwargs: dict[str, Any] = {"input": prompt}
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        text, _ = _call_with_fallback(key, model=model, timeout_ms=12_000, **kwargs)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as exc:
        logger.debug("Gemini concise text call skipped: %s", exc)
        return ""


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def clear_news_cache() -> None:
    with _NEWS_CACHE_LOCK:
        _NEWS_CACHE.clear()


def _fetch_live_rss_headlines(asset_group: str, limit: int = 6) -> list[str]:
    """Fetch live real-time Gold/BTC macro headlines from public Google News RSS."""
    import ssl
    import xml.etree.ElementTree as ET

    import httpx
    import truststore

    query = (
        "Gold+XAUUSD+OR+Federal+Reserve+FOMC+CPI+NFP+when:1d"
        if asset_group == "GOLD"
        else "Bitcoin+BTCUSD+OR+crypto+ETF+OR+Federal+Reserve+CPI+when:1d"
    )
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    try:
        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        resp = httpx.get(url, verify=ctx, timeout=8.0, follow_redirects=True)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        titles: list[str] = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            if title:
                titles.append(title[:140])
        return titles
    except Exception as exc:
        logger.debug("Live RSS headline fetch failed (%s): %s", asset_group, exc)
        return []


def fetch_live_macro_news(
    symbol: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    cache_minutes: int = 10,
) -> dict[str, Any] | None:
    """Fetch live Gold (XAUUSD) or BTC (BTCUSD) macro news via live RSS + Gemini analysis.

    Results are cached per asset group ('GOLD' or 'BTC') for `cache_minutes`
    so 1-minute prediction loops stay fast and preserve API quota.
    """
    key = resolve_gemini_key(api_key)
    if not key:
        return None

    sym = symbol.strip().upper()
    asset_group = "GOLD" if "XAU" in sym else ("BTC" if "BTC" in sym else sym)
    ttl_seconds = max(60.0, float(cache_minutes) * 60.0)
    now_ts = time.time()

    with _NEWS_CACHE_LOCK:
        cached = _NEWS_CACHE.get(asset_group)
        if cached and (now_ts - cached[0]) < ttl_seconds:
            return dict(cached[1], cached=True)

    rss_headlines = _fetch_live_rss_headlines(asset_group, limit=6)
    asset_focus = (
        "Gold (XAUUSD), Federal Reserve / FOMC, US CPI, PPI, NFP, Treasury yields, DXY, and geopolitical shocks"
        if asset_group == "GOLD"
        else "Bitcoin (BTCUSD), US macro (FOMC/CPI/Fed), crypto ETF flows, regulatory shocks, and exchange/liquidation events"
    )

    headlines_block = (
        "Live breaking headlines (last 24h):\n"
        + "\n".join(f"- {h}" for h in rss_headlines)
        if rss_headlines
        else "No external RSS headlines returned."
    )

    prompt = (
        f"You are a 1-minute scalping macro risk officer for {asset_focus}.\n"
        f"{headlines_block}\n\n"
        "Assess immediate 1-minute scalping news/volatility risk right now based on these headlines.\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{"risk_level": "LOW" | "MEDIUM" | "HIGH", '
        '"action": "ALLOW" | "REDUCE" | "BLOCK", '
        '"events": ["short key headline 1", "short key headline 2"], '
        '"summary": "one concise sentence <= 25 words"}\n'
        "Rules:\n"
        "- HIGH / BLOCK only if an acute breaking shock (live FOMC decision, CPI/NFP release shock, war escalation, flash crash, exchange halt) threatens immediate whipsaw.\n"
        "- MEDIUM / REDUCE if elevated macro/Fed/ETF volatility headlines are active today.\n"
        "- LOW / ALLOW if news is routine commentary or quiet."
    )

    try:
        raw_text, used_model = _call_with_fallback(
            key,
            model=model,
            timeout_ms=15_000,
            input=prompt,
        )
        parsed = _extract_json_object(raw_text)
        if not parsed:
            return None

        risk_level = str(parsed.get("risk_level", "LOW")).strip().upper()
        if risk_level not in ("LOW", "MEDIUM", "HIGH"):
            risk_level = "LOW"

        action = str(parsed.get("action", "ALLOW")).strip().upper()
        if action not in ("ALLOW", "REDUCE", "BLOCK"):
            action = "BLOCK" if risk_level == "HIGH" else ("REDUCE" if risk_level == "MEDIUM" else "ALLOW")

        events = [str(e).strip()[:120] for e in (parsed.get("events") or rss_headlines[:2]) if str(e).strip()][:4]
        summary = str(parsed.get("summary", "")).strip()[:220] or f"Live {asset_group} news scan: {risk_level}."

        result = {
            "asset_group": asset_group,
            "model_used": used_model,
            "risk_level": risk_level,
            "action": action,
            "events": events,
            "summary": summary,
            "cached": False,
        }
        with _NEWS_CACHE_LOCK:
            _NEWS_CACHE[asset_group] = (now_ts, result)
        return result
    except Exception as exc:
        logger.warning("Gemini live macro news analysis failed (%s): %s", asset_group, exc)
        return None
