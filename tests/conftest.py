"""Pytest offline isolation: strip GEMINI_API_KEY and block non-localhost outbound sockets."""

from __future__ import annotations

import os
import socket
from typing import Any

import pytest

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", ""}
_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex


def _extract_host(address: Any) -> str:
    if isinstance(address, tuple) and address:
        return str(address[0]).strip().lower()
    if isinstance(address, str):
        return address.strip().lower()
    return ""


def _guard_address(address: Any) -> None:
    host = _extract_host(address)
    if host not in _ALLOWED_HOSTS:
        raise RuntimeError(f"Outbound network blocked in pytest: {address!r}")


# Scrub before test modules import backend.main
os.environ.pop("GEMINI_API_KEY", None)


@pytest.fixture(autouse=True)
def _offline_test_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove GEMINI_API_KEY and block any outbound network socket except localhost/127.0.0.1."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def _blocked_connect(self: socket.socket, address: Any) -> Any:
        _guard_address(address)
        return _REAL_CONNECT(self, address)

    def _blocked_connect_ex(self: socket.socket, address: Any) -> int:
        _guard_address(address)
        return _REAL_CONNECT_EX(self, address)

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)
    yield
    os.environ.pop("GEMINI_API_KEY", None)
