"""Application settings loaded from environment variables / `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


VALID_TIMEFRAMES = (
    "S1", "S5", "S15",
    "M1", "M3", "M5", "M10", "M15", "M30",
    "H1", "H2", "H4", "D1", "W1", "MN",
)


class Settings(BaseSettings):
    """Typed configuration for DRAGIO trading engine, Exness adapter, LangGraph & FastAPI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Exness Official Trading API ---
    exn_api_key: str = Field(default="", description="Exness API key identifier (EXN-API-KEY).")
    exn_private_key: str = Field(
        default="",
        description="128-hex Ed25519 private key or inline PKCS#8 PEM contents.",
    )
    exn_private_key_file: str = Field(
        default="",
        description="Optional path to an unencrypted PKCS#8 Ed25519 private.pem file.",
    )
    exn_account_id: str = Field(default="", description="Exness trading account ID (uint64 string).")
    exn_discovery_base_url: str = Field(
        default="",
        description="Gateway HTTPS base URL from Exness Key Management DNS widget.",
    )
    exn_user_agent: str = Field(default="DragioGoldTrader/0.1")

    # --- Trading & Market ---
    # Primary strategy target is Gold (XAUUSD); currently active on BTCUSD for 24/7 testing.
    symbol: str = Field(default="BTCUSD")
    timeframe: str = Field(default="M1")
    entry_timeframe_only: str = Field(default="M1")
    candle_lookback: int = Field(default=100, ge=10, le=1000)
    engine_poll_seconds: float = Field(default=15.0, ge=1.0, le=3600.0)

    # --- Risk Limits ---
    paper_initial_balance: float = Field(default=10_000.0, gt=0.0)
    risk_per_trade_pct: float = Field(default=1.0, gt=0.0, le=10.0)
    min_risk_per_trade_pct: float = Field(default=0.5, gt=0.0, le=5.0)
    max_risk_per_trade_pct: float = Field(default=2.0, gt=0.0, le=5.0)
    max_daily_loss_pct: float = Field(default=3.0, gt=0.0, le=50.0)
    max_open_trades: int = Field(default=1, ge=1, le=20)
    max_spread_points: float = Field(default=0.80, gt=0.0)

    # --- Advisory Layer (LangGraph + Gemini AI) ---
    gemini_api_key: str = Field(default="", description="Google Gemini API key for LangGraph nodes.")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", description="Gemini model for LangGraph reasoning & live news.")
    htf_timeframe: str = Field(default="H1", description="Higher timeframe for directional bias.")
    news_cache_minutes: int = Field(default=10, ge=1, le=120)
    advice_expiry_minutes: int = Field(default=15, ge=1, le=1440)
    advisory_provider: Literal["auto", "gemini", "stub"] = Field(default="auto")
    advisory_interval_seconds: float = Field(default=300.0, ge=5.0)

    # --- Persistence & API ---
    online_reinforce_enabled: bool = Field(
        default=False,
        description="Enable online LightGBM specialist reinforcement (disabled during research).",
    )
    allow_live_probe_entries: bool = Field(
        default=False,
        description="Allow 0.34 LEARNING_PROBE and 0.20 momentum-probe live entries (False = research mode, shadow-only).",
    )
    sqlite_db_path: str = Field(default="data/dragio.db")
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    @field_validator("timeframe", "htf_timeframe")
    @classmethod
    def validate_timeframe(cls, value: str) -> str:
        tf = value.strip().upper()
        if tf not in VALID_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe '{value}'. Must be one of {VALID_TIMEFRAMES}.")
        return tf

    @field_validator("exn_discovery_base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    def resolve_exn_private_key(self) -> str:
        """Return raw private key text from env or key file without logging it."""
        if self.exn_private_key.strip():
            # Handle escaped newlines if PEM was stored on one line in .env
            return self.exn_private_key.strip().replace("\\n", "\n")
        if self.exn_private_key_file.strip():
            key_path = Path(self.exn_private_key_file.strip())
            if not key_path.is_file():
                raise FileNotFoundError(f"EXN_PRIVATE_KEY_FILE not found: {key_path}")
            return key_path.read_text(encoding="utf-8").strip()
        return ""

    @property
    def exness_configured(self) -> bool:
        """True when all required Exness API credentials are present."""
        return bool(
            self.exn_api_key.strip()
            and self.exn_account_id.strip()
            and self.exn_discovery_base_url.strip()
            and (self.exn_private_key.strip() or self.exn_private_key_file.strip())
        )

    @property
    def gemini_configured(self) -> bool:
        """True when a Gemini API key is configured in .env."""
        return bool(self.gemini_api_key.strip())

    @property
    def effective_advisory_provider(self) -> str:
        """Resolved advisory provider name ('gemini' when configured & enabled, else 'stub')."""
        if self.advisory_provider == "stub":
            return "stub"
        return "gemini" if self.gemini_configured else "stub"
