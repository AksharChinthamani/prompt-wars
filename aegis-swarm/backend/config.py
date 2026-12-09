"""Typed runtime configuration with built-in .env loader, Groq support, and Vercel /tmp DB detection."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from project .env without requiring python-dotenv."""
    env_file = BASE_DIR / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present()


def _default_db_path() -> str:
    if os.getenv("AEGIS_DB_PATH"):
        return os.environ["AEGIS_DB_PATH"]
    # Vercel / AWS Lambda serverless filesystems are read-only outside /tmp
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return "/tmp/aegis_swarm.db"
    return str(BASE_DIR / "aegis_swarm.db")


class Settings(BaseModel):
    """Typed runtime settings supporting localhost, Vercel serverless, Render, and Docker."""

    app_name: str = "Aegis Swarm"
    environment: str = Field(default_factory=lambda: os.getenv("AEGIS_ENV", "production"))
    is_serverless: bool = Field(
        default_factory=lambda: bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
    )
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Storage & Scaling
    db_path: str = Field(default_factory=_default_db_path)
    redis_url: str | None = Field(
        default_factory=lambda: os.getenv("REDIS_URL") or None
    )

    # Primary AI Provider: Groq (ultra-fast inference) + optional OpenAI fallback
    groq_api_key: str | None = Field(
        default_factory=lambda: os.getenv("GROQ_API_KEY") or None
    )
    groq_model: str = Field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    )
    groq_fallback_model: str = Field(
        default_factory=lambda: os.getenv("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile")
    )
    openai_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None
    )
    openai_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )

    # Weather & Routing
    openweather_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENWEATHER_API_KEY") or None
    )
    openrouteservice_api_key: str | None = Field(
        default_factory=lambda: os.getenv("OPENROUTESERVICE_API_KEY") or None
    )
    enable_osrm_roads: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_OSRM_ROADS", "true").lower()
        in {"1", "true", "yes"}
    )

    # Resilience, Caching & Simulation
    weather_cache_ttl_seconds: int = Field(
        default_factory=lambda: int(os.getenv("WEATHER_CACHE_TTL_SECONDS", "300"))
    )
    simulation_tick_seconds: float = Field(
        default_factory=lambda: float(os.getenv("SIMULATION_TICK_SECONDS", "4.0"))
    )
    rate_limit_rpm: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_RPM", "300"))
    )
    circuit_breaker_threshold: int = Field(
        default_factory=lambda: int(os.getenv("CIRCUIT_BREAKER_THRESHOLD", "3"))
    )
    circuit_breaker_recovery_seconds: float = Field(
        default_factory=lambda: float(
            os.getenv("CIRCUIT_BREAKER_RECOVERY_SECONDS", "30.0")
        )
    )
    use_mock_apis: bool = Field(
        default_factory=lambda: os.getenv("AEGIS_MOCK_MODE", "false").lower()
        in {"1", "true", "yes"}
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
