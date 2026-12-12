"""Central configuration for QLoRA Domain Induction & Sentinel Recover v2."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database (PostgreSQL in production; SQLite for zero-setup local dev/tests)
    database_url: str = Field(
        default="sqlite:///./sentinel_qlora.db",
        alias="DATABASE_URL",
    )

    # Model provider selection (Section VI-E endpoint substitution)
    auditor_provider: Literal["qlora_local", "groq", "mock"] = Field(
        default="mock",
        alias="AUDITOR_PROVIDER",
    )

    # Local QLoRA hot-swappable inference server (M_tuned)
    qlora_base_url: str = Field(
        default="http://127.0.0.1:8001/v1",
        alias="QLORA_BASE_URL",
    )
    qlora_model_name: str = Field(
        default="sentinel-auditor-qlora-8b",
        alias="QLORA_MODEL_NAME",
    )
    qlora_adapter_name: str = Field(
        default="chargeback-v1",
        alias="QLORA_ADAPTER_NAME",
    )
    qlora_api_key: str = Field(
        default="local-dev-key",
        alias="QLORA_API_KEY",
    )

    # Groq Baseline (M_base: Llama-3.3-70B)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model_name: str = Field(
        default="llama-3.3-70b-versatile",
        alias="GROQ_MODEL_NAME",
    )

    # Boundary-Verification Checkpoint v_ver & Regulatory HITL Policy (Section VII)
    verification_confidence_tau: float = Field(
        default=0.80,
        ge=0.0,
        le=1.0,
        alias="VERIFICATION_CONFIDENCE_TAU",
    )
    hitl_amount_threshold_usd: float = Field(
        default=500.00,
        ge=0.0,
        alias="HITL_AMOUNT_THRESHOLD_USD",
    )
    retry_ceiling_b: int = Field(
        default=2,
        ge=1,
        le=10,
        alias="RETRY_CEILING_B",
    )
    latency_budget_ms: float = Field(
        default=4000.0,
        gt=0.0,
        alias="LATENCY_BUDGET_MS",
    )
    verdict_rules_version: str = Field(
        default="v2.0.0",
        alias="VERDICT_RULES_VERSION",
    )
    organization_name: str = Field(
        default="Sentinel Financial",
        alias="ORGANIZATION_NAME",
    )

    # External MCP Integrations
    shippo_api_key: str = Field(default="", alias="SHIPPO_API_KEY")
    stripe_secret_key: str = Field(default="", alias="STRIPE_SECRET_KEY")
    resend_api_key: str = Field(default="", alias="RESEND_API_KEY")
    email_from: str = Field(default="abinav.korati@gmail.com", alias="EMAIL_FROM")

    # Dashboard server
    dashboard_host: str = Field(default="127.0.0.1", alias="DASHBOARD_HOST")
    dashboard_port: int = Field(default=8000, alias="DASHBOARD_PORT")


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
