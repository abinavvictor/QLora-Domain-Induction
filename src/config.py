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
    # Default is "qlora_local" (M_tuned) — replaces legacy Groq baseline in production.
    # "qlora_peft" loads the trained adapter directly in-process.
    # "groq" is retained solely as the Section VIII evaluation baseline (M_base).
    auditor_provider: Literal["qlora_local", "qlora_peft", "groq", "mock"] = Field(
        default="qlora_local",
        alias="AUDITOR_PROVIDER",
    )

    # Local QLoRA hot-swappable inference server & trained adapter paths (M_tuned)
    qlora_base_url: str = Field(
        default="http://127.0.0.1:8001/v1",
        alias="QLORA_BASE_URL",
    )
    qlora_base_model_id: str = Field(
        default="meta-llama/Llama-3.1-8B-Instruct",
        alias="QLORA_BASE_MODEL_ID",
    )
    qlora_model_name: str = Field(
        default="sentinel-auditor-qlora-8b",
        alias="QLORA_MODEL_NAME",
    )
    qlora_adapter_name: str = Field(
        default="chargeback-v1",
        alias="QLORA_ADAPTER_NAME",
    )
    qlora_adapter_path: str = Field(
        default="artifacts/active_adapter",
        alias="QLORA_ADAPTER_PATH",
    )
    qlora_serving_backend: Literal["auto", "peft", "mock"] = Field(
        default="auto",
        alias="QLORA_SERVING_BACKEND",
    )
    qlora_api_key: str = Field(
        default="local-dev-key",
        alias="QLORA_API_KEY",
    )

    # Legacy Groq Baseline (retained ONLY for Section VIII M_base paired evaluation)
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
