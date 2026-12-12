"""Endpoint-substitutable Auditor Model Providers (Section VI-E).

Supports seamless endpoint substitution with zero structural change to the
Auditor Agent client code:
  1. QLoRALocalProvider (M_tuned): Local OpenAI-compatible LoRA hot-swapping
     inference server (vLLM --enable-lora or built-in src/serving/lora_server.py).
  2. GroqBaselineProvider (M_base): Groq-hosted Llama-3.3-70B production baseline.
  3. DeterministicMockProvider: Deterministic offline/CI provider simulating
     both an un-adapted generic baseline and a domain-induced QLoRA model for
     unit tests and local dry-runs.
"""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

from src.config import Settings, get_settings


@dataclass
class ModelInvocationResult:
    """Structured output returned by any Auditor model provider."""

    raw_output: str
    model_id: str
    provider_name: str
    latency_ms: float
    adapter_name: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


class AuditorModelProvider(ABC):
    """Abstract interface for any model M occupying state v_infer."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        ...

    @abstractmethod
    async def generate(self, messages: List[Dict[str, str]]) -> ModelInvocationResult:
        ...


class QLoRALocalProvider(AuditorModelProvider):
    """Calls a locally hosted LoRA-capable OpenAI-compatible inference server.

    Compatible with:
      - Built-in FastAPI PEFT server (`src/serving/lora_server.py`)
      - vLLM (`--enable-lora --lora-modules chargeback-v1=/path/to/adapter`)
      - Ollama / TGI / LM Studio OpenAI-compatible endpoints
    """

    def __init__(
        self,
        base_url: str,
        model_name: str,
        adapter_name: Optional[str] = None,
        api_key: str = "local-dev-key",
        temperature: float = 0.0,
        max_tokens: int = 384,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._adapter_name = adapter_name
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds

    @property
    def model_id(self) -> str:
        if self._adapter_name:
            return f"qlora://{self._model_name}/{self._adapter_name}"
        return f"qlora://{self._model_name}"

    async def generate(self, messages: List[Dict[str, str]]) -> ModelInvocationResult:
        endpoint = f"{self._base_url}/chat/completions"
        # When hot-swapping adapters on vLLM or our LoRA server, pass adapter_name
        payload: Dict[str, Any] = {
            "model": self._adapter_name or self._model_name,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "extra_body": {"adapter_name": self._adapter_name} if self._adapter_name else {},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = data.get("choices") or []
        content = choices[0]["message"]["content"] if choices else ""
        usage = data.get("usage") or {}

        return ModelInvocationResult(
            raw_output=content,
            model_id=self.model_id,
            provider_name="qlora_local",
            latency_ms=round(elapsed_ms, 2),
            adapter_name=self._adapter_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class GroqBaselineProvider(AuditorModelProvider):
    """Groq-hosted Llama-3.3-70B baseline (M_base from Sentinel Recover [1])."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "llama-3.3-70b-versatile",
        temperature: float = 0.0,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._temperature = temperature

    @property
    def model_id(self) -> str:
        return f"groq://{self._model_name}"

    async def generate(self, messages: List[Dict[str, str]]) -> ModelInvocationResult:
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=self._model_name,
            temperature=self._temperature,
            api_key=self._api_key or None,
        )
        t0 = time.perf_counter()
        response = await llm.ainvoke(messages)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        content = response.content if isinstance(response.content, str) else str(response.content)
        return ModelInvocationResult(
            raw_output=content,
            model_id=self.model_id,
            provider_name="groq",
            latency_ms=round(elapsed_ms, 2),
        )


class DeterministicMockProvider(AuditorModelProvider):
    """Offline deterministic provider for CI, local demos, and protocol verification.

    Supports `profile` modes:
      - "tuned": Simulates a domain-adapted QLoRA adapter with strict format
        adherence, calibrated confidence, and accurate edge-case handling.
      - "baseline_generic": Simulates an un-adapted general model with occasional
        format drift, lower confidence on domain edge cases, and transit confusion.
      - "adversarial": Emits malformed/garbage/contradictory strings to stress-test
        Theorem 1 & Proposition 1 (bounded termination regardless of model behavior).
    """

    def __init__(
        self,
        profile: str = "tuned",
        model_label: Optional[str] = None,
        simulated_latency_ms: float = 12.0,
    ) -> None:
        self._profile = profile
        self._model_label = model_label or f"mock://{profile}"
        self._simulated_latency_ms = simulated_latency_ms

    @property
    def model_id(self) -> str:
        return self._model_label

    @staticmethod
    def _extract_json_block(text: str, key: str) -> Dict[str, Any]:
        pattern = rf"^{re.escape(key)}:\s*(\{{.*\}})\s*$"
        match = re.search(pattern, text, flags=re.MULTILINE)
        if not match:
            return {}
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return {}

    async def generate(self, messages: List[Dict[str, str]]) -> ModelInvocationResult:
        t0 = time.perf_counter()
        user_content = messages[-1]["content"] if messages else ""
        tx = self._extract_json_block(user_content, "transaction")
        ev = self._extract_json_block(user_content, "evidence")

        order_id = tx.get("order_id", "UNKNOWN")
        db_status = str(ev.get("order_status_db", "UNKNOWN")).upper()
        shippo_status = str(ev.get("shippo_status", "UNKNOWN")).upper()
        stripe_pi = ev.get("stripe_pi_id")
        has_pi = bool(stripe_pi and str(stripe_pi).upper() not in ("", "MISSING", "NONE", "N/A"))
        fraud_ind = str(ev.get("fraud_indicator", "INCONCLUSIVE")).upper()
        prior_disputes = int(tx.get("customer_prior_disputes", 0) or 0)

        if self._profile == "adversarial":
            raw = "I think maybe refund? Or deny? Uncertain! No structured fields."
        elif self._profile == "baseline_generic":
            # Generic un-adapted LLM makes classic edge-case errors:
            # 1) Low confidence on DB-only delivered when Shippo is UNKNOWN
            # 2) Occasional malformed response when customer has prior disputes
            # 3) Misclassifies DB=Lost + Shippo=DELIVERED conflict
            if "LOST" in db_status and shippo_status == "DELIVERED":
                raw = (
                    "verdict: deny\n"
                    "confidence: 0.72\n"
                    f"rationale: Carrier says delivered for {order_id} despite internal lost flag."
                )
            elif "DELIVERED" in db_status and shippo_status == "UNKNOWN":
                raw = (
                    "verdict: deny\n"
                    "confidence: 0.68\n"
                    f"rationale: Internal DB shows delivered for {order_id}, though carrier tracking is unavailable."
                )
            elif shippo_status == "DELIVERED":
                if prior_disputes >= 3:
                    # Simulate occasional format drift
                    raw = f"Based on the carrier confirming delivery for {order_id}, we should reject this dispute."
                else:
                    raw = (
                        "verdict: deny\n"
                        "confidence: 0.89\n"
                        f"rationale: Carrier tracking confirms DELIVERED for {order_id} (DB: {db_status}), contradicting non-delivery claim."
                    )
            elif shippo_status in ("FAILURE", "RETURNED") and has_pi:
                raw = (
                    "verdict: approve\n"
                    "confidence: 0.86\n"
                    f"rationale: Carrier reports {shippo_status} for {order_id} and Stripe PI {stripe_pi} is verified."
                )
            else:
                raw = (
                    "verdict: escalate\n"
                    "confidence: 0.61\n"
                    f"rationale: Insufficient or conflicting DB ({db_status}) and carrier ({shippo_status}) evidence for {order_id}."
                )
        else:
            # Domain-induced QLoRA profile: strictly adheres to verdict_rules_snapshot
            if shippo_status == "TRANSIT":
                raw = (
                    "verdict: escalate\n"
                    "confidence: 0.94\n"
                    f"rationale: Order {order_id} carrier status is TRANSIT (DB: {db_status}); package is still moving and cannot be denied or refunded automatically."
                )
            elif "LOST" in db_status and shippo_status == "DELIVERED":
                raw = (
                    "verdict: escalate\n"
                    "confidence: 0.92\n"
                    f"rationale: Order {order_id} exhibits a DB/carrier conflict (DB: {db_status} vs Shippo: DELIVERED); routing to human specialist for verification."
                )
            elif shippo_status == "DELIVERED":
                raw = (
                    "verdict: deny\n"
                    "confidence: 0.96\n"
                    f"rationale: Carrier tracking confirms DELIVERED for order {order_id} (DB: {db_status}), directly refuting the non-delivery chargeback claim."
                )
            elif "DELIVERED" in db_status and shippo_status in ("UNKNOWN", "ERROR", "N/A", ""):
                raw = (
                    "verdict: deny\n"
                    "confidence: 0.91\n"
                    f"rationale: Order {order_id} internal DB confirms Delivered while carrier telemetry is {shippo_status}; per ruleset v2.0.0 DB confirmation suffices to defend chargeback."
                )
            elif shippo_status in ("FAILURE", "RETURNED") and has_pi:
                raw = (
                    "verdict: approve\n"
                    "confidence: 0.95\n"
                    f"rationale: Carrier confirms {shippo_status} for order {order_id} (DB: {db_status}) and valid Stripe Payment Intent {stripe_pi} is present for full refund."
                )
            elif shippo_status in ("FAILURE", "RETURNED") and not has_pi:
                raw = (
                    "verdict: escalate\n"
                    "confidence: 0.93\n"
                    f"rationale: Carrier confirms {shippo_status} for order {order_id}, but STRIPE_PI_ID is missing; routing to human reviewer to verify payment record."
                )
            else:
                raw = (
                    "verdict: escalate\n"
                    "confidence: 0.90\n"
                    f"rationale: Evidence for order {order_id} is inconclusive (DB: {db_status}, Shippo: {shippo_status}, Fraud: {fraud_ind}); escalating to human compliance review."
                )

        elapsed_ms = max(self._simulated_latency_ms, (time.perf_counter() - t0) * 1000.0)
        return ModelInvocationResult(
            raw_output=raw,
            model_id=self.model_id,
            provider_name=f"mock_{self._profile}",
            latency_ms=round(elapsed_ms, 2),
        )


def create_auditor_provider(
    provider_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> AuditorModelProvider:
    """Factory that performs Section VI-E endpoint substitution."""
    cfg = settings or get_settings()
    selected = (provider_name or cfg.auditor_provider).strip().lower()

    if selected == "qlora_local":
        return QLoRALocalProvider(
            base_url=cfg.qlora_base_url,
            model_name=cfg.qlora_model_name,
            adapter_name=cfg.qlora_adapter_name,
            api_key=cfg.qlora_api_key,
        )
    if selected == "groq":
        return GroqBaselineProvider(
            api_key=cfg.groq_api_key,
            model_name=cfg.groq_model_name,
        )
    if selected == "mock_baseline":
        return DeterministicMockProvider(profile="baseline_generic", model_label="mock://groq-baseline-70b")
    if selected == "mock_adversarial":
        return DeterministicMockProvider(profile="adversarial", model_label="mock://adversarial")
    return DeterministicMockProvider(profile="tuned", model_label="mock://qlora-domain-8b")
