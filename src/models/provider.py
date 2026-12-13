"""Endpoint-substitutable Auditor Model Providers (Section VI-E).

Supports seamless endpoint substitution with zero structural change to the
Auditor Agent client code:
  1. QLoRALocalProvider (M_tuned, DEFAULT): Local OpenAI-compatible LoRA
     hot-swapping inference server (vLLM --enable-lora or built-in
     `src/serving/lora_server.py`) — replaces legacy Groq in production.
  2. QLoRAPEFTProvider (M_tuned, in-process): Loads a trained PEFT LoRA
     adapter directory (`artifacts/active_adapter`) directly in-process.
  3. GroqBaselineProvider (M_base, evaluation baseline only): Groq-hosted
     Llama-3.3-70B baseline retained for Section VIII paired McNemar evaluation.
  4. DeterministicMockProvider: Deterministic offline/CI provider simulating
     both an un-adapted generic baseline and a domain-induced QLoRA model for
     unit tests and local dry-runs.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        timeout_seconds: float = 120.0,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._adapter_name = adapter_name
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout_seconds
        self._http_transport = http_transport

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
        client_kwargs: Dict[str, Any] = {"timeout": self._timeout}
        if self._http_transport is not None:
            client_kwargs["transport"] = self._http_transport
        async with httpx.AsyncClient(**client_kwargs) as client:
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


_PEFT_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


class QLoRAPEFTProvider(AuditorModelProvider):
    """Loads a trained PEFT QLoRA adapter directly in-process (M_tuned).

    Eliminates the need for an external Groq API or separate serving process
    when running on a machine with the trained adapter directory (`artifacts/active_adapter`).
    """

    def __init__(
        self,
        adapter_path: str = "artifacts/active_adapter",
        base_model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
        adapter_name: str = "chargeback-v1",
        temperature: float = 0.0,
        max_tokens: int = 384,
    ) -> None:
        self._adapter_path = Path(adapter_path)
        self._base_model_id = base_model_id
        self._adapter_name = adapter_name
        self._temperature = temperature
        self._max_tokens = max_tokens

        # Automatically read base_model_id & adapter_name from adapter_manifest.json / adapter_config.json if present
        manifest_path = self._adapter_path / "adapter_manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._base_model_id = manifest.get("base_model_id", self._base_model_id)
                self._adapter_name = manifest.get("adapter_name", self._adapter_name)
            except Exception:
                pass
        cfg_path = self._adapter_path / "adapter_config.json"
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cfg.get("base_model_name_or_path") and self._base_model_id == "meta-llama/Llama-3.1-8B-Instruct":
                    self._base_model_id = cfg["base_model_name_or_path"]
            except Exception:
                pass

    @property
    def model_id(self) -> str:
        return f"qlora-peft://{self._base_model_id}/{self._adapter_name}"

    def _load_model_and_tokenizer(self) -> Tuple[Any, Any]:
        cfg_path = self._adapter_path / "adapter_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"No trained QLoRA adapter found at '{self._adapter_path}' "
                f"(missing adapter_config.json). Train a domain adapter on a 16-24GB GPU via "
                "`uv run python -m scripts.train_qlora --execute-gpu` or "
                "`notebooks/qlora_domain_induction_colab.ipynb` and place it at "
                "`artifacts/active_adapter/` (or set QLORA_ADAPTER_PATH)."
            )

        cache_key = (self._base_model_id, str(self._adapter_path.resolve()))
        if cache_key in _PEFT_MODEL_CACHE:
            return _PEFT_MODEL_CACHE[cache_key]

        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "PEFT/QLoRA dependencies are not installed. Install with: `uv sync --extra qlora`"
            ) from exc

        local_hf_hub = Path.cwd() / "artifacts" / "hf_cache" / "hub"
        hf_cache_dir = str(local_hf_hub) if local_hf_hub.exists() else None
        load_local_only = False
        if hf_cache_dir is not None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self._base_model_id, use_fast=True, cache_dir=hf_cache_dir, local_files_only=True
                )
                load_local_only = True
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(
                    self._base_model_id, use_fast=True, cache_dir=hf_cache_dir
                )
        else:
            tokenizer = AutoTokenizer.from_pretrained(self._base_model_id, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=(
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                ),
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                self._base_model_id,
                quantization_config=bnb,
                device_map="auto",
                cache_dir=hf_cache_dir,
                local_files_only=load_local_only,
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                self._base_model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                cache_dir=hf_cache_dir,
                local_files_only=load_local_only,
            )

        peft_model = PeftModel.from_pretrained(
            base_model, str(self._adapter_path), adapter_name=self._adapter_name
        )
        peft_model.set_adapter(self._adapter_name)
        peft_model.eval()
        _PEFT_MODEL_CACHE[cache_key] = (peft_model, tokenizer)
        return peft_model, tokenizer

    def _generate_sync(self, messages: List[Dict[str, str]]) -> Tuple[str, int, int]:
        model, tokenizer = self._load_model_and_tokenizer()
        import torch

        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self._max_tokens,
            "do_sample": (self._temperature > 0.0),
            "pad_token_id": tokenizer.eos_token_id,
        }
        if self._temperature > 0.0:
            gen_kwargs["temperature"] = self._temperature
        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        content = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return content, int(inputs["input_ids"].shape[1]), int(len(gen_ids))

    async def generate(self, messages: List[Dict[str, str]]) -> ModelInvocationResult:
        t0 = time.perf_counter()
        content, prompt_tokens, completion_tokens = await asyncio.to_thread(
            self._generate_sync, messages
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ModelInvocationResult(
            raw_output=content,
            model_id=self.model_id,
            provider_name="qlora_peft",
            latency_ms=round(elapsed_ms, 2),
            adapter_name=self._adapter_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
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
    """Factory that performs Section VI-E endpoint substitution.

    Defaults to `qlora_local` (M_tuned), replacing the legacy Groq baseline.
    """
    cfg = settings or get_settings()
    selected = (provider_name or cfg.auditor_provider).strip().lower()

    if selected == "qlora_local":
        return QLoRALocalProvider(
            base_url=cfg.qlora_base_url,
            model_name=cfg.qlora_model_name,
            adapter_name=cfg.qlora_adapter_name,
            api_key=cfg.qlora_api_key,
        )
    if selected == "qlora_peft":
        return QLoRAPEFTProvider(
            adapter_path=cfg.qlora_adapter_path,
            base_model_id=cfg.qlora_base_model_id,
            adapter_name=cfg.qlora_adapter_name,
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
