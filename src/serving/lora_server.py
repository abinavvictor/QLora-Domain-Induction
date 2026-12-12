"""Section VI-E: Hot-Swappable Local LoRA Inference Server (OpenAI-compatible).

Exposes `/v1/chat/completions` plus adapter hot-swap endpoints:
  - `GET  /health`
  - `GET  /v1/models`
  - `GET  /v1/adapters`
  - `POST /v1/adapters/load`      (hot-load a newly trained LoRA adapter)
  - `POST /v1/adapters/activate`  (switch active LoRA adapter without restart)
  - `POST /v1/chat/completions`   (drop-in endpoint substitution for Groq)

Runs in two modes:
  - `backend=peft` (GPU): Loads 4-bit NF4 base model + PEFT adapters in memory
    and hot-swaps adapters via `model.load_adapter(...)` / `model.set_adapter(...)`.
  - `backend=mock` (CPU/local dev): Runs the exact same HTTP contract using
    `DeterministicMockProvider` so endpoint substitution and adapter hot-swapping
    can be tested end-to-end on any machine without CUDA.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.provider import DeterministicMockProvider


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "sentinel-auditor-qlora-8b"
    messages: List[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 384
    extra_body: Dict[str, Any] = Field(default_factory=dict)


class LoadAdapterRequest(BaseModel):
    adapter_name: str
    adapter_path: str
    activate: bool = True


class ActivateAdapterRequest(BaseModel):
    adapter_name: str


class LoRAServingEngine:
    """Manages base quantized model + hot-swappable LoRA adapters."""

    def __init__(self, backend: str = "mock", base_model_id: str = "meta-llama/Llama-3.1-8B-Instruct") -> None:
        self.backend = backend
        self.base_model_id = base_model_id
        self.adapters: Dict[str, str] = {"chargeback-v1": "builtin://mock-tuned-adapter"}
        self.active_adapter: Optional[str] = "chargeback-v1"
        self._tokenizer: Any = None
        self._model: Any = None
        self._mock_tuned = DeterministicMockProvider(profile="tuned", model_label="qlora://chargeback-v1")
        self._mock_untuned = DeterministicMockProvider(profile="baseline_generic", model_label="qlora://untuned-base")

        if self.backend == "peft":
            self._init_peft_base()

    def _init_peft_base(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_id, use_fast=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=bnb,
            device_map="auto",
        )
        self.adapters.clear()
        self.active_adapter = None

    def load_adapter(self, adapter_name: str, adapter_path: str, activate: bool = True) -> Dict[str, Any]:
        if self.backend == "peft":
            from peft import PeftModel

            if not isinstance(self._model, PeftModel):
                self._model = PeftModel.from_pretrained(
                    self._model, adapter_path, adapter_name=adapter_name
                )
            else:
                self._model.load_adapter(adapter_path, adapter_name=adapter_name)
            if activate:
                self._model.set_adapter(adapter_name)
        self.adapters[adapter_name] = adapter_path
        if activate:
            self.active_adapter = adapter_name
        return {
            "status": "loaded",
            "adapter_name": adapter_name,
            "adapter_path": adapter_path,
            "active_adapter": self.active_adapter,
        }

    def activate_adapter(self, adapter_name: str) -> Dict[str, Any]:
        if adapter_name != "base_untuned" and adapter_name not in self.adapters:
            raise KeyError(f"Adapter '{adapter_name}' is not loaded.")
        if self.backend == "peft" and self._model is not None:
            if adapter_name == "base_untuned":
                self._model.disable_adapter_layers()
            else:
                self._model.enable_adapter_layers()
                self._model.set_adapter(adapter_name)
        self.active_adapter = None if adapter_name == "base_untuned" else adapter_name
        return {"status": "activated", "active_adapter": self.active_adapter or "base_untuned"}

    async def complete(self, req: ChatCompletionRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        requested_adapter = (req.extra_body or {}).get("adapter_name") or self.active_adapter
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]

        if self.backend == "peft":
            import torch

            if requested_adapter and requested_adapter in self.adapters:
                self._model.enable_adapter_layers()
                self._model.set_adapter(requested_adapter)
            elif requested_adapter == "base_untuned":
                self._model.disable_adapter_layers()

            prompt_text = self._tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=req.max_tokens,
                    do_sample=(req.temperature > 0.0),
                    temperature=req.temperature if req.temperature > 0.0 else None,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            content = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            prompt_tokens = int(inputs["input_ids"].shape[1])
            completion_tokens = int(len(gen_ids))
        else:
            provider = (
                self._mock_untuned
                if requested_adapter == "base_untuned"
                else self._mock_tuned
            )
            res = await provider.generate(msgs)
            content = res.raw_output
            prompt_tokens = sum(len(m["content"].split()) for m in msgs)
            completion_tokens = len(content.split())

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": requested_adapter or self.base_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "x_qlora_meta": {
                "backend": self.backend,
                "active_adapter": requested_adapter or "base_untuned",
                "latency_ms": latency_ms,
            },
        }


def create_lora_server_app(
    backend: Optional[str] = None,
    base_model_id: Optional[str] = None,
) -> FastAPI:
    selected_backend = backend or os.getenv("QLORA_SERVING_BACKEND", "mock")
    selected_model = base_model_id or os.getenv(
        "QLORA_BASE_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"
    )
    engine = LoRAServingEngine(backend=selected_backend, base_model_id=selected_model)

    app = FastAPI(
        title="QLoRA Local Hot-Swappable Inference Server",
        description="Section VI-E drop-in OpenAI-compatible replacement for Groq Llama-3.3-70B.",
        version="0.1.0",
    )
    app.state.lora_engine = engine

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "backend": engine.backend,
            "base_model_id": engine.base_model_id,
            "active_adapter": engine.active_adapter,
            "loaded_adapters": list(engine.adapters.keys()),
        }

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        items = [{"id": engine.base_model_id, "object": "model", "owned_by": "local-qlora"}]
        for name in engine.adapters:
            items.append({"id": name, "object": "model", "owned_by": "qlora-adapter"})
        return {"object": "list", "data": items}

    @app.get("/v1/adapters")
    async def list_adapters() -> Dict[str, Any]:
        return {
            "active_adapter": engine.active_adapter,
            "adapters": engine.adapters,
        }

    @app.post("/v1/adapters/load")
    async def load_adapter(req: LoadAdapterRequest) -> Dict[str, Any]:
        try:
            return engine.load_adapter(req.adapter_name, req.adapter_path, activate=req.activate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/adapters/activate")
    async def activate_adapter(req: ActivateAdapterRequest) -> Dict[str, Any]:
        try:
            return engine.activate_adapter(req.adapter_name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Dict[str, Any]:
        return await engine.complete(req)

    return app


lora_app = create_lora_server_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(lora_app, host="127.0.0.1", port=8001)
