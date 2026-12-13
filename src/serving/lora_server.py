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

import importlib.util
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.provider import DeterministicMockProvider


def _peft_stack_available() -> bool:
    """Return True when torch, transformers, and peft are installed."""
    return all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "transformers", "peft")
    )


def discover_trained_adapter(
    adapter_path: Optional[str] = None,
    artifacts_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Locate a trained PEFT LoRA adapter directory on disk.

    Search order:
      1. Explicit `adapter_path` (or `QLORA_ADAPTER_PATH` env var)
      2. `<artifacts_dir>/active_adapter` (auto-promoted by Algorithm 1)
      3. `best_run.adapter_output_dir` recorded in `<artifacts_dir>/domain_induction_summary.json`

    Returns metadata dict if `adapter_config.json` exists, else None.
    """
    art_root = artifacts_dir or (Path.cwd() / "artifacts")
    candidates: List[Path] = []

    if adapter_path:
        candidates.append(Path(adapter_path))
    if artifacts_dir is not None:
        candidates.append(art_root / "active_adapter")
    else:
        raw_env_path = os.getenv("QLORA_ADAPTER_PATH", "").strip()
        if raw_env_path:
            candidates.append(Path(raw_env_path))
        candidates.append(art_root / "active_adapter")

    summary_file = art_root / "domain_induction_summary.json"
    if summary_file.exists():
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            best = summary.get("best_run") or {}
            if best.get("adapter_output_dir"):
                candidates.append(Path(best["adapter_output_dir"]))
        except Exception:
            pass

    seen: set[str] = set()
    for cand in candidates:
        resolved = str(cand.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        cfg_file = cand / "adapter_config.json"
        if cfg_file.exists():
            adapter_cfg: Dict[str, Any] = {}
            manifest: Dict[str, Any] = {}
            try:
                adapter_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                pass
            manifest_file = cand / "adapter_manifest.json"
            if manifest_file.exists():
                try:
                    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            base_model = (
                manifest.get("base_model_id")
                or adapter_cfg.get("base_model_name_or_path")
                or os.getenv("QLORA_BASE_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
            )
            adapter_name = (
                manifest.get("adapter_name")
                or os.getenv("QLORA_ADAPTER_NAME", "chargeback-v1")
            )
            return {
                "adapter_path": str(cand),
                "adapter_name": adapter_name,
                "base_model_id": base_model,
                "lora_r": adapter_cfg.get("r"),
                "lora_alpha": adapter_cfg.get("lora_alpha"),
                "val_loss": manifest.get("val_loss"),
                "run_id": manifest.get("run_id"),
            }

    return None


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

    def __init__(
        self,
        backend: str = "auto",
        base_model_id: str = "meta-llama/Llama-3.1-8B-Instruct",
        adapter_path: Optional[str] = None,
        adapter_name: Optional[str] = None,
        artifacts_dir: Optional[Path] = None,
    ) -> None:
        discovered = discover_trained_adapter(
            adapter_path=adapter_path,
            artifacts_dir=artifacts_dir,
        )
        self.discovered_adapter: Optional[Dict[str, Any]] = discovered
        self.base_model_id = (
            (discovered or {}).get("base_model_id")
            if base_model_id == "meta-llama/Llama-3.1-8B-Instruct" and discovered
            else base_model_id
        )

        if backend == "auto":
            if discovered is not None and _peft_stack_available():
                self.backend = "peft"
                self.adapter_status = "trained_peft_adapter_auto_loaded"
            elif discovered is not None:
                self.backend = "mock"
                self.adapter_status = (
                    "trained_adapter_found_but_peft_dependencies_missing_install_qlora_extra"
                )
            else:
                self.backend = "mock"
                self.adapter_status = (
                    "no_trained_adapter_weights_in_artifacts_using_mock_fallback"
                )
        else:
            self.backend = backend
            self.adapter_status = (
                "peft_backend_explicit" if backend == "peft" else "mock_backend_explicit"
            )

        self.adapters: Dict[str, str] = {"chargeback-v1": "builtin://mock-tuned-adapter"}
        self.active_adapter: Optional[str] = "chargeback-v1"
        self.trained_adapter_loaded: bool = False
        self._tokenizer: Any = None
        self._model: Any = None
        self._mock_tuned = DeterministicMockProvider(profile="tuned", model_label="qlora://chargeback-v1")
        self._mock_untuned = DeterministicMockProvider(profile="baseline_generic", model_label="qlora://untuned-base")

        if self.backend == "peft":
            self._init_peft_base()
            if discovered is not None:
                target_name = adapter_name or discovered["adapter_name"]
                self.load_adapter(
                    adapter_name=target_name,
                    adapter_path=discovered["adapter_path"],
                    activate=True,
                )
                self.trained_adapter_loaded = True
                self.adapter_status = f"trained_peft_adapter_loaded:{target_name}"

    def _init_peft_base(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        local_hf_hub = Path.cwd() / "artifacts" / "hf_cache" / "hub"
        hf_cache_dir = str(local_hf_hub) if local_hf_hub.exists() else None
        load_local_only = False
        if hf_cache_dir is not None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model_id, use_fast=True, cache_dir=hf_cache_dir, local_files_only=True
                )
                load_local_only = True
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.base_model_id, use_fast=True, cache_dir=hf_cache_dir
                )
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(self.base_model_id, use_fast=True)

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                quantization_config=bnb,
                device_map="auto",
                cache_dir=hf_cache_dir,
                local_files_only=load_local_only,
            )
        else:
            # CPU / Apple Silicon fallback when CUDA is unavailable
            self._model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                cache_dir=hf_cache_dir,
                local_files_only=load_local_only,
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
            self.trained_adapter_loaded = True
            self.adapter_status = f"trained_peft_adapter_loaded:{adapter_name}"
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
        effective_adapter = (
            requested_adapter
            if (requested_adapter == "base_untuned" or (requested_adapter and requested_adapter in self.adapters))
            else self.active_adapter
        )
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]

        if self.backend == "peft":
            import torch

            if effective_adapter and effective_adapter in self.adapters:
                self._model.enable_adapter_layers()
                self._model.set_adapter(effective_adapter)
            elif effective_adapter == "base_untuned":
                self._model.disable_adapter_layers()

            prompt_text = self._tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self._model.device)
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": req.max_tokens,
                "do_sample": (req.temperature > 0.0),
                "pad_token_id": self._tokenizer.eos_token_id,
            }
            if req.temperature > 0.0:
                gen_kwargs["temperature"] = req.temperature
            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kwargs)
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
            "model": effective_adapter or self.base_model_id,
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
                "trained_adapter_loaded": self.trained_adapter_loaded,
                "active_adapter": effective_adapter or "base_untuned",
                "latency_ms": latency_ms,
            },
        }


def create_lora_server_app(
    backend: Optional[str] = None,
    base_model_id: Optional[str] = None,
    adapter_path: Optional[str] = None,
    adapter_name: Optional[str] = None,
    artifacts_dir: Optional[Path] = None,
) -> FastAPI:
    from dotenv import load_dotenv

    load_dotenv()
    selected_backend = backend or os.getenv("QLORA_SERVING_BACKEND", "auto")
    selected_model = base_model_id or os.getenv(
        "QLORA_BASE_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct"
    )
    selected_adapter_path = adapter_path or os.getenv("QLORA_ADAPTER_PATH")
    selected_adapter_name = adapter_name or os.getenv("QLORA_ADAPTER_NAME")
    engine = LoRAServingEngine(
        backend=selected_backend,
        base_model_id=selected_model,
        adapter_path=selected_adapter_path,
        adapter_name=selected_adapter_name,
        artifacts_dir=artifacts_dir,
    )

    app = FastAPI(
        title="QLoRA Local Hot-Swappable Inference Server",
        description="Section VI-E drop-in OpenAI-compatible replacement for Groq Llama-3.3-70B.",
        version="0.1.0",
    )
    app.state.lora_engine = engine

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        active_path = (
            engine.adapters.get(engine.active_adapter)
            if engine.active_adapter
            else None
        )
        return {
            "status": "ok",
            "backend": engine.backend,
            "trained_adapter_loaded": engine.trained_adapter_loaded,
            "adapter_status": engine.adapter_status,
            "base_model_id": engine.base_model_id,
            "active_adapter": engine.active_adapter,
            "active_adapter_path": active_path,
            "loaded_adapters": list(engine.adapters.keys()),
            "discovered_adapter": engine.discovered_adapter,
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


class _LazyLoRAASGIApp:
    """Defer PEFT model weight loading until the ASGI server actually starts."""

    def __init__(self) -> None:
        self._app: Optional[FastAPI] = None

    def _get_app(self) -> FastAPI:
        if self._app is None:
            self._app = create_lora_server_app()
        return self._app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        app = self._get_app()
        await app(scope, receive, send)


lora_app = _LazyLoRAASGIApp()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_lora_server_app(), host="127.0.0.1", port=8001)
