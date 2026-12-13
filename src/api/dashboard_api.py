"""FastAPI Backend for Sentinel Recover v2 — Human-in-the-Loop Reviewer Dashboard.

Provides regulatory compliance endpoints for:
  - Running chargeback disputes through the hybrid FSM + v_ver + HITL engine
  - Inspecting paused high-value and ambiguous disputes in `human_review_queue`
  - Submitting binding human verdicts that resume paused workflows & write back
    human-verified training records into PostgreSQL `dispute_history`
  - Configuring regulatory dollar threshold & confidence tau dynamically
  - Triggering Section V SFT dataset extraction + SHA-256 hash-logged splits
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from src.config import Settings, get_settings
from src.data.quality import DataQualityConfig, run_sft_data_pipeline
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import DisputeRepository, get_repository
from src.engine.graph import resume_after_human_review, run_dispute_workflow
from src.models.provider import create_auditor_provider
from src.schema import (
    HumanDecisionRequest,
    PolicyUpdateRequest,
    TriggerDisputeRequest,
)
from src.serving.lora_server import discover_trained_adapter


DASHBOARD_HTML_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"


class RuntimePolicy:
    """Mutable runtime policy state initialized from environment settings."""

    def __init__(self, settings: Settings) -> None:
        self.hitl_amount_threshold_usd: float = settings.hitl_amount_threshold_usd
        self.verification_confidence_tau: float = settings.verification_confidence_tau
        self.auditor_provider: str = settings.auditor_provider
        self.retry_ceiling_b: int = settings.retry_ceiling_b

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hitl_amount_threshold_usd": self.hitl_amount_threshold_usd,
            "verification_confidence_tau": self.verification_confidence_tau,
            "auditor_provider": self.auditor_provider,
            "retry_ceiling_b": self.retry_ceiling_b,
        }


def create_dashboard_app(
    repository: Optional[DisputeRepository] = None,
    settings: Optional[Settings] = None,
    artifacts_dir: Optional[Path] = None,
) -> FastAPI:
    cfg = settings or get_settings()
    repo = repository or get_repository()
    policy = RuntimePolicy(cfg)
    art_dir = artifacts_dir or (Path.cwd() / "artifacts")

    app = FastAPI(
        title="QLoRA Domain Induction — Regulatory HITL Reviewer Dashboard",
        description=(
            "Sentinel Recover v2: Boundary-Constrained Agentic Chargeback Resolution "
            "with QLoRA Domain Model Induction & Human-in-the-Loop Compliance Queue"
        ),
        version="0.1.0",
    )
    app.state.repository = repo
    app.state.policy = policy
    app.state.settings = cfg

    @app.get("/", response_class=HTMLResponse)
    async def serve_dashboard() -> HTMLResponse:
        if DASHBOARD_HTML_PATH.exists():
            return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse(
            content="<h1>QLoRA Domain Induction — HITL Reviewer Dashboard</h1><p>UI file missing.</p>"
        )

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "qlora-domain-induction-dashboard",
            "database_backend": "sqlite" if repo.database_url.startswith("sqlite") else "postgresql",
            "policy": policy.to_dict(),
        }

    @app.get("/api/policy")
    async def get_policy() -> Dict[str, Any]:
        return policy.to_dict()

    @app.put("/api/policy")
    async def update_policy(req: PolicyUpdateRequest) -> Dict[str, Any]:
        if req.hitl_amount_threshold_usd is not None:
            policy.hitl_amount_threshold_usd = float(req.hitl_amount_threshold_usd)
        if req.verification_confidence_tau is not None:
            policy.verification_confidence_tau = float(req.verification_confidence_tau)
        if req.auditor_provider is not None:
            policy.auditor_provider = req.auditor_provider
        repo.log_audit(
            order_id="SYSTEM_POLICY",
            action="POLICY_UPDATED",
            actor="compliance_admin",
            detail=str(policy.to_dict()),
        )
        return policy.to_dict()

    @app.get("/api/metrics")
    async def get_metrics() -> Dict[str, Any]:
        metrics = repo.get_dashboard_metrics()
        metrics["policy"] = policy.to_dict()
        return metrics

    @app.get("/api/model-status")
    async def get_model_status() -> Dict[str, Any]:
        discovered = discover_trained_adapter(
            adapter_path=None if artifacts_dir is not None else cfg.qlora_adapter_path,
            artifacts_dir=art_dir,
        )
        health_url = cfg.qlora_base_url.rstrip("/")
        if health_url.endswith("/v1"):
            health_url = health_url[:-3]
        health_url = f"{health_url}/health"

        lora_server_reachable = False
        lora_server_health: Optional[Dict[str, Any]] = None
        try:
            async with httpx.AsyncClient(timeout=0.5) as client:
                resp = await client.get(health_url)
                if resp.status_code == 200:
                    lora_server_reachable = True
                    lora_server_health = resp.json()
        except Exception:
            pass

        return {
            "active_provider": policy.auditor_provider,
            "groq_replaced_as_default": policy.auditor_provider in ("qlora_local", "qlora_peft"),
            "qlora_base_url": cfg.qlora_base_url,
            "qlora_adapter_path": cfg.qlora_adapter_path,
            "trained_adapter_on_disk": discovered is not None,
            "discovered_adapter": discovered,
            "lora_server_reachable": lora_server_reachable,
            "lora_server_health": lora_server_health,
        }

    @app.get("/api/orders")
    async def list_orders(limit: int = Query(default=50, ge=1, le=500)) -> List[Dict[str, Any]]:
        return repo.list_orders(limit=limit)

    @app.post("/api/demo/seed")
    async def seed_demo(num_history: int = Query(default=80, ge=10, le=500)) -> Dict[str, Any]:
        return seed_demo_database(repo, num_history_records=num_history)

    @app.post("/api/disputes/run")
    async def trigger_dispute(req: TriggerDisputeRequest) -> Dict[str, Any]:
        provider_name = req.provider_override or policy.auditor_provider
        provider = create_auditor_provider(provider_name=provider_name, settings=cfg)

        try:
            final_state = await run_dispute_workflow(
                order_id=req.order_id,
                repository=repo,
                auditor_provider=provider,
                settings=cfg,
                amount_usd=req.amount_usd,
                customer_claim=req.customer_claim,
                confidence_tau=policy.verification_confidence_tau,
                hitl_amount_threshold_usd=policy.hitl_amount_threshold_usd,
                retry_ceiling=policy.retry_ceiling_b,
            )
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Local QLoRA inference server is not reachable at {cfg.qlora_base_url}. "
                    "Start it with `uv run uvicorn src.serving.lora_server:lora_app --host 127.0.0.1 --port 8001` "
                    "or switch provider to `qlora_peft` / `mock`."
                ),
            ) from exc
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "order_id": req.order_id,
            "thread_id": final_state.get("thread_id"),
            "resolution_status": final_state.get("resolution_status"),
            "canonical_verdict": final_state.get("canonical_verdict"),
            "resolution_layer": final_state.get("resolution_layer"),
            "awaiting_human_review": bool(final_state.get("awaiting_human_review", False)),
            "review_id": final_state.get("review_id"),
            "amount_usd": final_state.get("amount_usd"),
            "model_id": final_state.get("model_id"),
            "inference_latency_ms": final_state.get("inference_latency_ms"),
            "step_count": final_state.get("step_count"),
            "verification_result": final_state.get("verification_result"),
            "escalation_reasons": final_state.get("escalation_reasons", []),
            "history": final_state.get("history", []),
        }

    @app.get("/api/reviews")
    async def list_reviews(
        status: Optional[str] = Query(default="pending"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> List[Dict[str, Any]]:
        cases = repo.list_human_reviews(status=status, limit=limit)
        return [c.model_dump() for c in cases]

    @app.get("/api/reviews/{review_id}")
    async def get_review(review_id: str) -> Dict[str, Any]:
        case = repo.get_human_review(review_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"Review {review_id} not found.")
        return case.model_dump()

    @app.post("/api/reviews/{review_id}/decision")
    async def submit_human_decision(
        review_id: str,
        req: HumanDecisionRequest,
    ) -> Dict[str, Any]:
        try:
            final_state = await resume_after_human_review(
                review_id=review_id,
                verdict=req.verdict,
                rationale=req.rationale,
                reviewer_id=req.reviewer_id,
                repository=repo,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "review_id": review_id,
            "order_id": final_state.get("order_id"),
            "final_status": final_state.get("resolution_status"),
            "canonical_verdict": final_state.get("canonical_verdict"),
            "resolution_layer": final_state.get("resolution_layer"),
            "human_override": final_state.get("human_override"),
            "reviewer_id": req.reviewer_id,
            "logged_to_dispute_history": True,
            "history": final_state.get("history", []),
        }

    @app.post("/api/sft/extract")
    async def trigger_sft_extraction() -> Dict[str, Any]:
        splits_out = art_dir / "splits"
        artifacts = run_sft_data_pipeline(
            repository=repo,
            output_dir=splits_out,
            config=DataQualityConfig(),
            org_name=cfg.organization_name,
        )
        return {
            "status": "extracted_and_hash_logged",
            "manifest_path": artifacts.manifest_path,
            "file_paths": artifacts.file_paths,
            "split_hashes": artifacts.split_hashes,
            "class_weights": artifacts.class_weights,
            "stats": artifacts.stats,
        }

    @app.get("/api/audit-logs")
    async def get_audit_logs(
        order_id: Optional[str] = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> List[Dict[str, Any]]:
        return repo.list_audit_logs(order_id=order_id, limit=limit)

    return app


app = create_dashboard_app()


def run_server() -> None:
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "src.api.dashboard_api:app",
        host=cfg.dashboard_host,
        port=cfg.dashboard_port,
        reload=False,
    )


if __name__ == "__main__":
    run_server()
