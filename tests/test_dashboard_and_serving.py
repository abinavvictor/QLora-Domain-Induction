"""API Tests for the Human Reviewer Dashboard & Hot-Swappable Local LoRA Server."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.dashboard_api import create_dashboard_app
from src.config import Settings
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import DisputeRepository
from src.engine.graph import run_dispute_workflow
from src.models.provider import (
    QLoRALocalProvider,
    QLoRAPEFTProvider,
    create_auditor_provider,
)
from src.serving.lora_server import create_lora_server_app, discover_trained_adapter


def test_human_reviewer_dashboard_full_lifecycle(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'dash.db'}")
    app = create_dashboard_app(repository=repo, artifacts_dir=tmp_path / "artifacts")
    client = TestClient(app)

    # 1. Serve HTML dashboard & health
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"

    # 2. Seed synthetic showcase orders + history
    seed_res = client.post("/api/demo/seed?num_history=40")
    assert seed_res.status_code == 200
    assert seed_res.json()["showcase_orders_seeded"] >= 5

    # 3. Update regulatory dollar threshold dynamically
    pol_res = client.put(
        "/api/policy",
        json={"hitl_amount_threshold_usd": 500.0, "verification_confidence_tau": 0.80},
    )
    assert pol_res.status_code == 200
    assert pol_res.json()["hitl_amount_threshold_usd"] == 500.0

    # 4. Run high-value order ORD-2001 ($2,450) -> MUST pause for HITL
    run_res = client.post(
        "/api/disputes/run",
        json={"order_id": "ORD-2001", "provider_override": "mock"},
    )
    assert run_res.status_code == 200
    body = run_res.json()
    assert body["awaiting_human_review"] is True
    review_id = body["review_id"]
    assert review_id

    # 5. Inspect pending review queue
    q_res = client.get("/api/reviews?status=pending")
    assert q_res.status_code == 200
    assert any(c["review_id"] == review_id for c in q_res.json())

    # 6. Submit compliance decision -> resumes workflow & logs to dispute_history
    dec_res = client.post(
        f"/api/reviews/{review_id}/decision",
        json={
            "verdict": "deny",
            "rationale": "Reviewed signed carrier delivery photo and confirmed billing address match; chargeback denied.",
            "reviewer_id": "compliance_lead_07",
        },
    )
    assert dec_res.status_code == 200
    dec_body = dec_res.json()
    assert dec_body["final_status"] == "rejected"
    assert dec_body["resolution_layer"] == "human_review"
    assert dec_body["logged_to_dispute_history"] is True

    # 7. Trigger Section V SFT extraction via API
    sft_res = client.post("/api/sft/extract")
    assert sft_res.status_code == 200
    assert sft_res.json()["split_hashes"]["D_eval_sha256"]

    # 8. Metrics and immutable audit logs
    metrics = client.get("/api/metrics").json()
    assert metrics["pending_hitl_reviews"] == 0
    assert metrics["resolved_hitl_reviews"] == 1
    assert len(client.get("/api/audit-logs").json()) >= 2


def test_lora_local_server_hot_swap_and_openai_completions() -> None:
    app = create_lora_server_app(backend="mock")
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/models").status_code == 200

    # Hot-load new domain adapter without restarting server
    load_res = client.post(
        "/v1/adapters/load",
        json={
            "adapter_name": "chargeback-v2-r16",
            "adapter_path": "/adapters/chargeback-v2-r16",
            "activate": True,
        },
    )
    assert load_res.status_code == 200
    assert load_res.json()["active_adapter"] == "chargeback-v2-r16"

    # Switch to untuned base (Ablation A) and back to tuned adapter
    assert client.post("/v1/adapters/activate", json={"adapter_name": "base_untuned"}).status_code == 200
    assert client.post("/v1/adapters/activate", json={"adapter_name": "chargeback-v2-r16"}).status_code == 200

    # OpenAI-compatible chat completion
    comp_res = client.post(
        "/v1/chat/completions",
        json={
            "model": "chargeback-v2-r16",
            "messages": [
                {"role": "system", "content": "You are the Auditor Agent."},
                {
                    "role": "user",
                    "content": (
                        'transaction: {"order_id": "ORD-99", "amount_usd": 120.0}\n'
                        'evidence: {"order_status_db": "Delivered", "shippo_status": "DELIVERED", "stripe_pi_id": "pi_99"}'
                    ),
                },
            ],
        },
    )
    assert comp_res.status_code == 200
    content = comp_res.json()["choices"][0]["message"]["content"]
    assert "verdict: deny" in content
    assert "confidence:" in content
    assert "rationale:" in content


def test_qlora_replaces_groq_as_default_provider_and_auto_discovers_adapter(tmp_path) -> None:
    cfg = Settings(_env_file=None)
    assert cfg.auditor_provider == "qlora_local"

    provider = create_auditor_provider(settings=cfg)
    assert isinstance(provider, QLoRALocalProvider)
    assert provider.model_id.startswith("qlora://")

    # Discover trained adapter automatically from artifacts/active_adapter
    art_dir = tmp_path / "artifacts"
    active_dir = art_dir / "active_adapter"
    active_dir.mkdir(parents=True)
    (active_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
                "r": 16,
                "lora_alpha": 32,
            }
        ),
        encoding="utf-8",
    )
    (active_dir / "adapter_manifest.json").write_text(
        json.dumps(
            {
                "adapter_name": "chargeback-trial-001",
                "base_model_id": "Qwen/Qwen2.5-7B-Instruct",
                "val_loss": 0.142,
                "run_id": "trial-001",
            }
        ),
        encoding="utf-8",
    )

    discovered = discover_trained_adapter(artifacts_dir=art_dir)
    assert discovered is not None
    assert discovered["adapter_name"] == "chargeback-trial-001"
    assert discovered["base_model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert discovered["val_loss"] == 0.142

    # Dashboard /api/model-status reports QLoRA default and discovered adapter on disk
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'status.db'}")
    app = create_dashboard_app(repository=repo, settings=cfg, artifacts_dir=art_dir)
    client = TestClient(app)
    status = client.get("/api/model-status").json()
    assert status["active_provider"] == "qlora_local"
    assert status["groq_replaced_as_default"] is True
    assert status["trained_adapter_on_disk"] is True
    assert status["discovered_adapter"]["adapter_name"] == "chargeback-trial-001"


@pytest.mark.asyncio
async def test_qlora_peft_provider_reports_missing_weights_cleanly(tmp_path) -> None:
    provider = QLoRAPEFTProvider(adapter_path=str(tmp_path / "missing_adapter"))
    with pytest.raises(FileNotFoundError, match="No trained QLoRA adapter found"):
        await provider.generate([{"role": "user", "content": "test"}])


@pytest.mark.asyncio
async def test_end_to_end_fsm_runs_against_local_qlora_server_without_groq(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'e2e_qlora.db'}")
    seed_demo_database(repo, num_history_records=5)

    lora_app = create_lora_server_app(backend="mock", artifacts_dir=tmp_path / "empty_artifacts")
    transport = httpx.ASGITransport(app=lora_app)
    provider = QLoRALocalProvider(
        base_url="http://local-qlora/v1",
        model_name="sentinel-auditor-qlora-8b",
        adapter_name="chargeback-v1",
        http_transport=transport,
    )

    state = await run_dispute_workflow(
        order_id="ORD-1001",
        repository=repo,
        auditor_provider=provider,
        hitl_amount_threshold_usd=500.0,
    )
    assert state["model_id"] == "qlora://sentinel-auditor-qlora-8b/chargeback-v1"
    assert state["canonical_verdict"] == "deny"
    assert state["resolution_status"] == "rejected"
    assert state["awaiting_human_review"] is False
