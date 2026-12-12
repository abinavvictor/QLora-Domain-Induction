"""Formal Property Verification Tests (Lemma 1, Theorem 1, Proposition 1 & HITL Gate)."""

from __future__ import annotations

import pytest

from src.db.repository import DisputeRepository
from src.engine.graph import run_dispute_workflow
from src.models.provider import DeterministicMockProvider
from src.verification.checkpoint import evaluate_boundary_checkpoint


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "   \n\t  ",
        "nonsense output without verdict or confidence",
        "verdict: approve\nconfidence: 0.95\nrationale: Carrier confirms failure and valid Stripe PI is present.",
        "verdict: deny\nconfidence: 0.50\nrationale: Low confidence denial should always escalate safely.",
        "verdict: deny\nconfidence: 999\nrationale: Out-of-bounds confidence defaults to 0.0 -> escalate.",
        "verdict: unknown_label\nconfidence: 0.99\nrationale: Invalid label must escalate.",
        "verdict: deny\nconfidence: 0.95\nrationale: short",  # violates minimum rationale auditability
        "Approve this refund please!!!",  # keyword fallback layer -> still escalates at v_ver
    ],
)
def test_lemma_1_v_ver_determinism_and_totality(raw_output: str) -> None:
    """Lemma 1: g(sigma) is deterministic and total for any arbitrary string sigma."""
    evidence = {
        "order_status_db": "Delivered",
        "shippo_status": "DELIVERED",
        "stripe_pi_id": "pi_test_123",
        "fraud_indicator": "YES",
    }
    res1 = evaluate_boundary_checkpoint(
        raw_output=raw_output,
        evidence=evidence,
        amount_usd=120.0,
        confidence_tau=0.80,
        hitl_amount_threshold_usd=500.0,
    )
    res2 = evaluate_boundary_checkpoint(
        raw_output=raw_output,
        evidence=evidence,
        amount_usd=120.0,
        confidence_tau=0.80,
        hitl_amount_threshold_usd=500.0,
    )
    assert res1.model_dump() == res2.model_dump()
    assert res1.route_action in ("auto_approve", "auto_deny", "escalate_hitl")


def test_regulatory_high_value_threshold_forces_hitl_pause() -> None:
    """High-value disputes (> threshold) MUST pause for human review even at 0.99 confidence."""
    raw = (
        "verdict: deny\n"
        "confidence: 0.99\n"
        "rationale: Carrier confirms physical delivery with signature scan and DB confirms Delivered."
    )
    evidence = {
        "order_status_db": "Delivered",
        "shippo_status": "DELIVERED",
        "stripe_pi_id": "pi_hv_999",
        "fraud_indicator": "YES",
    }
    res = evaluate_boundary_checkpoint(
        raw_output=raw,
        evidence=evidence,
        amount_usd=2450.00,
        confidence_tau=0.80,
        hitl_amount_threshold_usd=500.00,
    )
    assert res.valid_format is True
    assert res.confidence_passed is True
    assert res.rules_consistent is True
    assert res.within_auto_amount_limit is False
    assert res.route_action == "escalate_hitl"
    assert any("high_value_regulatory_threshold" in r for r in res.escalation_reasons)


def test_rule_inconsistency_blocks_auto_routing_on_transit() -> None:
    """Model proposing deny while carrier says TRANSIT violates consistent(sigma, R) -> escalate."""
    raw = (
        "verdict: deny\n"
        "confidence: 0.97\n"
        "rationale: Package was shipped so denying the chargeback automatically."
    )
    evidence = {
        "order_status_db": "Shipped",
        "shippo_status": "TRANSIT",
        "stripe_pi_id": "pi_transit_1",
        "fraud_indicator": "INCONCLUSIVE",
    }
    res = evaluate_boundary_checkpoint(
        raw_output=raw,
        evidence=evidence,
        amount_usd=95.0,
        confidence_tau=0.80,
        hitl_amount_threshold_usd=500.0,
    )
    assert res.rules_consistent is False
    assert res.route_action == "escalate_hitl"
    assert res.resolution_layer == "verdict_rules"


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_ceiling", [1, 2, 3])
@pytest.mark.parametrize("profile", ["adversarial", "baseline_generic", "tuned"])
async def test_theorem_1_and_proposition_1_bounded_termination(
    tmp_path, retry_ceiling: int, profile: str
) -> None:
    """Theorem 1 & Proposition 1: S extended with v_ver terminates in <= B + 4 steps
    regardless of which model M (even adversarial garbage) occupies v_infer.
    """
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'theorem1.db'}")
    repo.upsert_order(
        {
            "order_id": f"ORD-T1-{profile}-{retry_ceiling}",
            "customer_name": "Test User",
            "customer_email": "test@example.com",
            "status": "Delivered",
            "tracking_num": "SHIPPO_DELIVERED",
            "carrier": "shippo",
            "stripe_pi_id": "pi_t1_123",
            "amount_cents": 15000,
        }
    )

    provider = DeterministicMockProvider(profile=profile)
    final_state = await run_dispute_workflow(
        order_id=f"ORD-T1-{profile}-{retry_ceiling}",
        repository=repo,
        auditor_provider=provider,
        retry_ceiling=retry_ceiling,
        hitl_amount_threshold_usd=500.0,
        confidence_tau=0.80,
    )

    assert final_state["retry_count"] <= retry_ceiling
    assert final_state["step_count"] <= retry_ceiling + 4
    if profile == "adversarial":
        assert final_state["awaiting_human_review"] is True
        assert final_state["resolution_status"] == "awaiting_human_review"
