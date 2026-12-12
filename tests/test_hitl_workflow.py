"""End-to-end tests for Hybrid FSM auto-resolution and HITL Pause/Resume flywheel."""

from __future__ import annotations

import pytest

from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import DisputeRepository
from src.engine.graph import resume_after_human_review, run_dispute_workflow
from src.models.provider import DeterministicMockProvider


@pytest.mark.asyncio
async def test_low_value_delivered_auto_denies_and_logs_table_i(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'auto_deny.db'}")
    seed_demo_database(repo, num_history_records=5)

    state = await run_dispute_workflow(
        order_id="ORD-1001",  # $185 Delivered + SHIPPO_DELIVERED
        repository=repo,
        auditor_provider=DeterministicMockProvider(profile="tuned"),
        hitl_amount_threshold_usd=500.0,
    )

    assert state["awaiting_human_review"] is False
    assert state["resolution_status"] == "rejected"
    assert state["canonical_verdict"] == "deny"
    assert state["resolution_layer"] == "deterministic_parsing"

    history = [h for h in repo.fetch_dispute_history() if h.order_id == "ORD-1001"]
    assert len(history) == 1
    assert history[0].resolved_verdict == "deny"
    assert history[0].rationale_text


@pytest.mark.asyncio
async def test_low_value_failure_auto_approves_refund(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'auto_approve.db'}")
    seed_demo_database(repo, num_history_records=5)

    state = await run_dispute_workflow(
        order_id="ORD-1002",  # $240 Lost + SHIPPO_FAILURE + valid Stripe PI
        repository=repo,
        auditor_provider=DeterministicMockProvider(profile="tuned"),
        hitl_amount_threshold_usd=500.0,
    )

    assert state["awaiting_human_review"] is False
    assert state["resolution_status"] == "refund_completed"
    assert state["canonical_verdict"] == "approve"


@pytest.mark.asyncio
async def test_high_value_dispute_pauses_then_resumes_into_qlora_training_corpus(tmp_path) -> None:
    """High-value $2,450 dispute pauses at HITL, waits in queue, then resumes on human decision
    and writes back a gold-standard human_review training record to dispute_history."""
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'hitl_cycle.db'}")
    seed_demo_database(repo, num_history_records=5)

    # Step 1: Run high-value order ($2,450 > $500 threshold)
    paused = await run_dispute_workflow(
        order_id="ORD-2001",
        repository=repo,
        auditor_provider=DeterministicMockProvider(profile="tuned"),
        hitl_amount_threshold_usd=500.0,
    )

    assert paused["awaiting_human_review"] is True
    assert paused["resolution_status"] == "awaiting_human_review"
    review_id = paused["review_id"]
    assert review_id is not None

    pending = repo.list_human_reviews(status="pending")
    assert len(pending) == 1
    assert pending[0].review_id == review_id
    assert pending[0].amount_usd == 2450.0

    # Ensure it was NOT prematurely logged as resolved in dispute_history
    assert not [h for h in repo.fetch_dispute_history() if h.order_id == "ORD-2001"]

    # Step 2: Compliance officer approves refund (overriding model's proposed deny!)
    resumed = await resume_after_human_review(
        review_id=review_id,
        verdict="approve",
        rationale="Cardholder provided police report & carrier confirmed misdelivery to wrong building; refund approved.",
        reviewer_id="officer_jane_doe",
        repository=repo,
    )

    assert resumed["resolution_status"] == "refund_completed"
    assert resumed["canonical_verdict"] == "approve"
    assert resumed["resolution_layer"] == "human_review"
    assert resumed["human_override"] is True

    # Verify queue updated to resolved & dispute_history now holds human-verified SFT example
    case = repo.get_human_review(review_id)
    assert case is not None and case.status == "resolved"
    assert case.reviewer_id == "officer_jane_doe"

    logged = [h for h in repo.fetch_dispute_history() if h.order_id == "ORD-2001"]
    assert len(logged) == 1
    assert logged[0].resolution_layer == "human_review"
    assert logged[0].resolved_verdict == "approve"
    assert logged[0].human_override is True
    assert logged[0].reviewer_id == "officer_jane_doe"
