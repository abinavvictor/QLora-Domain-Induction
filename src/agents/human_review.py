"""Human-in-the-Loop (HITL) Regulatory Review Node (state v_escalate).

For high-value disputes exceeding the configured regulatory dollar threshold
OR ambiguous / low-confidence / rule-inconsistent cases flagged by v_ver:
  - Phase 1 (Pause): Persists the complete case snapshot into `human_review_queue`
    and pauses execution without auto-resolving or executing any Stripe refund.
  - Phase 2 (Resume): Once a compliance reviewer submits a binding verdict
    (approve | deny) with rationale in the Human Reviewer Dashboard, the node
    applies the human decision, sets `resolution_layer = "human_review"`, and
    routes cleanly to `refund` or `notifier` (which writes back to `dispute_history`).
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from src.db.repository import DisputeRepository, get_repository
from src.schema import canonical_to_workflow
from src.state import DisputeState


def _serializable_snapshot(state: DisputeState) -> Dict[str, Any]:
    """Strip non-JSON-serializable live handles (MCP sessions, repos) before persisting."""
    skip_keys = {"mcp_session", "stripe_session", "db_session", "mcp_tools", "repository", "auditor_provider"}
    return {k: v for k, v in state.items() if k not in skip_keys}


async def human_review_node(state: DisputeState) -> Dict[str, Any]:
    """State v_escalate: Pause for Human Reviewer Dashboard or apply resumed decision."""
    step_count = int(state.get("step_count", 0)) + 1
    human_verdict = state.get("human_verdict")

    # Phase 2: Resumed with binding human reviewer decision
    if human_verdict in ("approve", "deny"):
        proposed = (state.get("verification_result") or {}).get("parsed_verdict")
        override = bool(proposed and proposed != human_verdict)
        reviewer_id = state.get("reviewer_id") or "compliance_reviewer"
        rationale = state.get("human_rationale") or "Resolved via Human Reviewer Dashboard."
        wf_status = canonical_to_workflow(human_verdict)  # type: ignore[arg-type]

        return {
            "awaiting_human_review": False,
            "resolution_status": wf_status,
            "canonical_verdict": human_verdict,
            "resolution_layer": "human_review",
            "rationale_text": rationale,
            "human_override": override,
            "step_count": step_count,
            "history": [
                f"[HITL Resumed by {reviewer_id}] verdict={human_verdict} "
                f"(override={override}) | rationale={rationale[:200]}"
            ],
        }

    # Phase 1: Pause execution and enqueue to Human Reviewer Dashboard
    repo: Optional[DisputeRepository] = state.get("repository")
    if repo is None:
        repo = get_repository()

    thread_id = state.get("thread_id") or f"thr-{uuid.uuid4().hex[:12]}"
    verification = state.get("verification_result") or {}
    reasons = list(state.get("escalation_reasons") or verification.get("escalation_reasons") or ["manual_review_required"])

    review_case = repo.enqueue_human_review(
        thread_id=thread_id,
        order_id=state["order_id"],
        amount_usd=float(state.get("amount_usd", 0.0)),
        threshold_usd=float(state.get("hitl_amount_threshold_usd", 500.0)),
        escalation_reasons=reasons,
        transaction_meta=state.get("transaction_meta") or {},
        evidence_bundle=state.get("evidence_bundle") or {},
        verdict_rules_snapshot=state.get("verdict_rules_snapshot") or "",
        model_id=state.get("model_id"),
        raw_model_output=state.get("raw_model_output"),
        proposed_verdict=verification.get("parsed_verdict"),
        proposed_rationale=verification.get("parsed_rationale"),
        confidence_score=verification.get("confidence"),
        verification_report=verification,
        graph_state_snapshot=_serializable_snapshot(state),
        review_id=state.get("review_id"),
    )

    return {
        "thread_id": thread_id,
        "review_id": review_case.review_id,
        "awaiting_human_review": True,
        "resolution_status": "awaiting_human_review",
        "canonical_verdict": "escalate",
        "step_count": step_count,
        "history": [
            f"[HITL PAUSED -> Reviewer Dashboard] review_id={review_case.review_id} | "
            f"amount=${review_case.amount_usd:.2f} | reasons={reasons}"
        ],
    }
