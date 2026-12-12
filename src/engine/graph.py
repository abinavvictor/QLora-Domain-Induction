"""Extended Finite-State Machine S = (V, E, Sigma, delta, v_0, F) with v_ver & HITL.

Faithfully implements Figure 1 and Section VII of:
"Parameter-Efficient Native Domain Model Induction for Boundary-Constrained
Agentic Inference: A QLoRA Approach to Deterministic-LLM Hybrid Verdict Systems"

Graph topology:
  v_0: investigator
   -> v_infer: auditor (self-retry bounded by retry_ceiling B on malformed output)
   -> v_ver: verification_checkpoint (deterministic, total, O(1), NO cycle back to v_infer)
       |-- auto_approve  --> refund --> notifier --> END
       |-- auto_deny     --> notifier --> END
       +-- escalate_hitl --> human_review (HITL PAUSE -> END until human submits verdict)
                                 |-- [on resume: human approve] --> refund --> notifier --> END
                                 +-- [on resume: human deny]    --> notifier --> END

Theorem 1 Step Bound:
  investigator (1) + auditor (<= B) + verification_checkpoint (1)
  + {human_review (1) | refund (1) + notifier (1)}
  <= B + 4 steps, strictly bounded independent of model M occupying v_infer.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, Literal, Optional

from langgraph.graph import END, StateGraph

from src.agents.auditor import auditor_node
from src.agents.human_review import human_review_node
from src.agents.investigator import investigator_node
from src.agents.notifier import notifier_node
from src.agents.refund import refund_node
from src.agents.verification import verification_checkpoint_node
from src.config import Settings, get_settings
from src.db.repository import DisputeRepository, get_repository
from src.models.provider import AuditorModelProvider, create_auditor_provider
from src.state import DisputeState
from src.verification.checkpoint import DEFAULT_RULE_SET, parse_structured_verdict


def route_after_auditor(state: DisputeState) -> Literal["auditor", "verification_checkpoint"]:
    """Retry ceiling B guard on v_infer (Figure 1: retry <= B before entering v_ver)."""
    retries = int(state.get("retry_count", 0))
    ceiling = int(state.get("retry_ceiling", 2))
    raw_output = state.get("raw_model_output") or ""

    valid, _, _ = parse_structured_verdict(raw_output, DEFAULT_RULE_SET)
    if not valid and retries < ceiling:
        return "auditor"
    return "verification_checkpoint"


def route_after_verification(
    state: DisputeState,
) -> Literal["refund", "notifier", "human_review"]:
    """Deterministic total transition delta(v_ver, g(sigma)) (Lemma 1)."""
    ver = state.get("verification_result") or {}
    action = ver.get("route_action", "escalate_hitl")

    if action == "auto_approve":
        return "refund"
    if action == "auto_deny":
        return "notifier"
    return "human_review"


def route_after_human_review(state: DisputeState) -> Literal["refund", "notifier", "__end__"]:
    """HITL pause/resume routing: pauses cleanly at END until human reviewer decides."""
    if state.get("awaiting_human_review", False):
        return "__end__"
    verdict = state.get("human_verdict")
    if verdict == "approve":
        return "refund"
    return "notifier"


def create_graph():
    """Compile the extended finite-state machine S with v_ver and HITL node."""
    workflow = StateGraph(DisputeState)

    workflow.add_node("investigator", investigator_node)
    workflow.add_node("auditor", auditor_node)
    workflow.add_node("verification_checkpoint", verification_checkpoint_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("refund", refund_node)
    workflow.add_node("notifier", notifier_node)

    workflow.set_entry_point("investigator")
    workflow.add_edge("investigator", "auditor")

    workflow.add_conditional_edges(
        "auditor",
        route_after_auditor,
        {
            "auditor": "auditor",
            "verification_checkpoint": "verification_checkpoint",
        },
    )

    workflow.add_conditional_edges(
        "verification_checkpoint",
        route_after_verification,
        {
            "refund": "refund",
            "notifier": "notifier",
            "human_review": "human_review",
        },
    )

    workflow.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "refund": "refund",
            "notifier": "notifier",
            "__end__": END,
        },
    )

    workflow.add_edge("refund", "notifier")
    workflow.add_edge("notifier", END)

    return workflow.compile()


def create_resume_graph():
    """Compile the post-HITL resumption sub-graph starting at human_review."""
    workflow = StateGraph(DisputeState)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("refund", refund_node)
    workflow.add_node("notifier", notifier_node)

    workflow.set_entry_point("human_review")
    workflow.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "refund": "refund",
            "notifier": "notifier",
            "__end__": END,
        },
    )
    workflow.add_edge("refund", "notifier")
    workflow.add_edge("notifier", END)
    return workflow.compile()


async def run_dispute_workflow(
    order_id: str,
    *,
    repository: Optional[DisputeRepository] = None,
    auditor_provider: Optional[AuditorModelProvider] = None,
    settings: Optional[Settings] = None,
    mcp_session: Any = None,
    mcp_tools: Optional[list[Any]] = None,
    amount_usd: Optional[float] = None,
    customer_claim: Optional[str] = None,
    confidence_tau: Optional[float] = None,
    hitl_amount_threshold_usd: Optional[float] = None,
    retry_ceiling: Optional[int] = None,
    transaction_meta: Optional[Dict[str, Any]] = None,
    evidence_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run a dispute through the full Sentinel Recover v2 + v_ver + HITL FSM."""
    cfg = settings or get_settings()
    repo = repository or get_repository()
    provider = auditor_provider or create_auditor_provider(settings=cfg)

    app = create_graph()
    initial_state: DisputeState = {
        "order_id": order_id,
        "thread_id": f"thr-{uuid.uuid4().hex[:12]}",
        "mcp_session": mcp_session,
        "stripe_session": mcp_session,
        "db_session": mcp_session,
        "mcp_tools": mcp_tools or [],
        "repository": repo,
        "auditor_provider": provider,
        "history": [],
        "messages": [],
        "retry_count": 0,
        "retry_ceiling": retry_ceiling if retry_ceiling is not None else cfg.retry_ceiling_b,
        "step_count": 0,
        "resolution_status": "pending",
        "awaiting_human_review": False,
        "confidence_tau": (
            confidence_tau if confidence_tau is not None else cfg.verification_confidence_tau
        ),
        "hitl_amount_threshold_usd": (
            hitl_amount_threshold_usd
            if hitl_amount_threshold_usd is not None
            else cfg.hitl_amount_threshold_usd
        ),
    }
    if amount_usd is not None:
        initial_state["amount_usd"] = float(amount_usd)
    if customer_claim is not None:
        initial_state["customer_claim"] = customer_claim
    if transaction_meta is not None:
        initial_state["transaction_meta"] = transaction_meta
    if evidence_bundle is not None:
        initial_state["evidence_bundle"] = evidence_bundle

    return await app.ainvoke(initial_state)


async def resume_after_human_review(
    review_id: str,
    *,
    verdict: Literal["approve", "deny"],
    rationale: str,
    reviewer_id: str,
    repository: Optional[DisputeRepository] = None,
    mcp_session: Any = None,
) -> Dict[str, Any]:
    """Resume a paused HITL dispute from the Human Reviewer Dashboard.

    1. Marks the review case resolved in `human_review_queue`.
    2. Restores the persisted graph snapshot and injects the human verdict/rationale.
    3. Resumes execution through `human_review -> {refund -> notifier | notifier}`
       so Stripe refunds execute (on approve), customer notifications send, and the
       human-verified label is written back to `dispute_history` for future QLoRA training!
    """
    repo = repository or get_repository()
    snapshot = repo.get_human_review_snapshot(review_id)
    if snapshot is None:
        raise KeyError(f"No paused graph snapshot found for review_id={review_id}")

    resolved_case = repo.resolve_human_review(
        review_id=review_id,
        verdict=verdict,
        rationale=rationale,
        reviewer_id=reviewer_id,
    )

    resume_state: DisputeState = dict(snapshot)  # type: ignore[assignment]
    resume_state.update(
        {
            "repository": repo,
            "mcp_session": mcp_session,
            "review_id": review_id,
            "awaiting_human_review": False,
            "human_verdict": verdict,
            "human_rationale": rationale,
            "reviewer_id": reviewer_id,
            "history": [],
            "messages": [],
        }
    )

    resume_app = create_resume_graph()
    final_state = await resume_app.ainvoke(resume_state)
    final_state["resolved_review_case"] = resolved_case.model_dump()
    return final_state
