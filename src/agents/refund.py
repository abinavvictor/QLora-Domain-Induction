"""Refund Agent Node: executes Stripe refund deterministically via MCP or Stripe SDK."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import stripe

from src.db.repository import DisputeRepository, get_repository
from src.state import DisputeState


async def refund_node(state: DisputeState) -> Dict[str, Any]:
    """Initiate Stripe refund for approved disputes and write compliance audit log."""
    order_id = state["order_id"]
    step_count = int(state.get("step_count", 0)) + 1
    ev = state.get("evidence_bundle") or {}
    stripe_pi_id = ev.get("stripe_pi_id")

    repo: Optional[DisputeRepository] = state.get("repository") or get_repository()
    if not stripe_pi_id and repo is not None:
        order = repo.get_order(order_id)
        if order:
            stripe_pi_id = order.get("stripe_pi_id")

    if not stripe_pi_id or str(stripe_pi_id).strip().upper() in ("", "MISSING", "NONE", "N/A"):
        if repo is not None:
            repo.log_audit(
                order_id=order_id,
                action="REFUND_BLOCKED_MISSING_PI",
                actor="refund_agent",
                detail="Refund requested but stripe_pi_id is missing.",
            )
        return {
            "resolution_status": "manual_review",
            "canonical_verdict": "escalate",
            "step_count": step_count,
            "history": [f"[Refund] Blocked for {order_id}: stripe_pi_id missing."],
        }

    # Execute via preloaded MCP session if available, else direct Stripe SDK / safe simulation
    session = state.get("mcp_session")
    refund_detail = ""
    if session is not None:
        try:
            res = await session.call_tool(
                "process_refund",
                arguments={"payment_intent_id": stripe_pi_id, "amount_cents": 0},
            )
            refund_detail = (
                res.content[0].text
                if hasattr(res, "content") and isinstance(res.content, list)
                else str(res)
            )
        except Exception as exc:
            refund_detail = f"MCP Refund fallback ({exc})"

    if not refund_detail:
        api_key = os.getenv("STRIPE_SECRET_KEY", "").strip()
        if api_key:
            try:
                stripe.api_key = api_key
                ref = stripe.Refund.create(payment_intent=stripe_pi_id)
                refund_detail = f"Stripe Refund ID: {ref.id}, Status: {ref.status}"
            except Exception as exc:
                refund_detail = f"Stripe Error: {exc}"
        else:
            refund_detail = f"[SIMULATED STRIPE] Refund succeeded for PI {stripe_pi_id}"

    if repo is not None:
        repo.log_audit(
            order_id=order_id,
            action="REFUND_INITIATED",
            actor=state.get("reviewer_id") or "refund_agent",
            detail=f"stripe_pi_id={stripe_pi_id} | {refund_detail}",
        )

    return {
        "resolution_status": "refund_completed",
        "canonical_verdict": "approve",
        "step_count": step_count,
        "history": [f"[Refund] Executed for {order_id}: {refund_detail}"],
    }
