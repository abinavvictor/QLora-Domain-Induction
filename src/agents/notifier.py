"""Notifier & Table I Audit-Trail Write-Back Node (terminal state in F).

Sends customer notification via Resend MCP tool (or safe local simulation) AND
writes the complete Table I record to `dispute_history` so every resolved case
automatically expands the QLoRA domain-induction training corpus at zero
marginal labeling cost (Section V).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import resend

from src.db.repository import DisputeRepository, get_repository
from src.prompts.auditor_prompt import DEFAULT_VERDICT_RULES_SNAPSHOT, VERDICT_RULES_VERSION
from src.schema import DisputeHistoryRecord, workflow_to_canonical
from src.state import DisputeState


def _build_email_template(status: str, order_id: str, customer_name: str) -> Dict[str, str]:
    templates = {
        "rejected": {
            "label": "CHARGEBACK DEFENDED",
            "subject": f"Update on Your Dispute — Order #{order_id}",
            "body": (
                f"Dear {customer_name},\n\n"
                f"We have completed our investigation of your dispute for Order #{order_id}.\n"
                "Our records, including carrier tracking data, confirm that your order was "
                "successfully delivered. We are unable to process a refund and will submit "
                "this compelling evidence to defend the chargeback.\n\n"
                "Thank you for your understanding."
            ),
        },
        "refund_completed": {
            "label": "REFUND PROCESSED",
            "subject": f"Refund Processed — Order #{order_id}",
            "body": (
                f"Dear {customer_name},\n\n"
                f"Your refund for Order #{order_id} has been processed via Stripe. "
                "Please allow 3-5 business days for it to appear in your account.\n\n"
                "Thank you for your patience."
            ),
        },
        "approved": {
            "label": "REFUND APPROVED",
            "subject": f"Refund Approved — Order #{order_id}",
            "body": (
                f"Dear {customer_name},\n\n"
                f"We have approved your refund for Order #{order_id}. "
                "Funds will appear in your account within 3-5 business days."
            ),
        },
        "manual_review": {
            "label": "ESCALATED TO SPECIALIST",
            "subject": f"Your Case Is Under Specialist Review — Order #{order_id}",
            "body": (
                f"Dear {customer_name},\n\n"
                f"Your dispute for Order #{order_id} has been routed to a compliance "
                "specialist for review. We will follow up within 24-48 hours."
            ),
        },
    }
    return templates.get(
        status,
        {
            "label": "DISPUTE UPDATE",
            "subject": f"Update on Order #{order_id}",
            "body": f"Dear {customer_name}, the status of Order #{order_id} is: {status}.",
        },
    )


async def notifier_node(state: DisputeState) -> Dict[str, Any]:
    """Terminal state: send customer notification and persist Table I dispute_history row."""
    order_id = state["order_id"]
    status = state.get("resolution_status", "manual_review")
    step_count = int(state.get("step_count", 0)) + 1

    repo: Optional[DisputeRepository] = state.get("repository") or get_repository()
    customer_name = "Valued Customer"
    customer_email = "customer@example.com"
    if repo is not None:
        order = repo.get_order(order_id)
        if order:
            customer_name = order.get("customer_name") or customer_name
            customer_email = order.get("customer_email") or customer_email

    tpl = _build_email_template(status, order_id, customer_name)

    # Send via preloaded MCP session if available, else Resend SDK / safe local log
    email_status = ""
    session = state.get("mcp_session")
    if session is not None:
        try:
            res = await session.call_tool(
                "send_email",
                arguments={
                    "email": customer_email,
                    "subject": tpl["subject"],
                    "body": tpl["body"],
                },
            )
            email_status = (
                res.content[0].text
                if hasattr(res, "content") and isinstance(res.content, list)
                else str(res)
            )
        except Exception as exc:
            email_status = f"MCP Email fallback ({exc})"

    if not email_status:
        api_key = os.getenv("RESEND_API_KEY", "").strip()
        if api_key:
            try:
                resend.api_key = api_key
                resp = resend.Emails.send(
                    {
                        "from": os.getenv("EMAIL_FROM", "abinav.korati@gmail.com"),
                        "to": [customer_email],
                        "subject": tpl["subject"],
                        "text": tpl["body"],
                    }
                )
                email_status = f"Resend sent ID={resp.get('id', 'ok')}"
            except Exception as exc:
                email_status = f"Resend Error: {exc}"
        else:
            email_status = f"[SIMULATED EMAIL] To={customer_email} | Subject={tpl['subject']}"

    # Write Table I record back to dispute_history for QLoRA SFT training corpus
    canonical_verdict = state.get("canonical_verdict") or workflow_to_canonical(status)
    if canonical_verdict not in ("approve", "deny", "escalate"):
        canonical_verdict = workflow_to_canonical(status)

    resolution_layer = state.get("resolution_layer") or "hard_override"
    if resolution_layer not in (
        "verdict_rules",
        "deterministic_parsing",
        "keyword_fallback",
        "hard_override",
        "human_review",
    ):
        resolution_layer = "hard_override"

    escalated_flag = bool(
        state.get("reviewer_id")
        or resolution_layer == "human_review"
        or canonical_verdict == "escalate"
    )

    if repo is not None:
        record = DisputeHistoryRecord(
            order_id=order_id,
            transaction_meta=state.get("transaction_meta") or {"order_id": order_id},
            evidence_bundle=state.get("evidence_bundle") or {},
            verdict_rules_snapshot=state.get("verdict_rules_snapshot")
            or DEFAULT_VERDICT_RULES_SNAPSHOT,
            verdict_rules_version=state.get("verdict_rules_version")
            or VERDICT_RULES_VERSION,
            raw_model_output=state.get("raw_model_output"),
            resolved_verdict=canonical_verdict,  # type: ignore[arg-type]
            resolution_layer=resolution_layer,  # type: ignore[arg-type]
            rationale_text=state.get("rationale_text")
            or f"Dispute {order_id} resolved with verdict '{canonical_verdict}'.",
            model_id=state.get("model_id"),
            confidence_score=state.get("confidence_score"),
            inference_latency_ms=state.get("inference_latency_ms"),
            amount_usd=float(state.get("amount_usd", 0.0)),
            escalated_to_human=escalated_flag,
            human_override=bool(state.get("human_override", False)),
            reviewer_id=state.get("reviewer_id"),
        )
        history_id = repo.record_dispute_history(record)
        repo.log_audit(
            order_id=order_id,
            action="DISPUTE_RESOLVED_AND_LOGGED",
            actor=state.get("reviewer_id") or (state.get("model_id") or "system"),
            detail=(
                f"history_id={history_id} verdict={canonical_verdict} "
                f"layer={resolution_layer} email={email_status}"
            ),
        )

    return {
        "resolution_status": status,
        "canonical_verdict": canonical_verdict,
        "step_count": step_count,
        "history": [f"[Notifier | {tpl['label']}] {email_status} | Logged to dispute_history."],
    }
