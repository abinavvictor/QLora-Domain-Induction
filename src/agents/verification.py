"""Boundary-Verification Checkpoint Node (state v_ver).

Implements Section VII & Algorithm 2 as a standalone, deterministic, total
state-machine node inserted between v_infer (auditor) and routing states
(v_route / v_escalate). Enforces both the three formal predicates g(sigma)
and the regulatory High-Value Dollar Threshold HITL gate.
"""

from __future__ import annotations

from typing import Any, Dict

from src.config import get_settings
from src.schema import canonical_to_workflow
from src.state import DisputeState
from src.verification.checkpoint import DEFAULT_RULE_SET, evaluate_boundary_checkpoint


async def verification_checkpoint_node(state: DisputeState) -> Dict[str, Any]:
    """State v_ver: Deterministic, total verification checkpoint g(sigma)."""
    settings = get_settings()
    step_count = int(state.get("step_count", 0)) + 1

    raw_output = state.get("raw_model_output") or ""
    evidence = state.get("evidence_bundle") or {}
    amount_usd = float(state.get("amount_usd", 0.0))
    confidence_tau = float(state.get("confidence_tau", settings.verification_confidence_tau))
    hitl_threshold = float(
        state.get("hitl_amount_threshold_usd", settings.hitl_amount_threshold_usd)
    )
    retry_count = int(state.get("retry_count", 0))
    retry_ceiling = int(state.get("retry_ceiling", settings.retry_ceiling_b))

    # Only mark retries_exhausted if format STILL failed after hitting retry ceiling B
    result = evaluate_boundary_checkpoint(
        raw_output=raw_output,
        evidence=evidence,
        amount_usd=amount_usd,
        confidence_tau=confidence_tau,
        hitl_amount_threshold_usd=hitl_threshold,
        rule_set=DEFAULT_RULE_SET,
        retries_exhausted=False,
    )
    if not result.valid_format and retry_count >= retry_ceiling:
        result = evaluate_boundary_checkpoint(
            raw_output=raw_output,
            evidence=evidence,
            amount_usd=amount_usd,
            confidence_tau=confidence_tau,
            hitl_amount_threshold_usd=hitl_threshold,
            rule_set=DEFAULT_RULE_SET,
            retries_exhausted=True,
        )

    if result.route_action == "auto_approve":
        wf_status = canonical_to_workflow("approve")
        canonical = "approve"
    elif result.route_action == "auto_deny":
        wf_status = canonical_to_workflow("deny")
        canonical = "deny"
    else:
        wf_status = "awaiting_human_review"
        canonical = "escalate"

    return {
        "verification_result": result.model_dump(),
        "resolution_status": wf_status,
        "canonical_verdict": canonical,
        "resolution_layer": result.resolution_layer,
        "rationale_text": result.parsed_rationale,
        "confidence_score": result.confidence,
        "escalation_reasons": result.escalation_reasons,
        "step_count": step_count,
        "history": [
            f"[Boundary Checkpoint v_ver] route={result.route_action} | "
            f"valid={result.valid_format} | conf={result.confidence:.2f}/{confidence_tau:.2f} | "
            f"rules_ok={result.rules_consistent} | amount=${amount_usd:.2f}/${hitl_threshold:.2f} | "
            f"layer={result.resolution_layer}"
        ],
    }
