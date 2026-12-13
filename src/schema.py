"""Core Pydantic schemas for Sentinel Recover v2 & QLoRA Domain Induction.

Aligns Table I (dispute_history SFT schema), Algorithm 2 (boundary-verification
checkpoint g(sigma)), and Regulatory Human-in-the-Loop (HITL) review workflows.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# Paper canonical verdicts (Table I & Appendix A)
CanonicalVerdict = Literal["approve", "deny", "escalate"]

# Four-layer pipeline + human review resolution provenance (Section III & Table I)
ResolutionLayer = Literal[
    "verdict_rules",
    "deterministic_parsing",
    "keyword_fallback",
    "hard_override",
    "human_review",
]

# Legacy Sentinel Recover workflow statuses mapped cleanly to canonical verdicts
WorkflowStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "manual_review",
    "needs_more_info",
    "awaiting_human_review",
    "refund_completed",
]


def workflow_to_canonical(status: str) -> CanonicalVerdict:
    """Map Sentinel Recover workflow status into paper Table I verdict label."""
    normalized = (status or "").strip().lower()
    if normalized in ("approve", "approved", "refund_completed", "approve_refund"):
        return "approve"
    if normalized in ("deny", "denied", "rejected", "reject", "reject_dispute"):
        return "deny"
    return "escalate"


def canonical_to_workflow(verdict: CanonicalVerdict) -> WorkflowStatus:
    """Map paper Table I verdict label into Sentinel Recover workflow status."""
    if verdict == "approve":
        return "approved"
    if verdict == "deny":
        return "rejected"
    return "manual_review"


class TransactionMeta(BaseModel):
    """Table I context field: structured transaction metadata."""

    order_id: str
    amount_usd: float = Field(ge=0.0)
    currency: str = "usd"
    merchant_category: str = "general_retail"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    payment_method: str = "card_not_present"
    dispute_type: str = "item_not_received"
    customer_prior_disputes: int = 0


class EvidenceBundle(BaseModel):
    """Table I context field: merchant & carrier evidence assembled upstream."""

    order_status_db: str = "UNKNOWN"
    shippo_status: str = "UNKNOWN"
    tracking_number: Optional[str] = None
    carrier: str = "unknown"
    last_location: str = "N/A"
    stripe_pi_id: Optional[str] = None
    fraud_indicator: str = "INCONCLUSIVE"
    delivery_signature: Optional[str] = None
    customer_claim: str = "Customer claims item not received."
    investigator_summary: str = ""
    raw_history: List[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    """Output of deterministic boundary-verification checkpoint g(sigma) at v_ver."""

    # Algorithm 2 three core deterministic predicates
    valid_format: bool
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_threshold_tau: float
    confidence_passed: bool
    rules_consistent: bool

    # Regulatory High-Value Dollar Threshold Gate (HITL requirement)
    amount_usd: float
    hitl_threshold_usd: float
    within_auto_amount_limit: bool

    # Parsed outputs & deterministic routing decision
    parsed_verdict: CanonicalVerdict
    parsed_rationale: str
    resolution_layer: ResolutionLayer
    route_action: Literal["auto_approve", "auto_deny", "escalate_hitl"]
    escalation_reasons: List[str] = Field(default_factory=list)
    rule_verdict_expected: Optional[CanonicalVerdict] = None

    @property
    def passed_all_gates(self) -> bool:
        return self.route_action in ("auto_approve", "auto_deny")


class DisputeHistoryRecord(BaseModel):
    """Exact Table I schema extracted from PostgreSQL dispute_history."""

    id: Optional[int] = None
    order_id: str
    transaction_meta: Dict[str, Any]
    evidence_bundle: Dict[str, Any]
    verdict_rules_snapshot: str
    verdict_rules_version: str = "v2.0.0"
    raw_model_output: Optional[str] = None
    resolved_verdict: CanonicalVerdict
    resolution_layer: ResolutionLayer
    rationale_text: str
    model_id: Optional[str] = None
    confidence_score: Optional[float] = None
    inference_latency_ms: Optional[float] = None
    amount_usd: float = 0.0
    escalated_to_human: bool = False
    human_override: bool = False
    reviewer_id: Optional[str] = None
    resolved_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HumanReviewCase(BaseModel):
    """A dispute paused at the HITL node awaiting compliance reviewer action."""

    review_id: str
    thread_id: str
    order_id: str
    status: Literal["pending", "in_review", "resolved"] = "pending"
    amount_usd: float
    threshold_usd: float
    merchant_category: str = "general_retail"
    dispute_type: str = "item_not_received"
    escalation_reasons: List[str] = Field(default_factory=list)
    transaction_meta: Dict[str, Any] = Field(default_factory=dict)
    evidence_bundle: Dict[str, Any] = Field(default_factory=dict)
    verdict_rules_snapshot: str = ""
    model_id: Optional[str] = None
    raw_model_output: Optional[str] = None
    proposed_verdict: Optional[CanonicalVerdict] = None
    proposed_rationale: Optional[str] = None
    confidence_score: Optional[float] = None
    verification_report: Dict[str, Any] = Field(default_factory=dict)
    human_verdict: Optional[Literal["approve", "deny"]] = None
    human_rationale: Optional[str] = None
    reviewer_id: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    resolved_at: Optional[str] = None


class HumanDecisionRequest(BaseModel):
    """Payload submitted from the Human Reviewer Dashboard to resume a paused dispute."""

    verdict: Literal["approve", "deny"]
    rationale: str = Field(min_length=10, description="Evidence-grounded compliance rationale.")
    reviewer_id: str = Field(min_length=2, description="Authenticated reviewer identifier.")


class TriggerDisputeRequest(BaseModel):
    """Request to run a dispute through the hybrid FSM + v_ver + HITL workflow."""

    order_id: str
    amount_usd: Optional[float] = None
    customer_claim: Optional[str] = None
    provider_override: Optional[Literal["qlora_local", "qlora_peft", "groq", "mock"]] = None


class PolicyUpdateRequest(BaseModel):
    """Runtime update for regulatory HITL dollar threshold and confidence tau."""

    hitl_amount_threshold_usd: Optional[float] = Field(default=None, ge=0.0)
    verification_confidence_tau: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    auditor_provider: Optional[Literal["qlora_local", "qlora_peft", "groq", "mock"]] = None


# Backward-compatible Sentinel Recover v1 structured response models
class EvidencePack(BaseModel):
    """The structured output for a bank dispute submission."""

    is_contradiction: bool = Field(
        description="Whether the user claim contradicts logistics data."
    )
    confidence_score: float = Field(
        description="A score from 0 to 1 on how certain the AI is of fraud."
    )
    summary_of_findings: str = Field(
        description="A concise technical summary of the contradiction."
    )
    carrier_data_reference: str = Field(
        description="The specific tracking event used as evidence."
    )
    recommended_action: str = Field(
        description="Action for the bank: e.g., 'REJECT_DISPUTE' or 'APPROVE_REFUND'."
    )


class DisputeAuditResponse(BaseModel):
    """The wrapper for the auditor's internal reasoning."""

    reasoning_steps: List[str]
    final_verdict: EvidencePack
