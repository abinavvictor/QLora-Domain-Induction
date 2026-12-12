"""LangGraph Finite-State Machine state definition for Sentinel Recover v2.

Extends Sentinel Recover's DisputeState with structured Table I audit context,
boundary-verification checkpoint (v_ver) telemetry, and Human-in-the-Loop (HITL)
pause/resume state fields.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


class DisputeState(TypedDict, total=False):
    # Core Sentinel Recover graph-scoped resources
    order_id: str
    thread_id: str
    mcp_session: Any
    stripe_session: Any
    db_session: Any
    mcp_tools: List[Any]
    repository: Any  # Optional DisputeRepository for direct SQL/SQLite persistence
    auditor_provider: Any  # Optional injected AuditorModelProvider

    # Accumulating execution log (preserved across retries & HITL resume)
    history: Annotated[List[str], operator.add]
    messages: Annotated[List[Any], operator.add]

    # Retry ceiling B & step accounting (Theorem 1 bounded termination)
    retry_count: int
    retry_ceiling: int
    step_count: int

    # Structured Table I Context (shared verbatim with SFT pipeline)
    transaction_meta: Dict[str, Any]
    evidence_bundle: Dict[str, Any]
    verdict_rules_snapshot: str
    verdict_rules_version: str
    shipping_status: str
    customer_claim: str

    # Raw model inference telemetry (state v_infer)
    model_id: str
    raw_model_output: str
    inference_latency_ms: float

    # Boundary-Verification Checkpoint output (state v_ver)
    verification_result: Dict[str, Any]
    confidence_tau: float
    hitl_amount_threshold_usd: float
    amount_usd: float

    # Verdict & Resolution Provenance
    resolution_status: str
    canonical_verdict: str
    resolution_layer: str
    rationale_text: str
    confidence_score: float

    # Human-in-the-Loop (HITL) Regulatory Review Node fields
    review_id: Optional[str]
    escalation_reasons: List[str]
    awaiting_human_review: bool
    human_verdict: Optional[str]
    human_rationale: Optional[str]
    reviewer_id: Optional[str]
    human_override: bool
