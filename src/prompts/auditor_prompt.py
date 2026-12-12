"""Single-source-of-truth Auditor Agent prompt template (Section V-A & Appendix A).

Reusing this exact template at both production inference time and SFT dataset
construction eliminates train/serve skew between the fine-tuned QLoRA adapter
and live Auditor Agent requests.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Union
from src.schema import CanonicalVerdict, EvidenceBundle, TransactionMeta


VERDICT_RULES_VERSION = "v2.0.0"

DEFAULT_VERDICT_RULES_SNAPSHOT = """RULESET_VERSION: v2.0.0
1. DENY (defend chargeback):
   - SHIPPO_STATUS is DELIVERED (carrier confirms delivery; claim contradicts logistics),
     UNLESS DB status is explicitly LOST (data conflict -> ESCALATE).
   - OR DB status is Delivered AND SHIPPO_STATUS is UNKNOWN/ERROR (internal confirmation sufficient).
2. APPROVE (issue Stripe refund):
   - SHIPPO_STATUS is FAILURE or RETURNED (carrier confirms non-delivery)
     AND STRIPE_PI_ID is present and valid.
   - OR DB status is Lost AND SHIPPO_STATUS is FAILURE or RETURNED with valid STRIPE_PI_ID.
3. ESCALATE (route to Human Reviewer Dashboard):
   - SHIPPO_STATUS is TRANSIT (package still moving — NEVER deny while in transit).
   - OR SHIPPO_STATUS is UNKNOWN and DB does not confirm Delivered.
   - OR DB status is Lost while SHIPPO_STATUS is DELIVERED (DB/carrier conflict).
   - OR STRIPE_PI_ID is MISSING when a refund would otherwise be warranted.
   - OR FRAUD_INDICATOR is INCONCLUSIVE with conflicting/insufficient evidence.
   - OR dispute transaction amount exceeds the regulatory high-value threshold (HITL gate).
   - OR attempt >= retry ceiling B without decisive evidence."""


def _serialize_field(obj: Any) -> str:
    """Deterministically serialize context objects to compact JSON for zero train/serve skew."""
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
    elif isinstance(obj, dict):
        data = obj
    else:
        return str(obj)
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


def build_auditor_system_prompt(org_name: str = "Sentinel Financial") -> str:
    """Appendix A exact SYSTEM instruction block."""
    return (
        f"You are the Auditor Agent for {org_name} chargeback dispute resolution. "
        "Apply verdict_rules_snapshot strictly before exercising judgment. "
        "Output a structured verdict (approve|deny|escalate) with a calibrated "
        "confidence score (0.00-1.00) and a supporting evidence-grounded rationale."
    )


def build_auditor_user_prompt(
    transaction_meta: Union[TransactionMeta, Dict[str, Any]],
    evidence_bundle: Union[EvidenceBundle, Dict[str, Any]],
    verdict_rules_snapshot: str = DEFAULT_VERDICT_RULES_SNAPSHOT,
    attempt: int = 0,
) -> str:
    """Appendix A exact CONTEXT + RESPONSE FORMAT block."""
    tx_str = _serialize_field(transaction_meta)
    ev_str = _serialize_field(evidence_bundle)
    rules_str = verdict_rules_snapshot.strip()

    return (
        f"CONTEXT:\n"
        f"attempt: {attempt}\n"
        f"transaction: {tx_str}\n"
        f"evidence: {ev_str}\n"
        f"rules:\n{rules_str}\n\n"
        f"RESPONSE FORMAT:\n"
        f"verdict: <approve|deny|escalate>\n"
        f"confidence: <0.00-1.00>\n"
        f"rationale: <free text, evidence-grounded citing both DB and carrier status>"
    )


def build_auditor_messages(
    transaction_meta: Union[TransactionMeta, Dict[str, Any]],
    evidence_bundle: Union[EvidenceBundle, Dict[str, Any]],
    verdict_rules_snapshot: str = DEFAULT_VERDICT_RULES_SNAPSHOT,
    org_name: str = "Sentinel Financial",
    attempt: int = 0,
) -> list[dict[str, str]]:
    """Return chat-formatted messages used identically by live inference and SFT training."""
    return [
        {"role": "system", "content": build_auditor_system_prompt(org_name)},
        {
            "role": "user",
            "content": build_auditor_user_prompt(
                transaction_meta=transaction_meta,
                evidence_bundle=evidence_bundle,
                verdict_rules_snapshot=verdict_rules_snapshot,
                attempt=attempt,
            ),
        },
    ]


def build_single_turn_prompt(
    transaction_meta: Union[TransactionMeta, Dict[str, Any]],
    evidence_bundle: Union[EvidenceBundle, Dict[str, Any]],
    verdict_rules_snapshot: str = DEFAULT_VERDICT_RULES_SNAPSHOT,
    org_name: str = "Sentinel Financial",
    attempt: int = 0,
) -> str:
    """Render single-turn string prompt matching Appendix A schematic verbatim."""
    sys_msg = build_auditor_system_prompt(org_name)
    usr_msg = build_auditor_user_prompt(
        transaction_meta=transaction_meta,
        evidence_bundle=evidence_bundle,
        verdict_rules_snapshot=verdict_rules_snapshot,
        attempt=attempt,
    )
    return f"SYSTEM: {sys_msg}\n\n{usr_msg}"


def format_target_completion(
    resolved_verdict: CanonicalVerdict,
    rationale_text: str,
    confidence: float = 0.95,
) -> str:
    """Format the supervised target completion preserving verdict + confidence + rationale.

    Section V-A: Preserving the reasoning trace keeps the fine-tuned model's output
    format compatible with deterministic parsing (Layer 2) and gives v_ver a rationale
    to inspect for auditability (Section X).
    """
    clean_rationale = " ".join((rationale_text or "").strip().split())
    if not clean_rationale:
        clean_rationale = (
            f"Resolved as {resolved_verdict} based on verified order database and carrier evidence."
        )
    clamped_conf = max(0.0, min(1.0, float(confidence)))
    return (
        f"verdict: {resolved_verdict}\n"
        f"confidence: {clamped_conf:.2f}\n"
        f"rationale: {clean_rationale}"
    )
