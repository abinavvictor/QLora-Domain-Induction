"""Formal Boundary-Verification Checkpoint (v_ver) & 4-Layer Verdict Pipeline.

Implements Section III (four-layer verdict determination pipeline), Section VII
(boundary-verification state v_ver, Lemma 1, Theorem 1, Proposition 1), and
Algorithm 2 (deterministic function g(sigma)), augmented with the regulatory
high-value dollar threshold Human-in-the-Loop (HITL) gate.

Key Formal Properties (verified in tests/test_formal_properties.py):
- Lemma 1 (Determinism & Totality): For any raw model output sigma in Sigma,
  evidence bundle E, rule set R, threshold tau, and amount threshold A_max,
  g(sigma) is a pure, deterministic, total function with O(1) bounded branches.
- Theorem 1 (Bounded Termination under Model Substitution): Because v_ver is
  downstream of v_infer (retry ceiling B) and has no cycle back to v_infer,
  total execution steps are strictly bounded regardless of which model M
  occupies v_infer.
- Proposition 1 (Model-Agnostic Invariance): Correctness does not depend on
  any accuracy, calibration, or structural property of M_tuned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.schema import (
    CanonicalVerdict,
    EvidenceBundle,
    ResolutionLayer,
    VerificationResult,
)


# Canonical alias map for structured parsing (Layer 2)
_VERDICT_ALIASES: Dict[str, CanonicalVerdict] = {
    "approve": "approve",
    "approved": "approve",
    "approve_refund": "approve",
    "refund": "approve",
    "deny": "deny",
    "denied": "deny",
    "reject": "deny",
    "rejected": "deny",
    "reject_dispute": "deny",
    "reject_claim": "deny",
    "escalate": "escalate",
    "manual_review": "escalate",
    "manual review": "escalate",
    "human_review": "escalate",
    "needs_more_info": "escalate",
}

_VERDICT_LINE_RE = re.compile(
    r"^\s*(?:\*\*)?verdict(?:\*\*)?\s*:\s*([a-zA-Z_\-\s]+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CONFIDENCE_LINE_RE = re.compile(
    r"^\s*(?:\*\*)?confidence(?:_score)?(?:\*\*)?\s*:\s*([0-9]*\.?[0-9]+%?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_RATIONALE_LINE_RE = re.compile(
    r"(?:\*\*)?rationale(?:\*\*)?\s*:\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class RuleSet:
    """Deterministic verdict-rules set R (Layer 1 & Algorithm 2 CheckAgainstRules)."""

    version: str = "v2.0.0"
    require_rationale_min_chars: int = 12
    disallow_auto_deny_on_transit: bool = True
    disallow_auto_approve_without_stripe_pi: bool = True
    disallow_auto_on_db_carrier_conflict: bool = True


DEFAULT_RULE_SET = RuleSet()


def _coerce_evidence(evidence: EvidenceBundle | Dict[str, Any]) -> EvidenceBundle:
    if isinstance(evidence, EvidenceBundle):
        return evidence
    if isinstance(evidence, dict):
        return EvidenceBundle(**{k: v for k, v in evidence.items() if k in EvidenceBundle.model_fields})
    return EvidenceBundle()


def evaluate_verdict_rules(
    evidence: EvidenceBundle | Dict[str, Any],
    rule_set: RuleSet = DEFAULT_RULE_SET,
) -> Tuple[Optional[CanonicalVerdict], str]:
    """Layer 1: Evaluate deterministic business rules R on evidence bundle.

    Returns (expected_verdict_or_None, rule_explanation).
    When expected_verdict is non-None, any model output contradicting it
    fails `consistent(sigma, R)` at v_ver.
    """
    ev = _coerce_evidence(evidence)
    db_status = (ev.order_status_db or "UNKNOWN").strip().upper()
    shippo_status = (ev.shippo_status or "UNKNOWN").strip().upper()
    fraud = (ev.fraud_indicator or "INCONCLUSIVE").strip().upper()
    has_pi = bool(ev.stripe_pi_id and str(ev.stripe_pi_id).strip().upper() not in ("", "MISSING", "NONE", "N/A"))

    # Rule: Package still in transit -> MUST escalate (never auto-deny or auto-approve)
    if rule_set.disallow_auto_deny_on_transit and shippo_status == "TRANSIT":
        return "escalate", "Rule R-TRANSIT: Carrier status is TRANSIT; package still in motion."

    # Rule: Direct DB vs Carrier conflict (DB says Lost while Carrier says DELIVERED)
    if (
        rule_set.disallow_auto_on_db_carrier_conflict
        and "LOST" in db_status
        and shippo_status == "DELIVERED"
    ):
        return "escalate", "Rule R-CONFLICT: DB reports Lost while carrier reports DELIVERED."

    # Rule: Carrier confirms DELIVERED (without DB Lost conflict) -> DENY chargeback
    if shippo_status == "DELIVERED":
        return "deny", "Rule R-DELIVERED: Carrier confirms physical delivery; defend chargeback."

    # Rule: DB confirms Delivered and carrier is UNKNOWN/ERROR -> DENY chargeback
    if "DELIVERED" in db_status and shippo_status in ("UNKNOWN", "ERROR", "N/A", ""):
        return "deny", "Rule R-DB-DELIVERED: Internal DB confirms delivery while carrier data unavailable."

    # Rule: Carrier confirms FAILURE or RETURNED -> APPROVE only if Stripe PI is present
    if shippo_status in ("FAILURE", "RETURNED"):
        if has_pi:
            return "approve", "Rule R-NONDELIVERY: Carrier confirms FAILURE/RETURNED with valid Stripe PI."
        if rule_set.disallow_auto_approve_without_stripe_pi:
            return "escalate", "Rule R-MISSING-PI: Non-delivery confirmed but STRIPE_PI_ID is missing."

    # Rule: Both DB and Carrier lack conclusive delivery or failure evidence
    if shippo_status in ("UNKNOWN", "ERROR", "N/A", "") and "DELIVERED" not in db_status:
        return "escalate", "Rule R-INSUFFICIENT: Neither carrier nor DB provides conclusive resolution."

    if fraud == "INCONCLUSIVE":
        return "escalate", "Rule R-INCONCLUSIVE: Fraud indicator is INCONCLUSIVE."

    return None, "Rule R-OPEN: No hard deterministic override; deferring to verified model judgment."


def parse_structured_verdict(
    raw_output: str,
    rule_set: RuleSet = DEFAULT_RULE_SET,
) -> Tuple[bool, Optional[CanonicalVerdict], str]:
    """Algorithm 2 Step 2: ParsesToStructuredVerdict(sigma) (Layer 2).

    Requires explicit `verdict: <approve|deny|escalate>` (or known canonical alias)
    and an inspectable evidence-grounded `rationale:` trace (Section X Auditability).
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return False, None, ""

    verdict_match = _VERDICT_LINE_RE.search(raw_output)
    if not verdict_match:
        return False, None, ""

    raw_label = verdict_match.group(1).strip().lower().replace(" ", "_")
    canonical = _VERDICT_ALIASES.get(raw_label)
    if canonical is None:
        return False, None, ""

    # Extract rationale text (Auditability hard requirement, Section X)
    rationale_match = _RATIONALE_LINE_RE.search(raw_output)
    if rationale_match:
        rationale = " ".join(rationale_match.group(1).strip().split())
    else:
        # Fallback: take non-header lines following verdict/confidence
        body_lines = [
            line.strip()
            for line in raw_output.splitlines()
            if line.strip()
            and not _VERDICT_LINE_RE.match(line)
            and not _CONFIDENCE_LINE_RE.match(line)
        ]
        rationale = " ".join(body_lines)

    if len(rationale) < rule_set.require_rationale_min_chars:
        return False, canonical, rationale

    return True, canonical, rationale


def extract_confidence(raw_output: str, default_when_missing: float = 0.0) -> float:
    """Algorithm 2 Step 6: ExtractConfidence(sigma).

    Extracts calibrated confidence in [0.0, 1.0]. Missing or unparseable confidence
    defaults conservatively to 0.0 so conf < tau routes safely to ESCALATE.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return default_when_missing

    match = _CONFIDENCE_LINE_RE.search(raw_output)
    if not match:
        return default_when_missing

    token = match.group(1).strip()
    try:
        if token.endswith("%"):
            val = float(token[:-1]) / 100.0
        else:
            val = float(token)
            if val > 1.0 and val <= 100.0:
                val = val / 100.0
    except ValueError:
        return default_when_missing

    if val < 0.0 or val > 1.0:
        return default_when_missing
    return round(val, 4)


def keyword_fallback_verdict(raw_output: str) -> Tuple[Optional[CanonicalVerdict], str]:
    """Layer 3: Looser keyword-based recovery from malformed raw output."""
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, ""

    lower = raw_output.lower()
    if any(k in lower for k in ("deny", "rejected", "reject_dispute", "defend chargeback")):
        return "deny", raw_output.strip()[:400]
    if any(k in lower for k in ("approve", "approved", "approve_refund", "process refund")):
        return "approve", raw_output.strip()[:400]
    if any(k in lower for k in ("escalate", "manual_review", "manual review", "human review")):
        return "escalate", raw_output.strip()[:400]
    return None, raw_output.strip()[:400]


def check_against_rules(
    verdict: CanonicalVerdict,
    evidence: EvidenceBundle | Dict[str, Any],
    rule_set: RuleSet = DEFAULT_RULE_SET,
) -> Tuple[bool, Optional[CanonicalVerdict], str]:
    """Algorithm 2 Step 10: CheckAgainstRules(sigma, R).

    Verifies that the model's proposed verdict does not violate deterministic
    business rules R. Escalating is always conservative/safe; auto-approving
    or auto-denying when rules disagree is flagged as inconsistent.
    """
    expected, reason = evaluate_verdict_rules(evidence, rule_set)
    if expected is None:
        return True, None, reason

    # Escalate is always a safe conservative choice
    if verdict == "escalate":
        return True, expected, reason

    if verdict == expected:
        return True, expected, reason

    return (
        False,
        expected,
        f"Inconsistent with rules: model proposed '{verdict}' but rules require '{expected}' ({reason})",
    )


def evaluate_boundary_checkpoint(
    raw_output: str,
    evidence: EvidenceBundle | Dict[str, Any],
    *,
    amount_usd: float = 0.0,
    confidence_tau: float = 0.80,
    hitl_amount_threshold_usd: float = 500.0,
    rule_set: RuleSet = DEFAULT_RULE_SET,
    retries_exhausted: bool = False,
) -> VerificationResult:
    """Execute Algorithm 2 g(sigma) at v_ver + Regulatory High-Value HITL Gate.

    Strictly deterministic and total (Lemma 1):
      g(sigma) = (valid(sigma), conf(sigma) >= tau, consistent(sigma, R))
      + Regulatory Dollar Gate: amount_usd <= hitl_amount_threshold_usd

    Only when ALL predicates succeed AND parsed verdict is approve/deny does
    v_ver emit an automated route action (`auto_approve` or `auto_deny`).
    Otherwise, it deterministically routes to `escalate_hitl`.
    """
    escalation_reasons: List[str] = []

    # Step 1: Layer 2 structured parsing
    valid, parsed_verdict, parsed_rationale = parse_structured_verdict(raw_output, rule_set)

    # Step 2: Confidence extraction
    conf = extract_confidence(raw_output, default_when_missing=0.0)
    conf_passed = conf >= confidence_tau

    # Step 3: Determine resolution_layer & fallback recovery
    resolution_layer: ResolutionLayer
    if valid and parsed_verdict is not None:
        resolution_layer = "deterministic_parsing"
    else:
        escalation_reasons.append("malformed_output_or_missing_rationale")
        fb_verdict, fb_rationale = keyword_fallback_verdict(raw_output)
        if fb_verdict is not None:
            parsed_verdict = fb_verdict
            parsed_rationale = fb_rationale or "Recovered via keyword fallback."
            resolution_layer = "keyword_fallback"
        else:
            parsed_verdict = "escalate"
            parsed_rationale = (
                "Hard override: raw model output could not be parsed into a valid verdict."
            )
            resolution_layer = "hard_override"

    # Step 4: Rule consistency check against R
    consistent, expected_rule_verdict, rule_msg = check_against_rules(
        parsed_verdict, evidence, rule_set
    )

    if not conf_passed:
        escalation_reasons.append(f"confidence_below_tau ({conf:.2f} < {confidence_tau:.2f})")

    if not consistent:
        escalation_reasons.append(f"rule_inconsistency: {rule_msg}")
        resolution_layer = "verdict_rules"

    if parsed_verdict == "escalate":
        escalation_reasons.append("model_or_rule_requested_escalation")

    if retries_exhausted:
        escalation_reasons.append("retry_ceiling_exceeded")

    # Step 5: Regulatory High-Value Dollar Threshold Gate (HITL Compliance Requirement)
    within_amount_limit = float(amount_usd) <= float(hitl_amount_threshold_usd)
    if not within_amount_limit:
        escalation_reasons.append(
            f"high_value_regulatory_threshold (${amount_usd:,.2f} > ${hitl_amount_threshold_usd:,.2f})"
        )

    # Step 6: Total deterministic routing decision
    all_algorithm2_passed = valid and conf_passed and consistent and (parsed_verdict in ("approve", "deny"))
    if all_algorithm2_passed and within_amount_limit and not retries_exhausted:
        route_action = "auto_approve" if parsed_verdict == "approve" else "auto_deny"
    else:
        route_action = "escalate_hitl"
        if resolution_layer == "deterministic_parsing" and not all_algorithm2_passed:
            # If parsing succeeded but confidence or rules failed, record hard_override if rules didn't already override
            if consistent and not conf_passed:
                resolution_layer = "hard_override"

    return VerificationResult(
        valid_format=valid,
        confidence=conf,
        confidence_threshold_tau=confidence_tau,
        confidence_passed=conf_passed,
        rules_consistent=consistent,
        amount_usd=float(amount_usd),
        hitl_threshold_usd=float(hitl_amount_threshold_usd),
        within_auto_amount_limit=within_amount_limit,
        parsed_verdict=parsed_verdict,
        parsed_rationale=parsed_rationale,
        resolution_layer=resolution_layer,
        route_action=route_action,
        escalation_reasons=escalation_reasons,
        rule_verdict_expected=expected_rule_verdict,
    )


def run_four_layer_pipeline(
    raw_output: str,
    evidence: EvidenceBundle | Dict[str, Any],
    *,
    amount_usd: float = 0.0,
    confidence_tau: float = 0.80,
    hitl_amount_threshold_usd: float = 500.0,
    rule_set: RuleSet = DEFAULT_RULE_SET,
    retries_exhausted: bool = False,
) -> VerificationResult:
    """Convenience alias executing the full 4-layer + v_ver pipeline for evaluation."""
    return evaluate_boundary_checkpoint(
        raw_output=raw_output,
        evidence=evidence,
        amount_usd=amount_usd,
        confidence_tau=confidence_tau,
        hitl_amount_threshold_usd=hitl_amount_threshold_usd,
        rule_set=rule_set,
        retries_exhausted=retries_exhausted,
    )
