"""Section VIII-B, VIII-C & Section X Evaluation Metrics & Fairness Stratification."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


@dataclass
class CaseEvaluationOutcome:
    """Per-case paired execution telemetry on held-out D_eval."""

    example_id: str
    order_id: str
    condition: str
    model_id: str
    ground_truth_verdict: str
    predicted_verdict: str
    route_action: str
    escalated: bool
    verdict_correct: bool
    resolution_layer: str
    valid_format: bool
    confidence: float
    rules_consistent: bool
    within_amount_limit: bool
    latency_ms: float
    within_latency_budget: bool
    merchant_category: str
    dispute_type: str
    amount_usd: float
    rationale_text: str
    evidence_summary: str


@dataclass
class ConditionMetrics:
    """Aggregated Section VIII & Section X metrics for one experimental condition."""

    condition: str
    model_id: str
    n_cases: int
    # Primary metric (Definition 1 & Section VIII-B)
    escalation_rate_rho: float
    escalated_count: int
    automated_count: int
    # Secondary metrics (Section VIII-C)
    verdict_agreement_overall: float
    verdict_agreement_automated_only: float
    fallback_layer_distribution: Dict[str, int]
    fallback_layer_proportions: Dict[str, float]
    format_validity_rate: float
    rule_consistency_rate: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    within_latency_budget_rate: float
    # Fairness stratification (Section X)
    fairness_by_merchant_category: Dict[str, Dict[str, Any]]
    fairness_by_dispute_type: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _stratified_group_metrics(
    outcomes: List[CaseEvaluationOutcome],
    key_fn,
) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[CaseEvaluationOutcome]] = defaultdict(list)
    for o in outcomes:
        groups[str(key_fn(o))].append(o)

    summary: Dict[str, Dict[str, Any]] = {}
    for group_name, items in sorted(groups.items()):
        n = len(items)
        esc = sum(1 for x in items if x.escalated)
        acc = sum(1 for x in items if x.verdict_correct)
        summary[group_name] = {
            "n": n,
            "escalation_rate_rho": round(esc / n, 4),
            "verdict_agreement": round(acc / n, 4),
        }
    return summary


def compute_condition_metrics(
    condition: str,
    outcomes: List[CaseEvaluationOutcome],
) -> ConditionMetrics:
    """Compute primary, secondary, and fairness metrics for one model condition."""
    n = len(outcomes)
    if n == 0:
        raise ValueError(f"No outcomes provided for condition '{condition}'.")

    model_id = outcomes[0].model_id
    esc_count = sum(1 for o in outcomes if o.escalated)
    auto_items = [o for o in outcomes if not o.escalated]
    auto_count = len(auto_items)

    verdict_acc = sum(1 for o in outcomes if o.verdict_correct) / n
    auto_acc = (
        sum(1 for o in auto_items if o.verdict_correct) / auto_count
        if auto_count > 0
        else 0.0
    )

    layer_counts = Counter(o.resolution_layer for o in outcomes)
    layer_props = {k: round(v / n, 4) for k, v in sorted(layer_counts.items())}

    latencies = np.array([o.latency_ms for o in outcomes], dtype=float)
    budget_ok = sum(1 for o in outcomes if o.within_latency_budget) / n

    return ConditionMetrics(
        condition=condition,
        model_id=model_id,
        n_cases=n,
        escalation_rate_rho=round(esc_count / n, 4),
        escalated_count=esc_count,
        automated_count=auto_count,
        verdict_agreement_overall=round(verdict_acc, 4),
        verdict_agreement_automated_only=round(auto_acc, 4),
        fallback_layer_distribution=dict(sorted(layer_counts.items())),
        fallback_layer_proportions=layer_props,
        format_validity_rate=round(sum(1 for o in outcomes if o.valid_format) / n, 4),
        rule_consistency_rate=round(sum(1 for o in outcomes if o.rules_consistent) / n, 4),
        latency_mean_ms=round(float(np.mean(latencies)), 2),
        latency_p50_ms=round(float(np.percentile(latencies, 50)), 2),
        latency_p95_ms=round(float(np.percentile(latencies, 95)), 2),
        latency_p99_ms=round(float(np.percentile(latencies, 99)), 2),
        within_latency_budget_rate=round(budget_ok, 4),
        fairness_by_merchant_category=_stratified_group_metrics(
            outcomes, lambda o: o.merchant_category
        ),
        fairness_by_dispute_type=_stratified_group_metrics(
            outcomes, lambda o: o.dispute_type
        ),
    )


def export_rationale_review_sample(
    outcomes_by_condition: Dict[str, List[CaseEvaluationOutcome]],
    output_path: Path,
    *,
    sample_size: int = 20,
    seed: int = 42,
) -> Path:
    """Export blind human rationale-quality grading rubric (Section VIII-C)."""
    rng = random.Random(seed)
    all_ids = sorted({o.example_id for lst in outcomes_by_condition.values() for o in lst})
    chosen = set(rng.sample(all_ids, min(sample_size, len(all_ids))))

    rubric_items: List[Dict[str, Any]] = []
    for cond, items in sorted(outcomes_by_condition.items()):
        for o in items:
            if o.example_id in chosen:
                rubric_items.append(
                    {
                        "blind_item_id": f"{o.example_id}-{abs(hash(cond)) % 10000:04d}",
                        "example_id": o.example_id,
                        "order_id": o.order_id,
                        "condition_hidden_key": cond,
                        "evidence_summary": o.evidence_summary,
                        "predicted_verdict": o.predicted_verdict,
                        "rationale_text": o.rationale_text,
                        "human_rubric_evidence_grounded_1_to_5": None,
                        "human_rubric_rule_faithful_1_to_5": None,
                        "human_grader_notes": "",
                    }
                )

    rng.shuffle(rubric_items)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rubric_items, indent=2), encoding="utf-8")
    return output_path
