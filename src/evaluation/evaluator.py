"""Section VIII Paired Evaluation Harness & Appendix D Reproducibility Manifest."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.evaluation.metrics import (
    CaseEvaluationOutcome,
    compute_condition_metrics,
    export_rationale_review_sample,
)
from src.evaluation.stats import mcnemar_paired_test, power_analysis_mcnemar
from src.models.provider import AuditorModelProvider
from src.prompts.auditor_prompt import build_auditor_messages
from src.verification.checkpoint import DEFAULT_RULE_SET, evaluate_boundary_checkpoint


def _load_eval_split(eval_jsonl: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with eval_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_eval_split_hash(eval_jsonl: Path, manifest_path: Path) -> Dict[str, Any]:
    """Verify held-out D_eval integrity against pre-training SHA-256 hash log (Section V-B3)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = manifest.get("split_hashes", {}).get("D_eval_sha256")
    rows = _load_eval_split(eval_jsonl)

    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["example_id"]):
        payload = f"{row['example_id']}|{row['order_id']}|{row['resolved_verdict']}|{row['prompt']}"
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    actual_hash = h.hexdigest()

    if expected_hash and actual_hash != expected_hash:
        raise ValueError(
            f"Held-out D_eval SHA-256 mismatch! Expected {expected_hash}, got {actual_hash}. "
            "Evaluation aborted to prevent split contamination."
        )
    return {
        "verified": True,
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "n_eval": len(rows),
    }


async def run_paired_evaluation(
    *,
    eval_jsonl: Path,
    providers_by_condition: Dict[str, AuditorModelProvider],
    output_dir: Path,
    manifest_path: Optional[Path] = None,
    confidence_tau: float = 0.80,
    hitl_amount_threshold_usd: float = 10_000.0,
    latency_budget_ms: float = 4000.0,
    org_name: str = "Sentinel Financial",
    alpha: float = 0.05,
    data_provenance_label: str = "synthetic_demo_not_production_empirical",
) -> Dict[str, Any]:
    """Execute Section VIII paired comparison identically across all model conditions.

    Note on `hitl_amount_threshold_usd`: When isolating pure model escalation rate
    rho(M, D_eval) per Definition 1, callers can set `hitl_amount_threshold_usd`
    above max transaction amount (or pass production threshold e.g. $500 to measure
    combined model + regulatory-gate escalation rate). Both are logged explicitly
    in the Appendix D reproducibility manifest.
    """
    hash_check = (
        verify_eval_split_hash(eval_jsonl, manifest_path)
        if manifest_path and manifest_path.exists()
        else {"verified": False, "reason": "No manifest provided"}
    )

    eval_rows = _load_eval_split(eval_jsonl)
    if not eval_rows:
        raise ValueError(f"Evaluation split {eval_jsonl} is empty.")

    outcomes_by_condition: Dict[str, List[CaseEvaluationOutcome]] = {}
    metrics_by_condition: Dict[str, Dict[str, Any]] = {}

    for cond_name, provider in providers_by_condition.items():
        cond_outcomes: List[CaseEvaluationOutcome] = []
        for row in eval_rows:
            tx_meta = row["transaction_meta"]
            ev_bundle = row["evidence_bundle"]
            rules_snap = row["verdict_rules_snapshot"]
            messages = build_auditor_messages(
                transaction_meta=tx_meta,
                evidence_bundle=ev_bundle,
                verdict_rules_snapshot=rules_snap,
                org_name=org_name,
                attempt=0,
            )
            inv = await provider.generate(messages)
            ver = evaluate_boundary_checkpoint(
                raw_output=inv.raw_output,
                evidence=ev_bundle,
                amount_usd=float(row.get("amount_usd", tx_meta.get("amount_usd", 0.0))),
                confidence_tau=confidence_tau,
                hitl_amount_threshold_usd=hitl_amount_threshold_usd,
                rule_set=DEFAULT_RULE_SET,
            )

            escalated = ver.route_action == "escalate_hitl"
            predicted = (
                "approve"
                if ver.route_action == "auto_approve"
                else "deny"
                if ver.route_action == "auto_deny"
                else "escalate"
            )
            gt = row["resolved_verdict"]

            cond_outcomes.append(
                CaseEvaluationOutcome(
                    example_id=row["example_id"],
                    order_id=row["order_id"],
                    condition=cond_name,
                    model_id=inv.model_id,
                    ground_truth_verdict=gt,
                    predicted_verdict=predicted,
                    route_action=ver.route_action,
                    escalated=escalated,
                    verdict_correct=(predicted == gt),
                    resolution_layer=ver.resolution_layer,
                    valid_format=ver.valid_format,
                    confidence=ver.confidence,
                    rules_consistent=ver.rules_consistent,
                    within_amount_limit=ver.within_auto_amount_limit,
                    latency_ms=inv.latency_ms,
                    within_latency_budget=(inv.latency_ms <= latency_budget_ms),
                    merchant_category=row.get("merchant_category", "general_retail"),
                    dispute_type=row.get("dispute_type", "item_not_received"),
                    amount_usd=float(row.get("amount_usd", 0.0)),
                    rationale_text=ver.parsed_rationale,
                    evidence_summary=str(ev_bundle.get("investigator_summary", "")),
                )
            )

        outcomes_by_condition[cond_name] = cond_outcomes
        metrics_by_condition[cond_name] = compute_condition_metrics(
            cond_name, cond_outcomes
        ).to_dict()

    # Paired statistical comparisons (McNemar's test, alpha = 0.05)
    comparisons: Dict[str, Any] = {}
    power_reports: Dict[str, Any] = {}
    if "baseline_m_base" in outcomes_by_condition:
        base_esc = [o.escalated for o in outcomes_by_condition["baseline_m_base"]]
        rho_base = metrics_by_condition["baseline_m_base"]["escalation_rate_rho"]
        for other_name, other_outcomes in outcomes_by_condition.items():
            if other_name == "baseline_m_base":
                continue
            other_esc = [o.escalated for o in other_outcomes]
            mc = mcnemar_paired_test(base_esc, other_esc, alpha=alpha)
            comparisons[f"{other_name}_vs_baseline_m_base"] = mc.to_dict()
            power_reports[f"{other_name}_vs_baseline_m_base"] = power_analysis_mcnemar(
                rho_baseline=rho_base,
                rho_treatment=metrics_by_condition[other_name]["escalation_rate_rho"],
                observed_n_eval=len(eval_rows),
                alpha=alpha,
            ).to_dict()

    # Export blind human rationale-quality review sample
    output_dir.mkdir(parents=True, exist_ok=True)
    rationale_sample_path = export_rationale_review_sample(
        outcomes_by_condition,
        output_dir / "rationale_quality_review_sample.json",
    )

    # Appendix D Reproducibility Checklist Manifest
    reproducibility_checklist = {
        "data_provenance": data_provenance_label,
        "confidence_threshold_tau": confidence_tau,
        "hitl_amount_threshold_usd": hitl_amount_threshold_usd,
        "latency_budget_ms": latency_budget_ms,
        "alpha": alpha,
        "eval_split_integrity": hash_check,
        "conditions_evaluated": {
            k: v.model_id for k, v in providers_by_condition.items()
        },
        "rationale_review_sample_path": str(rationale_sample_path),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report = {
        "protocol": "Section VIII Paired Evaluation — QLoRA Domain Induction",
        "reproducibility_checklist_appendix_d": reproducibility_checklist,
        "condition_metrics": metrics_by_condition,
        "paired_mcnemar_tests": comparisons,
        "power_analysis": power_reports,
    }

    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
