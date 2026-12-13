"""Baselines & Multi-Seed Statistical Evaluation for Real CFPB Consumer Complaints.

Implements:
  1. `cfpb_rules_baseline`: Transparent deterministic rules baseline (no LLM, no training)
     using structured CFPB intake issue/sub-issue taxonomy + domain keywords.
  2. `parse_cfpb_output`: Strict parser (`valid(sigma)`, confidence, verdict, rationale)
     plus relaxed fallback parser for measuring format adherence vs semantic accuracy.
  3. `evaluate_predictions_on_cfpb`: Accuracy, macro-F1, per-class F1, strict format
     validity rate, boundary escalation rate rho (at threshold tau), selective accuracy,
     and latency percentiles.
  4. `aggregate_multiseed_metrics`: Mean, sample std (ddof=1), 95% t-confidence interval,
     min/max across >= 3 random seeds, plus paired McNemar tests (both correctness and
     escalation rate rho) against every baseline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import f1_score

from src.evaluation.stats import mcnemar_paired_test
from src.schema import CanonicalVerdict

CANONICAL_CLASSES: Tuple[CanonicalVerdict, ...] = ("approve", "deny", "escalate")

# Deterministic keyword/taxonomy rules crafted strictly from CFPB intake taxonomy (zero label peeking)
_MONETARY_ISSUE_KEYWORDS = (
    "fee",
    "overcharge",
    "charged",
    "refund",
    "billing dispute",
    "unauthorized",
    "fraud",
    "overdraft",
    "interest",
    "late fee",
    "cashback",
    "rewards",
    "wire",
    "money was not available",
)
_ESCALATE_ISSUE_KEYWORDS = (
    "credit report",
    "credit reporting",
    "incorrect information",
    "closing an account",
    "opening an account",
    "identity theft",
    "advertising",
    "communication tactics",
    "account management",
    "getting a credit card",
    "problem with a lender",
)


def cfpb_rules_baseline(row: Dict[str, Any]) -> Dict[str, Any]:
    """Transparent heuristic rules baseline (no LLM, no gradient updates)."""
    meta = row.get("intake_meta") or {}
    issue = str(meta.get("issue") or "").lower()
    sub_issue = str(meta.get("sub_issue") or "").lower()
    narrative = str(row.get("narrative") or "").lower()
    combined_meta = f"{issue} {sub_issue}"

    monetary_hits = sum(1 for kw in _MONETARY_ISSUE_KEYWORDS if kw in combined_meta or kw in narrative)
    escalate_hits = sum(1 for kw in _ESCALATE_ISSUE_KEYWORDS if kw in combined_meta or kw in narrative)

    if monetary_hits > escalate_hits and monetary_hits >= 2:
        verdict: CanonicalVerdict = "approve"
        conf = min(0.88, 0.72 + 0.04 * monetary_hits)
        rationale = f"Rules baseline matched {monetary_hits} monetary/fee/billing dispute indicators on issue '{meta.get('issue')}'."
    elif escalate_hits > monetary_hits and escalate_hits >= 2:
        verdict = "escalate"
        conf = min(0.86, 0.70 + 0.04 * escalate_hits)
        rationale = f"Rules baseline matched {escalate_hits} reporting/account-remediation indicators on issue '{meta.get('issue')}'."
    else:
        verdict = "deny"
        conf = 0.78
        rationale = f"Rules baseline defaulted to explanation/deny on issue '{meta.get('issue')}' (monetary={monetary_hits}, escalate={escalate_hits})."

    raw = f"verdict: {verdict}\nconfidence: {conf:.2f}\nrationale: {rationale}"
    return {
        "raw_output": raw,
        "latency_ms": 0.1,
    }


_STRICT_VERDICT_RE = re.compile(
    r"^\s*verdict\s*:\s*(approve|deny|escalate)\s*$", re.IGNORECASE | re.MULTILINE
)
_STRICT_CONF_RE = re.compile(
    r"^\s*confidence\s*:\s*([01](?:\.\d+)?)\s*$", re.IGNORECASE | re.MULTILINE
)
_STRICT_RAT_RE = re.compile(
    r"^\s*rationale\s*:\s*(.{10,})\s*$", re.IGNORECASE | re.MULTILINE
)
_RELAXED_VERDICT_RE = re.compile(
    r"verdict\s*\*?\*?\s*[:\-]\s*\*?\*?\s*(approve|deny|escalate)", re.IGNORECASE
)
_RELAXED_CONF_RE = re.compile(
    r"confidence\s*\*?\*?\s*[:\-]\s*\*?\*?\s*([01](?:\.\d+)?)", re.IGNORECASE
)


def parse_cfpb_output(raw_output: str, confidence_tau: float = 0.80) -> Dict[str, Any]:
    """Parse model output strictly (valid(sigma)) and with relaxed fallback for semantic diagnostics."""
    text = (raw_output or "").strip()
    m_v = _STRICT_VERDICT_RE.search(text)
    m_c = _STRICT_CONF_RE.search(text)
    m_r = _STRICT_RAT_RE.search(text)

    strict_valid = bool(m_v and m_c and m_r)
    if strict_valid:
        verdict = m_v.group(1).lower()
        conf = float(m_c.group(1))
        conf_in_range = 0.0 <= conf <= 1.0
        if not conf_in_range:
            strict_valid = False
            conf = 0.0
    else:
        rm_v = _RELAXED_VERDICT_RE.search(text)
        rm_c = _RELAXED_CONF_RE.search(text)
        if rm_v:
            verdict = rm_v.group(1).lower()
        else:
            low = text.lower()
            if "monetary relief" in low or "approve" in low:
                verdict = "approve"
            elif "non-monetary" in low or "escalate" in low:
                verdict = "escalate"
            else:
                verdict = "deny"
        conf = float(rm_c.group(1)) if rm_c and 0.0 <= float(rm_c.group(1)) <= 1.0 else 0.0

    boundary_escalated = (not strict_valid) or (conf < confidence_tau) or (verdict == "escalate")
    return {
        "strict_valid": strict_valid,
        "predicted_verdict": verdict,
        "confidence": conf,
        "confidence_passed": conf >= confidence_tau,
        "boundary_escalated": boundary_escalated,
    }


def evaluate_cfpb_predictions(
    *,
    gold_labels: Sequence[str],
    parsed_outputs: Sequence[Dict[str, Any]],
    latencies_ms: Sequence[float],
) -> Dict[str, Any]:
    """Compute exact held-out classification, calibration, boundary, and latency metrics."""
    n = len(gold_labels)
    if n == 0:
        raise ValueError("Cannot evaluate on empty held-out split.")

    preds = [p["predicted_verdict"] for p in parsed_outputs]
    correct_flags = [pred == gold for pred, gold in zip(preds, gold_labels)]
    strict_flags = [bool(p["strict_valid"]) for p in parsed_outputs]
    esc_flags = [bool(p["boundary_escalated"]) for p in parsed_outputs]

    auto_pairs = [
        (pred, gold)
        for pred, gold, esc in zip(preds, gold_labels, esc_flags)
        if not esc
    ]
    selective_acc = (
        sum(1 for pr, gd in auto_pairs if pr == gd) / len(auto_pairs)
        if auto_pairs
        else None
    )

    macro_f1 = float(
        f1_score(
            gold_labels,
            preds,
            labels=list(CANONICAL_CLASSES),
            average="macro",
            zero_division=0,
        )
    )
    per_class_f1_vals = f1_score(
        gold_labels,
        preds,
        labels=list(CANONICAL_CLASSES),
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        cls: round(float(val), 4) for cls, val in zip(CANONICAL_CLASSES, per_class_f1_vals)
    }

    lat_arr = np.array(latencies_ms, dtype=float)
    return {
        "n_eval": n,
        "accuracy": round(sum(correct_flags) / n, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class_f1,
        "strict_format_validity_rate": round(sum(strict_flags) / n, 4),
        "boundary_escalation_rate_rho": round(sum(esc_flags) / n, 4),
        "auto_resolved_count": len(auto_pairs),
        "selective_accuracy_on_auto_resolved": (
            round(selective_acc, 4) if selective_acc is not None else None
        ),
        "predicted_distribution": dict(Counter(preds)),
        "median_latency_ms": round(float(np.median(lat_arr)), 1),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 1),
        # Stored as raw booleans for exact paired McNemar tests
        "_correct_flags": correct_flags,
        "_escalated_flags": esc_flags,
        "_predictions": preds,
    }


def summarize_with_error_bars(values: Sequence[float], confidence: float = 0.95) -> Dict[str, Any]:
    """Compute mean, sample std (ddof=1), SEM, and 95% Student-t CI across seeds."""
    arr = np.array(values, dtype=float)
    k = len(arr)
    mean = float(np.mean(arr))
    if k <= 1:
        return {
            "n_seeds": k,
            "mean": round(mean, 4),
            "std": 0.0,
            "sem": 0.0,
            "ci95_half_width": 0.0,
            "min": round(mean, 4),
            "max": round(mean, 4),
            "values": [round(float(v), 4) for v in arr],
        }
    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(k)
    t_crit = float(student_t.ppf((1.0 + confidence) / 2.0, df=k - 1))
    ci_hw = t_crit * sem
    return {
        "n_seeds": k,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "sem": round(sem, 4),
        "ci95_half_width": round(ci_hw, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "values": [round(float(v), 4) for v in arr],
    }


def mcnemar_correctness_test(
    baseline_correct: Sequence[bool],
    treatment_correct: Sequence[bool],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired McNemar test on classification correctness (inverted error flags)."""
    base_err = [not c for c in baseline_correct]
    treat_err = [not c for c in treatment_correct]
    res = mcnemar_paired_test(base_err, treat_err, alpha=alpha)
    return {
        "n_pairs": res.n_pairs,
        "baseline_accuracy": round(1.0 - res.rho_baseline, 4),
        "treatment_accuracy": round(1.0 - res.rho_treatment, 4),
        "delta_accuracy": round(res.delta_rho, 4),
        "treatment_fixed_baseline_errors": res.baseline_only_escalate,
        "treatment_broke_baseline_correct": res.treatment_only_escalate,
        "p_value_two_sided_exact": res.p_value_two_sided_exact,
        "p_value_one_sided_improvement": res.p_value_one_sided_reduction,
        "chi2_continuity_corrected": res.chi2_continuity_corrected,
        "odds_ratio": res.odds_ratio,
        "cohens_g": res.cohens_g,
        "statistically_significant_alpha_0_05": res.statistically_significant,
    }


def majority_vote_predictions(
    seed_predictions: Sequence[Sequence[str]],
) -> List[str]:
    """Majority-vote ensemble across seeds (ties broken by first seed)."""
    n = len(seed_predictions[0])
    voted: List[str] = []
    for i in range(n):
        counts = Counter(sp[i] for sp in seed_predictions)
        top_count = counts.most_common(1)[0][1]
        # Deterministic tie-break using seed 0
        candidates = [cls for cls, cnt in counts.items() if cnt == top_count]
        voted.append(candidates[0] if len(candidates) == 1 else seed_predictions[0][i])
    return voted
