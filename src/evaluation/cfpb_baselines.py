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
import time
from collections import Counter
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import hstack
from scipy.stats import t as student_t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from src.data.cfpb_loader import build_company_mask_pattern, mask_company_names_in_narrative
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
    bal_acc = float(balanced_accuracy_score(gold_labels, preds))
    confs = [float(p.get("confidence", 0.0)) for p in parsed_outputs]
    boot = bootstrap_eval_cis(
        gold_labels=gold_labels,
        preds=preds,
        esc_flags=esc_flags,
        n_resamples=5000,
        seed=42,
    )
    rc_curve = compute_risk_coverage_curve(
        gold_labels=gold_labels,
        preds=preds,
        confidences=confs,
    )
    auto_cov = round(len(auto_pairs) / n, 4)
    return {
        "n_eval": n,
        "accuracy": round(sum(correct_flags) / n, 4),
        "accuracy_bootstrap_95ci": boot["accuracy_95ci"],
        "balanced_accuracy": round(bal_acc, 4),
        "balanced_accuracy_bootstrap_95ci": boot["balanced_accuracy_95ci"],
        "macro_f1": round(macro_f1, 4),
        "macro_f1_bootstrap_95ci": boot["macro_f1_95ci"],
        "per_class_f1": per_class_f1,
        "strict_format_validity_rate": round(sum(strict_flags) / n, 4),
        "boundary_escalation_rate_rho": round(sum(esc_flags) / n, 4),
        "rho_bootstrap_95ci": boot["rho_95ci"],
        "auto_resolved_count": len(auto_pairs),
        "auto_coverage_at_tau": auto_cov,
        "selective_accuracy_on_auto_resolved": (
            round(selective_acc, 4) if selective_acc is not None else None
        ),
        "risk_coverage_curve": rc_curve,
        "predicted_distribution": dict(Counter(preds)),
        "median_latency_ms": round(float(np.median(lat_arr)), 1),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 1),
        # Stored as raw booleans for exact paired McNemar & paired bootstrap delta tests
        "_correct_flags": correct_flags,
        "_escalated_flags": esc_flags,
        "_predictions": preds,
        "_confidences": confs,
    }


def compute_risk_coverage_curve(
    *,
    gold_labels: Sequence[str],
    preds: Sequence[str],
    confidences: Sequence[float],
    target_coverages: Sequence[float] = (0.10, 0.20, 0.30, 0.50, 0.75, 1.00),
) -> Dict[str, Any]:
    """Compute selective accuracy, selective risk (1 - acc), and AURC across coverage levels."""
    n = len(gold_labels)
    if n == 0:
        return {"aurc": 1.0, "operating_points": []}

    correct = np.array([p == g for p, g in zip(preds, gold_labels)], dtype=np.float64)
    conf_arr = np.array(confidences, dtype=np.float64)
    # Sort descending by confidence (stable deterministic tie-break by index)
    order = np.argsort(-conf_arr, kind="mergesort")
    sorted_corr = correct[order]
    sorted_conf = conf_arr[order]

    # Exact discrete AURC = mean risk across all k = 1..n top-confident prefixes
    cum_corr = np.cumsum(sorted_corr)
    k_vals = np.arange(1, n + 1, dtype=np.float64)
    risks_all = 1.0 - (cum_corr / k_vals)
    aurc = float(np.mean(risks_all))

    points: List[Dict[str, Any]] = []
    for cov in target_coverages:
        k = max(1, min(n, int(round(cov * n))))
        sel_acc = float(cum_corr[k - 1] / k)
        points.append(
            {
                "target_coverage": round(float(cov), 2),
                "actual_coverage": round(k / n, 4),
                "n_covered": k,
                "min_confidence_cutoff": round(float(sorted_conf[k - 1]), 4),
                "selective_accuracy": round(sel_acc, 4),
                "selective_risk": round(1.0 - sel_acc, 4),
            }
        )

    return {
        "aurc": round(aurc, 4),
        "operating_points": points,
    }


def paired_bootstrap_delta_ci(
    *,
    gold_labels: Sequence[str],
    baseline_preds: Sequence[str],
    treatment_preds: Sequence[str],
    n_resamples: int = 5000,
    seed: int = 42,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI on (treatment - baseline) for Accuracy and Macro-F1."""
    n = len(gold_labels)
    if n == 0:
        return {
            "delta_accuracy": 0.0,
            "delta_accuracy_paired_bootstrap_95ci": [0.0, 0.0],
            "delta_macro_f1": 0.0,
            "delta_macro_f1_paired_bootstrap_95ci": [0.0, 0.0],
        }

    cls_to_idx = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    n_cls = len(CANONICAL_CLASSES)
    y_true = np.array([cls_to_idx.get(g, 1) for g in gold_labels], dtype=np.int64)
    y_base = np.array([cls_to_idx.get(p, 1) for p in baseline_preds], dtype=np.int64)
    y_treat = np.array([cls_to_idx.get(p, 1) for p in treatment_preds], dtype=np.int64)

    obs_delta_acc = float((y_treat == y_true).mean() - (y_base == y_true).mean())
    obs_f1_base = float(
        f1_score(gold_labels, baseline_preds, labels=list(CANONICAL_CLASSES), average="macro", zero_division=0)
    )
    obs_f1_treat = float(
        f1_score(gold_labels, treatment_preds, labels=list(CANONICAL_CLASSES), average="macro", zero_division=0)
    )
    obs_delta_f1 = obs_f1_treat - obs_f1_base

    # Exact O(1)-memory bootstrap via Multinomial resampling over the 3x3x3 joint contingency table
    joint_idx = (y_true * n_cls + y_base) * n_cls + y_treat
    cell_counts = np.bincount(joint_idx, minlength=n_cls ** 3).astype(np.float64)
    cell_probs = cell_counts / float(n)

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, cell_probs, size=n_resamples).reshape(n_resamples, n_cls, n_cls, n_cls).astype(np.float64)

    # Marginalized 3x3 confusion matrices for baseline (true, base) and treatment (true, treat)
    cm_base = draws.sum(axis=3)
    cm_treat = draws.sum(axis=2)

    acc_base = np.trace(cm_base, axis1=1, axis2=2) / float(n)
    acc_treat = np.trace(cm_treat, axis1=1, axis2=2) / float(n)
    delta_acc_samples = acc_treat - acc_base

    def _boot_macro_f1(cm: np.ndarray) -> np.ndarray:
        tp = np.diagonal(cm, axis1=1, axis2=2)
        pred_tot = cm.sum(axis=1)
        true_tot = cm.sum(axis=2)
        denom = pred_tot + true_tot
        f1_c = np.where(denom > 0, (2.0 * tp) / np.where(denom > 0, denom, 1.0), 0.0)
        return f1_c.mean(axis=1)

    delta_f1_samples = _boot_macro_f1(cm_treat) - _boot_macro_f1(cm_base)

    alpha = (1.0 - confidence) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0

    acc_ci = [round(float(np.percentile(delta_acc_samples, lo_q)), 4), round(float(np.percentile(delta_acc_samples, hi_q)), 4)]
    f1_ci = [round(float(np.percentile(delta_f1_samples, lo_q)), 4), round(float(np.percentile(delta_f1_samples, hi_q)), 4)]
    return {
        "delta_accuracy": round(obs_delta_acc, 4),
        "delta_accuracy_paired_bootstrap_95ci": acc_ci,
        "delta_macro_f1": round(obs_delta_f1, 4),
        "delta_macro_f1_paired_bootstrap_95ci": f1_ci,
    }


def bootstrap_eval_cis(
    *,
    gold_labels: Sequence[str],
    preds: Sequence[str],
    esc_flags: Sequence[bool],
    n_resamples: int = 5000,
    seed: int = 42,
    confidence: float = 0.95,
) -> Dict[str, List[float]]:
    """Non-parametric percentile bootstrap 95% CIs over held-out test examples (strictly in [0, 1]).

    Measures test-set sampling uncertainty separately from training-seed instability.
    Uses exact Multinomial resampling over the (true, pred, escalated) contingency table so
    5,000 resamples run in milliseconds at any sample size N.
    """
    n = len(gold_labels)
    if n == 0:
        return {
            "accuracy_95ci": [0.0, 0.0],
            "balanced_accuracy_95ci": [0.0, 0.0],
            "macro_f1_95ci": [0.0, 0.0],
            "rho_95ci": [0.0, 0.0],
        }

    cls_to_idx = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
    n_cls = len(CANONICAL_CLASSES)
    y_true = np.array([cls_to_idx.get(g, 1) for g in gold_labels], dtype=np.int64)
    y_pred = np.array([cls_to_idx.get(p, 1) for p in preds], dtype=np.int64)
    esc_int = np.array([1 if e else 0 for e in esc_flags], dtype=np.int64)

    cell_idx = (y_true * n_cls + y_pred) * 2 + esc_int
    cell_counts = np.bincount(cell_idx, minlength=(n_cls * n_cls * 2)).astype(np.float64)
    cell_probs = cell_counts / float(n)

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, cell_probs, size=n_resamples).reshape(n_resamples, n_cls, n_cls, 2).astype(np.float64)

    cm = draws.sum(axis=3)  # (n_resamples, n_cls, n_cls)
    acc_samples = np.trace(cm, axis1=1, axis2=2) / float(n)
    rho_samples = draws[:, :, :, 1].sum(axis=(1, 2)) / float(n)

    tp = np.diagonal(cm, axis1=1, axis2=2)
    pred_tot = cm.sum(axis=1)
    true_tot = cm.sum(axis=2)
    denom_f1 = pred_tot + true_tot
    f1_c = np.where(denom_f1 > 0, (2.0 * tp) / np.where(denom_f1 > 0, denom_f1, 1.0), 0.0)
    macro_f1_samples = f1_c.mean(axis=1)

    present = (true_tot > 0).astype(np.float64)
    rec_c = np.where(true_tot > 0, tp / np.where(true_tot > 0, true_tot, 1.0), 0.0)
    present_cnt = present.sum(axis=1)
    bal_acc_samples = np.where(
        present_cnt > 0,
        rec_c.sum(axis=1) / np.where(present_cnt > 0, present_cnt, 1.0),
        0.0,
    )

    alpha = (1.0 - confidence) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0

    def _bounds(arr: np.ndarray) -> List[float]:
        lo = max(0.0, min(1.0, float(np.percentile(arr, lo_q))))
        hi = max(0.0, min(1.0, float(np.percentile(arr, hi_q))))
        return [round(lo, 4), round(hi, 4)]

    return {
        "accuracy_95ci": _bounds(acc_samples),
        "balanced_accuracy_95ci": _bounds(bal_acc_samples),
        "macro_f1_95ci": _bounds(macro_f1_samples),
        "rho_95ci": _bounds(rho_samples),
    }


def holm_bonferroni_adjust(p_values_by_name: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment."""
    m = len(p_values_by_name)
    if m == 0:
        return {}
    ordered = sorted(p_values_by_name.items(), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(ordered):
        adj = min(1.0, (m - rank) * float(p_val))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def summarize_seed_stability(values: Sequence[float]) -> Dict[str, Any]:
    """Report training-seed stability cleanly without unbounded Student-t CIs outside [0, 1]."""
    arr = np.array(values, dtype=float)
    k = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    return {
        "n_seeds": k,
        "per_seed_values": [round(float(v), 4) for v in arr],
        "mean": round(mean, 4),
        "std": round(std, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


# Explicit CFPB Feature Audit (strictly pre-submission intake fields ONLY)
CFPB_LEGITIMATE_INTAKE_FIELDS: Tuple[str, ...] = (
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "state",
    "submitted_via",
    "tags",
)
CFPB_INTAKE_FIELDS_WITH_COMPANY: Tuple[str, ...] = CFPB_LEGITIMATE_INTAKE_FIELDS + ("company",)
CFPB_EXCLUDED_POST_SUBMISSION_FIELDS: Tuple[str, ...] = (
    "company_response_to_consumer",
    "company_response",
    "company_public_response",
    "timely_response",
    "consumer_disputed",
    "date_sent_to_company",
)


class CFPBTfidfLogRegBaseline:
    """Fast classical learnability baseline: TF-IDF n-grams + structured metadata + L2 Logistic Regression.

    Supports five feature ablations to audit metadata leakage and company-identity shortcuts:
      - `narrative_only`        : Pure text learnability from consumer narratives alone
      - `metadata_no_company`   : Strictly single-institution intake fields (no `company`)
      - `combined_no_company`   : Narrative + single-institution intake fields (no `company`)
      - `metadata_with_company` : Intake fields + `company` identity (cross-bank sensitivity check)
      - `combined_with_company` : Narrative + intake fields + `company` identity (sensitivity check)
    Legacy aliases `metadata_only` -> `metadata_no_company` and `combined` -> `combined_no_company`.
    """

    def __init__(
        self,
        mode: Literal[
            "narrative_only",
            "narrative_masked",
            "metadata_no_company",
            "combined_no_company",
            "combined_masked_no_company",
            "metadata_with_company",
            "combined_with_company",
            "metadata_only",
            "combined",
        ] = "combined_no_company",
        class_weight: Optional[str] = "balanced",
        random_seed: int = 42,
        mask_pattern: Optional[re.Pattern[str]] = None,
    ) -> None:
        if mode == "metadata_only":
            mode = "metadata_no_company"
        elif mode == "combined":
            mode = "combined_no_company"
        self.mode = mode
        self.class_weight = class_weight
        self.random_seed = random_seed
        self._mask_pattern = mask_pattern
        self._meta_fields = (
            CFPB_INTAKE_FIELDS_WITH_COMPANY
            if mode.endswith("_with_company")
            else CFPB_LEGITIMATE_INTAKE_FIELDS
        )
        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=12_000,
            stop_words="english",
        )
        self._ohe = OneHotEncoder(handle_unknown="ignore")
        self._clf = LogisticRegression(
            class_weight=class_weight,
            max_iter=1000,
            random_state=random_seed,
        )

    def _extract_meta_matrix(self, rows: Sequence[Dict[str, Any]]) -> List[List[str]]:
        out: List[List[str]] = []
        for r in rows:
            m = r.get("intake_meta") or {}
            out.append([str(m.get(k) or "None") for k in self._meta_fields])
        return out

    def _extract_narratives(self, rows: Sequence[Dict[str, Any]], fit: bool) -> List[str]:
        use_mask = self.mode in ("narrative_masked", "combined_masked_no_company")
        if use_mask and fit and self._mask_pattern is None:
            companies = [str((r.get("intake_meta") or {}).get("company") or "") for r in rows]
            self._mask_pattern = build_company_mask_pattern(companies)
        narrs: List[str] = []
        for r in rows:
            txt = str(r.get("narrative") or "")
            if use_mask:
                comp = str((r.get("intake_meta") or {}).get("company") or "")
                txt = mask_company_names_in_narrative(txt, company_name=comp, compiled_pattern=self._mask_pattern)
            narrs.append(txt)
        return narrs

    def _featurize(self, rows: Sequence[Dict[str, Any]], fit: bool):
        narratives = self._extract_narratives(rows, fit=fit)
        meta = self._extract_meta_matrix(rows)
        if self.mode in ("narrative_only", "narrative_masked"):
            return self._word_vec.fit_transform(narratives) if fit else self._word_vec.transform(narratives)
        if self.mode.startswith("metadata_"):
            return self._ohe.fit_transform(meta) if fit else self._ohe.transform(meta)
        x_txt = self._word_vec.fit_transform(narratives) if fit else self._word_vec.transform(narratives)
        x_meta = self._ohe.fit_transform(meta) if fit else self._ohe.transform(meta)
        return hstack([x_txt, x_meta]).tocsr()

    def top_text_features(self, top_k: int = 12) -> Dict[str, List[Tuple[str, float]]]:
        """Return highest-weight TF-IDF n-grams per class for leakage auditing."""
        if self.mode.startswith("metadata_"):
            return {}
        feat_names = list(self._word_vec.get_feature_names_out())
        n_txt = len(feat_names)
        out: Dict[str, List[Tuple[str, float]]] = {}
        for c_idx, cls in enumerate(self._clf.classes_):
            coefs = self._clf.coef_[c_idx][:n_txt]
            top_idx = np.argsort(-coefs)[:top_k]
            out[str(cls)] = [(feat_names[int(i)], round(float(coefs[int(i)]), 4)) for i in top_idx]
        return out

    def fit(self, train_rows: Sequence[Dict[str, Any]]) -> "CFPBTfidfLogRegBaseline":
        X = self._featurize(train_rows, fit=True)
        y = [str(r["resolved_verdict"]) for r in train_rows]
        self._clf.fit(X, y)
        return self

    def predict_parsed(
        self,
        eval_rows: Sequence[Dict[str, Any]],
        confidence_tau: float = 0.80,
    ) -> Tuple[List[Dict[str, Any]], List[float]]:
        t0 = time.perf_counter()
        X = self._featurize(eval_rows, fit=False)
        probs = self._clf.predict_proba(X)
        classes = list(self._clf.classes_)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_row_ms = total_ms / max(1, len(eval_rows))

        parsed: List[Dict[str, Any]] = []
        for row_probs in probs:
            best_idx = int(np.argmax(row_probs))
            pred = classes[best_idx]
            conf = float(row_probs[best_idx])
            parsed.append(
                {
                    "strict_valid": True,
                    "predicted_verdict": pred,
                    "confidence": round(conf, 4),
                    "confidence_passed": conf >= confidence_tau,
                    "boundary_escalated": (conf < confidence_tau) or (pred == "escalate"),
                }
            )
        return parsed, [per_row_ms] * len(eval_rows)


def run_cfpb_learnability_cv(
    *,
    records: Sequence[Dict[str, Any]],
    n_splits: int = 5,
    confidence_tau: float = 0.80,
    random_seed: int = 42,
    class_weight: Optional[str] = "balanced",
) -> Dict[str, Any]:
    """Run N-fold stratified CV over ALL records for classical baselines & feature ablations.

    Prespecifies ONE primary McNemar comparison (`tfidf_logreg_combined` vs `rules_baseline`)
    and applies Holm-Bonferroni correction across all exploratory pairwise comparisons.
    """
    n = len(records)
    gold = [str(r["resolved_verdict"]) for r in records]
    class_counts = dict(Counter(gold))
    majority_cls = Counter(gold).most_common(1)[0][0]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    idx_arr = np.arange(n)

    # 1. Majority-class reference
    maj_parsed = [
        {
            "strict_valid": True,
            "predicted_verdict": majority_cls,
            "confidence": round(class_counts[majority_cls] / n, 4),
            "confidence_passed": (class_counts[majority_cls] / n) >= confidence_tau,
            "boundary_escalated": ((class_counts[majority_cls] / n) < confidence_tau) or (majority_cls == "escalate"),
        }
        for _ in records
    ]
    maj_metrics = evaluate_cfpb_predictions(gold_labels=gold, parsed_outputs=maj_parsed, latencies_ms=[0.01] * n)

    # 2. Deterministic rules baseline over all N
    rules_raw = [cfpb_rules_baseline(r) for r in records]
    rules_parsed = [parse_cfpb_output(x["raw_output"], confidence_tau=confidence_tau) for x in rules_raw]
    rules_metrics = evaluate_cfpb_predictions(
        gold_labels=gold,
        parsed_outputs=rules_parsed,
        latencies_ms=[x["latency_ms"] for x in rules_raw],
    )

    # 3. Out-of-fold 5-fold CV for TF-IDF + LogReg across all 7 feature ablations
    #    (auditing both structured `company` field AND inline bank names inside narratives!)
    all_companies = [str((r.get("intake_meta") or {}).get("company") or "") for r in records]
    shared_mask_pat = build_company_mask_pattern(all_companies)

    logreg_results: Dict[str, Dict[str, Any]] = {}
    modes = (
        "narrative_only",
        "narrative_masked",
        "metadata_no_company",
        "combined_no_company",
        "combined_masked_no_company",
        "metadata_with_company",
        "combined_with_company",
    )
    for mode in modes:
        oof_parsed: List[Optional[Dict[str, Any]]] = [None] * n
        oof_lat: List[float] = [0.0] * n
        fold_accs: List[float] = []
        fold_f1s: List[float] = []

        for tr_idx, te_idx in skf.split(idx_arr, gold):
            tr_rows = [records[int(i)] for i in tr_idx]
            te_rows = [records[int(i)] for i in te_idx]
            model = CFPBTfidfLogRegBaseline(
                mode=mode,  # type: ignore[arg-type]
                class_weight=class_weight,
                random_seed=random_seed,
                mask_pattern=shared_mask_pat if "masked" in mode else None,
            ).fit(tr_rows)
            p_list, l_list = model.predict_parsed(te_rows, confidence_tau=confidence_tau)
            te_gold = [gold[int(i)] for i in te_idx]
            te_preds = [p["predicted_verdict"] for p in p_list]
            fold_accs.append(sum(a == b for a, b in zip(te_gold, te_preds)) / len(te_gold))
            fold_f1s.append(
                float(f1_score(te_gold, te_preds, labels=list(CANONICAL_CLASSES), average="macro", zero_division=0))
            )
            for pos, orig_i in enumerate(te_idx):
                oof_parsed[int(orig_i)] = p_list[pos]
                oof_lat[int(orig_i)] = l_list[pos]

        m = evaluate_cfpb_predictions(
            gold_labels=gold,
            parsed_outputs=[p for p in oof_parsed if p is not None],
            latencies_ms=oof_lat,
        )
        m["cv_fold_accuracy"] = summarize_seed_stability(fold_accs)
        m["cv_fold_macro_f1"] = summarize_seed_stability(fold_f1s)
        logreg_results[f"tfidf_logreg_{mode}"] = m

    # Top TF-IDF coefficients audit on full dataset (unmasked vs company-masked narratives)
    unmasked_full = CFPBTfidfLogRegBaseline(
        mode="narrative_only", class_weight=class_weight, random_seed=random_seed
    ).fit(records)
    masked_full = CFPBTfidfLogRegBaseline(
        mode="narrative_masked",
        class_weight=class_weight,
        random_seed=random_seed,
        mask_pattern=shared_mask_pat,
    ).fit(records)
    top_coef_audit = {
        "narrative_only_unmasked_top10": unmasked_full.top_text_features(top_k=10),
        "narrative_masked_top10": masked_full.top_text_features(top_k=10),
    }

    # Exact naive majority-class risk-coverage reference (constant risk = 1 - p_majority at every coverage)
    naive_maj_acc = round(class_counts[majority_cls] / n, 4)
    naive_maj_risk = round(1.0 - naive_maj_acc, 4)
    naive_rc_ref = {
        "majority_class": majority_cls,
        "constant_accuracy_all_coverages": naive_maj_acc,
        "constant_risk_aurc": naive_maj_risk,
    }
    for m in (maj_metrics, rules_metrics, *logreg_results.values()):
        m["delta_aurc_vs_naive_majority"] = round(m["risk_coverage_curve"]["aurc"] - naive_maj_risk, 4)

    # All retrospective / exploratory pairwise comparisons (Holm-Bonferroni adjusted + paired bootstrap delta CIs)
    def _pair_cmp(base_m: Dict[str, Any], treat_m: Dict[str, Any]) -> Dict[str, Any]:
        mc = mcnemar_correctness_test(base_m["_correct_flags"], treat_m["_correct_flags"])
        pb = paired_bootstrap_delta_ci(
            gold_labels=gold,
            baseline_preds=base_m["_predictions"],
            treatment_preds=treat_m["_predictions"],
            n_resamples=5000,
            seed=random_seed,
        )
        return {**mc, **pb}

    exploratory_raw = {
        "narrative_masked_vs_rules": _pair_cmp(rules_metrics, logreg_results["tfidf_logreg_narrative_masked"]),
        "narrative_masked_vs_unmasked": _pair_cmp(
            logreg_results["tfidf_logreg_narrative_only"],
            logreg_results["tfidf_logreg_narrative_masked"],
        ),
        "combined_masked_no_company_vs_rules": _pair_cmp(
            rules_metrics, logreg_results["tfidf_logreg_combined_masked_no_company"]
        ),
        "combined_no_company_vs_rules": _pair_cmp(rules_metrics, logreg_results["tfidf_logreg_combined_no_company"]),
        "combined_no_company_vs_majority": _pair_cmp(maj_metrics, logreg_results["tfidf_logreg_combined_no_company"]),
        "narrative_only_vs_rules": _pair_cmp(rules_metrics, logreg_results["tfidf_logreg_narrative_only"]),
        "metadata_no_company_vs_rules": _pair_cmp(rules_metrics, logreg_results["tfidf_logreg_metadata_no_company"]),
        "combined_no_company_vs_metadata_no_company": _pair_cmp(
            logreg_results["tfidf_logreg_metadata_no_company"],
            logreg_results["tfidf_logreg_combined_no_company"],
        ),
        "company_identity_effect_metadata_only": _pair_cmp(
            logreg_results["tfidf_logreg_metadata_no_company"],
            logreg_results["tfidf_logreg_metadata_with_company"],
        ),
        "company_identity_effect_combined": _pair_cmp(
            logreg_results["tfidf_logreg_combined_no_company"],
            logreg_results["tfidf_logreg_combined_with_company"],
        ),
        "combined_with_company_vs_metadata_with_company": _pair_cmp(
            logreg_results["tfidf_logreg_metadata_with_company"],
            logreg_results["tfidf_logreg_combined_with_company"],
        ),
    }
    holm_p = holm_bonferroni_adjust(
        {k: v["p_value_two_sided_exact"] for k, v in exploratory_raw.items()}
    )
    for k, v in exploratory_raw.items():
        v["p_value_holm_bonferroni"] = holm_p[k]
        v["significant_after_holm_alpha_0_05"] = holm_p[k] < 0.05

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    return {
        "n_total": n,
        "n_splits": n_splits,
        "oof_pooling_note": (
            "Out-of-fold predictions are pooled across 5 stratified folds for McNemar and paired bootstrap; "
            "because training folds overlap across splits, p-values are mildly optimistic relative to fully "
            "independent splits. Per-fold accuracy and Macro-F1 are also reported."
        ),
        "naive_majority_risk_coverage_reference": naive_rc_ref,
        "feature_audit": {
            "single_institution_intake_fields_no_company": list(CFPB_LEGITIMATE_INTAKE_FIELDS),
            "cross_institution_fields_with_company": list(CFPB_INTAKE_FIELDS_WITH_COMPANY),
            "excluded_post_submission_fields": list(CFPB_EXCLUDED_POST_SUBMISSION_FIELDS),
            "top_tfidf_coefficients": top_coef_audit,
        },
        "class_distribution": class_counts,
        "majority_class": majority_cls,
        "models": {
            "majority_class": _clean(maj_metrics),
            "rules_baseline": _clean(rules_metrics),
            **{k: _clean(v) for k, v in logreg_results.items()},
        },
        "retrospective_exploratory_mcnemar_holm": exploratory_raw,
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
