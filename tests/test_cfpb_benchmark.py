"""Tests for Real CFPB Public Dataset Loader, Zero-Leakage Prompts & Multi-Seed Stats."""

from __future__ import annotations

import json

import pytest

from src.data.cfpb_loader import (
    CFPB_DATASET_PROVENANCE,
    build_cfpb_splits,
    build_cfpb_user_prompt,
    build_company_mask_pattern,
    format_cfpb_target_completion,
    mask_company_names_in_narrative,
)
from src.evaluation.cfpb_baselines import (
    CFPB_EXCLUDED_POST_SUBMISSION_FIELDS,
    CFPB_LEGITIMATE_INTAKE_FIELDS,
    CFPBTfidfLogRegBaseline,
    bootstrap_eval_cis,
    cfpb_rules_baseline,
    compute_risk_coverage_curve,
    evaluate_cfpb_predictions,
    holm_bonferroni_adjust,
    majority_vote_predictions,
    mcnemar_correctness_test,
    paired_bootstrap_delta_ci,
    parse_cfpb_output,
    run_cfpb_learnability_cv,
    summarize_seed_stability,
    summarize_with_error_bars,
)


def test_cfpb_prompt_has_zero_outcome_leakage() -> None:
    meta = {
        "complaint_id": "999001",
        "product": "Credit card",
        "sub_product": "General-purpose credit card",
        "issue": "Problem with a purchase shown on your statement",
        "sub_issue": "Credit card company isn't resolving a dispute",
        "company": "EXAMPLE BANK",
        "state": "CA",
        "submitted_via": "Web",
        "tags": "None",
        # Deliberately include outcome keys to verify build_cfpb_user_prompt strips them
        "company_response_to_consumer": "Closed with monetary relief",
        "resolved_verdict": "approve",
    }
    prompt = build_cfpb_user_prompt(
        meta,
        "I was charged twice for a hotel booking and the merchant refused to reverse the duplicate charge.",
    )
    assert "Closed with monetary relief" not in prompt
    assert '"resolved_verdict"' not in prompt
    assert "EXAMPLE BANK" not in prompt  # company identity excluded by default for single-issuer realism
    assert "999001" in prompt
    assert "duplicate charge" in prompt
    assert "CC0" in CFPB_DATASET_PROVENANCE["license"]
    assert "company" not in CFPB_LEGITIMATE_INTAKE_FIELDS
    assert "timely_response" in CFPB_EXCLUDED_POST_SUBMISSION_FIELDS


def test_cfpb_rules_baseline_and_parser() -> None:
    row = {
        "intake_meta": {
            "complaint_id": "101",
            "product": "Credit card",
            "issue": "Fees or interest",
            "sub_issue": "Problem with late fee and unauthorized billing dispute",
        },
        "narrative": "Bank charged an unauthorized overdraft fee and refused my refund request.",
    }
    out = cfpb_rules_baseline(row)
    parsed = parse_cfpb_output(out["raw_output"], confidence_tau=0.80)
    assert parsed["strict_valid"] is True
    assert parsed["predicted_verdict"] == "approve"

    # Markdown-formatted output fails strict valid(sigma) -> boundary_escalated=True
    md_out = "**VERDICT:** DENY\n**CONFIDENCE:** 0.91\n**RATIONALE:** Policy disclosed clearly."
    md_parsed = parse_cfpb_output(md_out, confidence_tau=0.80)
    assert md_parsed["strict_valid"] is False
    assert md_parsed["predicted_verdict"] == "deny"
    assert md_parsed["boundary_escalated"] is True


def test_cfpb_splits_multiseed_error_bars_and_mcnemar(tmp_path) -> None:
    # Build 30 synthetic-shaped rows strictly to test split stratification & hash locking
    rows = []
    verdicts = ["approve", "deny", "escalate"]
    topics = [
        "hotel reservation double billing",
        "unauthorized ATM withdrawal abroad",
        "credit bureau late mark dispute",
        "wire transfer delayed settlement",
        "annual fee waiver discrepancy",
        "fraudulent mobile wallet charge",
        "account closure balance refund",
        "cashback promotional points missing",
        "mortgage escrow overcharge error",
        "identity theft card opening",
    ]
    cities = ["Seattle", "Miami", "Denver", "Boston", "Austin", "Chicago"]
    for i in range(30):
        v = verdicts[i % 3]
        meta = {
            "complaint_id": str(1000 + i),
            "product": "Credit card",
            "sub_product": "General-purpose",
            "issue": f"Issue category {i}",
            "sub_issue": "None",
            "company": f"Bank {i % 5}",
            "state": "NY",
            "submitted_via": "Web",
            "tags": "None",
        }
        narrative = (
            f"Case {1000 + i} in {cities[i % len(cities)]}: {topics[i % len(topics)]} "
            f"involving merchant code M{i * 131 + 17} and invoice ref INV{i * 97 + 3}."
        )
        rows.append(
            {
                "example_id": f"cfpb-{1000 + i}",
                "complaint_id": str(1000 + i),
                "order_id": f"CFPB-{1000 + i}",
                "intake_meta": meta,
                "narrative": narrative,
                "raw_company_response": "test",
                "resolved_verdict": v,
                "prompt": build_cfpb_user_prompt(meta, narrative),
                "completion": format_cfpb_target_completion(v, meta["issue"], None, "Credit card"),
                "messages": [],
            }
        )

    manifest = build_cfpb_splits(raw_records=rows, output_dir=tmp_path / "cfpb_splits")
    assert manifest["split_sizes"]["total_deduped"] == 30
    assert manifest["split_hashes"]["D_eval_sha256"]
    assert (tmp_path / "cfpb_splits" / "cfpb_split_manifest.json").exists()

    # Error bars across 3 seeds
    stats = summarize_with_error_bars([0.60, 0.65, 0.70])
    assert stats["n_seeds"] == 3
    assert stats["mean"] == pytest.approx(0.65, abs=1e-4)
    assert stats["std"] == pytest.approx(0.05, abs=1e-4)
    assert stats["ci95_half_width"] > 0

    # Majority vote & paired McNemar correctness test
    voted = majority_vote_predictions(
        [
            ["approve", "deny", "escalate", "approve"],
            ["approve", "approve", "escalate", "deny"],
            ["approve", "deny", "escalate", "approve"],
        ]
    )
    assert voted == ["approve", "deny", "escalate", "approve"]

    mc = mcnemar_correctness_test(
        baseline_correct=[False] * 15 + [True] * 15,
        treatment_correct=[True] * 28 + [False] * 2,
    )
    assert mc["treatment_fixed_baseline_errors"] >= 13
    assert mc["statistically_significant_alpha_0_05"] is True

    # Bootstrap 95% CIs are strictly bounded in [0, 1]
    boot = bootstrap_eval_cis(
        gold_labels=["approve", "deny", "escalate"] * 10,
        preds=["approve", "deny", "deny"] * 10,
        esc_flags=[False, False, True] * 10,
        n_resamples=500,
    )
    for bounds in boot.values():
        assert 0.0 <= bounds[0] <= bounds[1] <= 1.0

    # Holm-Bonferroni adjustment enforces step-down monotonicity & FWER bounds
    holm = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
    assert holm["a"] == pytest.approx(0.03, abs=1e-6)
    assert holm["b"] == pytest.approx(0.08, abs=1e-6)
    assert holm["c"] == pytest.approx(0.20, abs=1e-6)

    # Seed stability separates per-seed values cleanly
    stab = summarize_seed_stability([0.0, 0.0, 0.7333])
    assert stab["per_seed_values"] == [0.0, 0.0, 0.7333]
    assert stab["min"] == 0.0 and stab["max"] == 0.7333

    # Paired bootstrap delta CI & risk-coverage curve
    pdelta = paired_bootstrap_delta_ci(
        gold_labels=["approve", "deny", "escalate"] * 10,
        baseline_preds=["deny"] * 30,
        treatment_preds=["approve", "deny", "escalate"] * 10,
        n_resamples=500,
    )
    assert pdelta["delta_accuracy"] > 0.5
    assert pdelta["delta_accuracy_paired_bootstrap_95ci"][0] > 0.0

    rc = compute_risk_coverage_curve(
        gold_labels=["approve", "deny", "escalate"] * 10,
        preds=["approve", "deny", "escalate"] * 10,
        confidences=[0.95] * 30,
    )
    assert rc["aurc"] == 0.0
    assert len(rc["operating_points"]) == 6

    # 3-fold CV learnability baseline (company-free + masked + naive AURC reference) runs cleanly
    cv = run_cfpb_learnability_cv(records=rows, n_splits=3)
    assert "tfidf_logreg_narrative_masked" in cv["models"]
    assert "tfidf_logreg_combined_no_company" in cv["models"]
    assert "tfidf_logreg_combined_masked_no_company" in cv["models"]
    assert "tfidf_logreg_metadata_no_company" in cv["models"]
    assert "naive_majority_risk_coverage_reference" in cv
    assert "constant_risk_aurc" in cv["naive_majority_risk_coverage_reference"]
    assert "delta_aurc_vs_naive_majority" in cv["models"]["tfidf_logreg_narrative_masked"]
    assert "top_tfidf_coefficients" in cv["feature_audit"]
    assert "retrospective_exploratory_mcnemar_holm" in cv


def test_inline_narrative_company_masking_and_top_coefficients() -> None:
    pat = build_company_mask_pattern(["ZETA FINANCIAL CORP", "PAYPAL HOLDINGS, INC."])
    raw = "I disputed a charge with Bank of America and PayPal, and Zeta never issued my refund."
    masked = mask_company_names_in_narrative(raw, company_name="ZETA FINANCIAL CORP", compiled_pattern=pat)
    assert "Bank of America" not in masked
    assert "PayPal" not in masked
    assert "Zeta" not in masked
    assert "[INSTITUTION]" in masked
    assert "refund" in masked

    prompt = build_cfpb_user_prompt(
        {
            "complaint_id": "555",
            "product": "Credit card",
            "issue": "Billing disputes",
            "company": "ZETA FINANCIAL CORP",
        },
        raw,
        mask_company_in_narrative=True,
        compiled_mask_pattern=pat,
    )
    assert "PayPal" not in prompt
    assert "Bank of America" not in prompt
    assert "[INSTITUTION]" in prompt

    # Verify masked TF-IDF baseline exposes top_text_features without bank names
    sample_rows = []
    for i in range(18):
        verdict = ("approve", "deny", "escalate")[i % 3]
        text = {
            "approve": f"PayPal refused my duplicate fee refund charge {i}",
            "deny": f"Chime explained policy terms clearly for dispute {i}",
            "escalate": f"Bank of America account hold credit report restriction {i}",
        }[verdict]
        sample_rows.append(
            {
                "intake_meta": {"company": "PayPal", "product": "Credit card", "issue": "Fees"},
                "narrative": text,
                "resolved_verdict": verdict,
            }
        )
    clf = CFPBTfidfLogRegBaseline(mode="narrative_masked", random_seed=42).fit(sample_rows)
    top_feats = clf.top_text_features(top_k=5)
    all_terms = [term for cls_feats in top_feats.values() for term, _weight in cls_feats]
    assert not any(bank in term for term in all_terms for bank in ("paypal", "chime", "america"))
