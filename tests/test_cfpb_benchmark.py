"""Tests for Real CFPB Public Dataset Loader, Zero-Leakage Prompts & Multi-Seed Stats."""

from __future__ import annotations

import json

import pytest

from src.data.cfpb_loader import (
    CFPB_DATASET_PROVENANCE,
    build_cfpb_splits,
    build_cfpb_user_prompt,
    format_cfpb_target_completion,
)
from src.evaluation.cfpb_baselines import (
    cfpb_rules_baseline,
    evaluate_cfpb_predictions,
    majority_vote_predictions,
    mcnemar_correctness_test,
    parse_cfpb_output,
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
    assert "999001" in prompt
    assert "duplicate charge" in prompt
    assert "CC0" in CFPB_DATASET_PROVENANCE["license"]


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
