"""Tests for Section VIII Paired Evaluation Protocol, McNemar's Test & Power Analysis."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.quality import DataQualityConfig, run_sft_data_pipeline
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import DisputeRepository
from src.evaluation.evaluator import run_paired_evaluation
from src.evaluation.stats import mcnemar_paired_test, power_analysis_mcnemar
from src.models.provider import DeterministicMockProvider


def test_mcnemar_test_and_power_analysis() -> None:
    # 50 matched cases: baseline escalates 20, treatment escalates 5 (all 5 also escalated by baseline)
    base = [True] * 20 + [False] * 30
    treat = [True] * 5 + [False] * 45

    res = mcnemar_paired_test(base, treat, alpha=0.05)
    assert res.n_pairs == 50
    assert res.rho_baseline == 0.4
    assert res.rho_treatment == 0.1
    assert res.delta_rho == 0.3
    assert res.baseline_only_escalate == 15
    assert res.treatment_only_escalate == 0
    assert res.p_value_one_sided_reduction < 0.001
    assert res.statistically_significant is True
    assert res.cohens_g == 0.5

    pwr = power_analysis_mcnemar(
        rho_baseline=0.40,
        rho_treatment=0.15,
        observed_n_eval=50,
        alpha=0.05,
        target_power=0.80,
    )
    assert pwr.required_n_eval > 0
    assert 0.0 <= pwr.achieved_power_at_observed_n <= 1.0


@pytest.mark.asyncio
async def test_paired_evaluation_protocol_end_to_end(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'eval.db'}")
    seed_demo_database(repo, num_history_records=120, seed=19)

    splits = run_sft_data_pipeline(
        repository=repo,
        output_dir=tmp_path / "splits",
        config=DataQualityConfig(random_seed=19),
    )

    providers = {
        "baseline_m_base": DeterministicMockProvider(
            profile="baseline_generic",
            model_label="mock://groq-llama-3.3-70b",
            simulated_latency_ms=220.0,
        ),
        "treatment_m_tuned": DeterministicMockProvider(
            profile="tuned",
            model_label="mock://qlora-domain-8b",
            simulated_latency_ms=340.0,
        ),
        "ablation_a_untuned": DeterministicMockProvider(
            profile="baseline_generic",
            model_label="mock://untuned-8b",
            simulated_latency_ms=310.0,
        ),
    }

    report = await run_paired_evaluation(
        eval_jsonl=Path(splits.file_paths["eval"]),
        manifest_path=Path(splits.manifest_path),  # type: ignore[arg-type]
        providers_by_condition=providers,
        output_dir=tmp_path / "eval_out",
        confidence_tau=0.80,
        hitl_amount_threshold_usd=10_000.0,
    )

    assert report["reproducibility_checklist_appendix_d"]["eval_split_integrity"]["verified"] is True
    assert "treatment_m_tuned_vs_baseline_m_base" in report["paired_mcnemar_tests"]

    rho_base = report["condition_metrics"]["baseline_m_base"]["escalation_rate_rho"]
    rho_tuned = report["condition_metrics"]["treatment_m_tuned"]["escalation_rate_rho"]
    assert rho_tuned <= rho_base

    # Fairness stratification & rationale review sample exist
    assert report["condition_metrics"]["treatment_m_tuned"]["fairness_by_merchant_category"]
    assert Path(
        report["reproducibility_checklist_appendix_d"]["rationale_review_sample_path"]
    ).exists()
    assert Path(report["report_path"]).exists()
