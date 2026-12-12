"""Section VIII Evaluation Protocol, Ablations, Fairness & Statistical Testing."""

from src.evaluation.stats import (
    McNemarResult,
    PowerAnalysisResult,
    mcnemar_paired_test,
    power_analysis_mcnemar,
)
from src.evaluation.metrics import (
    CaseEvaluationOutcome,
    ConditionMetrics,
    compute_condition_metrics,
    export_rationale_review_sample,
)
from src.evaluation.evaluator import run_paired_evaluation, verify_eval_split_hash

__all__ = [
    "McNemarResult",
    "PowerAnalysisResult",
    "mcnemar_paired_test",
    "power_analysis_mcnemar",
    "CaseEvaluationOutcome",
    "ConditionMetrics",
    "compute_condition_metrics",
    "export_rationale_review_sample",
    "run_paired_evaluation",
    "verify_eval_split_hash",
]
