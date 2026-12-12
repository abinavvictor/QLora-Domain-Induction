"""CLI: Run Section VIII Paired Evaluation Protocol, Ablations & McNemar Test."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.config import get_settings
from src.evaluation.evaluator import run_paired_evaluation
from src.models.provider import (
    DeterministicMockProvider,
    GroqBaselineProvider,
    QLoRALocalProvider,
)


async def _run(args: argparse.Namespace) -> None:
    cfg = get_settings()

    if args.mode == "live":
        providers = {
            "baseline_m_base": GroqBaselineProvider(
                api_key=cfg.groq_api_key,
                model_name=cfg.groq_model_name,
            ),
            "treatment_m_tuned": QLoRALocalProvider(
                base_url=cfg.qlora_base_url,
                model_name=cfg.qlora_model_name,
                adapter_name=cfg.qlora_adapter_name,
                api_key=cfg.qlora_api_key,
            ),
            "ablation_a_untuned": QLoRALocalProvider(
                base_url=cfg.qlora_base_url,
                model_name=cfg.qlora_model_name,
                adapter_name="base_untuned",
                api_key=cfg.qlora_api_key,
            ),
        }
        provenance = "live_endpoints_evaluation"
    else:
        providers = {
            "baseline_m_base": DeterministicMockProvider(
                profile="baseline_generic",
                model_label="mock://groq-llama-3.3-70b-baseline",
                simulated_latency_ms=260.0,
            ),
            "treatment_m_tuned": DeterministicMockProvider(
                profile="tuned",
                model_label="mock://qlora-domain-8b-tuned",
                simulated_latency_ms=420.0,
            ),
            "ablation_a_untuned": DeterministicMockProvider(
                profile="baseline_generic",
                model_label="mock://untuned-8b-ablation-a",
                simulated_latency_ms=390.0,
            ),
        }
        provenance = "synthetic_mock_protocol_verification_not_production_empirical"

    report = await run_paired_evaluation(
        eval_jsonl=args.eval_jsonl,
        manifest_path=args.manifest,
        providers_by_condition=providers,
        output_dir=args.output_dir,
        confidence_tau=args.tau,
        hitl_amount_threshold_usd=args.hitl_threshold,
        latency_budget_ms=args.latency_budget_ms,
        alpha=args.alpha,
        data_provenance_label=provenance,
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Section VIII Paired Evaluation Harness with McNemar Test & Power Analysis."
    )
    parser.add_argument("--eval-jsonl", type=Path, default=Path("artifacts/splits/eval.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/splits/split_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--hitl-threshold", type=float, default=10000.0)
    parser.add_argument("--latency-budget-ms", type=float, default=4000.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
