"""CLI: Run Algorithm 1 — QLoRA Domain Induction & Table II Hyperparameter Grid Search."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import get_repository
from src.training.grid_search import run_algorithm_1_domain_induction


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Algorithm 1: QLoRA Domain Induction (4-bit NF4, Table II grid search)."
    )
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--base-model",
        type=str,
        default="llama31_8b",
        choices=["llama31_8b", "qwen25_7b", "mistral_7b", "llama33_70b_ablation_b", "qwen25_05b"],
    )
    parser.add_argument("--max-trials", type=int, default=6)
    parser.add_argument("--max-session-minutes", type=float, default=180.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional optimizer step cap per trial (-1 = full epochs per Table II).",
    )
    parser.add_argument(
        "--execute-gpu",
        action="store_true",
        help="Execute real CUDA 4-bit NF4 QLoRA training (requires `uv sync --extra qlora` + GPU).",
    )
    parser.add_argument(
        "--execute-cpu",
        action="store_true",
        help="Execute real PEFT LoRA training on CPU (recommended with --base-model qwen25_05b).",
    )
    parser.add_argument("--seed-demo-if-empty", action="store_true")
    args = parser.parse_args()

    repo = get_repository(database_url=args.database_url)
    if args.seed_demo_if_empty and not repo.fetch_dispute_history(limit=1):
        seed_demo_database(repo, num_history_records=120)

    summary = run_algorithm_1_domain_induction(
        repository=repo,
        artifacts_dir=args.artifacts_dir,
        base_model_preset=args.base_model,
        max_grid_trials=args.max_trials,
        max_session_minutes=args.max_session_minutes,
        dry_run=not (args.execute_gpu or args.execute_cpu),
        allow_cpu_lora=args.execute_cpu,
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
