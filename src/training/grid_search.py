"""Algorithm 1: End-to-End QLoRA Domain Induction & Hyperparameter Grid Search.

Implements Algorithm 1 from the paper:
  1. ExtractPromptCompletionPairs(A) from dispute_history
  2. Deduplicate(D_sft)
  3. StratifiedSplit(D_sft) -> (D_train, D_val, D_eval) + SHA-256 hash log
  4. BalanceClasses(D_train)
  5. For each h in H (Table II, bounded by compute-session budget):
       M_h <- SFTTrain(AttachLoRA(QuantizeNF4(M_base), h), D_train, h)
       l_h <- ValidationLoss(M_h, D_val)
  6. M_tuned <- arg min_h l_h
  7. Output M_tuned, hash-locked D_eval, and Appendix D Reproducibility Manifest
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.quality import DataQualityConfig, run_sft_data_pipeline
from src.db.repository import DisputeRepository
from src.training.config import enumerate_hyperparameter_grid
from src.training.qlora_trainer import TrainingRunResult, train_qlora_adapter


def run_algorithm_1_domain_induction(
    *,
    repository: DisputeRepository,
    artifacts_dir: Path,
    base_model_preset: str = "llama31_8b",
    data_config: Optional[DataQualityConfig] = None,
    max_grid_trials: int = 6,
    max_session_minutes: float = 180.0,
    dry_run: bool = True,
    allow_cpu_lora: bool = False,
    max_steps: int = -1,
    org_name: str = "Sentinel Financial",
) -> Dict[str, Any]:
    """Execute Algorithm 1 with compute-session bounding (Section VI-D & Appendix C)."""
    session_start = time.perf_counter()
    splits_dir = artifacts_dir / "splits"
    runs_dir = artifacts_dir / "runs"

    # Steps 2-5: Data pipeline + pre-training hash-logged D_eval lock
    split_artifacts = run_sft_data_pipeline(
        repository=repository,
        output_dir=splits_dir,
        config=data_config,
        org_name=org_name,
    )

    train_path = Path(split_artifacts.file_paths["train"])
    val_path = Path(split_artifacts.file_paths["val"])

    # Step 7: Enumerate Table II hyperparameter grid H
    grid = enumerate_hyperparameter_grid(max_configs=max_grid_trials)
    results: List[TrainingRunResult] = []

    for idx, hp in enumerate(grid, start=1):
        elapsed_min = (time.perf_counter() - session_start) / 60.0
        if not dry_run and elapsed_min >= max_session_minutes:
            break

        run_id = f"trial-{idx:03d}-r{hp.lora_r}-a{hp.lora_alpha}-{hp.target_modules_preset}"
        res = train_qlora_adapter(
            train_jsonl=train_path,
            val_jsonl=val_path,
            output_dir=runs_dir / run_id,
            hyperparams=hp,
            base_model_preset=base_model_preset,
            class_weights=split_artifacts.class_weights,
            dry_run=dry_run,
            allow_cpu_lora=allow_cpu_lora,
            max_steps=max_steps,
            run_id=run_id,
        )
        results.append(res)

    # Step 12: Select M_tuned = arg min_h l_h (only when real GPU runs completed)
    completed = [r for r in results if r.status == "completed" and r.val_loss is not None]
    best_run: Optional[TrainingRunResult] = (
        min(completed, key=lambda r: float(r.val_loss)) if completed else None  # type: ignore[arg-type]
    )

    # Auto-promote winning trained adapter to canonical `artifacts/active_adapter`
    # so `lora_server.py` and `QLoRAPEFTProvider` immediately serve M_tuned instead of Groq.
    active_adapter_dir: Optional[str] = None
    if best_run is not None:
        src_adapter = Path(best_run.adapter_output_dir)
        if src_adapter.exists() and (src_adapter / "adapter_config.json").exists():
            dst_adapter = artifacts_dir / "active_adapter"
            if dst_adapter.exists():
                shutil.rmtree(dst_adapter)
            shutil.copytree(src_adapter, dst_adapter)
            manifest = {
                "adapter_name": f"chargeback-{best_run.run_id}",
                "run_id": best_run.run_id,
                "base_model_id": best_run.base_model_id,
                "base_model_preset": base_model_preset,
                "val_loss": best_run.val_loss,
                "train_loss": best_run.train_loss,
                "hyperparams": best_run.hyperparams,
                "source_adapter_dir": str(src_adapter),
                "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (dst_adapter / "adapter_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            active_adapter_dir = str(dst_adapter)

    summary = {
        "algorithm": "Algorithm 1 — QLoRA Domain Induction",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "base_model_preset": base_model_preset,
        "split_manifest": split_artifacts.manifest_path,
        "split_hashes": split_artifacts.split_hashes,
        "split_sizes": split_artifacts.stats["split_sizes"],
        "class_weights": split_artifacts.class_weights,
        "trials_evaluated": len(results),
        "best_run": best_run.to_dict() if best_run else None,
        "active_adapter_dir": active_adapter_dir,
        "all_trials": [r.to_dict() for r in results],
        "status_notice": (
            "Dry-run pipeline verified on CPU without fabricating empirical metrics (Section IX)."
            if dry_run
            else "GPU grid search completed; best adapter selected and promoted to active_adapter."
        ),
    }

    summary_path = artifacts_dir / "domain_induction_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary
