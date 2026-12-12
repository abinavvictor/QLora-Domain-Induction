"""Tests for Section V SFT Data Pipeline, Hash-Logged Splits & Section VI QLoRA Config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.quality import DataQualityConfig, run_sft_data_pipeline
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import DisputeRepository
from src.evaluation.evaluator import verify_eval_split_hash
from src.prompts.auditor_prompt import build_single_turn_prompt
from src.training.config import (
    BASE_MODEL_PRESETS,
    QLoRAHyperparams,
    enumerate_hyperparameter_grid,
    estimate_trainable_param_fraction,
)
from src.training.grid_search import run_algorithm_1_domain_induction


def test_sft_pipeline_zero_skew_dedup_balance_and_hash_integrity(tmp_path) -> None:
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'sft.db'}")
    seed_demo_database(repo, num_history_records=90, seed=7)

    splits_dir = tmp_path / "splits"
    artifacts = run_sft_data_pipeline(
        repository=repo,
        output_dir=splits_dir,
        config=DataQualityConfig(
            dedup_similarity_threshold=0.92,
            max_near_duplicates_per_cluster=3,
            skew_threshold=1.5,
            random_seed=7,
        ),
    )

    assert len(artifacts.train) > 0
    assert len(artifacts.val) > 0
    assert len(artifacts.eval) > 0

    # Zero leakage between train, val, and eval
    train_orders = {e.order_id for e in artifacts.train}
    val_orders = {e.order_id for e in artifacts.val}
    eval_orders = {e.order_id for e in artifacts.eval}
    assert train_orders.isdisjoint(eval_orders)
    assert val_orders.isdisjoint(eval_orders)
    assert train_orders.isdisjoint(val_orders)

    # Zero train/serve skew: prompt matches production prompt builder verbatim
    sample = artifacts.train[0]
    rebuilt = build_single_turn_prompt(
        transaction_meta=sample.transaction_meta,
        evidence_bundle=sample.evidence_bundle,
        verdict_rules_snapshot=sample.verdict_rules_snapshot,
        attempt=0,
    )
    assert sample.prompt == rebuilt

    # Hash verification passes on untouched eval.jsonl
    eval_path = Path(artifacts.file_paths["eval"])
    manifest_path = Path(artifacts.manifest_path)  # type: ignore[arg-type]
    check = verify_eval_split_hash(eval_path, manifest_path)
    assert check["verified"] is True

    # Tampering with eval.jsonl MUST trigger SHA-256 contamination error
    tampered_text = eval_path.read_text(encoding="utf-8").replace("verdict:", "VERDICT_TAMPERED:", 1)
    eval_path.write_text(tampered_text, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_eval_split_hash(eval_path, manifest_path)


def test_table_ii_grid_and_trainable_param_budget_under_one_percent() -> None:
    grid = enumerate_hyperparameter_grid()
    assert len(grid) > 50

    preset = BASE_MODEL_PRESETS["llama31_8b"]
    for hp in [
        QLoRAHyperparams(lora_r=8, lora_alpha=16, target_modules_preset="attn_only"),
        QLoRAHyperparams(lora_r=16, lora_alpha=32, target_modules_preset="attn_mlp"),
        QLoRAHyperparams(lora_r=32, lora_alpha=64, target_modules_preset="attn_only"),
    ]:
        budget = estimate_trainable_param_fraction(preset, hp)
        assert budget["under_one_percent"] is True
        assert budget["trainable_percent"] < 1.0

    widest = estimate_trainable_param_fraction(
        preset, QLoRAHyperparams(lora_r=32, lora_alpha=64, target_modules_preset="attn_mlp")
    )
    assert widest["trainable_percent"] < 1.2


def test_algorithm_1_dry_run_honest_reporting(tmp_path) -> None:
    """Dry-run validates Algorithm 1 end-to-end on CPU without fabricating val_loss."""
    repo = DisputeRepository(database_url=f"sqlite:///{tmp_path / 'alg1.db'}")
    seed_demo_database(repo, num_history_records=60, seed=11)

    summary = run_algorithm_1_domain_induction(
        repository=repo,
        artifacts_dir=tmp_path / "artifacts",
        max_grid_trials=3,
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert summary["trials_evaluated"] == 3
    assert summary["best_run"] is None  # Section IX: never fabricate empirical results
    assert all(t["val_loss"] is None for t in summary["all_trials"])
    assert Path(summary["summary_path"]).exists()
    loaded = json.loads(Path(summary["summary_path"]).read_text(encoding="utf-8"))
    assert loaded["split_hashes"]["D_eval_sha256"]
