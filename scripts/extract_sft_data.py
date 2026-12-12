"""CLI: Extract PostgreSQL/SQLite dispute_history -> Deduplicate -> Balance -> Hash-Log Splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.quality import DataQualityConfig, run_sft_data_pipeline
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import get_repository


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Section V Data Pipeline: Extract dispute_history into hash-logged SFT splits."
    )
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--dedup-threshold", type=float, default=0.90)
    parser.add_argument("--skew-threshold", type=float, default=1.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-demo-if-empty", action="store_true")
    args = parser.parse_args()

    repo = get_repository(database_url=args.database_url)
    if args.seed_demo_if_empty and not repo.fetch_dispute_history(limit=1):
        seed_demo_database(repo, num_history_records=120, seed=args.seed)

    cfg = DataQualityConfig(
        dedup_similarity_threshold=args.dedup_threshold,
        skew_threshold=args.skew_threshold,
        random_seed=args.seed,
    )
    artifacts = run_sft_data_pipeline(
        repository=repo,
        output_dir=args.output_dir,
        config=cfg,
    )
    print(
        json.dumps(
            {
                "manifest_path": artifacts.manifest_path,
                "file_paths": artifacts.file_paths,
                "split_hashes": artifacts.split_hashes,
                "class_weights": artifacts.class_weights,
                "stats": artifacts.stats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
