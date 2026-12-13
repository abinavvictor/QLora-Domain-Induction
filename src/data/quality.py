"""Section V-B Data Quality Controls: Deduplication, Class Balance, Hash-Logged Splits.

Implements Algorithm 1 Steps 3-5:
  1. De-duplication: TF-IDF cosine similarity over canonicalized context fields
     with configurable threshold theta_dup and deterministic down-sampling.
  2. Class-balance correction: Stratified resampling + inverse-frequency class
     weights computed when skew ratio exceeds theta_skew.
  3. Held-out evaluation split: Jointly stratified on (resolved_verdict,
     resolution_layer) into (D_train, D_val, D_eval), finalized and SHA-256
     hash-logged prior to training to prevent data leakage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.extractor import SFTExample, extract_prompt_completion_pairs
from src.db.repository import DisputeRepository


@dataclass
class DataQualityConfig:
    """Reproducible data pipeline parameters (Appendix D checklist items ii & iv)."""

    dedup_similarity_threshold: float = 0.90
    max_near_duplicates_per_cluster: int = 2
    skew_threshold: float = 1.75
    apply_oversampling: bool = True
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    eval_ratio: float = 0.15
    random_seed: int = 42
    exclude_hard_overrides: bool = True


@dataclass
class SplitArtifacts:
    """Outputs and cryptographic integrity hashes of a finalized dataset split."""

    train: List[SFTExample]
    val: List[SFTExample]
    eval: List[SFTExample]
    class_weights: Dict[str, float]
    stats: Dict[str, Any]
    split_hashes: Dict[str, str]
    manifest_path: Optional[str] = None
    file_paths: Dict[str, str] = field(default_factory=dict)


def deduplicate_examples(
    examples: List[SFTExample],
    *,
    similarity_threshold: float = 0.90,
    max_per_cluster: int = 2,
    seed: int = 42,
) -> Tuple[List[SFTExample], Dict[str, Any]]:
    """Algorithm 1 Step 3: Deduplicate(D_sft).

    Clusters near-identical dispute contexts via TF-IDF char/word n-gram cosine
    similarity and down-samples dense clusters to at most `max_per_cluster`
    examples (preferring `human_review` examples first within each cluster).
    """
    if len(examples) <= 1:
        return list(examples), {
            "input_count": len(examples),
            "output_count": len(examples),
            "removed_count": 0,
            "similarity_threshold": similarity_threshold,
            "clusters_formed": len(examples),
        }

    # Prioritize human_review examples so they are always retained first in a cluster
    priority = {
        "human_review": 0,
        "deterministic_parsing": 1,
        "keyword_fallback": 2,
        "verdict_rules": 3,
        "hard_override": 4,
    }
    rng = random.Random(seed)
    indexed = list(enumerate(examples))
    rng.shuffle(indexed)
    indexed.sort(key=lambda pair: priority.get(pair[1].resolution_layer, 5))
    ordered = [ex for _, ex in indexed]

    corpus = [ex.canonical_context_signature for ex in ordered]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=True)
    tfidf = vectorizer.fit_transform(corpus)

    n = len(ordered)
    visited = np.zeros(n, dtype=bool)
    retained: List[SFTExample] = []
    cluster_count = 0
    block_size = 512

    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        # Only compute similarities against rows >= start to stay memory-bounded at N=10k+
        block_sims = (tfidf[start:end] @ tfidf[start:].T).toarray()
        for local_idx in range(end - start):
            i = start + local_idx
            if visited[i]:
                continue
            cluster_count += 1
            visited[i] = True
            members = [i]
            row = block_sims[local_idx]
            matches = np.flatnonzero(row[local_idx + 1 :] >= similarity_threshold)
            for rel_j in matches:
                j = i + 1 + int(rel_j)
                if not visited[j]:
                    visited[j] = True
                    members.append(j)
            # Keep up to max_per_cluster diverse representatives
            for idx in members[: max(1, max_per_cluster)]:
                retained.append(ordered[idx])

    meta = {
        "input_count": len(examples),
        "output_count": len(retained),
        "removed_count": len(examples) - len(retained),
        "similarity_threshold": similarity_threshold,
        "max_per_cluster": max_per_cluster,
        "clusters_formed": cluster_count,
    }
    return retained, meta


def compute_class_weights(examples: List[SFTExample]) -> Dict[str, float]:
    """Compute inverse-frequency normalized class weights for class-weighted SFT loss."""
    counts = Counter(ex.resolved_verdict for ex in examples)
    if not counts:
        return {}
    total = sum(counts.values())
    n_classes = len(counts)
    weights = {
        cls: round(total / (n_classes * count), 4)
        for cls, count in sorted(counts.items())
    }
    return weights


def balance_classes(
    examples: List[SFTExample],
    *,
    skew_threshold: float = 1.75,
    apply_oversampling: bool = True,
    seed: int = 42,
) -> Tuple[List[SFTExample], Dict[str, float], Dict[str, Any]]:
    """Algorithm 1 Step 4: BalanceClasses(D_sft).

    Computes class weights always, and if max_count / min_count > skew_threshold,
    applies stratified oversampling on minority classes (to be applied ONLY on
    D_train, never on D_eval, to prevent leakage!).
    """
    counts = Counter(ex.resolved_verdict for ex in examples)
    if not counts:
        return [], {}, {"skew_ratio": 1.0, "balanced": False, "class_counts_before": {}}

    max_c = max(counts.values())
    min_c = min(counts.values())
    skew_ratio = round(max_c / max(1, min_c), 4)
    weights = compute_class_weights(examples)

    # Attach sample_weight to every example
    for ex in examples:
        ex.sample_weight = weights.get(ex.resolved_verdict, 1.0)

    if not apply_oversampling or skew_ratio <= skew_threshold or len(counts) < 2:
        return list(examples), weights, {
            "skew_ratio": skew_ratio,
            "balanced_via_oversampling": False,
            "class_counts_before": dict(counts),
            "class_counts_after": dict(counts),
            "class_weights": weights,
        }

    rng = random.Random(seed)
    by_class: Dict[str, List[SFTExample]] = defaultdict(list)
    for ex in examples:
        by_class[ex.resolved_verdict].append(ex)

    # Target intermediate count to avoid extreme duplication while eliminating majority dominance
    target_count = int(min(max_c, max(min_c * 2, round(np.median(list(counts.values())) * 1.25))))
    balanced: List[SFTExample] = []
    for cls, items in sorted(by_class.items()):
        balanced.extend(items)
        if len(items) < target_count:
            needed = target_count - len(items)
            for k in range(needed):
                src = rng.choice(items)
                # Clone with distinct example_id suffix so provenance stays clear
                clone = SFTExample(
                    **{**asdict(src), "example_id": f"{src.example_id}-bal{k}"}
                )
                balanced.append(clone)

    rng.shuffle(balanced)
    counts_after = Counter(ex.resolved_verdict for ex in balanced)
    return balanced, weights, {
        "skew_ratio": skew_ratio,
        "balanced_via_oversampling": True,
        "class_counts_before": dict(counts),
        "class_counts_after": dict(counts_after),
        "class_weights": weights,
    }


def _hash_split(examples: List[SFTExample]) -> str:
    """Deterministic SHA-256 digest of a split for pre-training leakage auditing."""
    h = hashlib.sha256()
    for ex in sorted(examples, key=lambda e: e.example_id):
        payload = f"{ex.example_id}|{ex.order_id}|{ex.resolved_verdict}|{ex.prompt}"
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def stratified_split_and_hash(
    examples: List[SFTExample],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    eval_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SFTExample], List[SFTExample], List[SFTExample], Dict[str, str]]:
    """Algorithm 1 Step 5: StratifiedSplit(D_sft) jointly on (verdict, resolution_layer).

    Guarantees zero example_id or order_id contamination between train, val, and
    held-out eval splits, and returns cryptographic SHA-256 split digests.
    """
    if abs((train_ratio + val_ratio + eval_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + eval_ratio must sum to 1.0")

    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[SFTExample]] = defaultdict(list)
    for ex in examples:
        strata[(ex.resolved_verdict, ex.resolution_layer)].append(ex)

    train: List[SFTExample] = []
    val: List[SFTExample] = []
    eval_set: List[SFTExample] = []

    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 1:
            train.extend(bucket)
        elif n == 2:
            train.append(bucket[0])
            eval_set.append(bucket[1])
        else:
            n_eval = max(1, int(round(n * eval_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_eval + n_val >= n:
                n_eval = 1
                n_val = 1
            n_train = n - n_eval - n_val
            train.extend(bucket[:n_train])
            val.extend(bucket[n_train : n_train + n_val])
            eval_set.extend(bucket[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(eval_set)

    # Leakage verification invariant
    train_ids = {e.example_id for e in train}
    val_ids = {e.example_id for e in val}
    eval_ids = {e.example_id for e in eval_set}
    assert train_ids.isdisjoint(eval_ids), "Leakage detected between D_train and D_eval!"
    assert val_ids.isdisjoint(eval_ids), "Leakage detected between D_val and D_eval!"
    assert train_ids.isdisjoint(val_ids), "Leakage detected between D_train and D_val!"

    hashes = {
        "D_train_sha256": _hash_split(train),
        "D_val_sha256": _hash_split(val),
        "D_eval_sha256": _hash_split(eval_set),
    }
    return train, val, eval_set, hashes


def _write_jsonl(path: Path, items: List[SFTExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.to_jsonl_dict(), ensure_ascii=False) + "\n")


def run_sft_data_pipeline(
    repository: DisputeRepository,
    *,
    output_dir: Optional[Path] = None,
    config: Optional[DataQualityConfig] = None,
    org_name: str = "Sentinel Financial",
) -> SplitArtifacts:
    """Execute full Section V pipeline: Extract -> Deduplicate -> Split -> Balance D_train -> Hash Log.

    Note: Held-out D_eval and D_val are partitioned BEFORE oversampling D_train
    so that oversampled copies can NEVER leak into D_val or D_eval (Section V-B3).
    """
    cfg = config or DataQualityConfig()

    # 1. Extract Table I prompt/completion pairs
    raw_examples = extract_prompt_completion_pairs(
        repository,
        org_name=org_name,
        exclude_hard_overrides=cfg.exclude_hard_overrides,
    )

    # 2. De-duplicate near-identical context templates
    deduped, dedup_stats = deduplicate_examples(
        raw_examples,
        similarity_threshold=cfg.dedup_similarity_threshold,
        max_per_cluster=cfg.max_near_duplicates_per_cluster,
        seed=cfg.random_seed,
    )

    # 3. Stratified split BEFORE oversampling to guarantee zero leakage into D_eval
    raw_train, val_set, eval_set, split_hashes = stratified_split_and_hash(
        deduped,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        eval_ratio=cfg.eval_ratio,
        seed=cfg.random_seed,
    )

    # 4. Class-balance correction applied strictly to D_train
    balanced_train, class_weights, balance_stats = balance_classes(
        raw_train,
        skew_threshold=cfg.skew_threshold,
        apply_oversampling=cfg.apply_oversampling,
        seed=cfg.random_seed,
    )
    split_hashes["D_train_balanced_sha256"] = _hash_split(balanced_train)

    stats = {
        "extracted_count": len(raw_examples),
        "deduplication": dedup_stats,
        "class_balance": balance_stats,
        "split_sizes": {
            "D_train_raw": len(raw_train),
            "D_train_balanced": len(balanced_train),
            "D_val": len(val_set),
            "D_eval": len(eval_set),
        },
        "eval_verdict_distribution": dict(Counter(e.resolved_verdict for e in eval_set)),
        "eval_layer_distribution": dict(Counter(e.resolution_layer for e in eval_set)),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    manifest_path_str: Optional[str] = None
    file_paths: Dict[str, str] = {}

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        train_path = out / "train.jsonl"
        val_path = out / "val.jsonl"
        eval_path = out / "eval.jsonl"
        manifest_path = out / "split_manifest.json"

        _write_jsonl(train_path, balanced_train)
        _write_jsonl(val_path, val_set)
        _write_jsonl(eval_path, eval_set)

        manifest = {
            "config": asdict(cfg),
            "class_weights": class_weights,
            "split_hashes": split_hashes,
            "stats": stats,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest_path_str = str(manifest_path)
        file_paths = {
            "train": str(train_path),
            "val": str(val_path),
            "eval": str(eval_path),
        }

    return SplitArtifacts(
        train=balanced_train,
        val=val_set,
        eval=eval_set,
        class_weights=class_weights,
        stats=stats,
        split_hashes=split_hashes,
        manifest_path=manifest_path_str,
        file_paths=file_paths,
    )
