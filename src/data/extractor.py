"""Section V-A: Audit-Trail Extraction from PostgreSQL dispute_history.

Converts relational write-backs in `dispute_history` into single-turn
instruction/response SFT pairs reusing the EXACT production prompt template
(`src/prompts/auditor_prompt.py`) to eliminate train/serve skew.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.db.repository import DisputeRepository
from src.prompts.auditor_prompt import (
    build_auditor_messages,
    build_single_turn_prompt,
    format_target_completion,
)
from src.schema import DisputeHistoryRecord


@dataclass
class SFTExample:
    """Single instruction/response training or evaluation example."""

    example_id: str
    order_id: str
    prompt: str
    completion: str
    messages: List[Dict[str, str]]
    resolved_verdict: str
    resolution_layer: str
    verdict_rules_version: str
    merchant_category: str
    dispute_type: str
    amount_usd: float
    transaction_meta: Dict[str, Any]
    evidence_bundle: Dict[str, Any]
    verdict_rules_snapshot: str
    rationale_text: str
    canonical_context_signature: str
    sample_weight: float = 1.0

    def to_jsonl_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _canonical_context_for_dedup(record: DisputeHistoryRecord) -> str:
    """Build normalized context text stripping volatile IDs/amounts/timestamps.

    Section V-B1: Identifies near-identical cases — e.g., repeated disputes of
    the same type from the same merchant with only transaction amount varying.
    """
    tx = dict(record.transaction_meta or {})
    for volatile_key in ("order_id", "timestamp", "amount_usd"):
        tx.pop(volatile_key, None)

    ev = dict(record.evidence_bundle or {})
    for volatile_key in ("tracking_number", "stripe_pi_id", "raw_history"):
        ev.pop(volatile_key, None)

    # Normalize order IDs out of investigator summary if present
    summary = str(ev.get("investigator_summary", ""))
    if record.order_id:
        summary = summary.replace(record.order_id, "<ORDER_ID>")
    ev["investigator_summary"] = summary

    return json.dumps(
        {
            "tx": tx,
            "ev": ev,
            "rules_version": record.verdict_rules_version,
            "verdict": record.resolved_verdict,
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def extract_prompt_completion_pairs(
    repository: DisputeRepository,
    *,
    org_name: str = "Sentinel Financial",
    allowed_layers: Optional[List[str]] = None,
    rules_version: Optional[str] = None,
    exclude_hard_overrides: bool = True,
) -> List[SFTExample]:
    """Algorithm 1 Step 2: ExtractPromptCompletionPairs(A).

    Conditioning on substantive layers (default excludes `hard_override` unless
    explicitly enabled) mitigates Section IX's inherited-M_base label-quality threat.
    """
    layers = allowed_layers
    if layers is None and exclude_hard_overrides:
        layers = ["human_review", "deterministic_parsing", "keyword_fallback", "verdict_rules"]

    rows = repository.fetch_dispute_history(
        allowed_layers=layers,
        rules_version=rules_version,
    )

    examples: List[SFTExample] = []
    for row in rows:
        # Target completion preserves rationale_text (Section V-A & Section X)
        conf = row.confidence_score if row.confidence_score is not None else (
            0.98 if row.resolution_layer == "human_review" else 0.92
        )
        prompt_str = build_single_turn_prompt(
            transaction_meta=row.transaction_meta,
            evidence_bundle=row.evidence_bundle,
            verdict_rules_snapshot=row.verdict_rules_snapshot,
            org_name=org_name,
            attempt=0,
        )
        completion_str = format_target_completion(
            resolved_verdict=row.resolved_verdict,
            rationale_text=row.rationale_text,
            confidence=conf,
        )
        chat_messages = build_auditor_messages(
            transaction_meta=row.transaction_meta,
            evidence_bundle=row.evidence_bundle,
            verdict_rules_snapshot=row.verdict_rules_snapshot,
            org_name=org_name,
            attempt=0,
        ) + [{"role": "assistant", "content": completion_str}]

        sig = _canonical_context_for_dedup(row)
        ex_hash = hashlib.sha256(
            f"{row.id}|{row.order_id}|{row.resolved_at}".encode("utf-8")
        ).hexdigest()[:16]

        examples.append(
            SFTExample(
                example_id=f"ex-{ex_hash}",
                order_id=row.order_id,
                prompt=prompt_str,
                completion=completion_str,
                messages=chat_messages,
                resolved_verdict=row.resolved_verdict,
                resolution_layer=row.resolution_layer,
                verdict_rules_version=row.verdict_rules_version,
                merchant_category=str(row.transaction_meta.get("merchant_category", "general_retail")),
                dispute_type=str(row.transaction_meta.get("dispute_type", "item_not_received")),
                amount_usd=float(row.amount_usd),
                transaction_meta=row.transaction_meta,
                evidence_bundle=row.evidence_bundle,
                verdict_rules_snapshot=row.verdict_rules_snapshot,
                rationale_text=row.rationale_text,
                canonical_context_signature=sig,
            )
        )

    return examples
