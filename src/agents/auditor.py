"""Auditor Agent Node (state v_infer): Domain-Induced QLoRA / Groq inference.

Uses the exact production prompt template shared with the SFT pipeline
(Section V-A & Appendix A) and invokes whichever AuditorModelProvider is bound
(QLoRA local server M_tuned or Groq Llama-3.3-70B M_base) via endpoint
substitution (Section VI-E).
"""

from __future__ import annotations

from typing import Any, Dict

from src.config import get_settings
from src.models.provider import AuditorModelProvider, create_auditor_provider
from src.prompts.auditor_prompt import DEFAULT_VERDICT_RULES_SNAPSHOT, build_auditor_messages
from src.state import DisputeState


async def auditor_node(state: DisputeState) -> Dict[str, Any]:
    """State v_infer: Invoke underlying model M to emit raw output sigma."""
    settings = get_settings()
    order_id = state["order_id"]
    retries = int(state.get("retry_count", 0))
    step_count = int(state.get("step_count", 0)) + 1

    tx_meta = state.get("transaction_meta") or {"order_id": order_id, "amount_usd": state.get("amount_usd", 0.0)}
    ev_bundle = state.get("evidence_bundle") or {"investigator_summary": state.get("shipping_status", "")}
    rules_snapshot = state.get("verdict_rules_snapshot") or DEFAULT_VERDICT_RULES_SNAPSHOT

    messages = build_auditor_messages(
        transaction_meta=tx_meta,
        evidence_bundle=ev_bundle,
        verdict_rules_snapshot=rules_snapshot,
        org_name=settings.organization_name,
        attempt=retries,
    )

    provider: AuditorModelProvider = (
        state.get("auditor_provider") or create_auditor_provider(settings=settings)
    )

    result = await provider.generate(messages)

    return {
        "raw_model_output": result.raw_output,
        "model_id": result.model_id,
        "inference_latency_ms": result.latency_ms,
        "retry_count": retries + 1,
        "step_count": step_count,
        "history": [
            f"[Auditor v_infer | Attempt {retries + 1} | {result.model_id} | {result.latency_ms:.1f}ms]: "
            f"{result.raw_output[:240]}"
        ],
    }
