"""Investigator Agent Node (state v_0): assembles TransactionMeta & EvidenceBundle."""

from __future__ import annotations

import ast
import json
import os
from typing import Any, Dict, Optional

import httpx

from src.config import get_settings
from src.db.repository import DisputeRepository, get_repository
from src.prompts.auditor_prompt import DEFAULT_VERDICT_RULES_SNAPSHOT, VERDICT_RULES_VERSION
from src.schema import EvidenceBundle, TransactionMeta
from src.state import DisputeState


def _detect_carrier(tracking_num: Optional[str], fallback: Optional[str] = None) -> str:
    if fallback:
        return fallback.lower()
    if not tracking_num:
        return "unknown"
    upper = tracking_num.upper()
    if upper.startswith("SHIPPO_"):
        return "shippo"
    if upper.startswith("1Z"):
        return "ups"
    if upper.startswith("FEDEX"):
        return "fedex"
    if len(tracking_num) == 22 and tracking_num.isdigit():
        return "usps"
    return "ups"


def _infer_shippo_status_offline(tracking_num: Optional[str], db_status: str) -> Dict[str, str]:
    """Deterministic Shippo token interpreter when SHIPPO_API_KEY is not configured.

    Follows Shippo's official test tracking numbers (SHIPPO_DELIVERED, SHIPPO_TRANSIT,
    SHIPPO_FAILURE, SHIPPO_RETURNED, SHIPPO_UNKNOWN) so local runs behave identically
    to live Shippo sandbox calls.
    """
    if not tracking_num:
        return {"status": "UNKNOWN", "location": "N/A"}
    upper = tracking_num.upper()
    for token in ("DELIVERED", "TRANSIT", "RETURNED", "FAILURE", "UNKNOWN"):
        if token in upper:
            loc = {
                "DELIVERED": "Front Porch / Destination Hub",
                "TRANSIT": "Regional Sorting Facility",
                "RETURNED": "Merchant Return Dock",
                "FAILURE": "Undeliverable Address Exception",
                "UNKNOWN": "N/A",
            }[token]
            return {"status": token, "location": loc}
    # If not a Shippo test token and no API key, infer conservatively as UNKNOWN
    return {"status": "UNKNOWN", "location": "N/A"}


async def _get_tracking_status(
    tracking_num: Optional[str],
    carrier: str,
    db_status: str,
) -> Dict[str, str]:
    """Fetch live carrier tracking via Shippo API, with deterministic offline fallback."""
    if not tracking_num:
        return {"status": "UNKNOWN", "location": "N/A", "raw": "No tracking number found"}

    api_key = os.getenv("SHIPPO_API_KEY", "").strip()
    if not api_key:
        sim = _infer_shippo_status_offline(tracking_num, db_status)
        return {
            "status": sim["status"],
            "location": sim["location"],
            "raw": f"Carrier Status: {sim['status']}, Last Location: {sim['location']}",
        }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"https://api.goshippo.com/tracks/{carrier}/{tracking_num}",
                headers={"Authorization": f"ShippoToken {api_key}"},
            )
            data = resp.json()
            t_status = (data.get("tracking_status") or {}).get("status", "UNKNOWN")
            loc = (data.get("tracking_status") or {}).get("location") or {}
            city = loc.get("city") or "N/A"
            return {
                "status": str(t_status).upper(),
                "location": city,
                "raw": f"Carrier Status: {t_status}, Last Location: {city}",
            }
    except Exception as exc:
        return {
            "status": "UNKNOWN",
            "location": "N/A",
            "raw": f"Tracking Error: {exc}",
        }


def _compute_fraud_indicator(db_status: str, shippo_status: str) -> str:
    db_up = (db_status or "UNKNOWN").upper()
    sp_up = (shippo_status or "UNKNOWN").upper()
    if "LOST" in db_up and sp_up == "DELIVERED":
        return "INCONCLUSIVE"
    if sp_up == "DELIVERED" or ("DELIVERED" in db_up and sp_up == "UNKNOWN"):
        return "YES"
    if sp_up in ("FAILURE", "RETURNED"):
        return "NO"
    return "INCONCLUSIVE"


async def _fetch_order_record(state: DisputeState) -> Optional[Dict[str, Any]]:
    order_id = state["order_id"]

    # Prefer injected repository (works for both PostgreSQL and SQLite)
    repo: Optional[DisputeRepository] = state.get("repository")
    if repo is not None:
        order = repo.get_order(order_id)
        if order:
            return order

    # Fallback to graph-scoped MCP session if provided (Sentinel Recover v1 pattern)
    session = state.get("mcp_session")
    if session is not None:
        try:
            db_res = await session.call_tool(
                "access_database",
                arguments={
                    "sql_command": (
                        "SELECT order_id, customer_name, customer_email, status, "
                        "tracking_num, carrier, stripe_pi_id, amount_cents, currency, "
                        "merchant_category, payment_method, dispute_type "
                        f"FROM orders WHERE order_id = '{order_id}';"
                    )
                },
            )
            raw = (
                db_res.content[0].text
                if hasattr(db_res, "content") and isinstance(db_res.content, list)
                else str(db_res)
            )
            try:
                records = json.loads(raw)
            except Exception:
                records = ast.literal_eval(raw)
            if isinstance(records, list) and records:
                return records[0]
        except Exception:
            pass

    # Final fallback: default repository
    try:
        return get_repository().get_order(order_id)
    except Exception:
        return None


async def investigator_node(state: DisputeState) -> Dict[str, Any]:
    """State v_0: Gather DB order record and live Shippo telemetry into Table I context."""
    settings = get_settings()
    order_id = state["order_id"]
    step_count = int(state.get("step_count", 0)) + 1

    # Preserve caller-supplied evidence_bundle / transaction_meta if already present (e.g., evaluation/tests)
    existing_tx = state.get("transaction_meta")
    existing_ev = state.get("evidence_bundle")

    if existing_tx and existing_ev:
        tx_meta = dict(existing_tx)
        ev_bundle = dict(existing_ev)
        amount_usd = float(state.get("amount_usd", tx_meta.get("amount_usd", 0.0)))
        summary = ev_bundle.get("investigator_summary") or (
            f"ORDER_STATUS={ev_bundle.get('order_status_db')}, "
            f"SHIPPO_STATUS={ev_bundle.get('shippo_status')}, "
            f"AMOUNT=${amount_usd:.2f}"
        )
    else:
        order = await _fetch_order_record(state) or {}
        db_status = str(order.get("status", "UNKNOWN"))
        tracking_num = order.get("tracking_num")
        carrier = _detect_carrier(tracking_num, order.get("carrier"))
        shippo_info = await _get_tracking_status(tracking_num, carrier, db_status)

        amount_cents = int(order.get("amount_cents", 0) or 0)
        amount_usd = (
            float(state["amount_usd"])
            if state.get("amount_usd") is not None
            else round(amount_cents / 100.0, 2)
        )
        fraud_ind = _compute_fraud_indicator(db_status, shippo_info["status"])
        customer_claim = state.get("customer_claim") or "Customer claims item not received."

        tx_model = TransactionMeta(
            order_id=order_id,
            amount_usd=amount_usd,
            currency=str(order.get("currency", "usd")),
            merchant_category=str(order.get("merchant_category", "general_retail")),
            payment_method=str(order.get("payment_method", "card_not_present")),
            dispute_type=str(order.get("dispute_type", "item_not_received")),
            customer_prior_disputes=int(order.get("customer_prior_disputes", 0) or 0),
        )
        summary = (
            f"ORDER_STATUS: {db_status} | SHIPPO_STATUS: {shippo_info['status']} | "
            f"CARRIER: {carrier.upper()} | LAST_LOCATION: {shippo_info['location']} | "
            f"STRIPE_PI_ID: {order.get('stripe_pi_id') or 'MISSING'} | "
            f"FRAUD_INDICATOR: {fraud_ind} | AMOUNT_USD: ${amount_usd:.2f}"
        )
        ev_model = EvidenceBundle(
            order_status_db=db_status,
            shippo_status=shippo_info["status"],
            tracking_number=tracking_num,
            carrier=carrier,
            last_location=shippo_info["location"],
            stripe_pi_id=order.get("stripe_pi_id"),
            fraud_indicator=fraud_ind,
            customer_claim=customer_claim,
            investigator_summary=summary,
        )
        tx_meta = tx_model.model_dump()
        ev_bundle = ev_model.model_dump()

    rules_snapshot = state.get("verdict_rules_snapshot") or DEFAULT_VERDICT_RULES_SNAPSHOT
    rules_version = state.get("verdict_rules_version") or VERDICT_RULES_VERSION

    return {
        "transaction_meta": tx_meta,
        "evidence_bundle": ev_bundle,
        "verdict_rules_snapshot": rules_snapshot,
        "verdict_rules_version": rules_version,
        "shipping_status": summary,
        "amount_usd": amount_usd,
        "confidence_tau": float(state.get("confidence_tau", settings.verification_confidence_tau)),
        "hitl_amount_threshold_usd": float(
            state.get("hitl_amount_threshold_usd", settings.hitl_amount_threshold_usd)
        ),
        "retry_ceiling": int(state.get("retry_ceiling", settings.retry_ceiling_b)),
        "step_count": step_count,
        "history": [f"[Investigator] Order {order_id}: {summary}"],
        "messages": [{"role": "assistant", "content": summary}],
    }
