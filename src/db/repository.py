"""PostgreSQL / SQLite Repository for Sentinel Recover v2 & QLoRA Domain Induction.

Implements full persistence for:
  - `orders`: Merchant order & shipping metadata
  - `dispute_history`: Exact Table I audit-trail corpus for QLoRA SFT extraction
  - `human_review_queue`: Durable HITL pause/resume queue for regulatory review
  - `audit_logs`: Immutable compliance event trail
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    desc,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from src.config import get_settings
from src.schema import DisputeHistoryRecord, HumanReviewCase


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _json_loads(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


class DisputeRepository:
    """Unified SQLAlchemy Core repository compatible with PostgreSQL and SQLite."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        url = database_url or get_settings().database_url
        # Normalize postgresql:// to psycopg v3 dialect if needed
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        self.database_url = url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(url, future=True, connect_args=connect_args)
        self.metadata = MetaData()
        self._define_tables()
        self.init_schema()

    def _define_tables(self) -> None:
        self.orders = Table(
            "orders",
            self.metadata,
            Column("order_id", String(64), primary_key=True),
            Column("customer_name", String(255), nullable=False),
            Column("customer_email", String(255), nullable=False),
            Column("status", String(64), nullable=False),
            Column("tracking_num", String(128), nullable=True),
            Column("carrier", String(64), nullable=True),
            Column("stripe_pi_id", String(128), nullable=True),
            Column("amount_cents", Integer, nullable=False, default=0),
            Column("currency", String(16), nullable=False, default="usd"),
            Column("merchant_category", String(128), nullable=False, default="general_retail"),
            Column("payment_method", String(64), nullable=False, default="card_not_present"),
            Column("dispute_type", String(64), nullable=False, default="item_not_received"),
            Column("customer_prior_disputes", Integer, nullable=False, default=0),
            Column("created_at", String(64), nullable=False, default=_utc_now_iso),
        )

        # Table I of the paper: dispute_history
        self.dispute_history = Table(
            "dispute_history",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("order_id", String(64), nullable=False, index=True),
            Column("transaction_meta", Text, nullable=False),
            Column("evidence_bundle", Text, nullable=False),
            Column("verdict_rules_snapshot", Text, nullable=False),
            Column("verdict_rules_version", String(32), nullable=False, default="v2.0.0"),
            Column("raw_model_output", Text, nullable=True),
            Column("resolved_verdict", String(32), nullable=False, index=True),
            Column("resolution_layer", String(64), nullable=False, index=True),
            Column("rationale_text", Text, nullable=False),
            Column("model_id", String(128), nullable=True),
            Column("confidence_score", Float, nullable=True),
            Column("inference_latency_ms", Float, nullable=True),
            Column("amount_usd", Float, nullable=False, default=0.0),
            Column("escalated_to_human", Boolean, nullable=False, default=False),
            Column("human_override", Boolean, nullable=False, default=False),
            Column("reviewer_id", String(128), nullable=True),
            Column("resolved_at", String(64), nullable=False, default=_utc_now_iso),
        )

        # Regulatory Human-in-the-Loop (HITL) review queue
        self.human_review_queue = Table(
            "human_review_queue",
            self.metadata,
            Column("review_id", String(64), primary_key=True),
            Column("thread_id", String(128), nullable=False, unique=True),
            Column("order_id", String(64), nullable=False, index=True),
            Column("status", String(32), nullable=False, default="pending", index=True),
            Column("amount_usd", Float, nullable=False, default=0.0),
            Column("threshold_usd", Float, nullable=False, default=500.0),
            Column("merchant_category", String(128), nullable=False, default="general_retail"),
            Column("dispute_type", String(64), nullable=False, default="item_not_received"),
            Column("escalation_reasons", Text, nullable=False),
            Column("transaction_meta", Text, nullable=False),
            Column("evidence_bundle", Text, nullable=False),
            Column("verdict_rules_snapshot", Text, nullable=False),
            Column("model_id", String(128), nullable=True),
            Column("raw_model_output", Text, nullable=True),
            Column("proposed_verdict", String(32), nullable=True),
            Column("proposed_rationale", Text, nullable=True),
            Column("confidence_score", Float, nullable=True),
            Column("verification_report", Text, nullable=False),
            Column("graph_state_snapshot", Text, nullable=False),
            Column("human_verdict", String(32), nullable=True),
            Column("human_rationale", Text, nullable=True),
            Column("reviewer_id", String(128), nullable=True),
            Column("created_at", String(64), nullable=False, default=_utc_now_iso),
            Column("resolved_at", String(64), nullable=True),
        )

        self.audit_logs = Table(
            "audit_logs",
            self.metadata,
            Column("id", Integer, primary_key=True, autoincrement=True),
            Column("order_id", String(64), nullable=False, index=True),
            Column("action", String(128), nullable=False),
            Column("actor", String(128), nullable=False, default="system"),
            Column("detail", Text, nullable=False),
            Column("created_at", String(64), nullable=False, default=_utc_now_iso),
        )

    def init_schema(self) -> None:
        self.metadata.create_all(self.engine)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------
    def upsert_order(self, order: Dict[str, Any]) -> None:
        with self.engine.begin() as conn:
            existing = conn.execute(
                select(self.orders.c.order_id).where(self.orders.c.order_id == order["order_id"])
            ).first()
            row = {
                "order_id": order["order_id"],
                "customer_name": order.get("customer_name", "Valued Customer"),
                "customer_email": order.get("customer_email", "customer@example.com"),
                "status": order.get("status", "Shipped"),
                "tracking_num": order.get("tracking_num"),
                "carrier": order.get("carrier"),
                "stripe_pi_id": order.get("stripe_pi_id"),
                "amount_cents": int(order.get("amount_cents", 0)),
                "currency": order.get("currency", "usd"),
                "merchant_category": order.get("merchant_category", "general_retail"),
                "payment_method": order.get("payment_method", "card_not_present"),
                "dispute_type": order.get("dispute_type", "item_not_received"),
                "customer_prior_disputes": int(order.get("customer_prior_disputes", 0)),
                "created_at": order.get("created_at", _utc_now_iso()),
            }
            if existing:
                conn.execute(
                    update(self.orders)
                    .where(self.orders.c.order_id == order["order_id"])
                    .values(**{k: v for k, v in row.items() if k != "order_id"})
                )
            else:
                conn.execute(insert(self.orders).values(**row))

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.orders).where(self.orders.c.order_id == order_id)
            ).mappings().first()
            return dict(row) if row else None

    def list_orders(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(self.orders).order_by(desc(self.orders.c.created_at)).limit(limit)
            ).mappings().all()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Table I: dispute_history write-back & SFT extraction
    # ------------------------------------------------------------------
    def record_dispute_history(self, record: DisputeHistoryRecord) -> int:
        payload = {
            "order_id": record.order_id,
            "transaction_meta": _json_dumps(record.transaction_meta),
            "evidence_bundle": _json_dumps(record.evidence_bundle),
            "verdict_rules_snapshot": record.verdict_rules_snapshot,
            "verdict_rules_version": record.verdict_rules_version,
            "raw_model_output": record.raw_model_output,
            "resolved_verdict": record.resolved_verdict,
            "resolution_layer": record.resolution_layer,
            "rationale_text": record.rationale_text,
            "model_id": record.model_id,
            "confidence_score": record.confidence_score,
            "inference_latency_ms": record.inference_latency_ms,
            "amount_usd": float(record.amount_usd),
            "escalated_to_human": bool(record.escalated_to_human),
            "human_override": bool(record.human_override),
            "reviewer_id": record.reviewer_id,
            "resolved_at": record.resolved_at or _utc_now_iso(),
        }
        with self.engine.begin() as conn:
            res = conn.execute(insert(self.dispute_history).values(**payload))
            return int(res.inserted_primary_key[0])

    def fetch_dispute_history(
        self,
        *,
        allowed_layers: Optional[List[str]] = None,
        rules_version: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[DisputeHistoryRecord]:
        stmt = select(self.dispute_history).order_by(self.dispute_history.c.id.asc())
        if allowed_layers:
            stmt = stmt.where(self.dispute_history.c.resolution_layer.in_(allowed_layers))
        if rules_version:
            stmt = stmt.where(self.dispute_history.c.verdict_rules_version == rules_version)
        if limit:
            stmt = stmt.limit(limit)

        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()

        records: List[DisputeHistoryRecord] = []
        for r in rows:
            records.append(
                DisputeHistoryRecord(
                    id=r["id"],
                    order_id=r["order_id"],
                    transaction_meta=_json_loads(r["transaction_meta"], {}),
                    evidence_bundle=_json_loads(r["evidence_bundle"], {}),
                    verdict_rules_snapshot=r["verdict_rules_snapshot"],
                    verdict_rules_version=r["verdict_rules_version"],
                    raw_model_output=r["raw_model_output"],
                    resolved_verdict=r["resolved_verdict"],
                    resolution_layer=r["resolution_layer"],
                    rationale_text=r["rationale_text"],
                    model_id=r["model_id"],
                    confidence_score=r["confidence_score"],
                    inference_latency_ms=r["inference_latency_ms"],
                    amount_usd=float(r["amount_usd"] or 0.0),
                    escalated_to_human=bool(r["escalated_to_human"]),
                    human_override=bool(r["human_override"]),
                    reviewer_id=r["reviewer_id"],
                    resolved_at=r["resolved_at"],
                )
            )
        return records

    # ------------------------------------------------------------------
    # Human-in-the-Loop (HITL) Reviewer Queue
    # ------------------------------------------------------------------
    def enqueue_human_review(
        self,
        *,
        thread_id: str,
        order_id: str,
        amount_usd: float,
        threshold_usd: float,
        escalation_reasons: List[str],
        transaction_meta: Dict[str, Any],
        evidence_bundle: Dict[str, Any],
        verdict_rules_snapshot: str,
        model_id: Optional[str],
        raw_model_output: Optional[str],
        proposed_verdict: Optional[str],
        proposed_rationale: Optional[str],
        confidence_score: Optional[float],
        verification_report: Dict[str, Any],
        graph_state_snapshot: Dict[str, Any],
        review_id: Optional[str] = None,
    ) -> HumanReviewCase:
        rid = review_id or f"REV-{uuid.uuid4().hex[:10].upper()}"
        now = _utc_now_iso()
        merchant_cat = str(transaction_meta.get("merchant_category", "general_retail"))
        dispute_type = str(transaction_meta.get("dispute_type", "item_not_received"))

        row = {
            "review_id": rid,
            "thread_id": thread_id,
            "order_id": order_id,
            "status": "pending",
            "amount_usd": float(amount_usd),
            "threshold_usd": float(threshold_usd),
            "merchant_category": merchant_cat,
            "dispute_type": dispute_type,
            "escalation_reasons": _json_dumps(escalation_reasons),
            "transaction_meta": _json_dumps(transaction_meta),
            "evidence_bundle": _json_dumps(evidence_bundle),
            "verdict_rules_snapshot": verdict_rules_snapshot,
            "model_id": model_id,
            "raw_model_output": raw_model_output,
            "proposed_verdict": proposed_verdict,
            "proposed_rationale": proposed_rationale,
            "confidence_score": confidence_score,
            "verification_report": _json_dumps(verification_report),
            "graph_state_snapshot": _json_dumps(graph_state_snapshot),
            "created_at": now,
        }

        with self.engine.begin() as conn:
            conn.execute(insert(self.human_review_queue).values(**row))

        self.log_audit(
            order_id=order_id,
            action="HITL_PAUSED_FOR_REVIEW",
            actor="v_ver_checkpoint",
            detail=f"review_id={rid} amount=${amount_usd:.2f} reasons={escalation_reasons}",
        )
        return self.get_human_review(rid)  # type: ignore[return-value]

    def _row_to_review_case(self, r: Any) -> HumanReviewCase:
        return HumanReviewCase(
            review_id=r["review_id"],
            thread_id=r["thread_id"],
            order_id=r["order_id"],
            status=r["status"],
            amount_usd=float(r["amount_usd"] or 0.0),
            threshold_usd=float(r["threshold_usd"] or 500.0),
            merchant_category=r["merchant_category"],
            dispute_type=r["dispute_type"],
            escalation_reasons=_json_loads(r["escalation_reasons"], []),
            transaction_meta=_json_loads(r["transaction_meta"], {}),
            evidence_bundle=_json_loads(r["evidence_bundle"], {}),
            verdict_rules_snapshot=r["verdict_rules_snapshot"],
            model_id=r["model_id"],
            raw_model_output=r["raw_model_output"],
            proposed_verdict=r["proposed_verdict"],
            proposed_rationale=r["proposed_rationale"],
            confidence_score=r["confidence_score"],
            verification_report=_json_loads(r["verification_report"], {}),
            human_verdict=r["human_verdict"],
            human_rationale=r["human_rationale"],
            reviewer_id=r["reviewer_id"],
            created_at=r["created_at"],
            resolved_at=r["resolved_at"],
        )

    def get_human_review(self, review_id: str) -> Optional[HumanReviewCase]:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.human_review_queue).where(
                    self.human_review_queue.c.review_id == review_id
                )
            ).mappings().first()
            return self._row_to_review_case(row) if row else None

    def get_human_review_snapshot(self, review_id: str) -> Optional[Dict[str, Any]]:
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self.human_review_queue.c.graph_state_snapshot).where(
                    self.human_review_queue.c.review_id == review_id
                )
            ).first()
            if not row:
                return None
            return _json_loads(row[0], {})

    def list_human_reviews(
        self,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[HumanReviewCase]:
        stmt = select(self.human_review_queue).order_by(
            desc(self.human_review_queue.c.created_at)
        )
        if status and status != "all":
            stmt = stmt.where(self.human_review_queue.c.status == status)
        stmt = stmt.limit(limit)

        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [self._row_to_review_case(r) for r in rows]

    def resolve_human_review(
        self,
        review_id: str,
        *,
        verdict: str,
        rationale: str,
        reviewer_id: str,
    ) -> HumanReviewCase:
        case = self.get_human_review(review_id)
        if case is None:
            raise KeyError(f"Review case {review_id} not found.")
        if case.status == "resolved":
            raise ValueError(f"Review case {review_id} is already resolved.")

        now = _utc_now_iso()
        with self.engine.begin() as conn:
            conn.execute(
                update(self.human_review_queue)
                .where(self.human_review_queue.c.review_id == review_id)
                .values(
                    status="resolved",
                    human_verdict=verdict,
                    human_rationale=rationale,
                    reviewer_id=reviewer_id,
                    resolved_at=now,
                )
            )

        human_override = bool(case.proposed_verdict and case.proposed_verdict != verdict)
        self.log_audit(
            order_id=case.order_id,
            action="HITL_HUMAN_DECISION",
            actor=reviewer_id,
            detail=(
                f"review_id={review_id} verdict={verdict} override={human_override} "
                f"rationale={rationale[:240]}"
            ),
        )
        return self.get_human_review(review_id)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Audit logs & Dashboard Metrics
    # ------------------------------------------------------------------
    def log_audit(self, order_id: str, action: str, detail: str, actor: str = "system") -> None:
        with self.engine.begin() as conn:
            conn.execute(
                insert(self.audit_logs).values(
                    order_id=order_id,
                    action=action,
                    actor=actor,
                    detail=detail,
                    created_at=_utc_now_iso(),
                )
            )

    def list_audit_logs(self, order_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        stmt = select(self.audit_logs).order_by(desc(self.audit_logs.c.id))
        if order_id:
            stmt = stmt.where(self.audit_logs.c.order_id == order_id)
        stmt = stmt.limit(limit)
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [dict(r) for r in rows]

    def get_dashboard_metrics(self) -> Dict[str, Any]:
        """Compute live operational, HITL, and QLoRA corpus metrics for the UI."""
        with self.engine.connect() as conn:
            total_history = conn.execute(
                select(func.count(self.dispute_history.c.id))
            ).scalar() or 0
            escalated_history = conn.execute(
                select(func.count(self.dispute_history.c.id)).where(
                    self.dispute_history.c.escalated_to_human == True  # noqa: E712
                )
            ).scalar() or 0
            human_verified = conn.execute(
                select(func.count(self.dispute_history.c.id)).where(
                    self.dispute_history.c.resolution_layer == "human_review"
                )
            ).scalar() or 0

            # Layer breakdown
            layer_rows = conn.execute(
                select(
                    self.dispute_history.c.resolution_layer,
                    func.count(self.dispute_history.c.id),
                ).group_by(self.dispute_history.c.resolution_layer)
            ).all()
            layer_dist = {row[0]: int(row[1]) for row in layer_rows}

            # Verdict breakdown
            verdict_rows = conn.execute(
                select(
                    self.dispute_history.c.resolved_verdict,
                    func.count(self.dispute_history.c.id),
                ).group_by(self.dispute_history.c.resolved_verdict)
            ).all()
            verdict_dist = {row[0]: int(row[1]) for row in verdict_rows}

            # Pending HITL queue stats
            pending_reviews = conn.execute(
                select(func.count(self.human_review_queue.c.review_id)).where(
                    self.human_review_queue.c.status == "pending"
                )
            ).scalar() or 0
            resolved_reviews = conn.execute(
                select(func.count(self.human_review_queue.c.review_id)).where(
                    self.human_review_queue.c.status == "resolved"
                )
            ).scalar() or 0
            pending_amount = conn.execute(
                select(func.coalesce(func.sum(self.human_review_queue.c.amount_usd), 0.0)).where(
                    self.human_review_queue.c.status == "pending"
                )
            ).scalar() or 0.0

            avg_latency = conn.execute(
                select(func.avg(self.dispute_history.c.inference_latency_ms))
            ).scalar()

        escalation_rate = (escalated_history / total_history) if total_history > 0 else 0.0
        return {
            "total_disputes_logged": int(total_history),
            "escalation_rate_rho": round(float(escalation_rate), 4),
            "escalated_count": int(escalated_history),
            "human_verified_sft_examples": int(human_verified),
            "pending_hitl_reviews": int(pending_reviews),
            "resolved_hitl_reviews": int(resolved_reviews),
            "pending_hitl_exposure_usd": round(float(pending_amount), 2),
            "avg_inference_latency_ms": round(float(avg_latency), 2) if avg_latency else 0.0,
            "resolution_layer_distribution": layer_dist,
            "verdict_distribution": verdict_dist,
        }


_DEFAULT_REPO: Optional[DisputeRepository] = None


def get_repository(database_url: Optional[str] = None) -> DisputeRepository:
    global _DEFAULT_REPO
    if database_url:
        return DisputeRepository(database_url=database_url)
    if _DEFAULT_REPO is None:
        _DEFAULT_REPO = DisputeRepository()
    return _DEFAULT_REPO
