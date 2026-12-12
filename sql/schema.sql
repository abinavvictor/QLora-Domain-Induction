-- =============================================================================
-- QLoRA Domain Induction — PostgreSQL Schema (Sentinel Recover v2)
-- Supports:
--   1. Core chargeback order & audit tables (Sentinel Recover [1])
--   2. Structured dispute_history table (Table I of the paper) for SFT extraction
--   3. Human-in-the-Loop (HITL) regulatory review queue for high-value/ambiguous cases
--   4. Evaluation runs & split integrity manifests (Section V & Section VIII)
-- =============================================================================

CREATE TABLE IF NOT EXISTS orders (
    order_id          VARCHAR(64) PRIMARY KEY,
    customer_name     VARCHAR(255) NOT NULL,
    customer_email    VARCHAR(255) NOT NULL,
    status            VARCHAR(64) NOT NULL,
    tracking_num      VARCHAR(128),
    carrier           VARCHAR(64),
    stripe_pi_id      VARCHAR(128),
    amount_cents      INTEGER NOT NULL DEFAULT 0,
    currency          VARCHAR(16) NOT NULL DEFAULT 'usd',
    merchant_category VARCHAR(128) NOT NULL DEFAULT 'general_retail',
    payment_method    VARCHAR(64) NOT NULL DEFAULT 'card_present',
    dispute_type      VARCHAR(64) NOT NULL DEFAULT 'item_not_received',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Table I: Fields extracted from dispute_history for QLoRA SFT construction
CREATE TABLE IF NOT EXISTS dispute_history (
    id                      BIGSERIAL PRIMARY KEY,
    order_id                VARCHAR(64) NOT NULL,
    -- Context fields (form the exact SFT prompt — zero train/serve skew)
    transaction_meta        JSONB NOT NULL,
    evidence_bundle         JSONB NOT NULL,
    verdict_rules_snapshot  TEXT NOT NULL,
    verdict_rules_version   VARCHAR(32) NOT NULL DEFAULT 'v2.0.0',
    -- Audit fields (retained for governance, stratified splitting, and label-quality filtering)
    raw_model_output        TEXT,
    resolution_layer        VARCHAR(64) NOT NULL CHECK (
        resolution_layer IN (
            'verdict_rules',
            'deterministic_parsing',
            'keyword_fallback',
            'hard_override',
            'human_review'
        )
    ),
    model_id                VARCHAR(128),
    confidence_score        DOUBLE PRECISION,
    inference_latency_ms    DOUBLE PRECISION,
    -- Outcome fields (form the SFT target completion)
    resolved_verdict        VARCHAR(32) NOT NULL CHECK (
        resolved_verdict IN ('approve', 'deny', 'escalate')
    ),
    rationale_text          TEXT NOT NULL,
    -- Regulatory & HITL metadata
    amount_usd              NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
    escalated_to_human      BOOLEAN NOT NULL DEFAULT FALSE,
    human_override          BOOLEAN NOT NULL DEFAULT FALSE,
    reviewer_id             VARCHAR(128),
    resolved_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dispute_history_order_id
    ON dispute_history (order_id);
CREATE INDEX IF NOT EXISTS idx_dispute_history_verdict_layer
    ON dispute_history (resolved_verdict, resolution_layer);
CREATE INDEX IF NOT EXISTS idx_dispute_history_resolved_at
    ON dispute_history (resolved_at DESC);

-- Human-in-the-Loop (HITL) Reviewer Queue for high-value & ambiguous disputes
CREATE TABLE IF NOT EXISTS human_review_queue (
    review_id               VARCHAR(64) PRIMARY KEY,
    thread_id               VARCHAR(128) NOT NULL UNIQUE,
    order_id                VARCHAR(64) NOT NULL,
    status                  VARCHAR(32) NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'in_review', 'resolved')
    ),
    amount_usd              NUMERIC(12, 2) NOT NULL DEFAULT 0.00,
    threshold_usd           NUMERIC(12, 2) NOT NULL DEFAULT 500.00,
    merchant_category       VARCHAR(128) NOT NULL DEFAULT 'general_retail',
    dispute_type            VARCHAR(64) NOT NULL DEFAULT 'item_not_received',
    escalation_reasons      JSONB NOT NULL,
    transaction_meta        JSONB NOT NULL,
    evidence_bundle         JSONB NOT NULL,
    verdict_rules_snapshot  TEXT NOT NULL,
    model_id                VARCHAR(128),
    raw_model_output        TEXT,
    proposed_verdict        VARCHAR(32),
    proposed_rationale      TEXT,
    confidence_score        DOUBLE PRECISION,
    verification_report     JSONB NOT NULL,
    graph_state_snapshot    JSONB NOT NULL,
    -- Human decision fields (filled on resolution)
    human_verdict           VARCHAR(32) CHECK (
        human_verdict IS NULL OR human_verdict IN ('approve', 'deny')
    ),
    human_rationale         TEXT,
    reviewer_id             VARCHAR(128),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at             TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_hitl_status_created
    ON human_review_queue (status, created_at DESC);

-- Immutable regulatory & operational audit trail
CREATE TABLE IF NOT EXISTS audit_logs (
    id          BIGSERIAL PRIMARY KEY,
    order_id    VARCHAR(64) NOT NULL,
    action      VARCHAR(128) NOT NULL,
    actor       VARCHAR(128) NOT NULL DEFAULT 'system',
    detail      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_order_id
    ON audit_logs (order_id, created_at DESC);
