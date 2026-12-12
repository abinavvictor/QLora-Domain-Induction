# QLoRA Domain Induction — Boundary-Constrained Agentic Chargeback Resolution (Sentinel Recover v2)

> Reference implementation supporting the research paper:
> **"Parameter-Efficient Native Domain Model Induction for Boundary-Constrained Agentic Inference: A QLoRA Approach to Deterministic-LLM Hybrid Verdict Systems"**
> *Elizah Krupa Abhinav Victor Korati* (`github.com/abinavvictor`)

Built directly upon [Sentinel Recover (`revenue_recovery_engine`)](https://github.com/abinavvictor/revenue_recovery_engine), this repository implements two production-critical upgrades for autonomous financial dispute resolution:

1. **Swap Groq for a Domain-Induced QLoRA Model ($M_{\text{tuned}}$):** Turns your own PostgreSQL `dispute_history` audit trail into a self-growing Supervised Fine-Tuning (SFT) corpus (zero train/serve prompt skew, near-duplicate filtering, class-balance correction, SHA-256 hash-logged held-out splits) to train a 4-bit NF4 QLoRA 8B domain model on commodity/free-tier 16–24GB GPUs and serve it locally via an OpenAI-compatible hot-swappable LoRA inference server.
2. **Formal Boundary-Verification Checkpoint ($v_{\text{ver}}$) + Regulatory Human-in-the-Loop (HITL) Node & Reviewer Dashboard:** Inserts a deterministic, total verification state $v_{\text{ver}}$ (`Algorithm 2`) preserving bounded termination under arbitrary model substitution (`Lemma 1`, `Theorem 1`, `Proposition 1`), paired with a **regulatory dollar threshold gate** (`HITL_AMOUNT_THRESHOLD_USD`, default `$500.00`). High-value or ambiguous disputes pause execution cleanly and route to a **Human Reviewer Dashboard** instead of auto-resolving — and every human compliance decision resumes execution and feeds back into PostgreSQL `dispute_history` as gold-standard QLoRA training data.

---

## Extended Finite-State Machine Architecture

```mermaid
flowchart LR
    v0["v_0: Investigator<br/>(Postgres/SQLite + Shippo)"] --> vinfer["v_infer: Auditor Agent<br/>(QLoRA M_tuned or Groq M_base)"]
    vinfer -->|"retry <= B (malformed)"| vinfer
    vinfer -->|"raw output σ"| vver["v_ver: Boundary Checkpoint<br/>g(σ) = valid ∧ conf≥τ ∧ consistent(σ,R)<br/>∧ amount ≤ HITL_THRESHOLD"]
    vver -->|"pass & approve"| refund["v_route: Stripe Refund"]
    vver -->|"pass & deny"| notifier["F: Notifier + Table I<br/>dispute_history Write-Back"]
    vver -->|"fail OR amount > threshold<br/>OR escalate"| hitl["v_escalate: HITL Pause<br/>(Human Reviewer Dashboard)"]
    hitl -->|"Human Approves"| refund
    hitl -->|"Human Denies"| notifier
    refund --> notifier
```

---

## Repository Structure Mapped to the Paper

| Paper Section / Artifact | Module Path | Description |
|---|---|---|
| **Section III & VII / Fig. 1** | `src/engine/graph.py` | Extended LangGraph FSM $S = (V, E, \Sigma, \delta, v_0, F)$ with retry ceiling $B$, deterministic $v_{\text{ver}}$, and HITL pause/resume |
| **Algorithm 2 / Lemma 1 / Theorem 1** | `src/verification/checkpoint.py` | Deterministic 4-layer verdict pipeline + $g(\sigma)$ + Regulatory High-Value Dollar Gate |
| **Section V-A & Appendix A** | `src/prompts/auditor_prompt.py` | Single-source-of-truth production prompt template shared verbatim between live inference and SFT construction (zero train/serve skew) |
| **Table I Schema** | `sql/schema.sql`, `src/db/repository.py` | PostgreSQL & SQLite persistence for `orders`, `dispute_history`, `human_review_queue`, and immutable `audit_logs` |
| **Section V-B Data Quality** | `src/data/extractor.py`, `src/data/quality.py` | Audit-trail extraction, TF-IDF near-duplicate down-sampling, class-balance correction + loss weights, stratified split & SHA-256 hash log |
| **Section VI, Table II & Alg. 1** | `src/training/config.py`, `src/training/qlora_trainer.py`, `src/training/grid_search.py` | 4-bit NF4 double-quantized QLoRA (`bfloat16`), Table II hyperparameter search space, `<1%` parameter budget check, early stopping, CPU `--dry-run` & CUDA GPU execution |
| **Section VI-E Local Serving** | `src/serving/lora_server.py`, `src/models/provider.py` | Endpoint-substitutable providers (`QLoRALocalProvider`, `GroqBaselineProvider`) + FastAPI OpenAI-compatible hot-swappable LoRA server |
| **Regulatory HITL Dashboard** | `src/agents/human_review.py`, `src/api/dashboard_api.py`, `src/dashboard/index.html` | Interactive compliance queue, 4-gate `v_ver` audit badges, live dollar-threshold control, and resume-to-SFT flywheel |
| **Section VIII, X & Appendix D** | `src/evaluation/evaluator.py`, `src/evaluation/metrics.py`, `src/evaluation/stats.py` | Paired evaluation across $M_{\text{base}}$, $M_{\text{tuned}}$, Ablation A/B, McNemar's test ($\alpha=0.05$), power analysis, fairness stratification, blind rationale grading rubric, and Appendix D manifest |
| **Formal & Integration Tests** | `tests/` | Automated proofs/property tests for Lemma 1, Theorem 1, Proposition 1, HITL pause/resume, SHA-256 tamper detection, dashboard API, and McNemar statistics |

---

## Quickstart (Zero External Credentials Required Locally)

### 1. Install dependencies
```bash
uv sync --group dev
```
*(For CUDA GPU QLoRA training, install the optional GPU stack: `uv sync --extra qlora`)*

### 2. Run the full verification & test suite
```bash
uv run pytest -v
```

### 3. Launch the Regulatory Human Reviewer Dashboard
```bash
uv run uvicorn src.api.dashboard_api:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser:
- Click **Seed Synthetic Demo Data** to load showcase orders (including `$2,450` high-value `ORD-2001`, `$1,299` `ORD-2002`, `$320` in-transit `ORD-2003`, `$410` DB/carrier conflict `ORD-2004`, and `$185` low-value auto-deny `ORD-1001`).
- Run `ORD-2001` (`$2,450 > $500`) to watch the engine **pause cleanly at the HITL node** rather than auto-resolving.
- Inspect the 4-gate formal verification matrix (`valid`, `conf >= τ`, `consistent(σ, R)`, `amount <= $500`), enter an evidence-grounded compliance rationale, and click **Approve Refund** or **Deny Dispute** to resume the workflow and log a human-verified gold example into `dispute_history`.
- Click **Extract SFT Splits + SHA-256 Hash** to export deduplicated, class-balanced, hash-locked JSONL datasets ready for QLoRA training.

### 4. Run the Local Hot-Swappable LoRA Server (Section VI-E)
```bash
# Local CPU mock mode for integration testing (or set QLORA_SERVING_BACKEND=peft on GPU):
uv run uvicorn src.serving.lora_server:lora_app --host 127.0.0.1 --port 8001
```
Then swap Groq for the local QLoRA server via `.env` with **zero code changes**:
```env
AUDITOR_PROVIDER=qlora_local
QLORA_BASE_URL=http://127.0.0.1:8001/v1
QLORA_ADAPTER_NAME=chargeback-v1
```

### 5. Run Algorithm 1 (SFT Extraction + QLoRA Domain Induction)
```bash
# Step A: Extract Postgres/SQLite dispute_history -> hash-logged splits
uv run python -m scripts.extract_sft_data --seed-demo-if-empty

# Step B: Validate Algorithm 1 on CPU (dry-run; no empirical numbers fabricated)
uv run python -m scripts.train_qlora --max-trials 6

# Step C: Execute real 4-bit NF4 QLoRA training on a 16-24GB VRAM GPU (e.g., Colab L4 / A10G / RTX 4090)
uv run python -m scripts.train_qlora --execute-gpu --base-model llama31_8b --max-trials 6
```

### 6. Run Section VIII Paired Evaluation & McNemar's Test
```bash
# Protocol verification mode (synthetic mock endpoints):
uv run python -m scripts.run_evaluation --mode mock

# Live paired evaluation (Groq Llama-3.3-70B M_base vs Local QLoRA M_tuned vs Ablation A):
uv run python -m scripts.run_evaluation --mode live
```

---

## PostgreSQL Production Setup

Apply [`sql/schema.sql`](sql/schema.sql) to your PostgreSQL instance and set `DATABASE_URL` in `.env`:
```bash
psql "$DATABASE_URL" -f sql/schema.sql
```
Copy `.env.example` to `.env` and configure `DATABASE_URL`, `STRIPE_SECRET_KEY`, `SHIPPO_API_KEY`, `RESEND_API_KEY`, and `HITL_AMOUNT_THRESHOLD_USD`.

---

## Honest Reporting Commitment (Section IX)

In strict accordance with Section IX of the accompanying paper:
- Synthetic datasets generated by `src/data/synthetic_seeder.py` and `--mode mock` runs exist solely to verify architectural correctness, formal safety properties (`Lemma 1`, `Theorem 1`, `Proposition 1`), HITL compliance workflows, and evaluation tooling reproducibility.
- Dry-run QLoRA checks never fabricate validation losses (`val_loss: null`), and measured empirical results against production `dispute_history` will be published separately in the companion technical report once the GPU training run on production-scale data completes.

---

## Citation

```bibtex
@article{korati2026qlora,
  title={Parameter-Efficient Native Domain Model Induction for Boundary-Constrained Agentic Inference: A QLoRA Approach to Deterministic-LLM Hybrid Verdict Systems},
  author={Korati, Elizah Krupa Abhinav Victor},
  year={2026},
  note={Independent Research Preprint}
}
```
