# QLoRA Domain Induction — Boundary-Constrained Agentic Chargeback Resolution (Sentinel Recover v2)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-37%20passed-2ea44f)](tests/)
[![Dataset: CFPB CC0](https://img.shields.io/badge/dataset-CFPB%20CC0%20Public%20Domain-0A66C2)](artifacts/cfpb_splits/cfpb_split_manifest.json)
[![PEFT / QLoRA](https://img.shields.io/badge/PEFT%20%2F%20QLoRA-4--bit%20NF4%20%2B%20CPU%20LoRA-FF6F00)](src/training/qlora_trainer.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](pyproject.toml)

> Reference implementation & empirical benchmark suite supporting the research paper:
> **"Parameter-Efficient Native Domain Model Induction for Boundary-Constrained Agentic Inference: A QLoRA Approach to Deterministic-LLM Hybrid Verdict Systems"**
> *Elizah Krupa Abhinav Victor Korati* (`github.com/abinavvictor`)

Most agentic LLM demos wire a cloud API directly into tool calls and hope the prompt holds up in production. **Sentinel Recover v2 (`QLoRA Domain Induction`)** is built as a **full-stack, production-grade research engineering system** for autonomous financial dispute resolution: it replaces external Groq API lock-in with locally trained, hot-swappable PEFT/QLoRA adapters, wraps every model invocation inside a formally verified deterministic boundary checkpoint ($v_{\text{ver}}$), enforces regulatory human-in-the-loop (HITL) dollar gates with a live Compliance Reviewer Dashboard, turns every human decision into zero-cost fine-tuning data, and validates the whole stack honestly on **real U.S. CFPB consumer complaints** across multiple seeds with statistical significance testing.

---

## Highlights — What We Packed In & Why Every Piece Matters

Every component in this repository exists to solve a concrete failure mode of real-world agentic financial AI. Below is a breakdown of the 8 core pillars—**why we built each one, how it impacted the system, and what breaks without it.**

### 1. Replaced External Groq Open-Source API with an In-House Domain-Trained PEFT Model on Real Public Financial Data (`src/serving/lora_server.py`, `src/models/provider.py`, `src/training/qlora_trainer.py`)
- **Why we used it:** Financial dispute engines should not stay permanently dependent on third-party hosted APIs (Groq Llama-3.3-70B) due to per-token cost, rate limits, vendor lock-in, and sensitive financial-data residency—nor should they rely on mock simulators. We built and trained an **in-house domain-adapted model using real PEFT LoRA weights (`adapter_model.safetensors`, `<1%` trainable parameters)** trained on **real public financial dispute data** (the U.S. CFPB Consumer Complaint Database, CC0 Public Domain) and served through an OpenAI-compatible hot-swappable local LoRA server (`/v1/adapters/load`, `/v1/adapters/activate`) with automatic startup discovery (`artifacts/active_adapter/`).
- **How it impacted the project:** Replaced Groq as the primary default Auditor (`AUDITOR_PROVIDER=qlora_local`), added direct in-process `QLoRAPEFTProvider` (`AUDITOR_PROVIDER=qlora_peft`) for single-process deployment, auto-promoted the best trained PEFT weights directly from training into live serving, and enabled live A/B and ablation switching (`active_adapter` vs `base_untuned`) with **zero changes to agent code** (while retaining Groq strictly as the Section VIII `M_base` evaluation baseline).
- **Situation without it:** Every chargeback verdict would stay locked to external cloud APIs or fake mock stubs, swapping or rolling back a newly fine-tuned adapter would require downtime and code rewrites, and private, offline inference with real in-house trained weights on real financial data would be impossible.

### 2. Formal Deterministic Boundary-Verification Checkpoint ($v_{\text{ver}}$ — Lemma 1, Theorem 1, Proposition 1) (`src/verification/checkpoint.py`, `src/engine/graph.py`)
- **Why we used it:** Swapping a 70B cloud model for a smaller fine-tuned local model (0.5B–8B) introduces real risks: malformed schemas, out-of-range confidences, or verdicts that contradict hard shipping telemetry (e.g., denying a dispute while the package is still `TRANSIT`).
- **How it impacted the project:** Inserted a total, $O(1)$, deterministic 4-gate checkpoint $g(\sigma) = \text{valid}(\sigma) \wedge (\text{conf} \ge \tau) \wedge \text{consistent}(\sigma, R) \wedge (\text{amount} \le \text{HITL\_THRESHOLD})$ with a strict retry ceiling $B$ and **no cycle back to inference**. Formally guarantees bounded termination in $\le B + 4$ steps under *any* substituted model—including adversarial garbage—verified across 36 automated tests and proven live during real CPU `Qwen2.5-0.5B` PEFT inference.
- **Situation without it:** A single formatting drift or low-confidence hallucination from a compact local model could trigger infinite retry loops, silently refund delivered goods, or auto-deny valid customer claims while packages are still in transit.

### 3. Regulatory High-Value Dollar Gate & Human-in-the-Loop (HITL) Pause/Resume Flywheel (`src/agents/human_review.py`, `src/api/dashboard_api.py`, `src/dashboard/index.html`)
- **Why we used it:** In regulated payments operations, high-dollar disputes (above `$500.00` by default) or DB-vs-carrier conflicts require human compliance sign-off regardless of how confident the AI claims to be. Moreover, compliance officers' decisions are the highest-value training signal an organization owns.
- **How it impacted the project:** Built a stateful pause/resume LangGraph mechanism backed by `human_review_queue` and an interactive **Compliance Reviewer Dashboard** featuring 4-gate `v_ver` audit cards, live dollar-threshold & $\tau$ controls, real-time `/api/model-status` adapter health monitoring, and one-click Approve/Deny resumption. Resuming executes Stripe refunds or notifications and writes the human-verified rationale straight back into `dispute_history`—creating a **self-growing SFT flywheel at zero marginal labeling cost**.
- **Situation without it:** High-value disputes (`$2,450+`) would either auto-execute in violation of compliance policy or stall in a disconnected ticketing queue that never resumes Stripe payouts and never feeds expert corrections back into future model training.

### 4. Single-Source-of-Truth Prompting & Cryptographic Split Integrity (`src/prompts/auditor_prompt.py`, `src/data/quality.py`)
- **Why we used it:** Two subtle bugs routinely ruin production fine-tuning pipelines: **train/serve prompt skew** (training on one string format while serving another) and **evaluation contamination** (near-duplicate records or accidental edits leaking into the held-out test set).
- **How it impacted the project:** Unified live inference and SFT dataset generation onto the exact same prompt serializer (`build_auditor_messages`), added TF-IDF cosine near-duplicate clustering, inverse-frequency class-balance correction, and **pre-training SHA-256 hash locking** on `D_eval` (aborting evaluation immediately if a single byte of `eval.jsonl` is altered).
- **Situation without it:** Fine-tuned adapters would face silent prompt distribution shift at inference time, duplicated dispute templates would artificially inflate accuracy, and reviewers would have no cryptographic assurance that `D_eval` was never touched during tuning.

### 5. Real Public Financial Dispute Benchmark — CFPB Consumer Complaints (CC0 Public Domain) (`src/data/cfpb_loader.py`)
- **Why we used it:** Synthetic data generators are great for verifying FSM plumbing, but a falling loss on synthetic data only proves a model memorized the generator's own template—not that it handles messy, real-world consumer disputes.
- **How it impacted the project:** Verified the **CC0 1.0 Public Domain** license of the U.S. Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database and built a streaming, leak-free ingestion pipeline (`450` unique real financial complaints with scrubbed consumer narratives and real company closure outcomes across credit cards, checking/savings, and money transfers), strictly stripping all outcome columns from prompts and locking `D_eval` with SHA-256.
- **Situation without it:** Every metric in the repository would remain a closed-loop test of a synthetic seeder with zero external validity to real human-written dispute narratives or ambiguous institutional outcomes.

### 6. Statistical Rigor: Three-Layer Leakage Audit (Metadata + Inline Bank Names + Temporal Matching), 10,000+ Scale-Up, Risk-Coverage vs. Naive Majority & Pre-Registered 7B Plan (`src/evaluation/cfpb_baselines.py`, `scripts/run_cfpb_learnability_study.py`, `docs/PRE_REGISTRATION_7B_PLAN.md`)
- **Why we used it:** A fine-tuned LLM only matters relative to strong classical and prompted baselines (`TF-IDF + Logistic Regression`, deterministic rules, untuned zero-shot, few-shot), evaluated at high statistical power (**`N = 10,200` year-matched balanced / `D_eval = 2,041`** and **`N = 11,244` natural / `D_eval = 2,250`**) with three-layer leakage auditing (`company` metadata IN vs. OUT, inline bank names masked to `[INSTITUTION]`, and **year-matched reservoir sampling** to eliminate chronological stream confounding), exact Multinomial 5,000-resample bootstrap 95% CIs strictly in `[0, 1]`, **risk-coverage curves (`AURC` and `10% / 20%` selective accuracy compared directly against the naive majority-class constant-risk reference)**, **Holm-Bonferroni FWER correction**, and a **commit-timestamped pre-registration plan** (`Amendment v1.2`) committed *before* running the 7B GPU experiment.
- **How it impacted the project:** Scaling by `+10,000` real CFPB complaints tightened 95% bootstrap CIs from `±2.8 pp` (`N = 1,239`) to **`±1.0 pp` (`N = 10,200`)** and raised McNemar power to **`>99.9%` for a 10 pp effect (`>90%` for 4 pp)**. Auditing top TF-IDF coefficients caught and removed **three** confounders: structured `company` metadata (`+5.53 pp` at `N=10,200`), inline bank names (`+2.75 pp`, `0.5504 -> 0.5228`), and chronological-stream date skew (fixed via exact year-matched reservoir sampling). On the clean, unconfounded `N = 10,200` corpus, `[INSTITUTION]`-masked `narrative_masked` rises from `0.4609` (`N=1,239`) to **`0.5228 [0.513, 0.533]`** (`AURC = 0.3678` vs naive `0.6251`, `+7.32 pp` over rules, $p_{\text{Holm}} < 10^{-15}$) and `combined_masked_no_company` reaches **`0.5477 [0.538, 0.558]`** (`AURC = 0.3400`). On natural `N = 11,244` (`76.6%` `deny`, naive `AURC = 0.2339`), unweighted `combined_masked_no_company` improves `AURC` to **`0.1731` (`ΔAURC = -0.0608`)** with **`87.2% / 86.1%`** selective accuracy at `10% / 20%` coverage (vs `76.6%` naive).
- **Situation without it:** Cross-bank metadata, inline bank names, and chronological date-redaction differences (`2023` vs `2026`) would artificially inflate accuracy; small `N` splits would hide true learning-curve signal; selective `AURC` on skewed priors would lack a naive majority reference; and testing `tuned 7B` only against `untuned 7B` would set too low a confirmatory bar.

### 7. Dual-Hardware Training & Deployment: Local CPU PEFT + Free-Tier Colab 7B/8B 4-bit NF4 + GGUF/Ollama Export (`src/training/qlora_trainer.py`, `notebooks/qlora_domain_induction_colab.ipynb`)
- **Why we used it:** Most open-source QLoRA repos assume an expensive multi-GPU server, forcing laptop developers back to mocks—or, conversely, lock out 7B/8B GPU scaling.
- **How it impacted the project:** Engineered one unified codebase that trains **real PyTorch + PEFT LoRA weights locally on CPU** (`Qwen/Qwen2.5-0.5B-Instruct`, `<0.23%` trainable params, `completion_only_loss=True`, automatic offline local HF caching) **and** runs full **4-bit NF4 double-quantized 7B/8B QLoRA** (`Qwen/Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct`) on free-tier 16–24GB Google Colab T4/L4 GPUs—complete with Step 4 **LoRA merge → GGUF `Q4_K_M` + Ollama `Modelfile` export** so the trained 7B/8B model runs locally on any CPU laptop via the exact same `QLoRALocalProvider` endpoint.
- **Situation without it:** Contributors without a 24GB CUDA desktop would be trapped on mock providers—unable to run real PEFT training, verify live weight loading, or deploy a 7B/8B fine-tuned adapter locally.

### 8. Graph-Scoped FastMCP Orchestration & Immutable Compliance Audit Trail (`src/engine/mcpserver.py`, `src/db/repository.py`, `sql/schema.sql`)
- **Why we used it:** Multi-agent tool ecosystems frequently suffer async task-group teardown crashes when opening separate MCP stdio sessions per node, and financial systems require full non-repudiation of every state transition.
- **How it impacted the project:** Preserved Sentinel Recover's single graph-scoped FastMCP session pattern (PostgreSQL, Stripe, Resend), added zero-setup SQLite fallback alongside production PostgreSQL (`sql/schema.sql`), and logged every policy change, raw model output, `v_ver` gate decision, and human override into immutable `audit_logs`.
- **Situation without it:** Live MCP tool calls across investigator/refund/notifier agents would risk async session crashes, local onboarding would require provisioning external Postgres/Stripe/Resend instances first, and auditors would have no immutable trace of why money moved.

---

## Extended Finite-State Machine Architecture

```mermaid
flowchart LR
    v0["v_0: Investigator<br/>(Postgres/SQLite + Shippo)"] --> vinfer["v_infer: Auditor Agent<br/>(Local Trained QLoRA/PEFT M_tuned)"]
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
| **Real Public Dataset (CFPB)** | `src/data/cfpb_loader.py`, `src/evaluation/cfpb_baselines.py`, `scripts/run_cfpb_benchmark.py` | CC0 CFPB Consumer Complaint Database streaming loader, leak-free prompt builder, rules & few-shot baselines, multi-seed error bars, and paired McNemar tests |
| **Section V-B Data Quality** | `src/data/extractor.py`, `src/data/quality.py` | Audit-trail extraction, TF-IDF near-duplicate down-sampling, class-balance correction + loss weights, stratified split & SHA-256 hash log |
| **Section VI, Table II & Alg. 1** | `src/training/config.py`, `src/training/qlora_trainer.py`, `src/training/grid_search.py` | 4-bit NF4 GPU QLoRA (`llama31_8b`, `qwen25_7b`, `mistral_7b`) + real CPU PEFT LoRA (`qwen25_05b`), completion-only loss, `<1%` parameter budget check, and automatic promotion to `artifacts/active_adapter/` |
| **Section VI-E Local Serving** | `src/serving/lora_server.py`, `src/models/provider.py` | `QLoRALocalProvider` (default), in-process `QLoRAPEFTProvider`, auto-discovering FastAPI hot-swappable PEFT LoRA server (`backend=auto`), and `GroqBaselineProvider` (evaluation baseline only) |
| **Regulatory HITL Dashboard** | `src/agents/human_review.py`, `src/api/dashboard_api.py`, `src/dashboard/index.html` | Interactive compliance queue, 4-gate `v_ver` audit badges, live `/api/model-status` adapter monitor, dollar-threshold control, and resume-to-SFT flywheel |
| **GPU Notebook & GGUF Export** | `notebooks/qlora_domain_induction_colab.ipynb` | Free-tier 16–24GB Colab T4/L4 notebook for 7B/8B 4-bit NF4 QLoRA training, `active_adapter.zip` export, **GGUF Q4_K_M + Ollama `Modelfile` export** (run 7B/8B on CPU laptops), and Step 5 real CFPB 3-seed benchmark |
| **Formal & Integration Tests** | `tests/` | 37 automated tests covering Lemma 1, Theorem 1, Proposition 1, HITL pause/resume, SHA-256 tamper detection, QLoRA default substitution, auto-discovery, zero-leakage CFPB splits, inline bank-name masking, naive AURC reference, error bars, and McNemar statistics |

---

## Real Public Dataset Benchmark: CFPB Consumer Complaints (CC0 Public Domain)

To eliminate synthetic-generator circularity and test real generalization on unstructured financial disputes, the repository includes a complete multi-seed benchmark on real public complaints from the **U.S. Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database**.

### Dataset Provenance, Terms of Use & Zero-Leakage Protocol
- **Upstream Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) (streamed via the public Parquet mirror `Mouwiya/cfpb-consumer-complaints`).
- **License & Terms Verified:** **CC0 1.0 Universal (Public Domain Dedication)** & U.S. Federal Government work (`17 U.S.C. § 105`). Open research and commercial use permitted without API keys.
- **Products Included:** `Credit card`, `Credit card or prepaid card`, `Checking or savings account`, and `Money transfer, virtual currency, or money service` (strictly filtered for real consumer narratives $\ge 80$ characters).
- **Proxy Outcome Mapping (Strictly Stripped from All Inputs):**
  - `approve` $\leftarrow$ `"Closed with monetary relief"` (financial refund / monetary restitution)
  - `deny` $\leftarrow$ `"Closed with explanation"` (company defended/explained without financial relief)
  - `escalate` $\leftarrow$ `"Closed with non-monetary relief"` (proxy for non-monetary specialist remediation — see *Methodological Limitations* below)
- **Five Hash-Locked Real CFPB Corpora (Scaled by `+10,000` Real Complaints):**
  1. **Primary 10k+ Year-Matched Balanced Corpus (`N = 10,200` after TF-IDF dedup):** `3,824` approve / `3,673` deny / `2,703` escalate (**`D_train = 6,630`, `D_val = 1,529`, `D_eval = 2,041`**, SHA-256 `907283d63894212ce5fe60fbd53e1e47058d3cc12b3d94647f573bd09f2ee223`) — [`artifacts/cfpb_splits_11500_balanced/cfpb_split_manifest.json`](artifacts/cfpb_splits_11500_balanced/cfpb_split_manifest.json). Uses **exact year-matched reservoir sampling** so all three classes share identical complaint-year windows (`2023`, `2025`, `2026`).
  2. **Primary 10k+ Natural Real-World Distribution Corpus (`N = 11,244`, zero subsampling):** **`8,614` deny (76.6%) / `1,776` approve (15.8%) / `854` escalate (7.6%)** (**`D_train = 7,308`, `D_val = 1,686`, `D_eval = 2,250`**, SHA-256 `600550827517958061b6a20c39c0f244db304274d1754b125fdb3e6e4fe00569`) — [`artifacts/cfpb_splits_11500_natural/cfpb_split_manifest.json`](artifacts/cfpb_splits_11500_natural/cfpb_split_manifest.json).
  3. **Learning-Curve Intermediate Corpora:** Balanced `N = 1,239` (`D_eval = 249`, [`artifacts/cfpb_splits_1500_balanced/cfpb_split_manifest.json`](artifacts/cfpb_splits_1500_balanced/cfpb_split_manifest.json)), Natural `N = 1,498` (`D_eval = 301`, [`artifacts/cfpb_splits_1500_natural/cfpb_split_manifest.json`](artifacts/cfpb_splits_1500_natural/cfpb_split_manifest.json)), and Initial Balanced Pilot `N = 450` (`D_eval = 91`, [`artifacts/cfpb_splits/cfpb_split_manifest.json`](artifacts/cfpb_splits/cfpb_split_manifest.json)).

---

### Feature Leakage Audit & Company-Identity Policy (Metadata + Inline Bank Names + Temporal Matching)

All post-submission / outcome-consequence columns are **strictly excluded** from every prompt, rule, and classical feature matrix. In addition, we audited shortcuts at **three levels**—structured `company` metadata, inline bank names inside consumer narratives, and chronological-stream date distribution:

| Category | Exact CFPB Columns / Processing | Included in Primary Single-Issuer Setting? |
|---|---|---|
| **Consumer Narrative (Masked)** | `consumer_complaint_narrative` (scrubbed `XXXX`, **inline bank/institution names masked to `[INSTITUTION]`**, capped at 420 chars) | **Yes** *(unmasked sensitivity reported separately below)* |
| **Legitimate Pre-Submission Intake Fields** | `product`, `sub_product`, `issue`, `sub_issue`, `state`, `submitted_via`, `tags` | **Yes** |
| **Institution Identity (Metadata & Inline Text)** | `company` column + inline mentions (`PayPal`, `Chime`, `Bank of America`, `Coinbase`, `Cash App`, `Discover`, `Venmo`, `Comenity`, `Barclays`, `USAA`, etc.) | **No** *(excluded/masked by default; quantified separately below)* |
| **Chronological-Stream Confounder (Balanced Split)** | `date_received` year alignment across classes | **Controlled via exact year-matched reservoir sampling** *(eliminated `2023` vs `2026` date-redaction artifact)* |
| **Post-Submission / Outcome Consequences** | `company_response_to_consumer`, `company_response`, `company_public_response`, `timely_response`, `consumer_disputed`, `date_sent_to_company` | **Never** *(strictly excluded; verified by unit test)* |

---

### Study A: 10,000+ Scale-Up Learnability, Three-Layer Leakage Audit & Risk-Coverage vs. Naive Majority (5-Fold Stratified CV, Retrospective / Exploratory)

Before investing GPU hours in 7B/8B fine-tuning, we evaluate **TF-IDF + L2 Logistic Regression** across seven feature ablations on our **10,000+ real CFPB corpora** (`N = 10,200` year-matched balanced and `N = 11,244` natural distribution), alongside the earlier `N = 1,239 / 1,498` corpora to track learning-curve scaling.  
Full machine-readable report: [`artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json`](artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json)

> **Statistical Method Notes:**  
> - All comparisons in Study A and Study B are **retrospective / exploratory** (analyzed before pre-registering the 7B GPU protocol in [`docs/PRE_REGISTRATION_7B_PLAN.md`](docs/PRE_REGISTRATION_7B_PLAN.md)) and use **Holm-Bonferroni FWER adjustment** alongside **5,000-resample exact Multinomial paired bootstrap 95% CIs on differences ($\Delta\text{Acc}$, $\Delta\text{Macro-F1}$)**.  
> - **Pooled OOF Caveat:** Pooling 5-fold out-of-fold predictions for McNemar and paired bootstrap shares training data across folds, which can make pooled $p$-values slightly optimistic relative to independent splits; per-fold accuracies and Macro-F1s are logged in the JSON report alongside pooled numbers.

#### 0. Inline Narrative Bank-Name & Temporal Audit (Top-10 Positive TF-IDF Coefficients, Year-Matched Balanced `N = 10,200`)

Inspecting top TF-IDF coefficients caught two subtle shortcuts before 7B training: (a) **inline bank names** inside unmasked narratives, and (b) **chronological-stream date skew** (`2026` vs `2023` redaction syntax) when capping classes sequentially—fixed via exact year-matched reservoir sampling. After both fixes, the top-10 masked coefficients contain **zero bank names and zero year/date artifacts**:

| Class | Top-10 Unmasked Narrative TF-IDF Coefficients *(Bank Names Bolded)* | Top-10 `[INSTITUTION]`-Masked, Year-Matched Coefficients *(Clean Dispute Semantics)* |
|---|---|---|
| `approve` *(monetary relief)* | `00 (2.90)`, **`comenity (2.25)`**, `fees (1.99)`, `atm (1.94)`, `charged (1.82)`, `xxxx (1.78)`, `balance (1.75)`, **`coinbase (1.71)`**, `fee (1.71)`, `charges (1.69)` | `00 (2.76)`, `fees (1.99)`, `atm (1.89)`, `claims (1.81)`, `xxxx (1.79)`, `fee (1.77)`, `statement (1.76)`, `charged (1.68)`, `balance (1.65)`, `edd (1.59)` |
| `deny` *(explanation)* | **`cash app (3.18)`**, **`cashapp (2.30)`**, `app (1.51)`, **`barclays (1.36)`**, `denied (1.35)`, `scam (1.28)`, **`zelle (1.28)`**, **`usaa (1.26)`**, **`netspend (1.24)`**, `cash (1.22)` | `denied (1.32)`, `scam (1.19)`, `pending (1.18)`, `loan (1.03)`, `said institution (1.02)`, `capitol (1.02)`, `platform (1.00)`, `fund (0.96)`, `recipient (0.95)`, `rate (0.95)` |
| `escalate` *(non-monetary)* | `opened (3.14)`, **`paypal (2.38)`**, **`discover (2.28)`**, `application (2.19)`, `reporting (1.75)`, `inquiry (1.71)`, `hard (1.64)`, `points (1.63)`, **`venmo (1.62)`**, `causing (1.46)` | `opened (2.85)`, `application (2.18)`, `inquiry (1.69)`, `hard (1.67)`, `reporting (1.66)`, `points (1.57)`, `restriction (1.54)`, `frozen (1.44)`, `identity (1.40)`, `credit report (1.34)` |

#### 1. 10,000+ Year-Matched Balanced Real CFPB Corpus (`N = 10,200`, 5-Fold Stratified OOF CV, $\tau = 0.80$)
**Naive Majority-Class Reference (`approve` always):** Constant accuracy **`37.5%`** at every coverage; constant risk **`AURC = 0.6251`**.

| Model / Feature Ablation (`N = 10,200`) | Accuracy `[95% Boot CI]` | Macro-F1 `[95% Boot CI]` | `AURC` ($\downarrow$) | $\Delta\text{AURC}$ vs Naive (`0.6251`) | Sel. Acc @ `10% / 20%` Cov *(Naive = `37.5%`)* | Cov / Sel. Acc @ $\tau=0.8$ |
|---|---:|---:|---:|---:|---|---|
| `naive_majority_ref` (`approve`) | 0.3749 `[0.366, 0.384]` | 0.1818 `[0.178, 0.185]` | 0.6251 | `0.0000` | `37.5% / 37.5%` *(constant)* | `0.0%` / — |
| `rules_baseline` (deterministic) | 0.4496 `[0.440, 0.459]` | 0.4118 `[0.402, 0.422]` | 0.4850 | `-0.1401` | `62.3% / 57.3%` | `20.4% (2,076)` / `0.562` |
| **`tfidf_logreg_narrative_masked` (primary)** | **0.5228 `[0.513, 0.533]`** | **0.5213 `[0.512, 0.531]`** | **0.3678** | **`-0.2573`** | **`75.8% / 70.0%`** | `1.3% (128)` / `0.789` |
| `tfidf_logreg_metadata_no_company` | 0.5275 `[0.518, 0.537]` | 0.5253 `[0.516, 0.535]` | 0.3624 | `-0.2627` | `76.9% / 72.0%` | `0.8% (83)` / `0.699` |
| **`tfidf_logreg_combined_masked_no_company`** | **0.5477 `[0.538, 0.558]`** | **0.5459 `[0.536, 0.556]`** | **0.3400** | **`-0.2851`** | **`79.8% / 73.0%`** | `4.3% (436)` / `0.759` |
| *Unmasked Text:* `tfidf_logreg_narrative_only` | 0.5504 `[0.541, 0.560]` | 0.5481 `[0.538, 0.558]` | 0.3286 | `-0.2965` | `80.0% / 74.7%` | `2.5% (254)` / `0.847` |
| *Unmasked Combined:* `combined_no_company` | 0.5710 `[0.561, 0.580]` | 0.5687 `[0.559, 0.578]` | 0.3096 | `-0.3155` | `82.5% / 77.3%` | `5.8% (595)` / `0.798` |
| *Sensitivity:* `metadata_with_company` | 0.5828 `[0.573, 0.592]` | 0.5803 `[0.571, 0.590]` | 0.2673 | `-0.3578` | `90.0% / 82.2%` | `8.2% (834)` / `0.889` |
| *Sensitivity:* `combined_with_company` | 0.6034 `[0.594, 0.613]` | 0.6009 `[0.592, 0.610]` | 0.2524 | `-0.3727` | `88.9% / 83.8%` | `12.3% (1,251)` / `0.858` |

**Key Findings & Learning-Curve Effect (`N = 1,239 -> N = 10,200`):**
- **Scaling by `+10,000` unlocked genuine masked-narrative signal:** At `N = 1,239`, TF-IDF was data-starved after `[INSTITUTION]` masking (`narrative_masked = 0.4609 [0.433, 0.488]`, dropping `-6.86 pp` from unmasked `0.5295`). At **`N = 10,200`**, 95% CI half-widths tighten to **`±1.0 pp`**, `narrative_masked` rises **`+6.19 pp` to `0.5228 [0.513, 0.533]`** (`+7.32 pp [+0.060, +0.086]` over `rules_baseline`, ΔMacro-F1 = `+0.1095 [+0.097, +0.122]`, $p_{\text{Holm}} < 10^{-15}$), and the bank-name masking drop shrinks to **`-2.75 pp` (`0.5504 -> 0.5228`, `[-0.034, -0.021]`)**.
- **Combined masked single-issuer baseline:** `combined_masked_no_company` reaches **`0.5477`** (`Macro-F1 = 0.5459`, `AURC = 0.3400`, **`79.8% / 73.0%`** selective accuracy at `10% / 20%` coverage vs `37.5%` naive), beating `rules_baseline` by **`+9.81 pp [+0.085, +0.111]`** ($p_{\text{Holm}} < 10^{-15}$).
- **Company-identity shortcut quantified at scale:** Adding `company` metadata adds `+5.53 pp` (`[+0.047, +0.064]`) to metadata-only and `+3.25 pp` (`[+0.025, +0.039]`) to combined (`0.5710 -> 0.6034`).

#### 2. 10,000+ Natural Real-World CFPB Distribution (`N = 11,244`, Zero Subsampling, 5-Fold Stratified OOF CV)
True class prior: **`76.6%` `deny` (`8,614`) / `15.8%` `approve` (`1,776`) / `7.6%` `escalate` (`854`)**.  
**Naive Majority-Class Reference (`deny` always):** Constant accuracy **`76.6%`** at every coverage; constant risk **`AURC = 0.2339`**.

| Model (`N = 11,244` Natural Priors) | Accuracy `[95% Boot CI]` | Macro-F1 `[95% Boot CI]` | `AURC` ($\downarrow$) | $\Delta\text{AURC}$ vs Naive (`0.2339`) | Sel. Acc @ `10% / 20%` Cov *(Naive = `76.6%`)* | Cov / Sel. Acc @ $\tau=0.8$ |
|---|---:|---:|---:|---:|---|---|
| `naive_majority_ref` (`deny` always) | **0.7661 `[0.758, 0.774]`** | 0.2892 `[0.288, 0.291]` | **0.2339** | `0.0000` | **`76.6% / 76.6%`** *(constant)* | `0.0%` / — |
| `rules_baseline` (deterministic) | 0.6564 `[0.647, 0.665]` | 0.4129 `[0.401, 0.425]` | 0.5101 | `+0.2762` *(worse)* | `27.1% / 25.1%` | `20.4% (2,289)` / `0.248` |
| **`narrative_masked` *(unweighted)*** | **0.7663 `[0.758, 0.774]`** | 0.3210 `[0.314, 0.329]` | **0.1787** | **`-0.0552`** | **`85.2% / 85.4%`** | `46.4% (5,212)` / `0.822` |
| **`combined_masked_no_company` *(unweighted)*** | 0.7621 `[0.754, 0.770]` | 0.3605 `[0.350, 0.372]` | **0.1731** | **`-0.0608`** | **`87.2% / 86.1%`** | `49.6% (5,577)` / `0.827` |
| **`narrative_masked` *(class-balanced)*** | 0.5900 `[0.581, 0.599]` | **0.4298 `[0.419, 0.441]`** | 0.3518 | `+0.1179` *(worse)* | `67.5% / 68.5%` | `1.3% (151)` / `0.735` |
| **`combined_masked_no_company` *(class-bal.)*** | 0.5850 `[0.576, 0.594]` | **0.4429 `[0.433, 0.454]`** | 0.3624 | `+0.1285` *(worse)* | `67.3% / 67.7%` | `5.4% (606)` / `0.772` |
| *Unmasked:* `narrative_only` *(unweighted)* | 0.7705 `[0.763, 0.778]` | 0.3447 `[0.336, 0.354]` | 0.1425 | `-0.0914` | `93.8% / 90.7%` | `47.8% (5,374)` / `0.855` |
| *Unmasked:* `combined_no_company` *(class-bal.)* | 0.6142 `[0.605, 0.623]` | **0.4731 `[0.462, 0.484]`** | 0.2994 | `+0.0655` *(worse)* | `79.2% / 75.0%` | `9.7% (1,090)` / `0.859` |
| *Sensitivity:* `combined_with_company` *(unw.)* | 0.7691 `[0.762, 0.777]` | 0.4401 `[0.427, 0.454]` | **0.1094** | **`-0.1245`** | `98.8% / 95.9%` | `53.5% (6,012)` / `0.883` |
| *Sensitivity:* `combined_with_company` *(bal.)* | 0.6452 `[0.637, 0.654]` | **0.5145 `[0.503, 0.526]`** | 0.2163 | `-0.0176` *(small)* | `96.4% / 88.5%` | `23.5% (2,639)` / `0.902` |

- **Clear Calibration vs. Minority-Recall Tradeoff at `N = 11,244`:** Always predicting `deny` achieves `0.2339` constant risk (`76.6%` accuracy at every coverage). With `11,244` natural complaints, **unweighted masked models now meaningfully beat the naive majority reference**: `narrative_masked` lowers `AURC` by **`-0.0552`** (`0.1787`, **`85.2% / 85.4%`** at `10% / 20%` vs `76.6%` naive) and `combined_masked_no_company` lowers `AURC` by **`-0.0608`** (`0.1731`, **`87.2% / 86.1%`** at `10% / 20%`). Conversely, inverse-frequency `class_weight="balanced"` lifts `Macro-F1` to **`0.4429`** (`+15.4` F1 pts over naive `0.2892`) at the expense of miscalibrated confidence ranking (`AURC = 0.3624`, worse than naive `0.2339`). Both regimes are logged alongside the earlier `N = 1,498` split in [`cfpb_learnability_and_stats_report.json`](artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json).

---

### Study B: Undertrained CPU 0.5B Pilot (`N_eval = 45`) — Retrospective / Exploratory Diagnostics

> **Statistical Power & Undertraining Notice:**  
> This initial CPU pilot (`Qwen/Qwen2.5-0.5B-Instruct`, LoRA `r=8, alpha=16`, `24` steps × effective batch `2` = **`48` examples = `0.16` epochs** of `D_train = 292`, evaluated on `N_eval = 45`) has **only 20.6% power to detect a 10 pp effect** (needs `N = 400` for 80% power) and **50.8% power for a 20 pp effect** (needs `N = 99`). At `N = 45` and $p \approx 0.35$, binomial $\text{SE} \approx 0.071$ (95% CI width $\approx \pm 0.14$). **"Not significant" here means underpowered / inconclusive—NOT evidence of no effect**, and `< 1` epoch on 0.5B does **not** test the full multi-epoch QLoRA hypothesis. All comparisons below are **retrospective / exploratory** (no comparison in this pilot is claimed as prespecified).

| Condition (`N_eval = 45`, Same Split `D_train = 292`) | Accuracy `[95% Test Boot CI]` | Macro-F1 `[95% Test Boot CI]` | Coverage @ $\tau=0.8$ | Sel. Acc @ $\tau=0.8$ |
|---|---:|---:|---:|---:|
| `tfidf_logreg_combined_no_company` *(single-issuer)* | 0.4889 `[0.333, 0.622]` | 0.4860 `[0.337, 0.618]` | 0.0% (`0`) | — |
| `tfidf_logreg_combined_with_company` *(sensitivity)* | 0.5333 `[0.378, 0.667]` | 0.5260 `[0.373, 0.662]` | 15.6% (`7`) | 0.8571 |
| `rules_baseline` (deterministic) | 0.4444 `[0.311, 0.578]` | 0.3952 `[0.262, 0.524]` | 26.7% (`12`) | 0.6667 |
| `base_untuned` (zero-shot 0.5B) | 0.3556 `[0.200, 0.511]` | 0.2815 `[0.166, 0.382]` | 77.8% (`35`) | 0.3714 |
| `base_prompted_fewshot` (3-shot 0.5B) | 0.3333 `[0.200, 0.467]` | 0.1667 `[0.111, 0.212]` | 100.0% (`45`) | 0.3333 |
| `tuned_lora` — Seed `42` | 0.3333 `[0.200, 0.467]` | 0.1667 `[0.111, 0.212]` | 100.0% (`45`) | 0.3333 |
| `tuned_lora` — Seed `1337` | 0.3333 `[0.200, 0.467]` | 0.1667 `[0.111, 0.212]` | 100.0% (`45`) | 0.3333 |
| `tuned_lora` — Seed `2026` | 0.3778 `[0.244, 0.511]` | 0.2901 `[0.179, 0.389]` | 26.7% (`12`) | 0.4167 |

**Separated Training-Seed Stability (0.5B Pilot, `k = 3` seeds — per-seed values reported directly, never unbounded CIs outside `[0, 1]`):**
- `train_loss`: `[0.8567, 0.7896, 0.8613]` (mean `0.8359`, SD `0.0401`) | `val_loss`: `[0.3382, 0.3260, 0.3447]` (mean `0.3363`, SD `0.0095`)
- `accuracy`: `[0.3333, 0.3333, 0.3778]` (mean `0.3481`, SD `0.0257`) | `macro_f1`: `[0.1667, 0.1667, 0.2901]` (mean `0.2078`, SD `0.0712`)
- `escalation_rho`: `[0.0000, 0.0000, 0.7333]` (bimodal across seeds due to mode collapse in 2/3 seeds)

**Retrospective / Exploratory Paired Comparisons (`N = 45`, Paired Bootstrap 95% CIs + Holm-Bonferroni Adjusted McNemar):**

| Exploratory Comparison (`N = 45`) | $\Delta$ Acc `[95% Paired Boot CI]` | $\Delta$ F1 `[95% Paired Boot CI]` | Exact 2-Sided $p$ | Holm-Adj $p$ | Interpretation |
|---|---:|---:|---:|---:|---|
| `tuned (seed=42)` vs `base_untuned` | `-0.0222 [-0.178, +0.111]` | `-0.1148 [-0.215, -0.007]` | `1.0000` | `1.0000` | Underpowered / inconclusive (`0.16` epochs) |
| `tuned (seed=2026)` vs `base_untuned` | `+0.0222 [-0.200, +0.244]` | `+0.0086 [-0.142, +0.160]` | `1.0000` | `1.0000` | Underpowered / inconclusive (`0.16` epochs) |
| `tfidf_no_company` vs `tuned (seed=42)` | `+0.1556 [-0.022, +0.333]` | `+0.3193 [+0.158, +0.462]` | `0.1671` | `1.0000` | Accuracy CI crosses 0 at `N=45` (not significant) |
| `tfidf_with_company` vs `tuned (seed=42)` | `+0.2000 [+0.022, +0.378]` | `+0.3593 [+0.205, +0.504]` | `0.0490` | `0.3923` | Not significant after Holm at `N=45` |

---

### Pre-Registered 7B GPU Analysis Plan & Go/No-Go Bar (**Amendment v1.2 — Pre-Run 10,000+ Scale-Up**)

To guarantee genuine pre-specification before running the full 7B GPU benchmark, the exact analysis plan—including frozen `D_eval` SHA-256 hashes (**`N = 2,041`** year-matched balanced from `10,200` + **`N = 2,250`** natural from `11,244`, giving `>99.9%` McNemar power for a 10 pp effect and `>90%` for 4 pp), `company`-excluded and `[INSTITUTION]`-masked narrative feature policy, **single primary confirmatory hypothesis (`tuned_qlora_7b seed=42` vs `tfidf_logreg_narrative_masked` on `D_eval = 2,041`, exact two-sided McNemar at $\alpha = 0.05$ + paired bootstrap 95% CIs)**, exploratory Holm-Bonferroni family (`combined_masked_no_company`, `base_untuned_7b`, unmasked `narrative_only`, `rules_baseline`, `few-shot`, remaining seeds), and **4-part Go/No-Go success bar** (must beat `tfidf_logreg_narrative_masked` [`0.5228`] statistically and lower `AURC` below `combined_masked_no_company` [`0.3400`], clear `base_untuned_7b`, avoid mode collapse across all 3 seeds, and beat both naive majority `AURC = 0.2339` and unweighted `combined_masked_no_company` `AURC = 0.1731` on natural `D_eval = 2,250`)—is locked in git prior to 7B execution at **[`docs/PRE_REGISTRATION_7B_PLAN.md`](docs/PRE_REGISTRATION_7B_PLAN.md)**.

### Methodological Limitations & Diagnostic Lessons

1. **Label Validity Proxy:** Mapping CFPB `"Closed with non-monetary relief"` to `escalate` is a proxy for non-monetary specialist remediation (e.g., credit bureau corrections or account adjustments), not an exact ground-truth human-in-the-loop compliance audit label. Furthermore, CFPB outcomes are company-reported closure categories rather than adjudicated legal determinations.
2. **Subsampling vs. Real-World Class Priors:** Balanced subsampling (`1:1:1`) is useful for equal-class diagnostics, but raw accuracy on a balanced subset does **not** transfer to production where `"Closed with explanation"` accounts for **79.1%** of real closures. Both balanced and natural-distribution evaluations (with Macro-F1, Balanced Accuracy, and Risk-Coverage `AURC`) are therefore reported side-by-side.
3. **Undertraining & Objective Flaws Fixed for Full 7B/8B GPU Execution:** The 0.5B CPU pilot trained for only `0.16` epochs (`24` steps) on 30-token boilerplate targets with hardcoded `confidence: 0.90`, causing template-dilution mode collapse and spurious $\rho \to 0$ confidence gaming. `scripts/run_cfpb_benchmark.py` and Step 5 of [`notebooks/qlora_domain_induction_colab.ipynb`](notebooks/qlora_domain_induction_colab.ipynb) now fix all three issues by default:
   - **Full multi-epoch training** (`--max-steps -1 --num-epochs 3` on `N = 1,239–1,500`, `D_eval >= 249`), with an automatic `undertrained_warning` flag whenever `< 1.0` epoch is run.
   - **Concise verdict-first targets** (`verdict: <cls>`) eliminating 30-token boilerplate dilution.
   - **Calibrated token log-probability confidence** (`softmax` over `{approve, deny, escalate}` logits after `verdict: `) so $v_{\text{ver}}$'s $\tau$ gate cannot be gamed by memorized text.
   - **`company`-excluded prompts by default** + included `TF-IDF + LogReg` ceiling and optional frontier LLM zero-shot ceiling (`--provider groq` / Llama-3.3-70B) on the exact same SHA-256 locked split.

---

## Real PEFT / QLoRA Training & Local Serving Guide (Zero Mock)

### 1. Install Dependencies
```bash
# Core application + test suite
uv sync --group dev

# Option A — CUDA 16-24GB GPU stack (4-bit NF4 QLoRA via bitsandbytes)
uv sync --extra qlora

# Option B — CPU-only laptop stack (lean ~120MB CPU PyTorch + PEFT/TRL, no CUDA bloat)
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch transformers peft trl datasets accelerate safetensors
```

### 2. Run the Full Verification & Test Suite (37 Tests)
```bash
uv run pytest -v
```

### 3. Run the Fast 5-Fold CV CFPB Learnability Study (10,000+ Year-Matched Balanced & Natural Priors)
```bash
# Stream 11,500 year-matched balanced + 11,500 natural real CFPB complaints and run 5-fold CV + exact Multinomial bootstrap CIs + Holm-Bonferroni McNemar
uv run python -m scripts.run_cfpb_learnability_study --fetch-11500
```

### 4. Train a Real PEFT LoRA Adapter Locally (CPU) or Full 7B/8B 4-bit NF4 QLoRA (GPU)

#### A. Real CFPB Multi-Seed LLM Benchmark (Calibrated Log-Prob Confidence & Concise Targets)
```bash
# Step 1: Stream real CFPB complaints (CC0) & create SHA-256 hash-locked splits
# (Add --natural-distribution to preserve true 79%/14%/7% CFPB priors)
uv run python -m scripts.run_cfpb_benchmark --fetch-only --per-class-limit 500

# Step 2 (16-24GB GPU / Colab — Qwen2.5-7B-Instruct 4-bit NF4, 3 full epochs, 3 seeds, calibrated log-prob confidence):
uv run python -m scripts.run_cfpb_benchmark --per-class-limit 500 --base-model qwen25_7b --seeds 42 1337 2026 --max-steps -1 --num-epochs 3 --promote-best

# Step 2 (CPU laptop — Qwen2.5-0.5B-Instruct, 1+ full epochs, concise targets, promotes best adapter to artifacts/active_adapter/):
uv run python -m scripts.run_cfpb_benchmark --base-model qwen25_05b --seeds 42 1337 2026 --max-steps -1 --num-epochs 1 --promote-best
```

#### B. Algorithm 1 on PostgreSQL / SQLite `dispute_history`
```bash
# Extract dispute_history -> hash-logged splits
uv run python -m scripts.extract_sft_data --seed-demo-if-empty

# Real CPU PEFT LoRA training (Qwen2.5-0.5B-Instruct; auto-promotes to artifacts/active_adapter/)
uv run python -m scripts.train_qlora --execute-cpu --base-model qwen25_05b --max-trials 1 --max-steps 24 --seed-demo-if-empty

# Real 4-bit NF4 QLoRA GPU training on 16-24GB VRAM (Colab T4/L4 / A10G / RTX 4090)
uv run python -m scripts.train_qlora --execute-gpu --base-model qwen25_7b --max-trials 6

# CPU dry-run protocol check (never fabricates losses)
uv run python -m scripts.train_qlora --max-trials 6
```

### 4. Serve Real Trained Weights Locally (Replaces Groq Automatically)
Whenever `artifacts/active_adapter/adapter_config.json` exists (auto-populated by `--promote-best` or Algorithm 1), `lora_server.py` automatically starts in **`backend=peft`** mode and loads the trained adapter weights (loading base weights offline from `artifacts/hf_cache/hub` if cached):

```bash
# Terminal 1 — Local Hot-Swappable PEFT LoRA Server (auto-detects artifacts/active_adapter/)
uv run uvicorn src.serving.lora_server:lora_app --host 127.0.0.1 --port 8001

# Terminal 2 — Regulatory Human Reviewer Dashboard (defaults to AUDITOR_PROVIDER=qlora_local)
uv run uvicorn src.api.dashboard_api:app --host 127.0.0.1 --port 8000
```

Verify live PEFT status:
- `GET http://127.0.0.1:8001/health` → confirms `"backend": "peft"` and `"trained_adapter_loaded": true`.
- `GET http://127.0.0.1:8000/api/model-status` → displays live provider (`qlora_local`), discovered adapter manifest, and LoRA server health in the Dashboard UI (`http://127.0.0.1:8000`).
- Alternatively, run the trained adapter **directly in-process** with no second server by setting `AUDITOR_PROVIDER=qlora_peft` in `.env` (or passing `--provider qlora_peft` to `main.py`).

### 5. Running the Trained 7B/8B Model on a CPU-Only Laptop (Colab GPU → GGUF / Ollama)
Open [`notebooks/qlora_domain_induction_colab.ipynb`](notebooks/qlora_domain_induction_colab.ipynb) on a free Google Colab T4/L4 GPU:
1. Run **Steps 1–3** (or **Step 5** for the 1,500-complaint 3-seed real CFPB benchmark) to train the 4-bit NF4 QLoRA adapter on `Qwen/Qwen2.5-7B-Instruct` or `meta-llama/Llama-3.1-8B-Instruct` and export `active_adapter.zip`.
2. Run **Step 4** to merge the LoRA weights into the base model, quantize to **GGUF `Q4_K_M`** (~4.5 GB), and generate an **Ollama `Modelfile`**.
3. On your CPU laptop, register the model with Ollama (`ollama create sentinel-auditor-7b -f Modelfile`) and point `.env` at Ollama's OpenAI-compatible endpoint with zero code changes:
   ```env
   AUDITOR_PROVIDER=qlora_local
   QLORA_BASE_URL=http://127.0.0.1:11434/v1
   QLORA_ADAPTER_NAME=sentinel-auditor-7b
   ```

---

## PostgreSQL Production Setup

Apply [`sql/schema.sql`](sql/schema.sql) to your PostgreSQL instance and copy `.env.example` to `.env`:
```bash
psql "$DATABASE_URL" -f sql/schema.sql
```
Configure `DATABASE_URL`, `STRIPE_SECRET_KEY`, `SHIPPO_API_KEY`, `RESEND_API_KEY`, and `HITL_AMOUNT_THRESHOLD_USD`. Groq (`GROQ_API_KEY`) is **not required** for production serving—it is only needed if you run Section VIII paired baseline evaluation (`uv run python -m scripts.run_evaluation --mode live`).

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
