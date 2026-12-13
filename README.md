# QLoRA Domain Induction — Boundary-Constrained Agentic Chargeback Resolution (Sentinel Recover v2)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-36%20passed-2ea44f)](tests/)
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

### 6. Statistical Rigor: Feature-Leakage Audit, TF-IDF+LogReg Baselines, Paired Bootstrap CIs, Risk-Coverage Curves & Pre-Registered 7B Plan (`src/evaluation/cfpb_baselines.py`, `scripts/run_cfpb_learnability_study.py`, `docs/PRE_REGISTRATION_7B_PLAN.md`)
- **Why we used it:** A fine-tuned LLM only matters relative to strong classical and prompted baselines (`TF-IDF + Logistic Regression`, deterministic rules, untuned zero-shot, few-shot), with strict metadata-leakage auditing (including testing `company` identity IN vs. OUT), **test-set sampling uncertainty** (5,000-resample percentile & paired-difference bootstrap 95% CIs strictly bounded in `[0, 1]`) separated cleanly from **training-seed instability** (per-seed values), **risk-coverage curves (`AURC`)** pairing selective accuracy with coverage, **Holm-Bonferroni FWER correction** across exploratory comparisons, and a **commit-timestamped pre-registration plan** committed *before* running the 7B GPU experiment.
- **How it impacted the project:** Auditing `company` identity caught a `+12.19 pp` cross-bank shortcut (`0.4536 -> 0.5755`) and showed that in the realistic single-institution setting (`company` excluded), **consumer narratives carry the primary modest learnable signal** (`0.5295` acc / `0.5101` Macro-F1 / `AURC = 0.3678` on balanced `N = 1,239`, beating `rules_baseline` by `+8.39 pp`, paired boot CI `[+0.044, +0.122]`, $p_{\text{Holm}} = 1.3 \times 10^{-4}$; and achieving `AURC = 0.1909` with `84.3%` selective accuracy at `20%` coverage on natural `N = 1,498`). Simultaneously, power analysis on the undertrained `N = 45` (`0.16`-epoch) 0.5B pilot exposed template dilution and hardcoded confidence gaming—leading directly to our upgraded **concise-target + calibrated verdict log-prob + full-epoch** GPU pipeline and pre-registered 7B go/no-go bar.
- **Situation without it:** Cross-bank `company` identity shortcuts would masquerade as narrative understanding, selective accuracy at low coverage (`17%`) would look inflated without a risk-coverage curve, underpowered `N = 45` checks would be misread as "no effect", and post-hoc seed selection would invalidate confirmatory claims.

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
| **Formal & Integration Tests** | `tests/` | 36 automated tests covering Lemma 1, Theorem 1, Proposition 1, HITL pause/resume, SHA-256 tamper detection, QLoRA default substitution, auto-discovery, zero-leakage CFPB splits, error bars, and McNemar statistics |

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
- **Three Hash-Locked Real CFPB Corpora:**
  1. **Balanced Pilot Corpus (`N = 450`):** `150` per class (`D_train = 292`, `D_val = 67`, `D_eval = 91`, SHA-256 `d59f61cae0872376bebe46f92b2b9f9a31af57e6fd4f86bb9f0b06995161a49c`) — [`artifacts/cfpb_splits/cfpb_split_manifest.json`](artifacts/cfpb_splits/cfpb_split_manifest.json).
  2. **Expanded Balanced Corpus (`N = 1,239` after TF-IDF dedup):** `500` approve / `500` deny / `239` escalate (`D_train = 805`, `D_val = 185`, `D_eval = 249`) — [`artifacts/cfpb_splits_1500_balanced/cfpb_split_manifest.json`](artifacts/cfpb_splits_1500_balanced/cfpb_split_manifest.json).
  3. **Natural Real-World Distribution Corpus (`N = 1,498`, zero subsampling):** **`1,185` deny (79.1%) / `216` approve (14.4%) / `97` escalate (6.5%)** — [`artifacts/cfpb_splits_1500_natural/cfpb_split_manifest.json`](artifacts/cfpb_splits_1500_natural/cfpb_split_manifest.json).

---

### Feature Leakage Audit & Company-Identity Policy

All post-submission / outcome-consequence columns are **strictly excluded** from every prompt, rule, and classical feature matrix. In addition, we explicitly audited `company` identity (IN vs. OUT) because a single-institution auditor model would not normally use rival bank names as predictive features:

| Category | Exact CFPB Columns | Included in Primary Single-Issuer Setting? |
|---|---|---|
| **Consumer Narrative** | `consumer_complaint_narrative` (scrubbed `XXXX`, capped at 420 chars) | **Yes** |
| **Legitimate Pre-Submission Intake Fields** | `product`, `sub_product`, `issue`, `sub_issue`, `state`, `submitted_via`, `tags` | **Yes** |
| **Institution Identity (Sensitivity Check Only)** | `company` | **No** *(excluded by default; reported separately below to quantify cross-bank policy shortcut)* |
| **Post-Submission / Outcome Consequences** | `company_response_to_consumer`, `company_response`, `company_public_response`, `timely_response`, `consumer_disputed`, `date_sent_to_company` | **Never** *(strictly excluded; verified by unit test)* |

---

### Study A: Learnability, Company-Identity Audit & Risk-Coverage Study (5-Fold Stratified CV, Retrospective / Exploratory)

Before investing GPU hours in 7B/8B fine-tuning, we evaluate **TF-IDF + L2 Logistic Regression** across five feature ablations to test whether company-reported CFPB closure categories carry learnable signal in the text vs. intake metadata.  
Full machine-readable report: [`artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json`](artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json)

> **Statistical Method Notes:**  
> - All comparisons in Study A and Study B are **retrospective / exploratory** (analyzed before pre-registering the 7B GPU protocol in [`docs/PRE_REGISTRATION_7B_PLAN.md`](docs/PRE_REGISTRATION_7B_PLAN.md)) and use **Holm-Bonferroni FWER adjustment** alongside **5,000-resample paired bootstrap 95% CIs on differences ($\Delta\text{Acc}$, $\Delta\text{Macro-F1}$)**.  
> - **Pooled OOF Caveat:** Pooling 5-fold out-of-fold predictions for McNemar and paired bootstrap shares training data across folds, which can make pooled $p$-values slightly optimistic relative to independent splits; per-fold accuracies and Macro-F1s are logged in the JSON report alongside pooled numbers.

#### 1. Expanded Balanced Real CFPB Corpus (`N = 1,239`, 5-Fold Stratified OOF CV, $\tau = 0.80$)

| Model / Feature Ablation | Accuracy `[95% Boot CI]` | Macro-F1 `[95% Boot CI]` | Coverage @ $\tau=0.8$ | Sel. Acc @ $\tau=0.8$ | Risk-Coverage `AURC` ($\downarrow$) | Sel. Acc @ `10% / 20% / 50%` Cov |
|---|---:|---:|---:|---:|---:|---|
| `majority_class` (`approve`) | 0.4036 `[0.376, 0.431]` | 0.1917 `[0.182, 0.201]` | 0.0% (`0`) | — | 0.5897 | `35.5% / 39.1% / 41.1%` |
| `rules_baseline` (deterministic) | 0.4455 `[0.419, 0.475]` | 0.3653 `[0.337, 0.395]` | 22.3% (`276`) | 0.5362 | 0.5117 | `58.9% / 54.8% / 47.6%` |
| `tfidf_logreg_metadata_no_company` | 0.4536 `[0.426, 0.482]` | 0.4437 `[0.416, 0.472]` | 0.6% (`8`) | 0.7500 | 0.4894 | `57.3% / 55.2% / 48.6%` |
| **`tfidf_logreg_narrative_only` (text only)** | **0.5295 `[0.503, 0.558]`** | **0.5101 `[0.482, 0.539]`** | 0.1% (`1`) | 1.0000 | **0.3678** | **`75.8% / 75.0% / 62.1%`** |
| **`tfidf_logreg_combined_no_company`** | **0.5222 `[0.495, 0.550]`** | **0.5100 `[0.481, 0.539]`** | 3.5% (`43`) | 0.7442 | 0.3932 | `69.4% / 66.5% / 60.0%` |
| *Sensitivity:* `metadata_with_company` | 0.5755 `[0.548, 0.603]` | 0.5622 `[0.533, 0.590]` | 14.9% (`185`) | 0.8324 | 0.2796 | `84.7% / 79.0% / 71.0%` |
| *Sensitivity:* `combined_with_company` | 0.5924 `[0.566, 0.620]` | 0.5778 `[0.549, 0.606]` | 17.1% (`212`) | 0.8396 | 0.2641 | `87.9% / 81.5% / 73.4%` |

**Key Paired Difference Findings (`N = 1,239`, Exploratory with Holm-Bonferroni & Paired Bootstrap 95% CIs):**
- **Company-identity audit resolved the metadata red flag:** Adding `company` to metadata alone accounts for **`+12.19 pp`** (`95% paired boot CI [+0.094, +0.149]`, $p_{\text{Holm}} < 10^{-10}$), reflecting cross-bank closure-rate differences rather than post-submission leakage. Once `company` is excluded for single-institution realism, `metadata_no_company` (`0.4536`) is indistinguishable from `rules_baseline` (`0.4455`, $\Delta\text{Acc} = +0.0081$ `[-0.032, +0.049]`, $p_{\text{Holm}} = 1.0$).
- **Narratives carry the primary learnable signal in the single-issuer setting:** `narrative_only` (`0.5295`) outperforms `rules_baseline` by **`+8.39 pp`** (`paired boot CI [+0.044, +0.122]`, $\Delta\text{F1} = +0.1448$ `[+0.105, +0.182]`, $p_{\text{Holm}} = 1.3 \times 10^{-4}$), and `combined_no_company` outperforms `metadata_no_company` by **`+6.86 pp`** (`[+0.046, +0.090]`, $p_{\text{Holm}} < 10^{-8}$). This **indicates modest but genuine text learnability** (`0.53` vs `0.333` balanced chance), justifying the 7B QLoRA GPU run.
- **Borderline sensitivity note (`with_company`):** When `company` is included, `combined_with_company` edges out `metadata_with_company` by a **small effect** of `+1.69 pp` (`paired boot CI [+0.002, +0.032]`, $\Delta\text{F1} = +0.0156$ `[-0.0003, +0.031]`, raw $p = 0.0417$, **$p_{\text{Holm}} = 0.1252$ across the 9-test family**).
- **Coverage context:** At $\tau = 0.80$, `combined_with_company` auto-resolves only **17.1% (`212 / 1,239`)** of cases (`84.0%` selective accuracy). Across the full risk-coverage curve, `narrative_only` achieves **`75.0%` selective accuracy at `20%` coverage** and **`62.1%` at `50%` coverage** (`AURC = 0.3678` vs `0.5117` for rules).

#### 2. Natural Real-World CFPB Distribution (`N = 1,498`, Zero Subsampling, 5-Fold Stratified OOF CV)
True class prior: **`79.1%` `deny` (`1,185`) / `14.4%` `approve` (`216`) / `6.5%` `escalate` (`97`)**.

| Model (Natural Priors, `class_weight="balanced"` unless noted) | Accuracy `[95% Boot CI]` | Balanced Acc `[95% Boot CI]` | Macro-F1 `[95% Boot CI]` | Coverage @ $\tau=0.8$ | Sel. Acc @ $\tau=0.8$ | `AURC` ($\downarrow$) | Sel. Acc @ `10% / 20% / 50%` Cov |
|---|---:|---:|---:|---:|---:|---:|---|
| `majority_class` (`deny` always) | **0.7911 `[0.770, 0.812]`** | 0.3333 `[0.333, 0.333]` | 0.2944 `[0.290, 0.299]` | 0.0% (`0`) | — | 0.2151 | `76.0% / 79.3% / 78.5%` |
| `rules_baseline` (deterministic) | 0.6602 `[0.635, 0.685]` | 0.3804 `[0.353, 0.409]` | 0.3790 `[0.349, 0.410]` | 20.1% (`301`) | 0.2027 | 0.5257 | `22.0% / 21.0% / 53.7%` |
| `tfidf_logreg_metadata_no_company` | 0.4399 `[0.416, 0.465]` | 0.4220 `[0.386, 0.460]` | 0.3481 `[0.323, 0.374]` | 6.5% (`98`) | 0.6531 | 0.5223 | `53.3% / 52.3% / 46.3%` |
| **`tfidf_logreg_narrative_only`** | **0.7083 `[0.686, 0.731]`** | 0.4164 `[0.387, 0.449]` | 0.4192 `[0.388, 0.452]` | 0.6% (`9`) | 1.0000 | **0.1909** | **`91.3% / 84.3% / 81.4%`** |
| **`tfidf_logreg_combined_no_company`** | 0.6429 `[0.619, 0.668]` | 0.4718 `[0.432, 0.511]` | **0.4377 `[0.407, 0.470]`** | 12.1% (`181`) | 0.7956 | 0.2798 | `78.0% / 75.3% / 70.6%` |
| *Sensitivity:* `combined_with_company` | 0.6662 `[0.643, 0.690]` | **0.5142 `[0.474, 0.555]`** | **0.4744 `[0.441, 0.507]`** | 28.3% (`424`) | 0.8797 | 0.1994 | `95.3% / 89.3% / 78.2%` |
| *Unweighted:* `combined_with_company` | 0.7817 `[0.760, 0.802]` | 0.3799 `[0.358, 0.404]` | 0.3875 `[0.352, 0.424]` | 60.9% (`912`) | 0.8542 | 0.1682 | `94.0% / 91.7% / 86.2%` |

- Under true real-world skew without `company`, `narrative_only` achieves the **lowest single-issuer `AURC` (`0.1909`)**, delivering **`91.3%` selective accuracy at `10%` coverage** and **`84.3%` at `20%` coverage**, while `combined_no_company` lifts Macro-F1 by **`+14.3` F1 points over majority class** (`paired boot CI [+0.111, +0.177]`, $p_{\text{Holm}} < 10^{-10}$) and **`+8.97` F1 points over `metadata_no_company`** (`[+0.065, +0.114]`, $p_{\text{Holm}} < 10^{-10}$).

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

### Pre-Registered 7B GPU Analysis Plan & Go/No-Go Bar

To guarantee genuine pre-specification before running the full 7B GPU benchmark, the exact analysis plan—including frozen `D_eval` SHA-256 hashes (`N = 249` balanced + `N = 301` natural), `company`-excluded single-institution feature policy, **single primary confirmatory hypothesis** (`tuned_qlora_7b seed=42` vs `base_untuned_7b` via exact two-sided McNemar at $\alpha = 0.05$ + paired bootstrap 95% CIs), exploratory Holm-Bonferroni family, and **4-part Go/No-Go success bar** (must beat `base_untuned_7b` statistically, beat `tfidf_logreg_narrative_only` / `combined_no_company` on `D_eval` & Risk-Coverage `AURC`, avoid mode collapse across all 3 seeds, and transfer to natural priors)—is locked in git prior to 7B execution at **[`docs/PRE_REGISTRATION_7B_PLAN.md`](docs/PRE_REGISTRATION_7B_PLAN.md)**.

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

### 2. Run the Full Verification & Test Suite (36 Tests)
```bash
uv run pytest -v
```

### 3. Run the Fast 5-Fold CV CFPB Learnability Study (TF-IDF + LogReg, Natural & Balanced Priors)
```bash
# Stream 1,500 balanced + 1,500 natural real CFPB complaints and run 5-fold CV + bootstrap CIs + Holm-Bonferroni McNemar
uv run python -m scripts.run_cfpb_learnability_study --fetch-1500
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
