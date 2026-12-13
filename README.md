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

### 6. Multi-Seed Statistical Rigor: Baselines, Error Bars & Paired McNemar's Tests (`src/evaluation/cfpb_baselines.py`, `scripts/run_cfpb_benchmark.py`, `src/evaluation/stats.py`)
- **Why we used it:** A tuned model only matters **relative to strong baselines** (deterministic rules, untuned zero-shot base, few-shot prompted base), evaluated across multiple random seeds with variance bounds and paired hypothesis testing on identical held-out cases.
- **How it impacted the project:** Built a resumable, stage-cached 4-condition benchmark (`rules_baseline`, `base_untuned`, `base_prompted_fewshot`, and `tuned_lora` across $\ge 3$ independent seeds `42, 1337, 2026`), reporting mean ± std, 95% Student-$t$ confidence intervals, macro-F1, selective accuracy, and exact paired McNemar's tests for both verdict correctness and escalation rate $\rho$. Crucially, this rigor **exposed two genuine scientific failure modes** on 0.5B CPU runs (template-token dilution causing mode collapse despite `val_loss` dropping to `0.336`, and hardcoded SFT confidence `0.90` gaming the $\tau$ gate)—preventing misleading claims and giving a clear roadmap for calibrated log-prob confidence and 7B/8B GPU training.
- **Situation without it:** A single lucky seed or a dropping validation loss curve would look like a breakthrough on paper while silently failing to beat a 20-line deterministic rules baseline in production.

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
- **Privacy & Methodological Caveats:** Consumer narratives are pre-scrubbed of PII (`XXXX` redactions) by the CFPB; no consumer re-identification is attempted. Closure outcomes reflect company-reported resolution categories rather than adjudicated legal findings.
- **Products Included:** `Credit card`, `Credit card or prepaid card`, `Checking or savings account`, and `Money transfer, virtual currency, or money service` (strictly filtered for real consumer narratives $\ge 80$ characters).
- **Real Outcome Mapping (Strictly Stripped from Inputs):**
  - `approve` $\leftarrow$ `"Closed with monetary relief"` (financial refund / monetary restitution)
  - `deny` $\leftarrow$ `"Closed with explanation"` (company defended/explained without financial relief)
  - `escalate` $\leftarrow$ `"Closed with non-monetary relief"` (specialist non-monetary remediation, e.g., credit bureau or account correction)
- **Zero-Leakage & Hash-Locked Splits** ([`artifacts/cfpb_splits/cfpb_split_manifest.json`](artifacts/cfpb_splits/cfpb_split_manifest.json)):
  - **450 unique real complaints** after TF-IDF near-duplicate filtering (`clusters_formed = 450`, `0` duplicates).
  - Stratified split: `D_train = 292` (`98` approve / `97` deny / `97` escalate), `D_val = 67` (`22 / 22 / 23`), `D_eval = 91` (`30 / 31 / 30`).
  - Held-out `D_eval` pre-training SHA-256 lock: `d59f61cae0872376bebe46f92b2b9f9a31af57e6fd4f86bb9f0b06995161a49c`.

### Measured 3-Seed Results on Real CFPB Held-Out Data (`Qwen/Qwen2.5-0.5B-Instruct`, CPU)

Full machine-readable report: [`artifacts/cfpb_benchmark/cfpb_benchmark_report.json`](artifacts/cfpb_benchmark/cfpb_benchmark_report.json)  
Setup: `Qwen/Qwen2.5-0.5B-Instruct` on CPU (`torch==2.15.0+cpu`, `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`), LoRA `r=8`, `alpha=16`, `target_modules=[q_proj, k_proj, v_proj, o_proj]` (`0.2264%` trainable params = `1,118,208` / `494M`), `lr=3e-4`, `completion_only_loss=True`, `24` optimizer steps/seed, **3 independent random seeds (`42, 1337, 2026`)**, evaluated on balanced `N_eval = 45` real held-out CFPB disputes (`15` per class; random chance = `0.3333`), $\tau = 0.80$.

| Condition | Accuracy | Macro-F1 | Strict `valid(σ)` | Escalation $\rho$ | Selective Acc (Auto) | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`rules_baseline`** (deterministic, no LLM) | **0.4444** | **0.3952** | 1.000 | 0.7333 | **0.6667** (12 cases) | 0.1 ms |
| **`base_untuned`** (zero-shot 0.5B) | 0.3556 | 0.2815 | 1.000 | 0.2222 | 0.3714 (35 cases) | 9,026 ms |
| **`base_prompted_fewshot`** (3-shot from `D_train`) | 0.3333 | 0.1667 | 1.000 | 0.0000 | 0.3333 (45 cases) | 16,756 ms |
| **`tuned_lora` (3-seed mean ± std)** | **0.3481 ± 0.0257** *(95% CI ± 0.0638)* | **0.2078 ± 0.0712** *(95% CI ± 0.1770)* | **1.000 ± 0.000** | **0.2444 ± 0.4234** *(95% CI ± 1.0517)* | 0.3611 | 12,541 ± 1,600 ms |
| **`tuned_lora` (3-seed majority vote)** | 0.3333 | 0.1667 | 1.000 | 0.0000 | 0.3333 (45 cases) | — |

**Per-Seed Breakdown (`tuned_lora`):**

| Seed | `train_loss` | `val_loss` | Accuracy | Macro-F1 | Escalation $\rho$ | Predicted Class Distribution |
|---:|---:|---:|---:|---:|---:|---|
| `42` | `0.8567` | `0.3382` | `0.3333` | `0.1667` | `0.0000` | `deny: 45` |
| `1337` | `0.7896` | `0.3260` | `0.3333` | `0.1667` | `0.0000` | `deny: 45` |
| `2026` | `0.8613` | `0.3447` | `0.3778` | `0.2901` | `0.7333` | `escalate: 33, deny: 12` |
| **Mean ± Std (95% CI)** | **0.8359 ± 0.0401** *(±0.0997)* | **0.3363 ± 0.0095** *(±0.0236)* | **0.3481 ± 0.0257** *(±0.0638)* | **0.2078 ± 0.0712** *(±0.1770)* | **0.2444 ± 0.4234** *(±1.0517)* | — |

**Paired McNemar's Tests (`N = 45`, $\alpha = 0.05$):**

| Comparison (Treatment vs. Baseline) | Metric | $\Delta$ | Discordant Pairs ($b$ vs $c$) | Exact 2-Sided $p$ | 1-Sided $p$ | Significant? |
|---|---|---:|---:|---:|---:|---|
| `tuned_lora` (majority vote) vs `base_untuned` | Verdict Accuracy | `-0.0222` | fixed `5` / broke `6` | `1.0000` | `0.7256` | **No** |
| `tuned_lora` (majority vote) vs `base_fewshot` | Verdict Accuracy | `0.0000` | fixed `0` / broke `0` | `1.0000` | `1.0000` | **No** |
| `tuned_lora` (majority vote) vs `rules_baseline` | Verdict Accuracy | `-0.1111` | fixed `4` / broke `9` | `0.2668` | `0.9539` | **No** *(rules higher)* |
| `tuned_lora` (`seed=2026`, best acc) vs `base_untuned` | Verdict Accuracy | `+0.0222` | fixed `13` / broke `12` | `1.0000` | `0.5000` | **No** |
| `tuned_lora` (`seed=2026`) vs `rules_baseline` | Verdict Accuracy | `-0.0667` | fixed `12` / broke `15` | `0.7011` | `0.7790` | **No** |
| `tuned_lora` (majority vote) vs `base_untuned` | Escalation $\rho$ | `+0.2222` | `10` vs `0` | `0.00195` | `0.00098` | **Yes — *spurious*** (see analysis) |

### Key Diagnostic Findings (Honest Scientific Reporting — Section IX)
Running real public data across 3 seeds against strong baselines uncovered three concrete empirical lessons that synthetic-only tests hide:

1. **Falling `val_loss` does not guarantee held-out generalization:** Across all 3 seeds, `val_loss` fell sharply from `0.836` to `0.336 ± 0.010`, yet the 24-step 0.5B model **did not beat either `base_untuned` ($p = 1.0$) or the simple deterministic `rules_baseline` (`0.4444` acc / `0.6667` selective acc)** on real CFPB narratives.
2. **Template-token dilution drives small-model mode collapse:** Because ~30 completion tokens were structured boilerplate while only **1 token** encoded the class label (`approve` / `deny` / `escalate`), 2 of 3 seeds collapsed to predicting `deny` for every case (`macro_f1 = 0.1667`). Scaling to 7B/8B models with full multi-epoch training (via Colab Step 5) and verdict-focused / weighted classification loss directly addresses this bottleneck.
3. **Hardcoded SFT confidence (`confidence: 0.90`) can game the $v_{\text{ver}}$ threshold gate:** Seeds `42` and `1337` memorized `confidence: 0.90`, producing a statistically significant reduction in $\rho$ (`0.2222 -> 0.0000`, $p = 0.00098$) while auto-resolving at chance accuracy (`33.3%`). Production deployments of $v_{\text{ver}}$ should therefore derive confidence from **calibrated model token log-probabilities** (softmax over valid verdict tokens) rather than self-reported free-text confidence tokens.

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

### 3. Train a Real PEFT LoRA Adapter Locally (CPU) or Full 7B/8B 4-bit NF4 QLoRA (GPU)

#### A. Real CFPB Multi-Seed Benchmark (Recommended)
```bash
# Step 1: Stream real CFPB complaints (CC0) & create SHA-256 hash-locked splits
uv run python -m scripts.run_cfpb_benchmark --fetch-only --per-class-limit 150

# Step 2 (CPU laptop — Qwen2.5-0.5B-Instruct, 3 seeds, promotes best adapter to artifacts/active_adapter/):
uv run python -m scripts.run_cfpb_benchmark --base-model qwen25_05b --seeds 42 1337 2026 --max-steps 24 --learning-rate 3e-4 --max-eval-examples 45 --max-new-tokens 36 --promote-best

# Step 2 (16-24GB GPU / Colab — Qwen2.5-7B-Instruct 4-bit NF4, 1,500 real CFPB complaints, 3 full epochs):
uv run python -m scripts.run_cfpb_benchmark --per-class-limit 500 --base-model qwen25_7b --seeds 42 1337 2026 --max-steps -1 --num-epochs 3 --promote-best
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
