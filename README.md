# QLoRA Domain Induction — Boundary-Constrained Agentic Chargeback Resolution (Sentinel Recover v2)

> Reference implementation & empirical benchmark suite supporting the research paper:
> **"Parameter-Efficient Native Domain Model Induction for Boundary-Constrained Agentic Inference: A QLoRA Approach to Deterministic-LLM Hybrid Verdict Systems"**
> *Elizah Krupa Abhinav Victor Korati* (`github.com/abinavvictor`)

Built directly upon [Sentinel Recover (`revenue_recovery_engine`)](https://github.com/abinavvictor/revenue_recovery_engine), this repository implements three core production and research upgrades for autonomous financial dispute resolution:

1. **Replace Groq with a Local Trained QLoRA/PEFT Model (`M_tuned` as Primary Default):** Replaces the legacy Groq Llama-3.3-70B production dependency with a local OpenAI-compatible hot-swappable LoRA inference server (`AUDITOR_PROVIDER=qlora_local`, default) or direct in-process PEFT adapter (`AUDITOR_PROVIDER=qlora_peft`). Trained adapters are automatically promoted to `artifacts/active_adapter/` and auto-loaded on server startup (`QLORA_SERVING_BACKEND=auto`) with **zero code changes**. Groq (`GroqBaselineProvider`) is retained solely as the Section VIII evaluation baseline (`M_base`).
2. **Formal Boundary-Verification Checkpoint ($v_{\text{ver}}$) + Regulatory Human-in-the-Loop (HITL) Node & Reviewer Dashboard:** Inserts a deterministic, total verification state $v_{\text{ver}}$ (`Algorithm 2`) preserving bounded termination ($\le B + 4$ steps) under arbitrary model substitution (`Lemma 1`, `Theorem 1`, `Proposition 1`), paired with a **regulatory dollar threshold gate** (`HITL_AMOUNT_THRESHOLD_USD`, default `$500.00`). High-value or ambiguous disputes pause cleanly and route to the **Human Reviewer Dashboard**, where every compliance verdict resumes execution and writes a gold-standard record back into `dispute_history`.
3. **Real Public Dataset Multi-Seed Benchmark (CFPB Consumer Complaint Database, CC0 Public Domain):** Replaces synthetic-only validation with a leak-free, SHA-256 hash-locked benchmark on **real consumer financial dispute narratives and outcomes** from the U.S. Consumer Financial Protection Bureau (CFPB), comparing a **deterministic rules baseline**, **untuned zero-shot base model**, **few-shot prompted base model**, and **multi-seed PEFT LoRA** across $\ge 3$ random seeds with Student-$t$ 95% confidence intervals and paired McNemar's tests.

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
