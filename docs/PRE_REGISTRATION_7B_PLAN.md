# Pre-Registered Analysis Plan — 7B QLoRA Real CFPB Benchmark

**Status:** PRE-REGISTERED PRIOR TO ANY 7B/8B GPU EXECUTION  
**Verification Evidence:** Git commit timestamp of this file precedes all 7B/8B training and evaluation runs.

---

## 1. Frozen Held-Out Datasets & SHA-256 Locks

All 7B/8B experiments will evaluate on the pre-built, SHA-256 hash-locked real CFPB Consumer Complaint Database splits (CC0 1.0 Public Domain):

1. **Primary Benchmark Split (Balanced, `N_total = 1,239`, `D_eval = 249`):**
   - Manifest: `artifacts/cfpb_splits_1500_balanced/cfpb_split_manifest.json`
   - `D_train = 805`, `D_val = 185`, `D_eval = 249` (`101` approve / `100` deny / `48` escalate)
   - **`D_eval` SHA-256:** `ee856759ae8619e1bc323898352c1a2ffdf7ba60ab2d7912d681ee8fd5752c6d`
2. **Secondary Transfer Split (Natural Real-World Priors, `N_total = 1,498`, `D_eval = 301`):**
   - Manifest: `artifacts/cfpb_splits_1500_natural/cfpb_split_manifest.json`
   - `D_train = 973`, `D_val = 224`, `D_eval = 301` (`238` deny [79.1%] / `44` approve [14.6%] / `19` escalate [6.3%])
   - **`D_eval` SHA-256:** `7815de922d19580728cafaee0e73c6a73a405e5c8e534bcd0ca07b9d9e4e1472`

---

## 2. Feature Policy (Single-Institution Realism, Zero Post-Submission Leakage)

- **Included Pre-Submission Features (Primary Setting, `include_company=False`):**
  - `consumer_complaint_narrative` (CFPB-scrubbed text, truncated deterministically to 420 chars)
  - `product`, `sub_product`, `issue`, `sub_issue`, `state`, `submitted_via`, `tags`
- **Excluded Institution Shortcut:**
  - `company` is **excluded** from the primary model prompt and primary TF-IDF baseline because our leakage audit showed `company` identity alone added `+12.19 pp` (`0.4536 -> 0.5755`) via cross-bank closure-rate differences unavailable to a single-issuer auditor.
- **Strictly Excluded Post-Submission / Outcome Columns (Never Exposed):**
  - `company_response_to_consumer`, `company_response`, `company_public_response`, `timely_response`, `consumer_disputed`, `date_sent_to_company`.

---

## 3. Model & Training Specification

- **Base Model:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 double quantization, `bfloat16`/`float16` compute)
- **LoRA Hyperparameters:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `target_modules = [q_proj, k_proj, v_proj, o_proj]`
- **Training Budget:** Full **3 epochs** (`--max-steps -1 --num-epochs 3`, `completion_only_loss=True`, concise verdict targets `verdict: <cls>`)
- **Random Seeds (Pre-Registered):** `seeds = [42, 1337, 2026]`
- **Confidence Calibration:** Next-token softmax probability over `{approve, deny, escalate}` logits after `verdict: ` (eliminates memorized free-text confidence gaming).

---

## 4. Statistical Testing Plan

### A. Single Pre-Registered Primary Confirmatory Comparison ($\alpha = 0.05$)
- **Primary Hypothesis ($H_1$):** `tuned_qlora_7b` (**pre-registered seed = `42`**) achieves higher held-out verdict accuracy than `base_untuned_7b` (zero-shot) on the locked balanced `D_eval` (`N = 249`).
- **Primary Test:** Exact two-sided paired McNemar's test at $\alpha = 0.05$, accompanied by the **5,000-resample paired bootstrap 95% CI on $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$**.

### B. Exploratory Comparison Family (Holm-Bonferroni FWER-Adjusted at $\alpha = 0.05$)
All additional comparisons are explicitly labeled **exploratory** and adjusted via step-down Holm-Bonferroni:
1. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_combined_no_company`
2. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_narrative_only`
3. `tuned_qlora_7b (seed=42)` vs `rules_baseline`
4. `tuned_qlora_7b (seed=42)` vs `base_prompted_fewshot_7b`
5. `tuned_qlora_7b (seed=1337)` vs `base_untuned_7b`
6. `tuned_qlora_7b (seed=2026)` vs `base_untuned_7b`
7. Optional frontier zero-shot ceiling (`Groq Llama-3.3-70B`) vs `tuned_qlora_7b (seed=42)`
8. Natural-distribution transfer evaluation on `D_eval` (`N = 301`): `Macro-F1`, `Balanced Accuracy`, and Risk-Coverage `AURC`.

### C. Uncertainty Reporting Rules
- **Test-set sampling uncertainty:** 5,000-resample percentile bootstrap 95% CIs strictly bounded in `[0, 1]` AND paired bootstrap 95% CIs on differences $\Delta$.
- **Training-seed stability:** All 3 individual per-seed values (`[s42, s1337, s2026]`) plus sample mean and SD (never unbounded Student-$t$ intervals overflowing `[0, 1]`).
- **Selective prediction:** Full **Risk-Coverage Curve** (`10%, 20%, 30%, 50%, 75%, 100%` coverage) + `AURC` + coverage percentage at $\tau = 0.80$.

---

## 5. Clear Go / No-Go Bar the 7B Run Must Clear

To claim a meaningful, deployable domain-induction win over simpler baselines on real CFPB financial disputes, the 7B QLoRA run must clear **all four criteria** on the single-institution (`company`-excluded) split:

1. **Beats Untuned Base Statistically:** Primary McNemar exact two-sided $p < 0.05$ over `base_untuned_7b`, with the paired bootstrap 95% CI on both $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$ strictly above `0`.
2. **Justifies LLM Cost Over Classical Linear Baseline:** Outperforms `tfidf_logreg_narrative_only` (`0.5295` acc / `0.5101` Macro-F1 / `AURC 0.3678` on 5-fold CV) and `tfidf_logreg_combined_no_company` (`0.5222` acc / `0.5100` Macro-F1 / `AURC 0.3932`) on `D_eval` (`N = 249`), with lower Risk-Coverage `AURC` at matched coverage (`20%`, `30%`, `50%`).
3. **No Mode Collapse Across Seeds:** All 3 seeds (`42, 1337, 2026`) produce non-zero F1 on all three classes (`approve`, `deny`, `escalate`) with seed accuracy SD `< 0.04`.
4. **Transfers to Natural Real-World Priors:** On the natural-distribution `D_eval` (`N = 301`), beats `majority_class` (`Macro-F1 = 0.294`) and `rules_baseline` (`Macro-F1 = 0.379`, `AURC = 0.526`) on both Macro-F1 and Risk-Coverage `AURC` without sacrificing selective accuracy at matched coverage.
