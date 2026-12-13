# Pre-Registered Analysis Plan — 7B QLoRA Real CFPB Benchmark

**Status:** PRE-REGISTERED PRIOR TO ANY 7B/8B GPU EXECUTION (**Amendment v1.1**)  
**Verification Evidence:** Git commit timestamps of v1.0 (`2b4d14f`) and Amendment v1.1 (this commit) both precede all 7B/8B training and evaluation runs.

### Pre-Run Amendment History
- **v1.0 (`2b4d14f`):** Initial pre-registration with frozen `D_eval` SHA-256 hashes, `company`-excluded metadata policy, and `tuned 7B vs base_untuned_7b` as primary comparison.
- **v1.1 (this commit, strictly prior to any 7B run):**
  1. **Raised the Primary Confirmatory Bar:** Changed the single primary hypothesis ($H_1$) from `tuned_qlora_7b vs base_untuned_7b` (too easy a bar to justify fine-tuning cost) to **`tuned_qlora_7b (pre-registered seed=42)` vs `tfidf_logreg_narrative_masked`** on frozen balanced `D_eval` (`N = 249`). Moved `tuned_qlora_7b vs base_untuned_7b` to the exploratory Holm-Bonferroni family (retained as a necessary sanity gate).
  2. **Added Inline Narrative Company-Name Masking (`[INSTITUTION]`):** Our TF-IDF top-coefficient audit revealed that raw CFPB narratives frequently name the bank (`PayPal`, `Chime`, `Bank of America`, `Coinbase`, `Cash App`, `Ally`, `Citibank`, `Navy Federal`), inflating unmasked `narrative_only` by **`+6.86 pp`** (`0.5295 -> 0.4609`, $p_{\text{Holm}} < 10^{-8}$). Both `tuned_qlora_7b` and `tfidf_logreg_narrative_masked` therefore receive `[INSTITUTION]`-masked narratives by default (with unmasked `tfidf_logreg_narrative_only` logged as an exploratory sensitivity check).
  3. **Added Naive Majority-Class Risk-Coverage Reference:** On the natural-distribution split (`79.1%` `deny`), a constant majority predictor already achieves `0.2089` constant risk (`AURC`) and `79.1%` accuracy at every coverage. Criterion #4 now explicitly requires beating naive majority `AURC` and matched-coverage (`10%`, `20%`) selective accuracy.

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

## 2. Feature Policy (Single-Institution Realism, Zero Post-Submission & Inline Bank-Name Leakage)

- **Included Pre-Submission Features (Primary Setting, `include_company=False`, `mask_company_in_narrative=True`):**
  - `consumer_complaint_narrative` (CFPB-scrubbed text, **inline institution names masked with `[INSTITUTION]`**, truncated deterministically to 420 chars)
  - `product`, `sub_product`, `issue`, `sub_issue`, `state`, `submitted_via`, `tags`
- **Excluded Institution Shortcuts (Both Metadata & Inline Text):**
  - `company` metadata is **excluded** (leakage audit: `+12.19 pp` shortcut, `0.4536 -> 0.5755`).
  - Inline institution names inside narratives are **masked to `[INSTITUTION]`** via `mask_company_names_in_narrative()` (coefficient audit: inline bank names accounted for `+6.86 pp`, `0.5295 -> 0.4609` on balanced `N = 1,239`).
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
- **Primary Hypothesis ($H_1$, Amendment v1.1):** `tuned_qlora_7b` (**pre-registered seed = `42`**) achieves higher held-out verdict accuracy than **`tfidf_logreg_narrative_masked`** (fitted strictly on `D_train`) on the locked balanced `D_eval` (`N = 249`), with both models evaluated on `[INSTITUTION]`-masked narratives.
- **Primary Test:** Exact two-sided paired McNemar's test at $\alpha = 0.05$, accompanied by the **5,000-resample paired bootstrap 95% CI on $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$**.

### B. Exploratory Comparison Family (Holm-Bonferroni FWER-Adjusted at $\alpha = 0.05$)
All additional comparisons are explicitly labeled **exploratory** and adjusted via step-down Holm-Bonferroni:
1. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_narrative_only` *(unmasked sensitivity)*
2. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_combined_masked_no_company`
3. `tuned_qlora_7b (seed=42)` vs `base_untuned_7b` *(sanity check)*
4. `tuned_qlora_7b (seed=42)` vs `base_prompted_fewshot_7b`
5. `tuned_qlora_7b (seed=42)` vs `rules_baseline`
6. `tuned_qlora_7b (seed=1337)` vs `tfidf_logreg_narrative_masked`
7. `tuned_qlora_7b (seed=2026)` vs `tfidf_logreg_narrative_masked`
8. Optional frontier zero-shot ceiling (`Groq Llama-3.3-70B`) vs `tuned_qlora_7b (seed=42)`
9. Natural-distribution transfer evaluation on `D_eval` (`N = 301`): `Macro-F1`, `Balanced Accuracy`, `AURC` vs naive majority constant risk (`0.2089`), and selective accuracy at `10%` & `20%` coverage vs naive `79.1%`.

### C. Uncertainty & Selective-Prediction Reporting Rules
- **Test-set sampling uncertainty:** 5,000-resample percentile bootstrap 95% CIs strictly bounded in `[0, 1]` AND paired bootstrap 95% CIs on differences $\Delta$.
- **Training-seed stability:** All 3 individual per-seed values (`[s42, s1337, s2026]`) plus sample mean and SD (never unbounded Student-$t$ intervals overflowing `[0, 1]`).
- **Selective prediction with naive reference:** Full **Risk-Coverage Curve** (`10%, 20%, 30%, 50%, 75%, 100%` coverage) + `AURC` + **`ΔAURC` vs naive majority constant risk (`1 - p_majority`)** + selective accuracy at `10%` and `20%` coverage reported directly alongside the constant majority-class selector accuracy (`40.4%` balanced / `79.1%` natural).

---

## 5. Clear Go / No-Go Bar the 7B Run Must Clear

To claim a meaningful, deployable domain-induction win over simpler baselines on real CFPB financial disputes (without bank-identity shortcuts), the 7B QLoRA run must clear **all four criteria** on the masked single-institution split:

1. **Beats Classical Masked Text Baseline Statistically (Primary $H_1$):** Exact two-sided McNemar $p < 0.05$ over `tfidf_logreg_narrative_masked` on `D_eval` (`N = 249`), with paired bootstrap 95% CIs on $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$ strictly above `0`, and lower Risk-Coverage `AURC` than both `tfidf_logreg_narrative_masked` (`0.4885` CV) and `tfidf_logreg_combined_masked_no_company` (`0.4558` CV) at matched `10%`, `20%`, and `50%` coverage.
2. **Clears Untuned 7B Sanity Gate:** Outperforms `base_untuned_7b` and `base_prompted_fewshot_7b` on both Accuracy and Macro-F1 with paired bootstrap 95% CIs strictly above `0`.
3. **No Mode Collapse Across Seeds:** All 3 seeds (`42, 1337, 2026`) produce non-zero F1 on all three classes (`approve`, `deny`, `escalate`) with seed accuracy SD `< 0.04`.
4. **Beats Naive Majority Risk-Coverage on Natural Priors:** On natural-distribution `D_eval` (`N = 301`, where always predicting `deny` has constant risk `AURC = 0.2089` and `79.1%` accuracy at all coverages), achieves **`AURC < 0.2089` (`ΔAURC < 0`)**, beats `79.1%` selective accuracy at both `10%` and `20%` coverage, and beats `majority_class` (`Macro-F1 = 0.294`) and `tfidf_logreg_narrative_masked` (`Macro-F1 = 0.366`, `AURC = 0.2428`) on Macro-F1.

*(Honest null-result commitment: If `tuned_qlora_7b` also plateaus near `0.46–0.50` on `[INSTITUTION]`-masked narratives without beating naive majority `AURC = 0.2089` on the natural split, we will report that negative result transparently as evidence that CFPB company-reported closure categories are largely institution-policy-driven rather than predictable from narrative text alone.)*
