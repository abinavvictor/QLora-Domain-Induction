# Pre-Registered Analysis Plan — 7B QLoRA Real CFPB Benchmark

**Status:** PRE-REGISTERED PRIOR TO ANY 7B/8B GPU EXECUTION (**Amendment v1.2 — 10,000+ Scale-Up**)  
**Verification Evidence:** Git commit timestamps of v1.0 (`2b4d14f`), Amendment v1.1 (`d818e38`), and Amendment v1.2 (this commit) all precede all 7B/8B training and evaluation runs.

### Pre-Run Amendment History
- **v1.0 (`2b4d14f`):** Initial pre-registration with frozen `N = 1,239` / `1,498` `D_eval` SHA-256 hashes, `company`-excluded metadata policy, and `tuned 7B vs base_untuned_7b` as primary comparison.
- **v1.1 (`d818e38`):** Raised primary hypothesis ($H_1$) to `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_narrative_masked`, required inline `[INSTITUTION]` bank-name masking, and added the naive majority-class constant-risk `AURC` reference.
- **v1.2 (this commit, strictly prior to any 7B run):**
  1. **+10,000 Sample Size Scale-Up (`D_eval = 2,041` Balanced / `D_eval = 2,250` Natural):** Upgraded primary and secondary held-out splits from `D_eval = 249 / 301` to **`D_eval = 2,041`** (from `N = 10,200` deduplicated year-matched balanced complaints) and **`D_eval = 2,250`** (from `N = 11,244` deduplicated natural-prior complaints). This raises McNemar power to **`>99.9%` for a 10 pp effect** and **`>90%` for a 4 pp effect**, shrinking 95% test bootstrap CI half-widths to `±1.0 pp`.
  2. **Eliminated Chronological-Stream Temporal Confounding:** Auditing the first 10k balanced pull revealed that sequential capping on the chronologically ordered CFPB Parquet stream filled `deny` from `2026` while `approve`/`escalate` scanned back to `2023`. Replaced sequential capping with **exact year-matched reservoir sampling** (`P(year | approve) == P(year | deny) == P(year | escalate)` before dedup), verified via top-10 TF-IDF coefficient inspection (zero year/date tokens).
  3. **Updated Linear Benchmark Bars to `N = 10,200 / 11,244` 5-Fold CV:** At `N = 10,200`, `[INSTITUTION]`-masked `tfidf_logreg_narrative_masked` rises from `0.4609` (`N=1,239`) to **`0.5228`** (`AURC = 0.3678`) and `combined_masked_no_company` rises to **`0.5477`** (`AURC = 0.3400`).

---

## 1. Frozen Held-Out Datasets & SHA-256 Locks

All 7B/8B experiments will evaluate on the pre-built, SHA-256 hash-locked 10,000+ real CFPB Consumer Complaint Database splits (CC0 1.0 Public Domain):

1. **Primary Benchmark Split (Year-Matched Balanced, `N_total = 10,200`, `D_eval = 2,041`):**
   - Manifest: `artifacts/cfpb_splits_11500_balanced/cfpb_split_manifest.json`
   - `D_train = 6,630`, `D_val = 1,529`, `D_eval = 2,041` (`765` approve / `735` deny / `541` escalate)
   - **`D_eval` SHA-256:** `907283d63894212ce5fe60fbd53e1e47058d3cc12b3d94647f573bd09f2ee223`
2. **Secondary Transfer Split (Natural Real-World Priors, `N_total = 11,244`, `D_eval = 2,250`):**
   - Manifest: `artifacts/cfpb_splits_11500_natural/cfpb_split_manifest.json`
   - `D_train = 7,308`, `D_val = 1,686`, `D_eval = 2,250` (`1,723` deny [76.6%] / `356` approve [15.8%] / `171` escalate [7.6%])
   - **`D_eval` SHA-256:** `600550827517958061b6a20c39c0f244db304274d1754b125fdb3e6e4fe00569`

*(Legacy `N = 1,239` / `1,498` manifests remain preserved in `artifacts/cfpb_splits_1500_*` for learning-curve comparison.)*

---

## 2. Feature Policy (Single-Institution Realism, Zero Post-Submission, Bank-Name & Temporal Leakage)

- **Included Pre-Submission Features (Primary Setting, `include_company=False`, `mask_company_in_narrative=True`):**
  - `consumer_complaint_narrative` (CFPB-scrubbed text, **inline institution names masked with `[INSTITUTION]`**, truncated deterministically to 420 chars)
  - `product`, `sub_product`, `issue`, `sub_issue`, `state`, `submitted_via`, `tags`
- **Excluded Shortcuts (Metadata, Inline Text, and Chronological Order):**
  - `company` metadata is **excluded** (at `N = 10,200`, `company` metadata adds `+5.53 pp` to metadata-only and `+3.25 pp` to combined).
  - Inline institution names inside narratives are **masked to `[INSTITUTION]`** via `mask_company_names_in_narrative()` (at `N = 10,200`, masking removes `-2.75 pp` of bank-name shortcut cleanly: `0.5504 -> 0.5228`).
  - Balanced sampling enforces **year-matched reservoir sampling** so year/redaction-format artifacts cannot separate classes.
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
- **Primary Hypothesis ($H_1$, Amendment v1.2):** `tuned_qlora_7b` (**pre-registered seed = `42`**) achieves higher held-out verdict accuracy than **`tfidf_logreg_narrative_masked`** (fitted strictly on `D_train = 6,630`) on the locked year-matched balanced `D_eval` (`N = 2,041`), with both models evaluated on `[INSTITUTION]`-masked narratives.
- **Primary Test:** Exact two-sided paired McNemar's test at $\alpha = 0.05$, accompanied by the **5,000-resample paired bootstrap 95% CI on $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$**.

### B. Exploratory Comparison Family (Holm-Bonferroni FWER-Adjusted at $\alpha = 0.05$)
All additional comparisons are explicitly labeled **exploratory** and adjusted via step-down Holm-Bonferroni:
1. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_combined_masked_no_company`
2. `tuned_qlora_7b (seed=42)` vs `tfidf_logreg_narrative_only` *(unmasked sensitivity)*
3. `tuned_qlora_7b (seed=42)` vs `base_untuned_7b` *(sanity check)*
4. `tuned_qlora_7b (seed=42)` vs `base_prompted_fewshot_7b`
5. `tuned_qlora_7b (seed=42)` vs `rules_baseline`
6. `tuned_qlora_7b (seed=1337)` vs `tfidf_logreg_narrative_masked`
7. `tuned_qlora_7b (seed=2026)` vs `tfidf_logreg_narrative_masked`
8. Optional frontier zero-shot ceiling (`Groq Llama-3.3-70B`) vs `tuned_qlora_7b (seed=42)`
9. Natural-distribution transfer evaluation on `D_eval` (`N = 2,250`): `Macro-F1`, `Balanced Accuracy`, `AURC` vs naive majority constant risk (`0.2339`), and selective accuracy at `10%` & `20%` coverage vs naive `76.6%`.

### C. Uncertainty & Selective-Prediction Reporting Rules
- **Test-set sampling uncertainty:** 5,000-resample exact Multinomial bootstrap 95% CIs strictly bounded in `[0, 1]` AND paired bootstrap 95% CIs on differences $\Delta$.
- **Training-seed stability:** All 3 individual per-seed values (`[s42, s1337, s2026]`) plus sample mean and SD (never unbounded Student-$t$ intervals overflowing `[0, 1]`).
- **Selective prediction with naive reference:** Full **Risk-Coverage Curve** (`10%, 20%, 30%, 50%, 75%, 100%` coverage) + `AURC` + **`ΔAURC` vs naive majority constant risk (`1 - p_majority`)** + selective accuracy at `10%` and `20%` coverage reported directly alongside the constant majority-class selector accuracy (`37.5%` balanced / `76.6%` natural).

---

## 5. Clear Go / No-Go Bar the 7B Run Must Clear

To claim a meaningful, deployable domain-induction win over simpler baselines on real CFPB financial disputes (without bank-identity or temporal shortcuts), the 7B QLoRA run must clear **all four criteria** on the masked 10,000+ single-institution splits:

1. **Beats Classical Masked Text Baseline Statistically (Primary $H_1$):** Exact two-sided McNemar $p < 0.05$ over `tfidf_logreg_narrative_masked` (`0.5228` acc / `0.5213` Macro-F1 / `AURC 0.3678` on 5-fold CV) on `D_eval` (`N = 2,041`), with paired bootstrap 95% CIs on $\Delta\text{Accuracy}$ and $\Delta\text{Macro-F1}$ strictly above `0`, and lower Risk-Coverage `AURC` than `tfidf_logreg_combined_masked_no_company` (`0.5477` acc / `AURC 0.3400` CV) at matched `10%`, `20%`, and `50%` coverage.
2. **Clears Untuned 7B Sanity Gate:** Outperforms `base_untuned_7b` and `base_prompted_fewshot_7b` on both Accuracy and Macro-F1 with paired bootstrap 95% CIs strictly above `0`.
3. **No Mode Collapse Across Seeds:** All 3 seeds (`42, 1337, 2026`) produce non-zero F1 on all three classes (`approve`, `deny`, `escalate`) with seed accuracy SD `< 0.03`.
4. **Beats Naive Majority Risk-Coverage & Masked TF-IDF on Natural Priors:** On natural-distribution `D_eval` (`N = 2,250`, where always predicting `deny` has constant risk `AURC = 0.2339` and `76.6%` accuracy at all coverages), achieves **`AURC < 0.1731`** (beating both naive `0.2339` and unweighted `combined_masked_no_company` `0.1731`), beats `87.2% / 86.1%` selective accuracy at `10% / 20%` coverage, and exceeds class-balanced `combined_masked_no_company` (`Macro-F1 = 0.4429`).

*(Honest null-result commitment: If `tuned_qlora_7b` plateaus near `0.52–0.55` on `[INSTITUTION]`-masked narratives without surpassing `tfidf_logreg_combined_masked_no_company` on `D_eval = 2,041` or beating `AURC = 0.1731` on natural `D_eval = 2,250`, we will report that negative result transparently.)*
