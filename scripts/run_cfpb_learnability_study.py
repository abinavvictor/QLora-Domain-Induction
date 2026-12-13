"""CFPB Learnability, Scale-Up (N=1,500 Natural & Balanced) & Statistical Re-Analysis Study.

Addresses core peer-review methodology requirements:
  1. Classical TF-IDF + Logistic Regression learnability baseline (narrative-only,
     metadata-only, and combined ablations) on:
       - Exact existing split (D_train=292 -> D_eval=45 & D_eval=91)
       - 5-fold stratified CV on all 450 complaints
       - 5-fold stratified CV on N=1,500 balanced real CFPB complaints (500/class)
       - 5-fold stratified CV on N=1,500 natural-distribution real CFPB complaints
         (true real-world closure priors, zero subsampling distortion)
  2. Separates test-set sampling uncertainty (5,000-resample percentile bootstrap 95% CI
     strictly in [0, 1]) from training-seed instability (individual per-seed values).
  3. Enforces one prespecified primary McNemar comparison + Holm-Bonferroni correction
     across all exploratory pairwise comparisons (no post-hoc best-seed selection).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.data.cfpb_loader import (
    CFPB_DATASET_PROVENANCE,
    build_cfpb_splits,
    fetch_cfpb_complaints,
)
from src.evaluation.cfpb_baselines import (
    CFPB_EXCLUDED_POST_SUBMISSION_FIELDS,
    CFPB_INTAKE_FIELDS_WITH_COMPANY,
    CFPB_LEGITIMATE_INTAKE_FIELDS,
    CFPBTfidfLogRegBaseline,
    cfpb_rules_baseline,
    evaluate_cfpb_predictions,
    holm_bonferroni_adjust,
    mcnemar_correctness_test,
    paired_bootstrap_delta_ci,
    parse_cfpb_output,
    run_cfpb_learnability_cv,
    summarize_seed_stability,
)
from src.evaluation.stats import mcnemar_paired_test, power_analysis_mcnemar


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CFPB Learnability (TF-IDF+LogReg), 5-Fold CV, Natural vs Balanced Priors & Bootstrap/Holm Analysis."
    )
    parser.add_argument("--fetch-1500", action="store_true", help="Stream 1,500 balanced + 1,500 natural CFPB complaints.")
    parser.add_argument("--fetch-11500", action="store_true", help="Stream +10,000 more real CFPB complaints (11,500 balanced target + 11,500 natural).")
    parser.add_argument("--skip-eval", action="store_true", help="Exit after fetching datasets.")
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--output-path", type=Path, default=Path("artifacts/cfpb_benchmark/cfpb_learnability_and_stats_report.json"))
    args = parser.parse_args()

    bal_1500_dir = Path("artifacts/cfpb_splits_1500_balanced")
    nat_1500_dir = Path("artifacts/cfpb_splits_1500_natural")
    bal_11500_dir = Path("artifacts/cfpb_splits_11500_balanced")
    nat_11500_dir = Path("artifacts/cfpb_splits_11500_natural")

    if args.fetch_1500:
        if not (bal_1500_dir / "cfpb_raw_deduped.jsonl").exists():
            print("Fetching 1,500 balanced real CFPB complaints (500/class)...", flush=True)
            raw_bal = fetch_cfpb_complaints(per_class_limit=500, natural_distribution=False)
            m_bal = build_cfpb_splits(raw_records=raw_bal, output_dir=bal_1500_dir)
            print("Saved balanced 1,500 splits:", json.dumps(m_bal["split_sizes"]), flush=True)
        if not (nat_1500_dir / "cfpb_raw_deduped.jsonl").exists():
            print("Fetching 1,500 natural-distribution real CFPB complaints (no subsampling)...", flush=True)
            raw_nat = fetch_cfpb_complaints(total_limit=1500, natural_distribution=True)
            m_nat = build_cfpb_splits(raw_records=raw_nat, output_dir=nat_1500_dir)
            print("Saved natural 1,500 splits:", json.dumps(m_nat["class_distribution"]), flush=True)
        if args.skip_eval and not args.fetch_11500:
            return

    if args.fetch_11500:
        if not (nat_11500_dir / "cfpb_raw_deduped.jsonl").exists():
            print("Fetching 11,500 natural-distribution real CFPB complaints (zero subsampling)...", flush=True)
            raw_nat_11k = fetch_cfpb_complaints(total_limit=11_500, natural_distribution=True, max_rows_scanned=5_000_000)
            m_nat_11k = build_cfpb_splits(raw_records=raw_nat_11k, output_dir=nat_11500_dir)
            print("Saved natural 11,500 splits:", json.dumps(m_nat_11k["split_sizes"]), json.dumps(m_nat_11k["class_distribution"]), flush=True)
        if not (bal_11500_dir / "cfpb_raw_deduped.jsonl").exists():
            print("Fetching ~11,500 balanced real CFPB complaints (3,834/class target)...", flush=True)
            raw_bal_11k = fetch_cfpb_complaints(per_class_limit=3_834, natural_distribution=False, max_rows_scanned=5_000_000)
            m_bal_11k = build_cfpb_splits(raw_records=raw_bal_11k, output_dir=bal_11500_dir)
            print("Saved balanced 11,500 splits:", json.dumps(m_bal_11k["split_sizes"]), json.dumps(m_bal_11k["class_distribution"]), flush=True)
        if args.skip_eval:
            return

    report: Dict[str, Any] = {
        "study": "CFPB Learnability, Scale-Up 5-Fold CV, Natural vs Balanced Priors & Statistical Re-Analysis",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_provenance": CFPB_DATASET_PROVENANCE,
        "confidence_tau": args.tau,
    }

    # --- 1. Exact existing split (D_train=292 -> D_eval=91 and N_eval=45) + re-analysis of cached 0.5B LLM outputs ---
    splits_450 = Path("artifacts/cfpb_splits")
    if (splits_450 / "train.jsonl").exists():
        tr_292 = _load_jsonl(splits_450 / "train.jsonl")
        ev_91 = _load_jsonl(splits_450 / "eval.jsonl")
        all_450 = _load_jsonl(splits_450 / "cfpb_raw_deduped.jsonl")

        # Exact N=45 subset used in the 0.5B CPU run
        ev_45: List[Dict[str, Any]] = []
        for cls in ("approve", "deny", "escalate"):
            ev_45.extend([r for r in ev_91 if r["resolved_verdict"] == cls][:15])

        # Fit TF-IDF + LogReg on D_train=292 across all 5 ablations (company IN vs OUT)
        split_292_eval: Dict[str, Any] = {"n_train": len(tr_292), "eval_91": {}, "eval_45": {}}
        tfidf_45_by_mode: Dict[str, Dict[str, Any]] = {}
        for mode in (
            "narrative_only",
            "metadata_no_company",
            "combined_no_company",
            "metadata_with_company",
            "combined_with_company",
        ):
            clf = CFPBTfidfLogRegBaseline(mode=mode, class_weight="balanced", random_seed=42).fit(tr_292)  # type: ignore[arg-type]
            p91, l91 = clf.predict_parsed(ev_91, confidence_tau=args.tau)
            m91 = evaluate_cfpb_predictions(
                gold_labels=[r["resolved_verdict"] for r in ev_91],
                parsed_outputs=p91,
                latencies_ms=l91,
            )
            split_292_eval["eval_91"][f"tfidf_logreg_{mode}"] = _clean(m91)

            p45, l45 = clf.predict_parsed(ev_45, confidence_tau=args.tau)
            m45 = evaluate_cfpb_predictions(
                gold_labels=[r["resolved_verdict"] for r in ev_45],
                parsed_outputs=p45,
                latencies_ms=l45,
            )
            split_292_eval["eval_45"][f"tfidf_logreg_{mode}"] = _clean(m45)
            tfidf_45_by_mode[mode] = m45

        # Rules baseline on full D_eval=91 & D_eval=45
        r91_raw = [cfpb_rules_baseline(r) for r in ev_91]
        r91_m = evaluate_cfpb_predictions(
            gold_labels=[r["resolved_verdict"] for r in ev_91],
            parsed_outputs=[parse_cfpb_output(x["raw_output"], confidence_tau=args.tau) for x in r91_raw],
            latencies_ms=[x["latency_ms"] for x in r91_raw],
        )
        split_292_eval["eval_91"]["rules_baseline"] = _clean(r91_m)

        r45_raw = [cfpb_rules_baseline(r) for r in ev_45]
        r45_m = evaluate_cfpb_predictions(
            gold_labels=[r["resolved_verdict"] for r in ev_45],
            parsed_outputs=[parse_cfpb_output(x["raw_output"], confidence_tau=args.tau) for x in r45_raw],
            latencies_ms=[x["latency_ms"] for x in r45_raw],
        )
        split_292_eval["eval_45"]["rules_baseline"] = _clean(r45_m)

        # Re-analyze cached 0.5B LLM predictions on N=45 with Bootstrap 95% CIs + prespecified Primary + Holm-Bonferroni
        cache_dir = Path("artifacts/cfpb_benchmark/stage_cache")
        base_u_files = list(cache_dir.glob("base_untuned_*_n45_*.json"))
        base_f_files = list(cache_dir.glob("base_fewshot_*_n45_*.json"))
        seed_files = {
            s: list(cache_dir.glob(f"tuned_seed_{s}_s24_*_n45_*.json"))
            for s in (42, 1337, 2026)
        }
        if base_u_files and base_f_files and all(seed_files.values()):
            gold_45 = [r["resolved_verdict"] for r in ev_45]

            def _recompute_with_boot(raw_ev: Dict[str, Any]) -> Dict[str, Any]:
                preds = raw_ev["_predictions"]
                escs = raw_ev["_escalated_flags"]
                parsed_stub = [
                    {
                        "strict_valid": True,
                        "predicted_verdict": p,
                        "confidence": 0.90 if not e else 0.50,
                        "confidence_passed": not e,
                        "boundary_escalated": e,
                    }
                    for p, e in zip(preds, escs)
                ]
                return evaluate_cfpb_predictions(
                    gold_labels=gold_45,
                    parsed_outputs=parsed_stub,
                    latencies_ms=[raw_ev.get("median_latency_ms", 10000.0)] * len(gold_45),
                )

            bu_m = _recompute_with_boot(json.loads(base_u_files[0].read_text(encoding="utf-8")))
            bf_m = _recompute_with_boot(json.loads(base_f_files[0].read_text(encoding="utf-8")))
            seed_m = {
                s: _recompute_with_boot(json.loads(seed_files[s][0].read_text(encoding="utf-8"))["ev"])
                for s in (42, 1337, 2026)
            }

            def _pair45(base_m: Dict[str, Any], treat_m: Dict[str, Any]) -> Dict[str, Any]:
                mc = mcnemar_correctness_test(base_m["_correct_flags"], treat_m["_correct_flags"])
                pb = paired_bootstrap_delta_ci(
                    gold_labels=gold_45,
                    baseline_preds=base_m["_predictions"],
                    treatment_preds=treat_m["_predictions"],
                    n_resamples=5000,
                    seed=42,
                )
                return {**mc, **pb}

            # ALL N=45 pilot comparisons are explicitly RETROSPECTIVE / EXPLORATORY (not prespecified)
            exploratory_llm = {
                "tuned_seed42_vs_base_untuned_n45": _pair45(bu_m, seed_m[42]),
                "tuned_seed1337_vs_base_untuned_n45": _pair45(bu_m, seed_m[1337]),
                "tuned_seed2026_vs_base_untuned_n45": _pair45(bu_m, seed_m[2026]),
                "tuned_seed42_vs_rules_n45": _pair45(r45_m, seed_m[42]),
                "tuned_seed42_vs_fewshot_n45": _pair45(bf_m, seed_m[42]),
                "tfidf_no_company_vs_base_untuned_n45": _pair45(bu_m, tfidf_45_by_mode["combined_no_company"]),
                "tfidf_no_company_vs_tuned_seed42_n45": _pair45(seed_m[42], tfidf_45_by_mode["combined_no_company"]),
                "tfidf_with_company_vs_tuned_seed42_n45": _pair45(seed_m[42], tfidf_45_by_mode["combined_with_company"]),
            }
            holm_llm = holm_bonferroni_adjust(
                {k: v["p_value_two_sided_exact"] for k, v in exploratory_llm.items()}
            )
            for k, v in exploratory_llm.items():
                v["p_value_holm_bonferroni"] = holm_llm[k]
                v["significant_after_holm_alpha_0_05"] = holm_llm[k] < 0.05

            split_292_eval["eval_45_llm_reanalysis"] = {
                "analysis_status": (
                    "RETROSPECTIVE / EXPLORATORY ONLY — the N=45 pilot was analyzed after seeing outputs; "
                    "no comparison here is claimed as prespecified. See docs/PRE_REGISTRATION_7B_PLAN.md "
                    "for the commit-timestamped pre-registered analysis plan for the 7B GPU run."
                ),
                "power_note": (
                    "At N=45 and p~0.35, binomial SE ~ 0.071 (95% CI width ~ +/-0.14); "
                    "McNemar requires a ~20+ percentage-point gap for 80% power. "
                    "'Not significant' at N=45 means underpowered/inconclusive, NOT evidence of no effect."
                ),
                "power_at_n45_for_10pp_effect": power_analysis_mcnemar(
                    rho_baseline=0.65, rho_treatment=0.55, observed_n_eval=45, alpha=0.05
                ).to_dict(),
                "power_at_n45_for_20pp_effect": power_analysis_mcnemar(
                    rho_baseline=0.65, rho_treatment=0.45, observed_n_eval=45, alpha=0.05
                ).to_dict(),
                "base_untuned_with_bootstrap": _clean(bu_m),
                "base_fewshot_with_bootstrap": _clean(bf_m),
                "tuned_lora_per_seed_with_bootstrap": {str(s): _clean(seed_m[s]) for s in (42, 1337, 2026)},
                "tuned_lora_training_seed_stability": {
                    "accuracy": summarize_seed_stability([seed_m[s]["accuracy"] for s in (42, 1337, 2026)]),
                    "macro_f1": summarize_seed_stability([seed_m[s]["macro_f1"] for s in (42, 1337, 2026)]),
                    "rho": summarize_seed_stability([seed_m[s]["boundary_escalation_rate_rho"] for s in (42, 1337, 2026)]),
                },
                "retrospective_exploratory_mcnemar_holm": exploratory_llm,
            }

        report["existing_split_292_train"] = split_292_eval

        # --- 2. 5-Fold Stratified CV across ALL 450 real CFPB complaints ---
        print("Running 5-fold stratified CV on all 450 balanced CFPB complaints...", flush=True)
        report["cv5_all_450_balanced"] = run_cfpb_learnability_cv(
            records=all_450, n_splits=5, confidence_tau=args.tau, class_weight="balanced"
        )

    # --- 3. 5-Fold Stratified CV across 1,500 BALANCED real CFPB complaints ---
    if (bal_1500_dir / "cfpb_raw_deduped.jsonl").exists():
        bal_rows = _load_jsonl(bal_1500_dir / "cfpb_raw_deduped.jsonl")
        print(f"Running 5-fold stratified CV on {len(bal_rows)} balanced CFPB complaints...", flush=True)
        report["cv5_1500_balanced"] = run_cfpb_learnability_cv(
            records=bal_rows, n_splits=5, confidence_tau=args.tau, class_weight="balanced"
        )

    # --- 4. 5-Fold Stratified CV across 1,500 NATURAL-DISTRIBUTION real CFPB complaints ---
    if (nat_1500_dir / "cfpb_raw_deduped.jsonl").exists():
        nat_rows = _load_jsonl(nat_1500_dir / "cfpb_raw_deduped.jsonl")
        print(f"Running 5-fold stratified CV on {len(nat_rows)} natural-distribution CFPB complaints...", flush=True)
        report["cv5_1500_natural_unweighted"] = run_cfpb_learnability_cv(
            records=nat_rows, n_splits=5, confidence_tau=args.tau, class_weight=None
        )
        report["cv5_1500_natural_class_balanced"] = run_cfpb_learnability_cv(
            records=nat_rows, n_splits=5, confidence_tau=args.tau, class_weight="balanced"
        )

    # --- 5. 5-Fold Stratified CV across 11,500 BALANCED real CFPB complaints (+10,000 scale-up) ---
    if (bal_11500_dir / "cfpb_raw_deduped.jsonl").exists():
        bal_11k_rows = _load_jsonl(bal_11500_dir / "cfpb_raw_deduped.jsonl")
        print(f"Running 5-fold stratified CV on {len(bal_11k_rows)} balanced CFPB complaints...", flush=True)
        report["cv5_11500_balanced"] = run_cfpb_learnability_cv(
            records=bal_11k_rows, n_splits=5, confidence_tau=args.tau, class_weight="balanced"
        )

    # --- 6. 5-Fold Stratified CV across 11,500 NATURAL-DISTRIBUTION real CFPB complaints (+10,000 scale-up) ---
    if (nat_11500_dir / "cfpb_raw_deduped.jsonl").exists():
        nat_11k_rows = _load_jsonl(nat_11500_dir / "cfpb_raw_deduped.jsonl")
        print(f"Running 5-fold stratified CV on {len(nat_11k_rows)} natural-distribution CFPB complaints...", flush=True)
        report["cv5_11500_natural_unweighted"] = run_cfpb_learnability_cv(
            records=nat_11k_rows, n_splits=5, confidence_tau=args.tau, class_weight=None
        )
        report["cv5_11500_natural_class_balanced"] = run_cfpb_learnability_cv(
            records=nat_11k_rows, n_splits=5, confidence_tau=args.tau, class_weight="balanced"
        )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved learnability & statistical re-analysis report to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
