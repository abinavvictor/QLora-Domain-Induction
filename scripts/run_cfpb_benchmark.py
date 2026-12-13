"""Multi-Seed Real-Data Benchmark on CFPB Consumer Complaints (CC0 Public Domain).

Compares four conditions on the exact same SHA-256 hash-locked held-out split (D_eval):
  1. `rules_baseline`        : Deterministic intake-metadata + keyword rules (no LLM)
  2. `base_untuned`          : Untuned base instruction model (zero-shot)
  3. `base_prompted_fewshot` : Untuned base model with 3 stratified few-shot examples from D_train
  4. `tuned_lora`            : LoRA / QLoRA fine-tuned across >= 3 random seeds (mean +/- std, 95% CI)

Reports paired McNemar's tests (both verdict correctness and boundary escalation rate rho)
per seed and for the multi-seed majority vote against every baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.data.cfpb_loader import (
    CFPB_DATASET_PROVENANCE,
    build_cfpb_messages,
    build_cfpb_splits,
    build_company_mask_pattern,
    fetch_cfpb_complaints,
)
from src.evaluation.cfpb_baselines import (
    CFPBTfidfLogRegBaseline,
    cfpb_rules_baseline,
    evaluate_cfpb_predictions,
    holm_bonferroni_adjust,
    mcnemar_correctness_test,
    paired_bootstrap_delta_ci,
    parse_cfpb_output,
    summarize_seed_stability,
)
from src.evaluation.stats import mcnemar_paired_test, power_analysis_mcnemar
from src.training.config import BASE_MODEL_PRESETS, QLoRAHyperparams


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _verify_cfpb_eval_hash(eval_path: Path, manifest_path: Path) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["split_hashes"]["D_eval_sha256"]
    rows = _load_jsonl(eval_path)
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["example_id"]):
        payload = f"{row['example_id']}|{row['complaint_id']}|{row['resolved_verdict']}|{row['prompt']}"
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    actual = h.hexdigest()
    if actual != expected:
        raise ValueError(f"CFPB D_eval SHA-256 mismatch! expected={expected}, actual={actual}")
    return {"verified": True, "sha256": actual, "n_eval_full": len(rows)}


def _select_few_shot_examples(train_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pick 1 short representative example per class strictly from D_train (zero leakage)."""
    selected: List[Dict[str, Any]] = []
    for cls in ("approve", "deny", "escalate"):
        cands = [r for r in train_rows if r["resolved_verdict"] == cls]
        cands.sort(key=lambda r: len(r["narrative"]))
        if cands:
            selected.append(cands[0])
    return selected


def _load_base_model_and_tokenizer(model_id: str, use_cuda: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_hf_hub = Path.cwd() / "artifacts" / "hf_cache" / "hub"
    hf_cache_dir = str(local_hf_hub) if local_hf_hub.exists() else None
    local_only = False
    if hf_cache_dir is not None:
        try:
            tok = AutoTokenizer.from_pretrained(
                model_id, use_fast=True, cache_dir=hf_cache_dir, local_files_only=True
            )
            local_only = True
        except Exception:
            tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, cache_dir=hf_cache_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    if use_cuda:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb,
            device_map="auto",
            dtype=compute_dtype,
            cache_dir=hf_cache_dir,
            local_files_only=local_only,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            cache_dir=hf_cache_dir,
            local_files_only=local_only,
        )
    return model, tok


def _calibrated_verdict_confidence(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
) -> Tuple[str, float, Dict[str, float]]:
    """Compute calibrated next-token softmax probability over {approve, deny, escalate}.

    Appends the prefix `verdict: ` to the assistant turn so confidence fed into v_ver
    reflects true model probability rather than memorized free-text `confidence: 0.90`.
    """
    import torch

    prefix = prompt_text + "verdict: "
    inputs = tokenizer(prefix, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]

    class_logits: Dict[str, float] = {}
    for cls in ("approve", "deny", "escalate"):
        ids = tokenizer.encode(cls, add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(" " + cls, add_special_tokens=False)
        class_logits[cls] = float(logits[ids[0]].item())

    vals = torch.tensor(list(class_logits.values()), dtype=torch.float32)
    probs = torch.softmax(vals, dim=0).tolist()
    prob_map = {cls: round(float(p), 4) for cls, p in zip(class_logits.keys(), probs)}
    best_cls = max(prob_map.items(), key=lambda kv: kv[1])[0]
    return best_cls, prob_map[best_cls], prob_map


def _generate_batch_eval(
    *,
    model: Any,
    tokenizer: Any,
    eval_rows: List[Dict[str, Any]],
    few_shot_examples: Optional[List[Dict[str, Any]]],
    max_new_tokens: int,
    confidence_tau: float,
    label: str,
    use_logprob_confidence: bool = True,
    mask_company_in_narrative: bool = True,
    compiled_mask_pattern: Any = None,
) -> Dict[str, Any]:
    import torch

    model.eval()
    parsed: List[Dict[str, Any]] = []
    latencies: List[float] = []
    sample_outputs: List[Dict[str, Any]] = []

    for idx, row in enumerate(eval_rows, start=1):
        msgs = build_cfpb_messages(
            row["intake_meta"],
            row["narrative"],
            few_shot_examples=few_shot_examples,
            mask_company_in_narrative=mask_company_in_narrative,
            compiled_mask_pattern=compiled_mask_pattern,
        )
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        if use_logprob_confidence:
            best_cls, cal_conf, prob_map = _calibrated_verdict_confidence(
                model, tokenizer, prompt_text
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_text = f"verdict: {best_cls}\nconfidence: {cal_conf:.4f}\nprobs: {json.dumps(prob_map)}"
            p = {
                "strict_valid": True,
                "predicted_verdict": best_cls,
                "confidence": cal_conf,
                "confidence_passed": cal_conf >= confidence_tau,
                "boundary_escalated": (cal_conf < confidence_tau) or (best_cls == "escalate"),
            }
        else:
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            p = parse_cfpb_output(raw_text, confidence_tau=confidence_tau)
        parsed.append(p)
        latencies.append(elapsed_ms)
        if idx <= 3:
            sample_outputs.append(
                {
                    "complaint_id": row["complaint_id"],
                    "gold": row["resolved_verdict"],
                    "predicted": p["predicted_verdict"],
                    "confidence": p["confidence"],
                    "strict_valid": p["strict_valid"],
                    "raw_output": raw_text[:280],
                }
            )
        if idx % 20 == 0 or idx == len(eval_rows):
            print(f"[{label}] evaluated {idx}/{len(eval_rows)} (last={elapsed_ms:.0f}ms)", flush=True)

    gold = [r["resolved_verdict"] for r in eval_rows]
    metrics = evaluate_cfpb_predictions(
        gold_labels=gold,
        parsed_outputs=parsed,
        latencies_ms=latencies,
    )
    metrics["sample_outputs"] = sample_outputs
    return metrics


def _train_one_seed(
    *,
    model_id: str,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    output_dir: Path,
    seed: int,
    use_cuda: bool,
    lora_r: int,
    lora_alpha: int,
    learning_rate: float,
    max_steps: int,
    num_epochs: int,
    max_seq_length: int,
    concise_verdict_targets: bool = True,
    mask_company_in_narrative: bool = True,
    compiled_mask_pattern: Any = None,
) -> Dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    model, tokenizer = _load_base_model_and_tokenizer(model_id, use_cuda=use_cuda)
    model.config.use_cache = False
    if use_cuda:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)

    def _fmt(row: Dict[str, Any]) -> Dict[str, str]:
        msgs = build_cfpb_messages(
            row["intake_meta"],
            row["narrative"],
            mask_company_in_narrative=mask_company_in_narrative,
            compiled_mask_pattern=compiled_mask_pattern,
        )
        prompt_str = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        # Concise target avoids 30-token boilerplate dilution and hardcoded `confidence: 0.90`
        target_str = (
            f"verdict: {row['resolved_verdict']}{tokenizer.eos_token}"
            if concise_verdict_targets
            else f"{row['completion']}{tokenizer.eos_token}"
        )
        return {
            "prompt": prompt_str,
            "completion": target_str,
        }

    train_items = [_fmt(r) for r in train_rows]
    val_items = [_fmt(r) for r in val_rows]
    # Ensure max_length never truncates completion tokens under completion_only_loss=True
    max_tok_len = max(
        len(tokenizer.encode(it["prompt"] + it["completion"]))
        for it in (train_items + val_items)
    )
    safe_max_length = min(1024, max(max_seq_length, max_tok_len + 16))
    print(f"[seed={seed}] max tokenized length={max_tok_len}, using safe_max_length={safe_max_length}", flush=True)

    train_ds = Dataset.from_list(train_items)
    val_ds = Dataset.from_list(val_items)

    eval_mode = "epoch" if use_cuda else "no"
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": 2 if use_cuda else 1,
        "per_device_eval_batch_size": 2 if use_cuda else 1,
        "gradient_accumulation_steps": 8 if use_cuda else 2,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "bf16": use_cuda and torch.cuda.is_bf16_supported(),
        "fp16": use_cuda and not torch.cuda.is_bf16_supported(),
        "use_cpu": not use_cuda,
        "logging_steps": 5,
        "eval_strategy": eval_mode,
        "save_strategy": "epoch" if use_cuda else "no",
        "load_best_model_at_end": use_cuda,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": 1,
        "optim": "paged_adamw_8bit" if use_cuda else "adamw_torch",
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
        "max_length": safe_max_length,
        "completion_only_loss": True,
    }
    if "warmup_ratio" in sft_sig:
        sft_kwargs["warmup_ratio"] = 0.05
    elif "warmup_steps" in sft_sig:
        est = max_steps if max_steps > 0 else max(1, len(train_rows) * num_epochs // 2)
        sft_kwargs["warmup_steps"] = max(1, int(est * 0.05))

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**sft_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    if len(trainer.train_dataset) == 0:
        raise RuntimeError(
            f"All training examples were dropped (safe_max_length={safe_max_length}); increase --max-seq-length."
        )
    train_out = trainer.train()
    eval_out = trainer.evaluate()

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    return {
        "seed": seed,
        "train_loss": round(float(train_out.training_loss), 6),
        "val_loss": round(float(eval_out.get("eval_loss", float("nan"))), 6),
        "train_duration_seconds": round(time.perf_counter() - t0, 2),
        "adapter_dir": str(adapter_dir),
    }


def _strip_private(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real CFPB Multi-Seed Benchmark: Rules vs Untuned Base vs Few-Shot vs Tuned LoRA."
    )
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch CFPB data & build hash-locked splits.")
    parser.add_argument("--force-refetch", action="store_true", help="Re-fetch CFPB complaints even if splits exist.")
    parser.add_argument("--per-class-limit", type=int, default=120, help="Complaints fetched per CFPB outcome class.")
    parser.add_argument("--splits-dir", type=Path, default=Path("artifacts/cfpb_splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/cfpb_benchmark"))
    parser.add_argument(
        "--base-model",
        type=str,
        default="qwen25_05b",
        choices=list(BASE_MODEL_PRESETS.keys()),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optimizer steps per seed (-1 = full multi-epoch training, recommended).")
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--max-seq-length", type=int, default=704)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--natural-distribution", action="store_true", help="Stream true real-world CFPB class priors (no subsampling).")
    parser.add_argument("--free-text-confidence", action="store_true", help="Use generated text confidence instead of calibrated verdict log-probs.")
    parser.add_argument("--full-template-targets", action="store_true", help="Train on full 3-line template instead of concise verdict-only targets.")
    parser.add_argument("--unmasked-narratives", action="store_true", help="Keep raw inline bank/institution names inside consumer narratives instead of [INSTITUTION] masking.")
    parser.add_argument("--max-eval-examples", type=int, default=None, help="Optional stratified cap on D_eval.")
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--promote-best", action="store_true", help="Promote lowest val_loss seed adapter to artifacts/active_adapter.")
    args = parser.parse_args()

    if len(args.seeds) < 3 and not args.fetch_only:
        raise ValueError("Scientific protocol requires at least 3 random seeds (--seeds s1 s2 s3).")

    manifest_path = args.splits_dir / "cfpb_split_manifest.json"
    if args.force_refetch or not manifest_path.exists():
        print(f"Fetching real CFPB complaints (natural={args.natural_distribution})...", flush=True)
        raw = fetch_cfpb_complaints(
            per_class_limit=args.per_class_limit,
            total_limit=args.per_class_limit * 3,
            natural_distribution=args.natural_distribution,
        )
        print(f"Fetched {len(raw)} raw CFPB complaints with narratives.", flush=True)
        manifest = build_cfpb_splits(raw_records=raw, output_dir=args.splits_dir)
        print("Built SHA-256 hash-locked CFPB splits:", json.dumps(manifest["split_sizes"]), flush=True)
        if args.fetch_only:
            print(json.dumps(manifest, indent=2))
            return
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if args.fetch_only:
            print(json.dumps(manifest, indent=2))
            return

    train_rows = _load_jsonl(args.splits_dir / "train.jsonl")
    val_rows = _load_jsonl(args.splits_dir / "val.jsonl")
    eval_rows_full = _load_jsonl(args.splits_dir / "eval.jsonl")
    hash_check = _verify_cfpb_eval_hash(args.splits_dir / "eval.jsonl", manifest_path)

    # Optional stratified subset of D_eval for CPU runtime bounding
    if args.max_eval_examples and args.max_eval_examples < len(eval_rows_full):
        per_cls = max(1, args.max_eval_examples // 3)
        eval_rows: List[Dict[str, Any]] = []
        for cls in ("approve", "deny", "escalate"):
            eval_rows.extend([r for r in eval_rows_full if r["resolved_verdict"] == cls][:per_cls])
    else:
        eval_rows = eval_rows_full

    gold_labels = [r["resolved_verdict"] for r in eval_rows]
    few_shot_examples = _select_few_shot_examples(train_rows)

    import torch
    from peft import PeftModel

    use_cuda = torch.cuda.is_available()
    preset = BASE_MODEL_PRESETS[args.base_model]
    print(
        f"Running real CFPB benchmark | model={preset.hf_model_id} | cuda={use_cuda} | "
        f"train={len(train_rows)} val={len(val_rows)} eval={len(eval_rows)} | seeds={args.seeds}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "stage_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = f"{args.base_model}_n{len(eval_rows)}_{hash_check['sha256'][:10]}"

    # 1. Deterministic Rules Baseline (no LLM)
    rules_raw = [cfpb_rules_baseline(r) for r in eval_rows]
    rules_parsed = [parse_cfpb_output(x["raw_output"], confidence_tau=args.tau) for x in rules_raw]
    rules_metrics = evaluate_cfpb_predictions(
        gold_labels=gold_labels,
        parsed_outputs=rules_parsed,
        latencies_ms=[x["latency_ms"] for x in rules_raw],
    )
    print(
        f"[rules_baseline] acc={rules_metrics['accuracy']} macro_f1={rules_metrics['macro_f1']} "
        f"valid={rules_metrics['strict_format_validity_rate']} rho={rules_metrics['boundary_escalation_rate_rho']}",
        flush=True,
    )

    # 1b. Classical Learnability Baselines (fitted strictly on D_train; primary = narrative_masked)
    mask_narratives = not args.unmasked_narratives
    mask_pattern = build_company_mask_pattern(
        [str((r.get("intake_meta") or {}).get("company") or "") for r in (train_rows + val_rows + eval_rows)]
    )
    tfidf_unmasked_clf = CFPBTfidfLogRegBaseline(mode="narrative_only", class_weight="balanced", random_seed=42).fit(train_rows)
    tfidf_unmasked_parsed, tfidf_unmasked_lat = tfidf_unmasked_clf.predict_parsed(eval_rows, confidence_tau=args.tau)
    tfidf_unmasked_metrics = evaluate_cfpb_predictions(
        gold_labels=gold_labels,
        parsed_outputs=tfidf_unmasked_parsed,
        latencies_ms=tfidf_unmasked_lat,
    )

    tfidf_narr_clf = CFPBTfidfLogRegBaseline(mode="narrative_masked", class_weight="balanced", random_seed=42).fit(train_rows)
    tfidf_narr_parsed, tfidf_narr_lat = tfidf_narr_clf.predict_parsed(eval_rows, confidence_tau=args.tau)
    tfidf_narr_metrics = evaluate_cfpb_predictions(
        gold_labels=gold_labels,
        parsed_outputs=tfidf_narr_parsed,
        latencies_ms=tfidf_narr_lat,
    )
    print(
        f"[tfidf_logreg_narrative_masked] acc={tfidf_narr_metrics['accuracy']} "
        f"(95% boot CI {tfidf_narr_metrics['accuracy_bootstrap_95ci']}) "
        f"macro_f1={tfidf_narr_metrics['macro_f1']} aurc={tfidf_narr_metrics['risk_coverage_curve']['aurc']}",
        flush=True,
    )

    tfidf_clf = CFPBTfidfLogRegBaseline(mode="combined_masked_no_company", class_weight="balanced", random_seed=42).fit(train_rows)
    tfidf_parsed, tfidf_lat = tfidf_clf.predict_parsed(eval_rows, confidence_tau=args.tau)
    tfidf_metrics = evaluate_cfpb_predictions(
        gold_labels=gold_labels,
        parsed_outputs=tfidf_parsed,
        latencies_ms=tfidf_lat,
    )
    print(
        f"[tfidf_logreg_combined_masked_no_company] acc={tfidf_metrics['accuracy']} "
        f"(95% boot CI {tfidf_metrics['accuracy_bootstrap_95ci']}) "
        f"macro_f1={tfidf_metrics['macro_f1']} aurc={tfidf_metrics['risk_coverage_curve']['aurc']}",
        flush=True,
    )

    use_logprob = not args.free_text_confidence
    concise_targets = not args.full_template_targets
    mode_tag = f"{'logprob' if use_logprob else 'gen'}_{'masked' if mask_narratives else 'raw'}"
    cache_key = f"{args.base_model}_{mode_tag}_n{len(eval_rows)}_{hash_check['sha256'][:10]}"

    # 2. Untuned Base Model (Zero-Shot) & 3. Few-Shot Prompted Base Model (with stage caching)
    base_untuned_cache = cache_dir / f"base_untuned_{cache_key}.json"
    base_fewshot_cache = cache_dir / f"base_fewshot_{cache_key}.json"

    base_model = None
    base_tok = None
    if base_untuned_cache.exists():
        base_untuned_metrics = json.loads(base_untuned_cache.read_text(encoding="utf-8"))
        print("[base_untuned] loaded from stage cache", flush=True)
    else:
        base_model, base_tok = _load_base_model_and_tokenizer(preset.hf_model_id, use_cuda=use_cuda)
        base_untuned_metrics = _generate_batch_eval(
            model=base_model,
            tokenizer=base_tok,
            eval_rows=eval_rows,
            few_shot_examples=None,
            max_new_tokens=args.max_new_tokens,
            confidence_tau=args.tau,
            label="base_untuned",
            use_logprob_confidence=use_logprob,
            mask_company_in_narrative=mask_narratives,
            compiled_mask_pattern=mask_pattern,
        )
        base_untuned_cache.write_text(json.dumps(base_untuned_metrics, indent=2), encoding="utf-8")
    print(
        f"[base_untuned] acc={base_untuned_metrics['accuracy']} macro_f1={base_untuned_metrics['macro_f1']} "
        f"valid={base_untuned_metrics['strict_format_validity_rate']} rho={base_untuned_metrics['boundary_escalation_rate_rho']}",
        flush=True,
    )

    if base_fewshot_cache.exists():
        base_fewshot_metrics = json.loads(base_fewshot_cache.read_text(encoding="utf-8"))
        print("[base_prompted_fewshot] loaded from stage cache", flush=True)
    else:
        if base_model is None:
            base_model, base_tok = _load_base_model_and_tokenizer(preset.hf_model_id, use_cuda=use_cuda)
        base_fewshot_metrics = _generate_batch_eval(
            model=base_model,
            tokenizer=base_tok,
            eval_rows=eval_rows,
            few_shot_examples=few_shot_examples,
            max_new_tokens=args.max_new_tokens,
            confidence_tau=args.tau,
            label="base_prompted_fewshot",
            use_logprob_confidence=use_logprob,
            mask_company_in_narrative=mask_narratives,
            compiled_mask_pattern=mask_pattern,
        )
        base_fewshot_cache.write_text(json.dumps(base_fewshot_metrics, indent=2), encoding="utf-8")
    print(
        f"[base_prompted_fewshot] acc={base_fewshot_metrics['accuracy']} macro_f1={base_fewshot_metrics['macro_f1']} "
        f"valid={base_fewshot_metrics['strict_format_validity_rate']} rho={base_fewshot_metrics['boundary_escalation_rate_rho']}",
        flush=True,
    )

    # Free base_model memory before training
    if base_model is not None:
        del base_model
    if use_cuda:
        torch.cuda.empty_cache()

    # 4. Multi-Seed Tuned LoRA / QLoRA (with per-seed caching)
    seed_runs: List[Dict[str, Any]] = []
    seed_eval_metrics: List[Dict[str, Any]] = []

    for seed in args.seeds:
        seed_cache = cache_dir / f"tuned_seed_{seed}_s{args.max_steps}_{cache_key}.json"
        if seed_cache.exists():
            cached = json.loads(seed_cache.read_text(encoding="utf-8"))
            train_info = cached["train_info"]
            ev = cached["ev"]
            print(f"[tuned_seed_{seed}] loaded from stage cache", flush=True)
        else:
            print(f"\n--- Training LoRA seed={seed} ---", flush=True)
            run_dir = args.output_dir / f"seed_{seed}"
            train_info = _train_one_seed(
                model_id=preset.hf_model_id,
                train_rows=train_rows,
                val_rows=val_rows,
                output_dir=run_dir,
                seed=seed,
                use_cuda=use_cuda,
                lora_r=args.lora_r,
                lora_alpha=args.lora_alpha,
                learning_rate=args.learning_rate,
                max_steps=args.max_steps,
                num_epochs=args.num_epochs,
                max_seq_length=args.max_seq_length,
                concise_verdict_targets=concise_targets,
                mask_company_in_narrative=mask_narratives,
                compiled_mask_pattern=mask_pattern,
            )
            print(
                f"[seed={seed} trained] train_loss={train_info['train_loss']} "
                f"val_loss={train_info['val_loss']} ({train_info['train_duration_seconds']}s)",
                flush=True,
            )

            # Evaluate trained seed adapter on identical held-out D_eval
            eval_base, eval_tok = _load_base_model_and_tokenizer(preset.hf_model_id, use_cuda=use_cuda)
            peft_model = PeftModel.from_pretrained(eval_base, train_info["adapter_dir"])
            ev = _generate_batch_eval(
                model=peft_model,
                tokenizer=eval_tok,
                eval_rows=eval_rows,
                few_shot_examples=None,
                max_new_tokens=args.max_new_tokens,
                confidence_tau=args.tau,
                label=f"tuned_seed_{seed}",
                use_logprob_confidence=use_logprob,
                mask_company_in_narrative=mask_narratives,
                compiled_mask_pattern=mask_pattern,
            )
            seed_cache.write_text(
                json.dumps({"train_info": train_info, "ev": ev}, indent=2),
                encoding="utf-8",
            )
            del peft_model, eval_base
            if use_cuda:
                torch.cuda.empty_cache()

        print(
            f"[tuned_seed_{seed}] acc={ev['accuracy']} macro_f1={ev['macro_f1']} "
            f"valid={ev['strict_format_validity_rate']} rho={ev['boundary_escalation_rate_rho']}",
            flush=True,
        )

        seed_runs.append(
            {
                **train_info,
                "eval_metrics": _strip_private(ev),
            }
        )
        seed_eval_metrics.append(ev)

    # Separate training-seed stability (per-seed values + mean/SD) from test-set bootstrap CIs
    tuned_summary = {
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "train_loss": summarize_seed_stability([r["train_loss"] for r in seed_runs]),
        "val_loss": summarize_seed_stability([r["val_loss"] for r in seed_runs]),
        "accuracy": summarize_seed_stability([m["accuracy"] for m in seed_eval_metrics]),
        "balanced_accuracy": summarize_seed_stability([m["balanced_accuracy"] for m in seed_eval_metrics]),
        "macro_f1": summarize_seed_stability([m["macro_f1"] for m in seed_eval_metrics]),
        "strict_format_validity_rate": summarize_seed_stability(
            [m["strict_format_validity_rate"] for m in seed_eval_metrics]
        ),
        "boundary_escalation_rate_rho": summarize_seed_stability(
            [m["boundary_escalation_rate_rho"] for m in seed_eval_metrics]
        ),
        "median_latency_ms": summarize_seed_stability(
            [m["median_latency_ms"] for m in seed_eval_metrics]
        ),
    }

    # ONE pre-registered primary McNemar test (Amendment v1.1: tuned_lora seed=42 vs tfidf_logreg_narrative_masked)
    primary_seed = args.seeds[0]
    primary_ev = seed_eval_metrics[0]
    primary_baseline_name = "tfidf_logreg_narrative_masked" if mask_narratives else "tfidf_logreg_narrative_only"
    primary_baseline_metrics = tfidf_narr_metrics if mask_narratives else tfidf_unmasked_metrics
    prespecified_primary = {
        "comparison": (
            f"tuned_lora (pre-registered seed={primary_seed}) vs {primary_baseline_name} "
            f"on D_eval (N={len(eval_rows)})"
        ),
        "accuracy_mcnemar": mcnemar_correctness_test(
            primary_baseline_metrics["_correct_flags"], primary_ev["_correct_flags"], alpha=0.05
        ),
        "paired_bootstrap_delta": paired_bootstrap_delta_ci(
            gold_labels=gold_labels,
            baseline_preds=primary_baseline_metrics["_predictions"],
            treatment_preds=primary_ev["_predictions"],
        ),
        "escalation_rho_mcnemar": mcnemar_paired_test(
            primary_baseline_metrics["_escalated_flags"], primary_ev["_escalated_flags"], alpha=0.05
        ).to_dict(),
        "power_for_10pp_effect": power_analysis_mcnemar(
            rho_baseline=0.55, rho_treatment=0.45, observed_n_eval=len(eval_rows), alpha=0.05
        ).to_dict(),
    }

    # All additional comparisons explicitly labeled EXPLORATORY with Holm-Bonferroni FWER correction
    exploratory_tests: Dict[str, Dict[str, Any]] = {
        f"seed{primary_seed}_vs_tfidf_narrative_unmasked": mcnemar_correctness_test(
            tfidf_unmasked_metrics["_correct_flags"], primary_ev["_correct_flags"]
        ),
        f"seed{primary_seed}_vs_base_untuned": mcnemar_correctness_test(
            base_untuned_metrics["_correct_flags"], primary_ev["_correct_flags"]
        ),
        f"seed{primary_seed}_vs_tfidf_combined_masked": mcnemar_correctness_test(
            tfidf_metrics["_correct_flags"], primary_ev["_correct_flags"]
        ),
        f"seed{primary_seed}_vs_rules_baseline": mcnemar_correctness_test(
            rules_metrics["_correct_flags"], primary_ev["_correct_flags"]
        ),
        f"seed{primary_seed}_vs_base_fewshot": mcnemar_correctness_test(
            base_fewshot_metrics["_correct_flags"], primary_ev["_correct_flags"]
        ),
        "tfidf_narrative_masked_vs_base_untuned": mcnemar_correctness_test(
            base_untuned_metrics["_correct_flags"], tfidf_narr_metrics["_correct_flags"]
        ),
    }
    for s_idx in range(1, len(args.seeds)):
        s_id = args.seeds[s_idx]
        exploratory_tests[f"seed{s_id}_vs_{primary_baseline_name}"] = mcnemar_correctness_test(
            primary_baseline_metrics["_correct_flags"], seed_eval_metrics[s_idx]["_correct_flags"]
        )
    holm_adj = holm_bonferroni_adjust(
        {k: v["p_value_two_sided_exact"] for k, v in exploratory_tests.items()}
    )
    for k, v in exploratory_tests.items():
        v["p_value_holm_bonferroni"] = holm_adj[k]
        v["significant_after_holm_alpha_0_05"] = holm_adj[k] < 0.05

    eff_batch = 16 if use_cuda else 2
    steps_per_epoch = max(1, len(train_rows) // eff_batch)
    actual_epochs_trained = (
        round(args.max_steps / steps_per_epoch, 2) if args.max_steps > 0 else float(args.num_epochs)
    )

    # Optional promotion of lowest-val-loss real-data adapter to artifacts/active_adapter
    promoted_path: Optional[str] = None
    if args.promote_best and seed_runs:
        best = min(seed_runs, key=lambda r: r["val_loss"])
        dst = Path("artifacts/active_adapter")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(best["adapter_dir"], dst)
        (dst / "adapter_manifest.json").write_text(
            json.dumps(
                {
                    "adapter_name": f"cfpb-{args.base_model}-seed{best['seed']}",
                    "run_id": f"cfpb-seed-{best['seed']}",
                    "base_model_id": preset.hf_model_id,
                    "val_loss": best["val_loss"],
                    "train_loss": best["train_loss"],
                    "dataset": CFPB_DATASET_PROVENANCE["dataset_name"],
                    "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        promoted_path = str(dst)

    report = {
        "benchmark": "Real CFPB Consumer Complaints Multi-Seed Evaluation (Zero Synthetic Data)",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_provenance": CFPB_DATASET_PROVENANCE,
        "split_manifest": manifest,
        "eval_split_integrity": hash_check,
        "n_eval_evaluated": len(eval_rows),
        "model_config": {
            "base_model_preset": args.base_model,
            "hf_model_id": preset.hf_model_id,
            "cuda_used": use_cuda,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
            "num_epochs": args.num_epochs,
            "effective_epochs_trained": actual_epochs_trained,
            "undertrained_warning": actual_epochs_trained < 1.0,
            "use_logprob_confidence": use_logprob,
            "concise_verdict_targets": concise_targets,
            "mask_company_in_narrative": mask_narratives,
            "natural_distribution": args.natural_distribution,
            "confidence_tau": args.tau,
            "seeds": args.seeds,
        },
        "baselines": {
            "rules_baseline": _strip_private(rules_metrics),
            "tfidf_logreg_narrative_only_unmasked": _strip_private(tfidf_unmasked_metrics),
            "tfidf_logreg_narrative_masked": _strip_private(tfidf_narr_metrics),
            "tfidf_logreg_combined_masked_no_company": _strip_private(tfidf_metrics),
            "base_untuned_zeroshot": _strip_private(base_untuned_metrics),
            "base_prompted_fewshot": _strip_private(base_fewshot_metrics),
        },
        "tuned_lora_training_seed_stability": tuned_summary,
        "tuned_lora_per_seed_runs": seed_runs,
        "prespecified_primary_mcnemar": prespecified_primary,
        "exploratory_mcnemar_holm_bonferroni": exploratory_tests,
        "promoted_active_adapter": promoted_path,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "cfpb_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
