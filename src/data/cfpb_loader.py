"""Real Public Dataset Loader: CFPB Consumer Complaint Database (CC0 1.0 Public Domain).

Data source & verified terms of use:
  - Source: Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database API v1
    https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/
  - License: CC0 1.0 Universal Public Domain Dedication / U.S. Federal Government work
    (17 U.S.C. § 105). Open programmatic access without API keys; research and commercial
    use permitted.
  - Privacy & caveats: Narratives are pre-scrubbed of PII (`XXXX`) by the CFPB; do not
    attempt consumer re-identification. Complaints represent consumer allegations and
    company-reported outcomes, not adjudicated findings of wrongdoing.

Label mapping (strictly derived from real CFPB `company_response`, NEVER leaked into inputs):
  - `approve`  <- "Closed with monetary relief"      (financial refund / monetary remediation)
  - `deny`     <- "Closed with explanation"          (company defended/explained without relief)
  - `escalate` <- "Closed with non-monetary relief"  (non-monetary specialist / bureau / account remediation)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from sklearn.model_selection import train_test_split

from src.data.quality import deduplicate_examples
from src.schema import CanonicalVerdict

CFPB_API_BASE = (
    "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
)

CFPB_HF_DATASET_ID = "Mouwiya/cfpb-consumer-complaints"

CFPB_DATASET_PROVENANCE: Dict[str, str] = {
    "dataset_name": "CFPB Consumer Complaint Database (Real Public Complaints)",
    "upstream_source": "https://www.consumerfinance.gov/data-research/consumer-complaints/",
    "hf_parquet_mirror": CFPB_HF_DATASET_ID,
    "license": "CC0 1.0 Universal (Public Domain Dedication; U.S. Government Work 17 U.S.C. § 105)",
    "pii_note": "Narratives pre-scrubbed by CFPB (XXXX tokens); no re-identification attempted.",
    "caveat": (
        "Complaints reflect consumer allegations and company-reported closure categories, "
        "not adjudicated legal findings. Mapping 'Closed with non-monetary relief' to "
        "'escalate' is a proxy for non-monetary specialist remediation rather than a direct "
        "HITL audit label. Balanced subsampling alters natural priors, so natural-distribution "
        "evaluations are reported alongside balanced splits."
    ),
    "label_mapping": (
        "approve='Closed with monetary relief', "
        "deny='Closed with explanation', "
        "escalate='Closed with non-monetary relief'"
    ),
}

CFPB_RESPONSE_TO_VERDICT: Dict[str, CanonicalVerdict] = {
    "Closed with monetary relief": "approve",
    "Closed with explanation": "deny",
    "Closed with non-monetary relief": "escalate",
}

CFPB_RULES_SNAPSHOT = """CFPB_DISPUTE_POLICY_v1:
Predict the resolution outcome for a real consumer financial dispute from intake metadata and consumer narrative ONLY:
1. approve (monetary relief): clear billing error, unauthorized charge, fee overcharge, failed refund, or concrete monetary loss warranting financial restitution.
2. deny (closed with explanation): complaint is addressed by policy/contract explanation without financial refund or account correction (e.g., disclosed terms, valid charges, or insufficient claim of monetary error).
3. escalate (non-monetary relief / specialist remediation): requires account/bureau/specialist intervention rather than direct cash refund (e.g., credit report correction, document update, account closure/reinstatement, or complex investigation).
Respond strictly with:
verdict: <approve|deny|escalate>
confidence: <0.00-1.00>
rationale: <one concise evidence-grounded sentence citing the narrative and issue>"""


_GENERIC_CORP_TOKENS = frozenset(
    {
        "bank",
        "banking",
        "financial",
        "finance",
        "group",
        "holdings",
        "holding",
        "corp",
        "corporation",
        "company",
        "co",
        "inc",
        "llc",
        "na",
        "national",
        "association",
        "services",
        "service",
        "solutions",
        "credit",
        "card",
        "cards",
        "usa",
        "us",
        "america",
        "american",
        "federal",
        "union",
        "savings",
        "trust",
        "capital",
        "first",
        "one",
        "north",
        "south",
        "west",
        "east",
        "united",
        "states",
        "consumer",
        "global",
        "international",
        "partners",
        "solutions",
        "technologies",
        "technology",
        "systems",
        "payment",
        "payments",
        "online",
        "digital",
        "retail",
        "auto",
        "home",
        "mortgage",
        "loan",
        "loans",
        "funding",
        "lending",
        "the",
        "and",
        "of",
        "for",
    }
)

_COMMON_INSTITUTION_ALIASES: Tuple[str, ...] = (
    "jpmorgan chase",
    "jp morgan",
    "jpmorgan",
    "chase",
    "bank of america",
    "bofa",
    "boa",
    "wells fargo",
    "wellsfargo",
    "capital one",
    "capitalone",
    "citibank",
    "citigroup",
    "citi",
    "american express",
    "amex",
    "discover",
    "synchrony",
    "barclays",
    "barclaycard",
    "paypal",
    "venmo",
    "zelle",
    "cash app",
    "cashapp",
    "chime",
    "usaa",
    "navy federal",
    "pnc",
    "truist",
    "td bank",
    "u.s. bank",
    "us bank",
    "usbank",
    "ally",
    "sofi",
    "goldman sachs",
    "marcus",
    "apple card",
    "robinhood",
    "coinbase",
    "klarna",
    "affirm",
    "comenity",
    "bread financial",
    "credit one",
    "creditone",
    "mission lane",
    "avant",
    "petal",
    "mercury",
    "revolut",
    "wise",
    "transferwise",
    "western union",
    "moneygram",
    "remitly",
    "regions",
    "huntington",
    "keybank",
    "fifth third",
    "citizens bank",
    "m&t bank",
    "bmo",
    "hsbc",
    "santander",
    "flagstar",
    "varomoney",
    "varo",
    "current",
    "dave",
    "experian",
    "equifax",
    "transunion",
    "block, inc",
    "square",
    "stripe",
    "amex",
    "b of a",
    "cap one",
    "capone",
    "imprint",
    "webbank",
    "celtic bank",
    "coastal community",
    "pathward",
    "metabank",
    "green dot",
    "greendot",
    "netspend",
    "bilt",
    "nbt",
    "nbt bank",
)


def build_company_mask_pattern(company_names: Sequence[str] = ()) -> re.Pattern[str]:
    """Compile a case-insensitive regex matching known financial institution names & distinctive tokens."""
    phrases: set[str] = set(_COMMON_INSTITUTION_ALIASES)
    for raw in company_names:
        name = str(raw or "").strip().lower()
        if not name or name == "unknown":
            continue
        # Add full normalized name and stripped legal suffix variants
        cleaned = re.sub(r"[^a-z0-9&.\-\s]", " ", name)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) >= 4:
            phrases.add(cleaned)
        # Add distinctive non-generic tokens (>= 4 chars) from company names
        for tok in re.findall(r"[a-z]{4,}", cleaned):
            if tok not in _GENERIC_CORP_TOKENS:
                phrases.add(tok)

    # Sort longest first so multi-word phrases like "bank of america" match before shorter tokens
    ordered = sorted(phrases, key=len, reverse=True)
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)"
    return re.compile(pattern, flags=re.IGNORECASE)


_DEFAULT_INSTITUTION_PATTERN: Optional[re.Pattern[str]] = None
_COMPANY_SPECIFIC_PATTERN_CACHE: Dict[str, Optional[re.Pattern[str]]] = {}


def _get_default_institution_pattern() -> re.Pattern[str]:
    global _DEFAULT_INSTITUTION_PATTERN
    if _DEFAULT_INSTITUTION_PATTERN is None:
        ordered = sorted(set(_COMMON_INSTITUTION_ALIASES), key=len, reverse=True)
        _DEFAULT_INSTITUTION_PATTERN = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)",
            flags=re.IGNORECASE,
        )
    return _DEFAULT_INSTITUTION_PATTERN


def _get_company_specific_pattern(company_name: str) -> Optional[re.Pattern[str]]:
    key = company_name.strip().lower()
    if not key or key == "unknown":
        return None
    if key in _COMPANY_SPECIFIC_PATTERN_CACHE:
        return _COMPANY_SPECIFIC_PATTERN_CACHE[key]
    phrases: set[str] = set()
    cleaned = re.sub(r"[^a-z0-9&.\-\s]", " ", key)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) >= 4:
        phrases.add(cleaned)
    for tok in re.findall(r"[a-z]{4,}", cleaned):
        if tok not in _GENERIC_CORP_TOKENS:
            phrases.add(tok)
    if not phrases:
        _COMPANY_SPECIFIC_PATTERN_CACHE[key] = None
        return None
    ordered = sorted(phrases, key=len, reverse=True)
    pat = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in ordered) + r")(?!\w)", flags=re.IGNORECASE)
    _COMPANY_SPECIFIC_PATTERN_CACHE[key] = pat
    return pat


def mask_company_names_in_narrative(
    narrative: str,
    company_name: Optional[str] = None,
    compiled_pattern: Optional[re.Pattern[str]] = None,
) -> str:
    """Replace institution names inside consumer narratives with `[INSTITUTION]`."""
    text = str(narrative or "")
    if compiled_pattern is not None:
        masked = compiled_pattern.sub("[INSTITUTION]", text)
    else:
        masked = _get_default_institution_pattern().sub("[INSTITUTION]", text)
        if company_name:
            comp_pat = _get_company_specific_pattern(company_name)
            if comp_pat is not None:
                masked = comp_pat.sub("[INSTITUTION]", masked)
    # Collapse repeated adjacent masks like "[INSTITUTION] [INSTITUTION]"
    masked = re.sub(r"(\[INSTITUTION\]\s*){2,}", "[INSTITUTION] ", masked)
    return masked.strip()


def _clean_narrative(text: str, max_chars: int = 420) -> str:
    """Normalize whitespace and bound narrative length for deterministic tokenization."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def build_cfpb_system_prompt() -> str:
    return (
        "You are a Financial Dispute Resolution Auditor trained on real CFPB consumer complaints. "
        "Classify each dispute strictly into approve (monetary relief), deny (explanation only), "
        "or escalate (non-monetary specialist remediation) using ONLY the intake metadata and narrative. "
        "Output exactly three lines: verdict, confidence (0.00-1.00), and rationale."
    )


def build_cfpb_user_prompt(
    intake_meta: Dict[str, Any],
    narrative: str,
    rules_snapshot: str = CFPB_RULES_SNAPSHOT,
    include_company: bool = False,
    mask_company_in_narrative: bool = True,
    compiled_mask_pattern: Optional[re.Pattern[str]] = None,
) -> str:
    """Leak-free prompt containing ONLY pre-submission intake fields and scrubbed consumer narrative.

    By default (`include_company=False`, `mask_company_in_narrative=True`), excludes `company`
    metadata AND masks inline bank/institution names inside consumer narratives with
    `[INSTITUTION]` so a single-institution auditor cannot rely on cross-bank shortcuts.
    Strictly excludes all post-submission fields (`company_response`, `company_public_response`,
    `timely_response`, `consumer_disputed`).
    """
    safe_meta: Dict[str, Any] = {
        "complaint_id": intake_meta.get("complaint_id"),
        "product": intake_meta.get("product"),
        "sub_product": intake_meta.get("sub_product"),
        "issue": intake_meta.get("issue"),
        "sub_issue": intake_meta.get("sub_issue"),
        "state": intake_meta.get("state"),
        "submitted_via": intake_meta.get("submitted_via"),
        "tags": intake_meta.get("tags"),
    }
    if include_company:
        safe_meta["company"] = intake_meta.get("company")
    rendered_narrative = (
        mask_company_names_in_narrative(
            narrative,
            company_name=str(intake_meta.get("company") or ""),
            compiled_pattern=compiled_mask_pattern,
        )
        if mask_company_in_narrative
        else narrative
    )
    return (
        f"POLICY:\n{rules_snapshot.strip()}\n\n"
        f"INTAKE_METADATA: {json.dumps(safe_meta, sort_keys=True, ensure_ascii=False)}\n"
        f"CONSUMER_NARRATIVE: {_clean_narrative(rendered_narrative)}\n\n"
        "RESPONSE FORMAT:\n"
        "verdict: <approve|deny|escalate>\n"
        "confidence: <0.00-1.00>\n"
        "rationale: <concise evidence-grounded sentence>"
    )


def build_cfpb_messages(
    intake_meta: Dict[str, Any],
    narrative: str,
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    include_company: bool = False,
    mask_company_in_narrative: bool = True,
    compiled_mask_pattern: Optional[re.Pattern[str]] = None,
) -> List[Dict[str, str]]:
    """Build chat messages (zero-shot or few-shot) identical across train and eval."""
    meta_keys = (
        ("complaint_id", "product", "sub_product", "issue", "sub_issue", "company", "state", "submitted_via", "tags")
        if include_company
        else ("complaint_id", "product", "sub_product", "issue", "sub_issue", "state", "submitted_via", "tags")
    )

    def _render_narr(text: str, meta: Dict[str, Any], max_chars: int = 420) -> str:
        t = (
            mask_company_names_in_narrative(
                text,
                company_name=str(meta.get("company") or ""),
                compiled_pattern=compiled_mask_pattern,
            )
            if mask_company_in_narrative
            else text
        )
        return _clean_narrative(t, max_chars=max_chars)

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": build_cfpb_system_prompt()}
    ]
    if few_shot_examples:
        for idx, ex in enumerate(few_shot_examples):
            # Include full POLICY once on the first example, concise metadata+narrative on subsequent turns
            ex_content = (
                build_cfpb_user_prompt(
                    ex["intake_meta"],
                    ex["narrative"],
                    include_company=include_company,
                    mask_company_in_narrative=mask_company_in_narrative,
                    compiled_mask_pattern=compiled_mask_pattern,
                )
                if idx == 0
                else (
                    f"INTAKE_METADATA: {json.dumps({k: ex['intake_meta'].get(k) for k in meta_keys}, sort_keys=True, ensure_ascii=False)}\n"
                    f"CONSUMER_NARRATIVE: {_render_narr(ex['narrative'], ex['intake_meta'], max_chars=240)}\n"
                    "Respond with verdict, confidence, and rationale."
                )
            )
            messages.append({"role": "user", "content": ex_content})
            messages.append({"role": "assistant", "content": ex["completion"]})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"INTAKE_METADATA: {json.dumps({k: intake_meta.get(k) for k in meta_keys}, sort_keys=True, ensure_ascii=False)}\n"
                    f"CONSUMER_NARRATIVE: {_render_narr(narrative, intake_meta)}\n\n"
                    "RESPONSE FORMAT:\n"
                    "verdict: <approve|deny|escalate>\n"
                    "confidence: <0.00-1.00>\n"
                    "rationale: <concise evidence-grounded sentence>"
                ),
            }
        )
    else:
        messages.append(
            {
                "role": "user",
                "content": build_cfpb_user_prompt(
                    intake_meta,
                    narrative,
                    include_company=include_company,
                    mask_company_in_narrative=mask_company_in_narrative,
                    compiled_mask_pattern=compiled_mask_pattern,
                ),
            }
        )
    return messages


def format_cfpb_target_completion(
    verdict: CanonicalVerdict,
    issue: str,
    sub_issue: Optional[str],
    product: str,
) -> str:
    """Structured supervised completion using intake issue metadata + real CFPB outcome."""
    detail = f"{issue} ({sub_issue})" if sub_issue else issue
    rationale_map = {
        "approve": (
            f"Real {product} dispute involving {detail} demonstrates direct financial/billing "
            "impact warranting monetary relief."
        ),
        "deny": (
            f"Real {product} dispute involving {detail} is resolved via account/policy explanation "
            "without direct monetary refund."
        ),
        "escalate": (
            f"Real {product} dispute involving {detail} requires specialist non-monetary "
            "remediation and compliance review."
        ),
    }
    return (
        f"verdict: {verdict}\n"
        f"confidence: 0.90\n"
        f"rationale: {rationale_map[verdict]}"
    )


def fetch_cfpb_complaints(
    *,
    per_class_limit: int = 120,
    total_limit: Optional[int] = None,
    natural_distribution: bool = False,
    products: Tuple[str, ...] = (
        "Credit card",
        "Credit card or prepaid card",
        "Checking or savings account",
        "Money transfer, virtual currency, or money service",
    ),
    hf_dataset_id: str = CFPB_HF_DATASET_ID,
    max_rows_scanned: int = 3_000_000,
    progress_every: int = 100_000,
    random_seed: int = 42,
) -> List[Dict[str, Any]]:
    """Stream real resolved CFPB complaints with narratives from the public CC0 Parquet mirror.

    When `natural_distribution=True`, preserves the true real-world CFPB closure distribution
    up to `total_limit` records (no class subsampling).
    When `natural_distribution=False`, performs **year-stratified balanced sampling** so
    `P(year | approve) == P(year | deny) == P(year | escalate)` identically, preventing
    chronological-order confounding across classes in the upstream Parquet stream.
    """
    import random as _random
    from collections import defaultdict as _defaultdict
    from datasets import load_dataset

    product_set = {p.lower() for p in products}
    counts: Dict[CanonicalVerdict, int] = {"approve": 0, "deny": 0, "escalate": 0}
    records: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    target_total = total_limit or (per_class_limit * 3)

    # For year-matched balanced sampling: reservoir-sample per (verdict, year)
    rng = _random.Random(random_seed)
    year_reservoirs: Dict[str, Dict[CanonicalVerdict, List[Dict[str, Any]]]] = _defaultdict(
        lambda: {"approve": [], "deny": [], "escalate": []}
    )
    year_seen: Dict[str, Dict[CanonicalVerdict, int]] = _defaultdict(
        lambda: {"approve": 0, "deny": 0, "escalate": 0}
    )

    def _matched_balanced_total() -> int:
        return sum(
            min(len(buckets["approve"]), len(buckets["deny"]), len(buckets["escalate"]))
            for buckets in year_reservoirs.values()
        )

    ds = load_dataset(hf_dataset_id, split="train", streaming=True)
    scanned = 0
    for src in ds:
        scanned += 1
        if scanned > max_rows_scanned:
            break
        if progress_every and scanned % progress_every == 0:
            if natural_distribution:
                print(
                    f"  [cfpb stream] scanned={scanned:,} collected={len(records):,} counts={dict(counts)}",
                    flush=True,
                )
            else:
                print(
                    f"  [cfpb stream] scanned={scanned:,} year_matched_per_class={_matched_balanced_total():,}/{per_class_limit:,} raw_counts={dict(counts)}",
                    flush=True,
                )

        prod = str(src.get("product") or "").strip()
        if prod.lower() not in product_set:
            continue

        actual_resp = str(
            src.get("company_response_to_consumer") or src.get("company_response") or ""
        ).strip()
        verdict = CFPB_RESPONSE_TO_VERDICT.get(actual_resp)
        if verdict is None:
            continue

        narrative_raw = src.get("consumer_complaint_narrative") or src.get("consumer_narrative")
        narrative = str(narrative_raw or "").strip()
        if not narrative or narrative.lower() == "none" or len(narrative) < 80:
            continue

        cid = str(src.get("complaint_id") or "").strip()
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)

        date_rec = str(src.get("date_received") or "").strip()
        year_bucket = date_rec[:4] if len(date_rec) >= 4 else "unknown"

        sub_prod = str(src.get("sub_product") or "None").strip()
        issue = str(src.get("issue") or "Unknown").strip()
        sub_issue = str(src.get("sub_issue") or "None").strip()
        intake_meta = {
            "complaint_id": cid,
            "date_received": date_rec,
            "product": prod,
            "sub_product": sub_prod,
            "issue": issue,
            "sub_issue": sub_issue,
            "company": str(src.get("company") or "Unknown").strip(),
            "state": str(src.get("state") or "Unknown").strip(),
            "submitted_via": str(src.get("submitted_via") or "Web").strip(),
            "tags": str(src.get("tags") or "None").strip(),
        }
        completion = format_cfpb_target_completion(
            verdict=verdict,
            issue=issue,
            sub_issue=None if sub_issue in ("", "None") else sub_issue,
            product=prod,
        )
        user_prompt = build_cfpb_user_prompt(intake_meta, narrative)
        row = {
            "example_id": f"cfpb-{cid}",
            "complaint_id": cid,
            "order_id": f"CFPB-{cid}",
            "intake_meta": intake_meta,
            "narrative": _clean_narrative(narrative),
            "raw_company_response": actual_resp,
            "resolved_verdict": verdict,
            "prompt": user_prompt,
            "completion": completion,
            "messages": [
                {"role": "system", "content": build_cfpb_system_prompt()},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": completion},
            ],
        }
        counts[verdict] += 1

        if natural_distribution:
            records.append(row)
            if len(records) >= target_total:
                break
        else:
            # Algorithm R reservoir sampling per (year, verdict) up to `per_class_limit`
            year_seen[year_bucket][verdict] += 1
            seen_k = year_seen[year_bucket][verdict]
            bucket = year_reservoirs[year_bucket][verdict]
            if len(bucket) < per_class_limit:
                bucket.append(row)
            else:
                j = rng.randint(0, seen_k - 1)
                if j < per_class_limit:
                    bucket[j] = row
            if _matched_balanced_total() >= per_class_limit:
                break

    if not natural_distribution:
        # Assemble exact year-matched balanced corpus: identical year counts across all 3 classes
        per_year_avail = {
            yr: min(len(b["approve"]), len(b["deny"]), len(b["escalate"]))
            for yr, b in sorted(year_reservoirs.items())
        }
        remaining = per_class_limit
        matched_records: List[Dict[str, Any]] = []
        for yr, avail in sorted(per_year_avail.items(), key=lambda kv: -kv[1]):
            take = min(avail, remaining)
            if take <= 0:
                continue
            for cls in ("approve", "deny", "escalate"):
                pool = list(year_reservoirs[yr][cls])
                rng.shuffle(pool)
                matched_records.extend(pool[:take])
            remaining -= take
            if remaining <= 0:
                break
        return matched_records

    return records


def _sha256_records(rows: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["example_id"]):
        payload = f"{row['example_id']}|{row['complaint_id']}|{row['resolved_verdict']}|{row['prompt']}"
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_cfpb_splits(
    *,
    raw_records: List[Dict[str, Any]],
    output_dir: Path,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    eval_frac: float = 0.20,
    dedup_threshold: float = 0.90,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Deduplicate real CFPB records, build stratified splits, and SHA-256 hash-lock D_eval."""
    if abs((train_frac + val_frac + eval_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + eval_frac must equal 1.0")

    # Near-duplicate filtering on real narratives
    class _Wrap:
        def __init__(self, row: Dict[str, Any]) -> None:
            self.row = row
            self.prompt = row["narrative"]
            self.canonical_context_signature = row["narrative"]
            self.resolution_layer = "human_review"

    wrapped = [_Wrap(r) for r in raw_records]
    deduped_wrap, dedup_stats = deduplicate_examples(
        wrapped,  # type: ignore[arg-type]
        similarity_threshold=dedup_threshold,
        max_per_cluster=1,
        seed=random_seed,
    )
    clean_records = [w.row for w in deduped_wrap]

    labels = [r["resolved_verdict"] for r in clean_records]
    train_rows, temp_rows = train_test_split(
        clean_records,
        test_size=(val_frac + eval_frac),
        stratify=labels,
        random_state=random_seed,
    )
    temp_labels = [r["resolved_verdict"] for r in temp_rows]
    rel_eval = eval_frac / (val_frac + eval_frac)
    val_rows, eval_rows = train_test_split(
        temp_rows,
        test_size=rel_eval,
        stratify=temp_labels,
        random_state=random_seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "cfpb_raw_deduped.jsonl"
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    eval_path = output_dir / "eval.jsonl"
    manifest_path = output_dir / "cfpb_split_manifest.json"

    _write_jsonl(raw_path, clean_records)
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)
    _write_jsonl(eval_path, eval_rows)

    manifest = {
        "provenance": CFPB_DATASET_PROVENANCE,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": random_seed,
        "deduplication": dedup_stats,
        "split_sizes": {
            "total_deduped": len(clean_records),
            "D_train": len(train_rows),
            "D_val": len(val_rows),
            "D_eval": len(eval_rows),
        },
        "class_distribution": {
            "D_train": dict(Counter(r["resolved_verdict"] for r in train_rows)),
            "D_val": dict(Counter(r["resolved_verdict"] for r in val_rows)),
            "D_eval": dict(Counter(r["resolved_verdict"] for r in eval_rows)),
        },
        "split_hashes": {
            "D_train_sha256": _sha256_records(train_rows),
            "D_val_sha256": _sha256_records(val_rows),
            "D_eval_sha256": _sha256_records(eval_rows),
        },
        "file_paths": {
            "raw_deduped": str(raw_path),
            "train": str(train_path),
            "val": str(val_path),
            "eval": str(eval_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
