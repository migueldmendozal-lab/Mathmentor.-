#!/usr/bin/env python3
"""Merge repo SFT data and extra JSONL/JSONL.GZ uploads; deduplicate and split."""
from __future__ import annotations
import argparse, gzip, hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

ALLOWED_ROLES = {"system", "user", "assistant"}

def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()

def load_rows(path: Path) -> Iterator[dict[str, Any]]:
    with open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
            yield row

def validate_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    cleaned = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = str(message.get("role", "")).strip()
        content = message.get("content")
        if role not in ALLOWED_ROLES or not isinstance(content, str) or not content.strip():
            return None
        cleaned.append({"role": role, "content": content.strip()})
    if cleaned[-1]["role"] != "assistant":
        return None
    dialogue = [m["role"] for m in cleaned if m["role"] != "system"]
    if not dialogue or dialogue[0] != "user":
        return None
    if any(role != ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(dialogue)):
        return None
    return cleaned

def source_domain(row: dict[str, Any], path: Path) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    for key in ("domain", "subject_area", "subject", "topic"):
        value = metadata.get(key) or row.get(key)
        if isinstance(value, str) and value.strip():
            return re.sub(r"[^a-z0-9_-]+", "_", value.strip().lower())[:64]
    name = path.name.lower()
    if "verified_unique" in name or "math" in name:
        return "math_tutoring"
    if "natural" in name or "conversation" in name:
        return "general_conversation"
    return "general_subjects"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-data", type=Path, default=Path("training/data"))
    ap.add_argument("--extra", type=Path, action="append", default=[], help="Extra user JSONL or JSONL.GZ; repeat for multiple files")
    ap.add_argument("--output-dir", type=Path, default=Path("training/data/combined_sft"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--validation-ratio", type=float, default=0.03)
    ap.add_argument("--test-ratio", type=float, default=0.02)
    args = ap.parse_args()
    if args.validation_ratio <= 0 or args.test_ratio <= 0 or args.validation_ratio + args.test_ratio >= 0.5:
        raise SystemExit("Validation/test ratios must be positive and sum to less than 0.5")

    sources = sorted(p for p in args.repo_data.rglob("*") if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz")))
    for extra in args.extra:
        if not extra.is_file() or not (extra.name.endswith(".jsonl") or extra.name.endswith(".jsonl.gz")):
            raise SystemExit(f"Extra source must exist and be .jsonl or .jsonl.gz: {extra}")
        sources.append(extra)
    sources = [p for p in sources if not any(part in {"combined_sft", "processed", "splits"} for part in p.parts)]
    if not sources:
        raise SystemExit(f"No JSONL sources found under {args.repo_data}; pass uploads with --extra")

    seen, examples = set(), []
    rejected = 0
    source_counts, duplicate_counts, domain_counts = Counter(), Counter(), Counter()
    for path in sources:
        for row in load_rows(path):
            messages = validate_messages(row)
            if messages is None:
                rejected += 1
                continue
            canonical = [{"role": m["role"], "content": normalize(m["content"])} for m in messages]
            key = hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if key in seen:
                duplicate_counts[path.name] += 1
                continue
            seen.add(key)
            domain = source_domain(row, path)
            examples.append({"messages": messages, "domain": domain, "source_file": path.name})
            source_counts[path.name] += 1
            domain_counts[domain] += 1

    if len(examples) < 100:
        raise SystemExit(f"Only {len(examples)} valid unique examples found; refusing to create a weak run")

    # Group identical first user prompts so a prompt cannot appear in both train and evaluation.
    groups = defaultdict(list)
    for i, example in enumerate(examples):
        first_user = next(m["content"] for m in example["messages"] if m["role"] == "user")
        group_key = example["domain"] + "\0" + normalize(first_user)
        groups[group_key].append(i)
    by_domain = defaultdict(list)
    for key in groups:
        by_domain[key.split("\0", 1)[0]].append(key)

    rng = random.Random(args.seed)
    assignment = {}
    for domain, keys in sorted(by_domain.items()):
        rng.shuffle(keys)
        n = len(keys)
        n_test = max(1, round(n * args.test_ratio)) if n >= 5 else 0
        n_val = max(1, round(n * args.validation_ratio)) if n >= 5 else 0
        while n_test + n_val >= n and n_test + n_val > 0:
            if n_val >= n_test and n_val:
                n_val -= 1
            elif n_test:
                n_test -= 1
        for i, key in enumerate(keys):
            assignment[key] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"

    splits = {"train": [], "validation": [], "test": []}
    for group_key, indices in groups.items():
        split = assignment[group_key]
        for idx in indices:
            splits[split].append({"messages": examples[idx]["messages"], "domain": examples[idx]["domain"]})
    for rows in splits.values():
        rng.shuffle(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (args.output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "total_valid_unique_examples": len(examples),
        "rejected_invalid_records": rejected,
        "exact_duplicate_conversations_removed": sum(duplicate_counts.values()),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "source_counts_after_deduplication": dict(sorted(source_counts.items())),
        "duplicates_removed_by_source": dict(sorted(duplicate_counts.items())),
        "domain_counts_before_split": dict(sorted(domain_counts.items())),
        "split_method": "deterministic domain-stratified split grouped by normalized first user prompt",
        "seed": args.seed,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
