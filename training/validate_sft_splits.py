#!/usr/bin/env python3
"""Validate prepared MathMentor train/validation/test JSONL splits.

Designed for output from prepare_all_sft.py. Checks structure, empty content,
duplicates, domain coverage, and first-user-prompt leakage across splits.
Does not alter files and does not certify factual correctness.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def inspect_split(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts = collections.Counter()
    hashes: set[str] = set()
    with open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                counts["blank_lines"] += 1
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: malformed JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: record must be an object")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_no}: messages must contain at least two turns")
            cleaned_roles = []
            for index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(f"{path}:{line_no}: message {index} must be an object")
                role, content = message.get("role"), message.get("content")
                if role not in {"system", "user", "assistant"}:
                    raise ValueError(f"{path}:{line_no}: unsupported role at message {index}")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"{path}:{line_no}: empty/non-text content at message {index}")
                cleaned_roles.append(role)
            dialogue = [role for role in cleaned_roles if role != "system"]
            if not dialogue or dialogue[0] != "user" or dialogue[-1] != "assistant":
                raise ValueError(f"{path}:{line_no}: dialogue must start with user and end with assistant")
            if any(role != ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(dialogue)):
                raise ValueError(f"{path}:{line_no}: user/assistant turns do not alternate")
            domain = row.get("domain")
            if not isinstance(domain, str) or not domain.strip():
                raise ValueError(f"{path}:{line_no}: missing domain label")
            canonical = json.dumps(
                [{"role": m["role"], "content": normalize(m["content"])} for m in messages],
                ensure_ascii=False, sort_keys=True,
            )
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if digest in hashes:
                raise ValueError(f"{path}:{line_no}: duplicate conversation within split")
            hashes.add(digest)
            first_user = next(m["content"] for m in messages if m["role"] == "user")
            counts["records"] += 1
            counts["domains:" + domain] += 1
            rows.append({"first_user_key": domain + "\0" + normalize(first_user), "digest": digest})
    if not rows:
        raise ValueError(f"{path}: split is empty")
    return rows, {
        "records": counts["records"],
        "domain_counts": dict(sorted(
            (key.removeprefix("domains:"), value)
            for key, value in counts.items() if key.startswith("domains:")
        )),
        "blank_lines": counts["blank_lines"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("training/data/combined_sft"))
    parser.add_argument("--min-train", type=int, default=100)
    args = parser.parse_args()

    split_rows: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {"status": "PASS", "splits": {}}
    try:
        for name in ("train", "validation", "test"):
            rows, summary = inspect_split(args.data_dir / f"{name}.jsonl")
            split_rows[name] = rows
            report["splits"][name] = summary
        if report["splits"]["train"]["records"] < args.min_train:
            raise ValueError(
                f"training split has {report['splits']['train']['records']} records; "
                f"minimum is {args.min_train}"
            )
        seen_prompts: dict[str, str] = {}
        leakage = []
        for split, rows in split_rows.items():
            for row in rows:
                key = row["first_user_key"]
                previous = seen_prompts.get(key)
                if previous is not None and previous != split:
                    leakage.append((previous, split))
                else:
                    seen_prompts[key] = split
        if leakage:
            raise ValueError(
                f"first-user-prompt leakage detected across splits ({len(leakage)} repeated prompts)"
            )
        report["total_records"] = sum(x["records"] for x in report["splits"].values())
        report["cross_split_prompt_leakage"] = 0
        report["note"] = (
            "Structural and split-isolation checks only; this does not verify factual accuracy, "
            "instruction quality, licensing, or model performance."
        )
    except (OSError, UnicodeError, ValueError) as exc:
        report["status"] = "FAIL"
        report["error"] = str(exc)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
