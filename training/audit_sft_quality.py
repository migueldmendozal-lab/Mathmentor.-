#!/usr/bin/env python3
"""Non-destructive quality audit for MathMentor SFT JSONL/JSONL.GZ sources.

Prints aggregate diagnostics only; never prints training examples or answer text.
Supports ChatML-style messages/conversations and common instruction/prompt pairs.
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
from typing import Any, Iterable


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def norm_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    return {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}.get(role, role)


def extract_turns(obj: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    raw = obj.get("messages")
    source = "messages"
    if raw is None:
        raw = obj.get("conversations")
        source = "conversations"
    if isinstance(raw, list):
        turns = []
        for item in raw:
            if not isinstance(item, dict):
                turns.append(("", ""))
                continue
            role = norm_role(item.get("role", item.get("from", item.get("speaker"))))
            text = item.get("content", item.get("value", item.get("text", "")))
            turns.append((role, text if isinstance(text, str) else ""))
        return turns, source

    for user_key, assistant_key in (
        ("instruction", "output"), ("prompt", "completion"),
        ("question", "answer"), ("input", "output"),
    ):
        user_text = obj.get(user_key)
        assistant_text = obj.get(assistant_key)
        if isinstance(user_text, str) and isinstance(assistant_text, str):
            return [("user", user_text), ("assistant", assistant_text)], user_key + "/" + assistant_key

    text = obj.get("text")
    if isinstance(text, str):
        return [], "text_only"
    return [], "unknown"


def valid_sequence(turns: list[tuple[str, str]]) -> bool:
    if len(turns) < 2 or turns[-1][0] != "assistant":
        return False
    roles = [r for r, _ in turns]
    if roles and roles[0] == "system":
        roles = roles[1:]
    return bool(roles) and roles[0] == "user" and all(
        role == ("user" if i % 2 == 0 else "assistant") for i, role in enumerate(roles)
    )


def digest(turns: list[tuple[str, str]]) -> str:
    canonical = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit(path: Path) -> dict[str, Any]:
    counts = collections.Counter()
    formats = collections.Counter()
    roles = collections.Counter()
    subjects = collections.Counter()
    seen: set[str] = set()
    duplicate_count = 0
    invalid_sequences = 0
    blank_user = 0
    blank_assistant = 0
    short_answers = 0
    missing_metadata = 0
    valid_records = 0
    line_count = 0

    with open_text(path) as handle:
        for line_count, line in enumerate(handle, 1):
            if not line.strip():
                counts["blank_lines"] += 1
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                counts["malformed_json"] += 1
                continue
            if not isinstance(obj, dict):
                counts["non_object_records"] += 1
                continue
            counts["records"] += 1
            turns, fmt = extract_turns(obj)
            formats[fmt] += 1
            if not turns:
                counts["unrecognized_format"] += 1
                continue
            for role, _ in turns:
                roles[role or "(missing)"] += 1
            users = [text for role, text in turns if role == "user"]
            answers = [text for role, text in turns if role == "assistant"]
            if not users or not any(text.strip() for text in users):
                blank_user += 1
            if not answers or not answers[-1].strip():
                blank_assistant += 1
            elif len(answers[-1].split()) < 8:
                short_answers += 1
            if not valid_sequence(turns):
                invalid_sequences += 1
            else:
                valid_records += 1
            key = digest(turns)
            if key in seen:
                duplicate_count += 1
            else:
                seen.add(key)
            metadata = obj.get("metadata")
            if not isinstance(metadata, dict) or not any(
                metadata.get(k) for k in ("subject", "topic", "domain", "category")
            ):
                missing_metadata += 1
            if isinstance(metadata, dict):
                subject = metadata.get("subject") or metadata.get("domain") or metadata.get("category")
                if subject:
                    subjects[str(subject)] += 1
            for key_name in ("subject", "topic", "domain", "category"):
                if obj.get(key_name):
                    subjects[str(obj[key_name])] += 1
                    break

    total = counts["records"]
    return {
        "file": path.name,
        "lines_read": line_count,
        "counts": dict(counts),
        "formats": dict(formats),
        "role_counts": dict(roles),
        "valid_message_sequences": valid_records,
        "invalid_message_sequences": invalid_sequences,
        "blank_user_prompts": blank_user,
        "blank_final_answers": blank_assistant,
        "short_final_answers_under_8_words": short_answers,
        "exact_duplicate_conversations": duplicate_count,
        "records_missing_subject_metadata": missing_metadata,
        "subject_distribution": dict(subjects.most_common()),
        "notes": [
            "Short answers are review flags, not automatic failures.",
            "Duplicate detection compares normalized extracted turn lists within this file only.",
            "This audit checks structure and coverage signals, not factual correctness.",
            "Source files are read-only; only the optional report file is written.",
        ],
        "record_total": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Input .jsonl or .jsonl.gz files")
    parser.add_argument("--report", type=Path, help="Optional path for a JSON report")
    args = parser.parse_args()

    reports = []
    for path in args.files:
        if not path.is_file():
            print("Input file not found: " + str(path), file=sys.stderr)
            return 2
        try:
            reports.append(audit(path))
        except (OSError, UnicodeError) as exc:
            print("Could not read " + str(path) + ": " + str(exc), file=sys.stderr)
            return 2

    output = json.dumps({"audits": reports}, indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output, encoding="utf-8")
        print("Audit report written to " + str(args.report))
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
