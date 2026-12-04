#!/usr/bin/env python3
"""Inspect JSONL/JSONL.GZ training sources without printing private example text.

Reports record counts, top-level schema shapes, chat roles, malformed lines,
and approximate text lengths. It does not modify source files.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def text_length(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(text_length(item) for item in value)
    if isinstance(value, dict):
        return sum(text_length(item) for key, item in value.items() if key in {"content", "text", "value"})
    return 0


def inspect(path: Path) -> dict[str, Any]:
    records = 0
    malformed = 0
    non_objects = 0
    key_shapes: Counter[str] = Counter()
    role_shapes: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    total_chars = 0
    min_chars: int | None = None
    max_chars = 0

    with open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(row, dict):
                non_objects += 1
                continue

            records += 1
            key_shapes[", ".join(sorted(row.keys()))] += 1
            if isinstance(row.get("messages"), list):
                format_counts["messages"] += 1
                role_shapes[" -> ".join(
                    str(item.get("role", "?")) if isinstance(item, dict) else "?"
                    for item in row["messages"]
                )] += 1
            elif isinstance(row.get("conversations"), list):
                format_counts["conversations"] += 1
            elif any(key in row for key in ("instruction", "prompt", "question")):
                format_counts["instruction/prompt"] += 1
            elif isinstance(row.get("text"), str):
                format_counts["text"] += 1
            else:
                format_counts["unknown"] += 1

            chars = text_length(row)
            total_chars += chars
            min_chars = chars if min_chars is None else min(min_chars, chars)
            max_chars = max(max_chars, chars)

    return {
        "file": str(path),
        "records": records,
        "malformed_json_lines": malformed,
        "non_object_lines": non_objects,
        "formats": dict(format_counts),
        "top_level_key_shapes": dict(key_shapes.most_common(10)),
        "message_role_sequences": dict(role_shapes.most_common(10)),
        "approx_text_characters": total_chars,
        "min_record_characters": min_chars,
        "max_record_characters": max_chars,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="JSONL or JSONL.GZ source files")
    args = parser.parse_args()

    reports = []
    for path in args.files:
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
        if not (path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz")):
            raise SystemExit(f"Expected .jsonl or .jsonl.gz: {path}")
        reports.append(inspect(path))

    print(json.dumps({"sources": reports}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
