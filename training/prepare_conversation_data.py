"""Validate and normalize ChatML-style JSONL conversation examples.

This prepares supervised fine-tuning seed data. It does not train a model.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


ALLOWED_ROLES = {"system", "user", "assistant"}
REVIEW_DOMAINS = {"practical_advice", "medical", "health", "legal", "financial"}


def load_conversations(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load JSONL records and return normalized examples plus review warnings."""
    records: list[dict[str, Any]] = []
    warnings: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON: {exc.msg}") from exc

            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number}: each JSONL row must be an object.")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"Line {line_number}: 'messages' must contain at least two messages.")

            normalized_messages: list[dict[str, str]] = []
            seen_user = False
            seen_assistant_after_user = False

            for message_index, message in enumerate(messages):
                if not isinstance(message, dict):
                    raise ValueError(f"Line {line_number}, message {message_index + 1}: expected an object.")
                role = message.get("role")
                content = message.get("content")
                if role not in ALLOWED_ROLES:
                    raise ValueError(
                        f"Line {line_number}, message {message_index + 1}: unsupported role {role!r}."
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(
                        f"Line {line_number}, message {message_index + 1}: content must be non-empty text."
                    )
                if role == "system" and message_index != 0:
                    raise ValueError(f"Line {line_number}: system message must be first.")

                normalized_messages.append({"role": role, "content": content.strip()})
                if role == "user":
                    seen_user = True
                elif role == "assistant" and seen_user:
                    seen_assistant_after_user = True

            if not seen_user or not seen_assistant_after_user:
                raise ValueError(
                    f"Line {line_number}: each example needs a user message followed by an assistant reply."
                )

            metadata = row.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"Line {line_number}: metadata must be an object.")
            normalized_metadata = {
                str(key): str(value)
                for key, value in metadata.items()
                if isinstance(key, str) and value is not None
            }
            domain = normalized_metadata.get("domain", "unspecified").lower()
            if domain in REVIEW_DOMAINS:
                warnings.append(
                    f"Line {line_number} ({domain}): review factual accuracy and suitability before fine-tuning."
                )

            records.append({
                "messages": normalized_messages,
                "metadata": normalized_metadata,
            })

    if not records:
        raise ValueError("No conversation examples were found.")
    return records, warnings


def build_summary(records: list[dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
    domains = Counter(row["metadata"].get("domain", "unspecified") for row in records)
    tones = Counter(row["metadata"].get("tone", "unspecified") for row in records)
    return {
        "examples": len(records),
        "domains": dict(sorted(domains.items())),
        "tones": dict(sorted(tones.items())),
        "review_warnings": warnings,
        "note": (
            "Validated SFT seed examples only. This file is not a trained model, "
            "and a handful of examples cannot create broad language capability."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate ChatML-style MathMentor conversation examples.")
    parser.add_argument(
        "--input",
        default="training/data/sft_seed_examples.jsonl",
        help="Path to source JSONL conversation examples.",
    )
    parser.add_argument(
        "--output",
        default="training/data/processed/sft_ready.jsonl",
        help="Path for normalized JSONL output.",
    )
    args = parser.parse_args()

    records, warnings = load_conversations(Path(args.input))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = build_summary(records, warnings)
    summary["output"] = str(output_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
