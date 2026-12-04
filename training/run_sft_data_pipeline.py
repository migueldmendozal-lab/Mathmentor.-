#!/usr/bin/env python3
"""Run the complete non-destructive MathMentor SFT data preparation pipeline.

Order: audit raw sources -> prepare/deduplicate/split -> validate prepared splits.
The source datasets are read-only. Generated splits and reports go to --output-dir.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"


def run_step(label: str, command: list[str]) -> None:
    print("\n== " + label + " ==", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def collect_sources(repo_data: Path, extras: list[Path]) -> list[Path]:
    excluded_parts = {"combined_sft", "processed", "splits"}
    sources = sorted(
        p.resolve()
        for p in repo_data.rglob("*")
        if p.is_file()
        and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
        and not any(part in excluded_parts for part in p.parts)
    )
    for extra in extras:
        if not extra.is_file() or not (
            extra.name.endswith(".jsonl") or extra.name.endswith(".jsonl.gz")
        ):
            raise SystemExit(f"Extra source must exist and be .jsonl or .jsonl.gz: {extra}")
        sources.append(extra.resolve())
    # Preserve order while removing repeated paths.
    return list(dict.fromkeys(sources))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-data", type=Path, default=ROOT / "training" / "data")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training" / "data" / "combined_sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.03)
    parser.add_argument("--test-ratio", type=float, default=0.02)
    parser.add_argument("--min-train", type=int, default=100)
    args = parser.parse_args()

    repo_data = args.repo_data.resolve()
    output_dir = args.output_dir.resolve()
    extras = [p.resolve() for p in args.extra]
    sources = collect_sources(repo_data, extras)
    if not sources:
        raise SystemExit(f"No JSONL sources found under {repo_data}; pass files with --extra")

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_report = output_dir / "source_quality_audit.json"

    run_step(
        "1/3: Audit raw SFT sources",
        [sys.executable, str(TRAINING / "audit_sft_quality.py"),
         *[str(p) for p in sources], "--report", str(audit_report)],
    )

    prepare_command = [
        sys.executable, str(TRAINING / "prepare_all_sft.py"),
        "--repo-data", str(repo_data),
        "--output-dir", str(output_dir),
        "--seed", str(args.seed),
        "--validation-ratio", str(args.validation_ratio),
        "--test-ratio", str(args.test_ratio),
    ]
    for extra in extras:
        prepare_command.extend(["--extra", str(extra)])
    run_step("2/3: Deduplicate and create train/validation/test splits", prepare_command)

    run_step(
        "3/3: Validate prepared splits and check leakage",
        [sys.executable, str(TRAINING / "validate_sft_splits.py"),
         "--data-dir", str(output_dir), "--min-train", str(args.min_train)],
    )

    print("\nPipeline complete.")
    print("Quality audit: " + str(audit_report))
    print("Prepared dataset: " + str(output_dir))
    print("Review manifest.json and both validation reports before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
