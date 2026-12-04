#!/usr/bin/env python3
"""Persist a completed MathMentor LoRA batch in a private Kaggle Dataset."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True,
                        help="Local folder containing dataset-metadata.json for the existing private Kaggle Dataset.")
    args = parser.parse_args()

    adapter = args.adapter_dir
    backup = args.backup_dir
    metadata_file = backup / "dataset-metadata.json"

    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"Adapter not found or incomplete: {adapter}")
    if not metadata_file.is_file():
        raise SystemExit(f"Missing {metadata_file}. Restore/create the backup dataset folder first.")

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    dataset_id = metadata.get("id")
    if not dataset_id or "/" not in dataset_id:
        raise SystemExit("dataset-metadata.json must contain a valid owner/dataset-slug id.")

    backup.mkdir(parents=True, exist_ok=True)
    batch_dir = backup / f"batch_{args.batch_index:03d}"
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_dir.mkdir(parents=True)
    shutil.copytree(adapter, batch_dir / "final_adapter")

    manifest = {
        "project": "MathMentor",
        "batch_index_zero_based": args.batch_index,
        "batch_number": args.batch_index + 1,
        "adapter_relative_path": f"batch_{args.batch_index:03d}/final_adapter",
        "backup_time_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "note": "LoRA adapter weights only; optimizer state is not preserved between training batches."
    }
    (batch_dir / "backup_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    message = f"MathMentor training batch {args.batch_index + 1:03d} adapter backup"
    command = ["kaggle", "datasets", "version", "-p", str(backup), "-m", message]
    print("Uploading completed adapter to private Kaggle Dataset...")
    result = subprocess.run(command, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout[-4000:])
    if result.stderr:
        print(result.stderr[-4000:])
    if result.returncode != 0:
        raise SystemExit(
            f"BACKUP FAILED (exit {result.returncode}). Do not start the next batch. "
            f"The local adapter remains at {adapter}."
        )
    print(f"BACKUP CONFIRMED: {dataset_id}, batch {args.batch_index + 1}.")


if __name__ == "__main__":
    main()
