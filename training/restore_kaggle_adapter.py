#!/usr/bin/env python3
"""Download the latest private Kaggle adapter backup and report the next batch."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-id", required=True, help="Kaggle owner/dataset-slug.")
    parser.add_argument("--download-dir", type=Path,
                        default=Path("/kaggle/working/mathmentor-kaggle-restore"))
    args = parser.parse_args()

    if args.download_dir.exists():
        shutil.rmtree(args.download_dir)
    args.download_dir.mkdir(parents=True)

    command = [
        "kaggle", "datasets", "download",
        "-d", args.dataset_id,
        "-p", str(args.download_dir),
        "--unzip",
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout[-3000:])
    if result.stderr:
        print(result.stderr[-3000:])
    if result.returncode != 0:
        raise SystemExit("Could not download the latest private Kaggle backup.")

    adapter = args.download_dir / "latest" / "final_adapter"
    manifest_path = args.download_dir / "latest" / "backup_manifest.json"
    if not (adapter / "adapter_config.json").is_file() or not manifest_path.is_file():
        raise SystemExit("Downloaded dataset has no complete latest adapter backup.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    last_batch = int(manifest["batch_index_zero_based"])
    print("RESTORE VERIFIED")
    print(f"Adapter path: {adapter}")
    print(f"Last completed batch: {last_batch + 1}")
    print(f"Next batch index: {last_batch + 1}")
    print("Use the adapter path above with --resume-adapter and the next batch index.")


if __name__ == "__main__":
    main()
