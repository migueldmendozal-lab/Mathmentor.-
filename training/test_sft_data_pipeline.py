#!/usr/bin/env python3
"""Integration test for the connected SFT data pipeline (standard library only)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "training" / "run_sft_data_pipeline.py"


class SFTDataPipelineIntegrationTest(unittest.TestCase):
    def test_audit_prepare_and_split_validation_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mathmentor-sft-test-") as temp:
            base = Path(temp)
            source_dir = base / "source"
            output_dir = base / "prepared"
            source_dir.mkdir()
            source = source_dir / "examples.jsonl"

            records = []
            for index in range(120):
                records.append({
                    "messages": [
                        {"role": "user", "content": f"Explain practice concept number {index} in simple terms."},
                        {"role": "assistant", "content": f"Concept {index} is explained clearly with a definition, a useful example, and a short reasoning process for learning."},
                    ],
                    "metadata": {"domain": "mathematics", "topic": f"topic_{index % 12}"},
                })
            # Include one exact duplicate to verify deduplication is reflected in the manifest.
            records.append(records[0])
            with source.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            command = [
                sys.executable, str(RUNNER),
                "--repo-data", str(source_dir),
                "--output-dir", str(output_dir),
                "--min-train", "1",
                "--seed", "42",
            ]
            completed = subprocess.run(
                command, cwd=ROOT, text=True, capture_output=True, check=False,
            )
            self.assertEqual(
                completed.returncode, 0,
                msg=f"Pipeline failed.\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}",
            )

            self.assertTrue((output_dir / "source_quality_audit.json").is_file())
            self.assertTrue((output_dir / "manifest.json").is_file())
            for split in ("train", "validation", "test"):
                self.assertTrue((output_dir / f"{split}.jsonl").is_file())

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_valid_unique_examples"], 120)
            self.assertEqual(manifest["exact_duplicate_conversations_removed"], 1)
            self.assertEqual(
                sum(manifest["split_counts"].values()), 120,
            )
            self.assertGreater(manifest["split_counts"]["train"], 0)
            self.assertGreater(manifest["split_counts"]["validation"], 0)
            self.assertGreater(manifest["split_counts"]["test"], 0)


if __name__ == "__main__":
    unittest.main()
