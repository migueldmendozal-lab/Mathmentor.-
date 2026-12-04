#!/usr/bin/env python3
"""CPU-only tests for the resumable QLoRA batch orchestrator."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from training.run_lora_batches import run_batches


class LoraBatchRunnerTests(unittest.TestCase):
    def make_data(self, root: Path, train_count: int = 11) -> Path:
        data_dir = root / "data"
        data_dir.mkdir()
        for split, count in (("train", train_count), ("validation", 2), ("test", 2)):
            with (data_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
                for index in range(count):
                    row = {
                        "messages": [
                            {"role": "user", "content": f"Question {split} {index}"},
                            {"role": "assistant", "content": f"Answer {split} {index}"},
                        ]
                    }
                    handle.write(json.dumps(row) + "\n")
        return data_dir

    def args(self, data_dir: Path, output_dir: Path, **overrides):
        values = {
            "data_dir": data_dir,
            "output_dir": output_dir,
            "model_id": "Qwen/Qwen3-0.6B",
            "batch_size": 4,
            "start_batch": 0,
            "max_batches": None,
            "num_train_epochs": 1.0,
            "max_length": 512,
            "learning_rate": 1e-4,
            "no_4bit": False,
            "kaggle_backup_dir": None,
            "dry_run": False,
        }
        values.update(overrides)
        from argparse import Namespace
        return Namespace(**values)

    def make_adapter(self, output_dir: Path, batch_index: int):
        adapter = output_dir / f"batch_{batch_index:03d}" / "final_adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"test adapter weights")
        return adapter

    def test_all_batches_chain_adapter_and_write_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"
            calls = []

            def fake_runner(command, check):
                self.assertTrue(check)
                calls.append(command)
                batch_index = int(command[command.index("--batch-index") + 1])
                self.make_adapter(output_dir, batch_index)

            result = run_batches(self.args(data_dir, output_dir), runner=fake_runner)
            self.assertEqual([int(c[c.index("--batch-index") + 1]) for c in calls], [0, 1, 2])
            self.assertNotIn("--resume-adapter", calls[0])
            self.assertEqual(
                calls[1][calls[1].index("--resume-adapter") + 1],
                str(output_dir / "batch_000" / "final_adapter"),
            )
            self.assertEqual(
                calls[2][calls[2].index("--resume-adapter") + 1],
                str(output_dir / "batch_001" / "final_adapter"),
            )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["completed_batches_this_run"], [0, 1, 2])
            self.assertEqual(result["train_examples"], 11)
            saved = json.loads((output_dir / "training_progress.json").read_text())
            self.assertEqual(saved["status"], "completed")
            self.assertEqual(saved["next_batch"], 3)
            self.assertEqual(set(saved["data_fingerprints"]), {"train", "validation", "test"})

    def test_resume_from_previous_adapter_and_matching_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"
            calls = []

            def first_runner(command, check):
                self.make_adapter(output_dir, 0)

            run_batches(
                self.args(data_dir, output_dir, max_batches=1),
                runner=first_runner,
            )
            previous = output_dir / "batch_000" / "final_adapter"

            def second_runner(command, check):
                calls.append(command)
                self.make_adapter(output_dir, 1)

            result = run_batches(
                self.args(data_dir, output_dir, start_batch=1, max_batches=1),
                runner=second_runner,
            )
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["next_batch"], 2)
            self.assertEqual(len(calls), 1)
            self.assertEqual(
                calls[0][calls[0].index("--resume-adapter") + 1],
                str(previous),
            )

    def test_resume_removes_incomplete_interrupted_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"

            def interrupted_runner(command, check):
                batch_dir = output_dir / "batch_000"
                batch_dir.mkdir(parents=True)
                (batch_dir / "trainer_state.tmp").write_text("partial", encoding="utf-8")
                raise subprocess.CalledProcessError(1, command)

            with self.assertRaises(subprocess.CalledProcessError):
                run_batches(self.args(data_dir, output_dir), runner=interrupted_runner)

            def retry_runner(command, check):
                batch_index = int(command[command.index("--batch-index") + 1])
                if batch_index == 0:
                    self.assertFalse((output_dir / "batch_000" / "trainer_state.tmp").exists())
                self.make_adapter(output_dir, batch_index)

            result = run_batches(self.args(data_dir, output_dir), runner=retry_runner)
            self.assertEqual(result["status"], "completed")

    def test_recover_adapter_saved_before_parent_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"

            def interrupted_after_save(command, check):
                self.make_adapter(output_dir, 0)
                raise subprocess.CalledProcessError(1, command)

            with self.assertRaises(subprocess.CalledProcessError):
                run_batches(self.args(data_dir, output_dir), runner=interrupted_after_save)

            calls = []

            def retry_runner(command, check):
                calls.append(command)
                batch_index = int(command[command.index("--batch-index") + 1])
                self.make_adapter(output_dir, batch_index)

            result = run_batches(self.args(data_dir, output_dir), runner=retry_runner)
            self.assertEqual([int(c[c.index("--batch-index") + 1]) for c in calls], [1, 2])
            self.assertEqual(result["status"], "completed")

    def test_refuse_resume_when_training_data_changed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"
            run_batches(
                self.args(data_dir, output_dir, max_batches=1),
                runner=lambda command, check: self.make_adapter(output_dir, 0),
            )
            with (data_dir / "train.jsonl").open("a", encoding="utf-8") as handle:
                row = {"messages": [
                    {"role": "user", "content": "new row"},
                    {"role": "assistant", "content": "new answer"},
                ]}
                handle.write(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "training setup changed"):
                run_batches(
                    self.args(data_dir, output_dir, start_batch=1, max_batches=1),
                    runner=Mock(),
                )

    def test_dry_run_plans_all_batches_without_gpu_or_adapter_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            output_dir = root / "outputs"
            result = run_batches(
                self.args(data_dir, output_dir, dry_run=True),
                runner=Mock(side_effect=AssertionError("dry run must not execute training")),
            )
            self.assertEqual(result["status"], "dry_run")
            self.assertEqual(result["total_batches"], 3)
            self.assertEqual(result["final_adapter_expected"],
                             str(output_dir / "batch_002" / "final_adapter"))

    def test_bad_json_stops_before_running_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            with (data_dir / "train.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{not json}\n")
            runner = Mock()
            with self.assertRaisesRegex(ValueError, "malformed JSON"):
                run_batches(self.args(data_dir, root / "outputs"), runner=runner)
            runner.assert_not_called()

    def test_bad_role_sequence_stops_before_running_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_dir = self.make_data(root)
            with (data_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
                handle.write(json.dumps({"messages": [
                    {"role": "assistant", "content": "I should be after user"}
                ]}) + "\n")
            runner = Mock()
            with self.assertRaisesRegex(ValueError, "at least two turns"):
                run_batches(self.args(data_dir, root / "outputs"), runner=runner)
            runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
