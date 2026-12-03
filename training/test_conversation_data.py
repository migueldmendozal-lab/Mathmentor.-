"""Tests for validating MathMentor supervised fine-tuning seed examples."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from prepare_conversation_data import build_summary, load_conversations


DATASET = Path(__file__).parent / "data" / "sft_seed_examples.jsonl"


class ConversationDatasetTests(unittest.TestCase):
    def test_uploaded_seed_file_has_five_valid_chat_examples(self):
        records, warnings = load_conversations(DATASET)
        self.assertEqual(len(records), 5)
        self.assertEqual(records[0]["messages"][1]["content"], "yo can u explain why the sky is blue real quick")
        self.assertEqual(records[-1]["metadata"]["domain"], "practical_advice")
        self.assertTrue(any("review factual accuracy" in warning for warning in warnings))

    def test_summary_reports_domains_and_tones(self):
        records, warnings = load_conversations(DATASET)
        summary = build_summary(records, warnings)
        self.assertEqual(summary["examples"], 5)
        self.assertEqual(len(summary["domains"]), 5)
        self.assertEqual(len(summary["tones"]), 5)
        self.assertIn("cannot create broad language capability", summary["note"])

    def test_invalid_json_line_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "bad.jsonl"
            source.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Line 1: invalid JSON"):
                load_conversations(source)

    def test_example_without_assistant_reply_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "missing_reply.jsonl"
            source.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "user", "content": "Are you there?"},
                ]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "user message followed by an assistant reply"):
                load_conversations(source)

    def test_non_initial_system_message_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "late_system.jsonl"
            source.write_text(
                json.dumps({"messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "system", "content": "Late instruction"},
                    {"role": "assistant", "content": "Hello"},
                ]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "system message must be first"):
                load_conversations(source)


if __name__ == "__main__":
    unittest.main()
