import tempfile
import unittest
from pathlib import Path

from store import LearningStore


class LearningStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = LearningStore(str(Path(self.temp.name) / "test.db"))

    def tearDown(self):
        self.temp.cleanup()

    def test_unapproved_feedback_is_not_memory(self):
        cid = self.store.save_conversation("What is a prime number?", "A number...", "test")
        self.store.save_feedback(cid, "bad", "A prime has exactly two positive divisors.", approved=False)
        self.assertEqual(self.store.list_knowledge(), [])

    def test_approved_correction_is_retrievable(self):
        cid = self.store.save_conversation("What is a prime number?", "Wrong answer", "test")
        self.store.save_feedback(
            cid, "bad", "A prime number is an integer greater than 1 with exactly two positive divisors.",
            approved=True,
        )
        results = self.store.retrieve("Explain prime number")
        self.assertEqual(len(results), 1)
        self.assertIn("exactly two", results[0]["content"])

    def test_approved_good_answer_exports(self):
        cid = self.store.save_conversation("What is 2+2?", "4", "test")
        self.store.save_feedback(cid, "good", approved=True)
        records = self.store.export_approved()
        self.assertEqual(records[0]["messages"][1]["content"], "4")


if __name__ == "__main__":
    unittest.main()
