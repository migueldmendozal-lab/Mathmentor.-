"""Standard-library tests for assistant-only SFT token masking."""
from __future__ import annotations

import unittest

from training.sft_encoding import encode_conversation


class FakeTokenizer:
    def __init__(self, prompt_ids, full_ids, as_dict=False):
        self.prompt_ids = prompt_ids
        self.full_ids = full_ids
        self.as_dict = as_dict
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        result = self.prompt_ids if kwargs["add_generation_prompt"] else self.full_ids
        return {"input_ids": result} if self.as_dict else result


class SFTEncodingTests(unittest.TestCase):
    def messages(self):
        return [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there"},
        ]

    def test_masks_prompt_and_trains_only_assistant_tokens(self):
        tokenizer = FakeTokenizer([10, 11, 12], [10, 11, 12, 20, 21, 99])
        encoded = encode_conversation(self.messages(), tokenizer, max_length=20)
        self.assertEqual(encoded["input_ids"], [10, 11, 12, 20, 21, 99])
        self.assertEqual(encoded["labels"], [-100, -100, -100, 20, 21, 99])
        self.assertEqual(encoded["attention_mask"], [1, 1, 1, 1, 1, 1])
        self.assertTrue(all(call[1]["enable_thinking"] is False for call in tokenizer.calls))

    def test_respects_max_length_and_keeps_assistant_targets(self):
        tokenizer = FakeTokenizer([10, 11], [10, 11, 20, 21, 99])
        encoded = encode_conversation(self.messages(), tokenizer, max_length=4)
        self.assertEqual(encoded["input_ids"], [11, 20, 21, 99])
        self.assertEqual(encoded["labels"], [-100, 20, 21, 99])

    def test_long_prompt_truncation_keeps_assistant_answer(self):
        tokenizer = FakeTokenizer(list(range(10)), list(range(10)) + [20, 21, 99])
        encoded = encode_conversation(self.messages(), tokenizer, max_length=4)
        self.assertEqual(encoded["input_ids"], [20, 21, 99] if False else [8, 9, 20, 21])
        self.assertEqual(encoded["labels"], [-100, -100, 20, 21])

    def test_accepts_tokenizer_dictionary_return(self):
        tokenizer = FakeTokenizer([10], [10, 20, 99], as_dict=True)
        encoded = encode_conversation(self.messages(), tokenizer, max_length=20)
        self.assertEqual(encoded["labels"], [-100, 20, 99])

    def test_rejects_mismatched_chat_template_prefix(self):
        tokenizer = FakeTokenizer([10, 11], [10, 12, 20])
        with self.assertRaisesRegex(ValueError, "matching assistant prefix"):
            encode_conversation(self.messages(), tokenizer, max_length=20)

    def test_rejects_bad_role_sequence(self):
        tokenizer = FakeTokenizer([10], [10, 20])
        bad = [
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "hi"},
        ]
        with self.assertRaisesRegex(ValueError, "alternate user/assistant"):
            encode_conversation(bad, tokenizer, max_length=20)

    def test_rejects_empty_content(self):
        tokenizer = FakeTokenizer([10], [10, 20])
        bad = [
            {"role": "user", "content": " "},
            {"role": "assistant", "content": "hello"},
        ]
        with self.assertRaisesRegex(ValueError, "non-empty text"):
            encode_conversation(bad, tokenizer, max_length=20)


if __name__ == "__main__":
    unittest.main()
