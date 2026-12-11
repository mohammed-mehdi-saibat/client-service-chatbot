"""Test conversational preparation without downloading a tokenizer."""

import unittest
from unittest.mock import Mock

import pandas as pd

from customer_support import preprocessing as prep


class TestPreprocessing(unittest.TestCase):
    def test_cleaning_preserves_placeholders_and_distinct_responses(self):
        pairs = pd.DataFrame({
            "instruction": [" Track\t{{Order Number}} ", "Track {{Order Number}}",
                            "Track {{Order Number}}", None, "  "],
            "response": ["Cafe\u0301\r\nCheck here.", "Café\nCheck here.",
                         "Open your account.", "Unused", "Unused"],
        })
        result = prep.prepare_pairs(pairs)
        self.assertEqual(result["instruction"].tolist(), ["Track {{Order Number}}"] * 2)
        self.assertEqual(result["response"].tolist(), ["Café\nCheck here.", "Open your account."])

    def test_split_is_reproducible_and_keeps_prompt_variants_together(self):
        pairs = pd.DataFrame({
            "instruction": [f"Question {index}" for index in range(98)]
            + ["question   1", "QUESTION 1"],
            "response": [f"Response {index}" for index in range(100)],
        })
        splits = prep.split_by_instruction(pairs)
        repeated = prep.split_by_instruction(pairs)
        seen = set()
        for (name, split), target in zip(splits.items(), [80, 10, 10], strict=True):
            pd.testing.assert_frame_equal(split, repeated[name])
            keys = set(split["instruction"].map(prep.instruction_key))
            self.assertTrue(seen.isdisjoint(keys))
            self.assertLessEqual(abs(len(split) - target), 2)
            seen.update(keys)
        self.assertEqual(sum(map(len, splits.values())), len(pairs))

    def test_template_receives_both_roles_and_no_generation_prompt(self):
        pairs = pd.DataFrame({"instruction": ["Help"], "response": ["Sure"]})
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = ["rendered"]
        result = prep.format_conversations(pairs, tokenizer)
        messages = [[{"role": "user", "content": "Help"},
                     {"role": "assistant", "content": "Sure"}]]
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=False
        )
        self.assertEqual(result["messages"].tolist(), messages)
        self.assertEqual(result["text"].tolist(), ["rendered"])

    def test_token_counts_exclude_special_tokens(self):
        tokenizer = Mock(return_value={"input_ids": [[1, 2, 3]]})
        result = prep.compare_token_lengths(["Two words"], tokenizer)
        tokenizer.assert_called_once_with(["Two words"], add_special_tokens=False)
        self.assertEqual(result.iloc[0].to_dict(), {"whitespace": 2, "qwen_subwords": 3})
