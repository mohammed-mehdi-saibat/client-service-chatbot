import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from customer_support.eval_data import load_test, sample_unique_prompts, write_json
from customer_support.eval_generate import decode_batch, predictions_for
from customer_support.eval_score import completed_predictions, export_review


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.rows = [
            {"id": 0, "prompt": "Refund?", "reference": "Start a return.", "category": "REFUND"},
            {"id": 1, "prompt": "Where is my order?", "reference": "Check tracking.", "category": "ORDER"},
            {"id": 2, "prompt": "  refund?  ", "reference": "Contact support.", "category": "REFUND"},
        ]

    def test_held_out_fingerprint_checks_exact_messages(self):
        messages = [{"role": "user", "content": "Échange?"}, {"role": "assistant", "content": "Yes."}]
        record = {"messages": messages, "category": "REFUND", "intent": "exchange"}
        path = self.output / "test.jsonl"
        write_json_line = json.dumps(record, ensure_ascii=False) + "\n"
        path.write_text(write_json_line, encoding="utf-8")
        hashed = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode() + b"\n"
        expected = {"examples": 1, "messages_sha256": hashlib.sha256(hashed).hexdigest()}
        self.assertEqual(load_test(path, expected)[0]["prompt"], "Échange?")
        path.write_text(write_json_line.replace("Yes.", "No."), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            load_test(path, expected)

    def test_prediction_order_checked_even_if_count_matches(self):
        model = self.output / "base"
        model.mkdir()
        write_json(model / "00000.json", {"predictions": [{"id": 1}, {"id": 0}]})
        with self.assertRaisesRegex(ValueError, "Unexpected prediction IDs"):
            predictions_for(self.output, "base", self.rows[:2], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional for preprocessing")
    def test_generation_uses_user_only_and_slices_padding_and_prompt(self):
        import torch
        from transformers import BatchEncoding

        tokenizer = Mock(pad_token_id=0)
        tokenizer.apply_chat_template.return_value = "rendered"
        tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[0, 10, 11]])})
        tokenizer.convert_tokens_to_ids.side_effect = [2, 0]
        tokenizer.decode.return_value = "Answer"
        model = Mock()
        model.generate.return_value = torch.tensor([[0, 10, 11, 20, 2, 0]])
        result = decode_batch(model, tokenizer, self.rows[:1], {"do_sample": False, "num_beams": 1,
                              "max_new_tokens": 3, "max_input_tokens": 16}, torch.device("cpu"))
        tokenizer.apply_chat_template.assert_called_once_with([{"role": "user", "content": "Refund?"}],
                                                              tokenize=False, add_generation_prompt=True)
        tokenizer.decode.assert_called_once_with([20], skip_special_tokens=True)
        self.assertEqual(result["predictions"][0], {"id": 0, "reply": "Answer", "generated_tokens": 2,
                                                     "hit_cap": False})

    def test_smoke_output_cannot_be_scored_as_full(self):
        expected = {"examples": 3}
        config = {"batch_size": 2}
        write_json(self.output / "generation.json", {"smoke": True, "test": expected,
                   "examples": 3, "config": config})
        with self.assertRaisesRegex(ValueError, "complete, matching"):
            completed_predictions(self.output, self.rows, expected, config)

    def test_smoke_scoring_uses_recorded_sample_ids(self):
        expected = {"examples": 3}
        config = {"batch_size": 2, "seed": 42}
        selected = sample_unique_prompts(self.rows, 2, 42)
        ids = [row["id"] for row in selected]
        metadata = {"smoke": True, "test": expected, "examples": 2, "config": config, "sample_ids": ids}
        path = self.output / "generation.json"
        write_json(path, metadata)
        for method in ("base", "lora", "qlora"):
            model = self.output / method
            model.mkdir()
            write_json(model / "00000.json", {"predictions": [{"id": i} for i in ids]})
        validate = lambda: completed_predictions(self.output, self.rows, expected, config, smoke=True)
        self.assertEqual([row["id"] for row in validate()["base"][0]], ids)
        write_json(path, {**metadata, "sample_ids": ids[::-1]})
        with self.assertRaisesRegex(ValueError, "Smoke sample IDs"):
            validate()

    def test_review_is_reproducible_unique_and_blind(self):
        sample = sample_unique_prompts(self.rows, 2, 42)
        self.assertEqual(sample, sample_unique_prompts(self.rows, 2, 42))
        self.assertEqual({row["category"] for row in sample}, {"REFUND", "ORDER"})
        config = {"batch_size": 3, "seed": 42}
        expected = {"examples": 3}
        write_json(self.output / "generation.json", {"smoke": False, "test": expected,
                   "examples": 3, "config": config})
        for method in ("base", "lora", "qlora"):
            path = self.output / method
            path.mkdir()
            write_json(path / "00000.json", {"predictions": [{"id": r["id"], "reply": "Reply"} for r in self.rows]})
        export_review(self.output, self.rows, expected, config, count=2)
        sheet = (self.output / "review.csv").read_text(encoding="utf-8-sig")
        self.assertNotIn("qlora", sheet)
        key = json.loads((self.output / "review-key.json").read_text())
        self.assertEqual(len(key["entries"]), 6)
        with self.assertRaises(FileExistsError):
            export_review(self.output, self.rows, expected, config, count=2)
