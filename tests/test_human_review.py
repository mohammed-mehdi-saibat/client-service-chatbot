import tempfile
import unittest
from pathlib import Path

from customer_support.human_review import Review
from scripts.judge_review import rating


class ReviewTests(unittest.TestCase):
    def test_resume_and_lock_with_required_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            worksheet = root / "worksheet.csv"
            worksheet.write_text("review_id,category,request,reference,candidate\n"
                                 "1,orders,Help,Reference,A\n2,orders,Help,Reference,B\n"
                                 "3,orders,Help,Reference,C\n", encoding="utf-8")
            database = root / "ratings.sqlite3"
            review = Review(worksheet, database)
            for identifier in review.ids:
                review.save(identifier, "relevance", 2)
                review.save(identifier, "correctness", 1)
                review.save(identifier, "hallucination", "unclear" if identifier == 1 else "no")
            resumed = Review(worksheet, database)
            self.assertEqual(resumed.snapshot()[1][1]["relevance"], 2)
            with self.assertRaisesRegex(ValueError, "required evidence"):
                resumed.lock()
            resumed.save(1, "evidence", "The claim could not be checked.")
            resumed.lock()
            with self.assertRaisesRegex(ValueError, "locked"):
                review.save(1, "correctness", 2)

    def test_judge_requires_structured_scores_and_justifications(self):
        valid = {"relevance": 2, "correctness": 1, "hallucination": "unclear",
                 "relevance_reason": "Addresses request", "correctness_reason": "Missing next step",
                 "hallucination_reason": "Cannot verify promise"}
        self.assertEqual(rating(valid), valid)
        with self.assertRaises(ValueError):
            rating({**valid, "relevance": True})
        with self.assertRaises(ValueError):
            rating({**valid, "hallucination_reason": " "})
