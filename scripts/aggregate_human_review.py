"""Combine locked ratings with model-level automatic scores."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean

from customer_support.human_review import Review, complete

ROOT = Path("artifacts/human-review")


def aggregate(review, archive_path, automatic_path):
    state, ratings = review.snapshot()
    if not state["locked"] or set(ratings) != review.ids or not all(map(complete, ratings.values())):
        raise ValueError("Complete and lock the review before aggregating")

    with tarfile.open(archive_path) as archive:
        with archive.extractfile("full/review.csv") as worksheet:
            if hashlib.sha256(worksheet.read()).hexdigest() != review.fingerprint:
                raise ValueError("The archive worksheet does not match the locked ratings")
        with archive.extractfile("full/review-key.json") as key:
            mapping = {row["review_id"]: row for row in json.load(key)["entries"]}
        with archive.extractfile("full/scores.json") as stream:
            archived_scores = json.load(stream)

    automatic = json.loads(automatic_path.read_text(encoding="utf-8"))["scores"]
    if automatic != archived_scores or set(mapping) != review.ids:
        raise ValueError("The evaluation scores or reviewer IDs do not match the archive")
    models = automatic["models"]
    for rows in review.groups.values():
        matched = [mapping[int(row["review_id"])] for row in rows]
        if {row["model"] for row in matched} != set(models) or len({row["test_id"] for row in matched}) != 1:
            raise ValueError("The archive mapping does not match the three candidates for each request")

    results = {}
    for model, scores in models.items():
        rows = [ratings[identifier] for identifier, row in mapping.items() if row["model"] == model]
        counts = Counter(row["hallucination"] for row in rows)
        results[model] = {
            "reviewed_responses": len(rows),
            "mean_relevance": mean(row["relevance"] for row in rows),
            "mean_correctness": mean(row["correctness"] for row in rows),
            "hallucinations": {label: counts[label] for label in ("yes", "no", "unclear")},
            "automatic_metrics": {name: scores[name] for name in ("bleu", "rouge1", "rouge2", "rougeL", "bert_f1")},
        }
    return {"reviewed_requests": len(review.groups), "automatic_examples_per_model": automatic["examples"],
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    database = ROOT / "ratings.sqlite3"
    if not database.is_file():
        parser.error("No ratings database exists yet")
    try:
        results = aggregate(Review(ROOT / "worksheet.csv", database), args.archive,
                            Path("reports/held-out-results.json"))
    except ValueError as error:
        parser.error(str(error))
    output = ROOT / "aggregates.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
