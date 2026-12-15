"""Audit a verified evaluation backup and export public metrics and a blind worksheet."""

import argparse
import csv
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

MODELS = ("base", "lora", "qlora")
METRICS = ("bleu", "rouge1", "rouge2", "rougeL", "bert_f1")


def audit(archive_path, expected_test):
    with tarfile.open(archive_path) as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return stream.read()

        generation = json.loads(read("full/generation.json"))
        scores = json.loads(read("full/scores.json"))
        count = expected_test["examples"]
        if (generation["smoke"] or scores["smoke"] or generation["test"] != expected_test
                or generation["examples"] != count or scores["examples"] != count
                or set(scores["models"]) != set(MODELS)):
            raise ValueError("The archive is not a complete evaluation of the recorded test split")
        expected_ids = list(range(count))
        batch = generation["config"]["batch_size"]
        for method in MODELS:
            names = sorted(name for name in archive.getnames() if name.startswith(f"full/{method}/"))
            if names != [f"full/{method}/{start:05d}.json" for start in range(0, count, batch)]:
                raise ValueError(f"Incorrect prediction shard set for {method}")
            predictions = [row for name in names for row in json.loads(read(name))["predictions"]]
            examples = json.loads(read(f"full/{method}-example-scores.json"))
            for rows in (predictions, examples):
                if [row["id"] for row in rows] != expected_ids:
                    raise ValueError(f"Missing, duplicate, or scrambled IDs for {method}")
            if any(not isinstance(row["reply"], str) or row["generated_tokens"] < 0 for row in predictions):
                raise ValueError(f"Invalid prediction fields for {method}")
            if any(not math.isfinite(scores["models"][method][metric]) for metric in METRICS):
                raise ValueError(f"Invalid aggregate score for {method}")
            for row in examples:
                if any(not math.isfinite(row[metric]) for metric in (*METRICS[1:], "bert_precision", "bert_recall")):
                    raise ValueError(f"Invalid per-example metric for {method}")

        for name in ("status.tsv", "orchestration.log", "smoke.log", "generate.log", "score.log",
                     "review.log", "report.md", "benchmark.json", "resume.sha256", "smoke/smoke-scores.json"):
            if not read(name) and name != "review.log":
                raise ValueError(f"Missing evaluation evidence: {name}")

        worksheet = read("full/review.csv")
        cases = list(csv.DictReader(io.StringIO(worksheet.decode("utf-8-sig"))))
        key = json.loads(read("full/review-key.json"))["entries"]
        ids = list(range(1, 181))
        if ([int(row["review_id"]) for row in cases] != ids or [row["review_id"] for row in key] != ids
                or len({row["request"] for row in cases}) != 60
                or "model" in cases[0] or any(row.get("reviewer") for row in cases)):
            raise ValueError("The blinded review sheet is incomplete or already filled")
        groups = Counter((row["test_id"], row["model"]) for row in key)
        test_ids = {row["test_id"] for row in key}
        if (len(test_ids) != 60 or not test_ids.issubset(expected_ids)
                or groups != Counter((i, m) for i in test_ids for m in MODELS)):
            raise ValueError("The blind review does not include three variants for every request")

    return {"generation": generation, "scores": scores, "prediction_count": count * len(MODELS),
            "review_requests": len(test_ids), "review_candidates": len(cases)}, worksheet


def plot(summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = summary["scores"]["models"]
    labels = ("Base", "LoRA", "QLoRA")
    colors = ("#64748b", "#1d4ed8", "#0f766e")
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    for axis, metric, title in zip(axes.flat, (*METRICS, "generation_seconds"),
                                   ("BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore F1",
                                    "GPU generation (minutes)"), strict=True):
        values = [scores[method][metric] for method in MODELS]
        if metric == "generation_seconds":
            values = [seconds / 60 for seconds in values]
        bars = axis.bar(labels, values, color=colors, width=0.60)
        axis.bar_label(bars, fmt="%.1f" if metric in ("bleu", "generation_seconds") else "%.3f", padding=3)
        axis.set_ylim(0, max(values) * 1.19)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Bitext held-out evaluation · 2,687 replies per model", fontweight="bold")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    expected = json.loads(Path("configs/bitext-splits.json").read_text(encoding="utf-8"))["test"]
    summary, worksheet = audit(args.archive, expected)
    print(f"Audited {summary['prediction_count']:,} predictions and per-example scores, logs, report, "
          f"and {summary['review_candidates']} blinded candidates")
    if args.review_file:
        args.review_file.parent.mkdir(parents=True, exist_ok=True)
        with args.review_file.open("xb") as stream:
            stream.write(worksheet)
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        path = args.report_dir / "held-out-results.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        plot(summary, args.report_dir / "held-out-comparison.png")


if __name__ == "__main__":
    main()
