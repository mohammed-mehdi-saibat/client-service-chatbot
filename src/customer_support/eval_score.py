"""Compute the reference metrics and export a blinded review worksheet."""

import csv
import random
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from customer_support.eval_data import MODELS, read_json, write_json
from customer_support.eval_generate import predictions_for
from customer_support.preprocessing import instruction_key


def completed_predictions(output, rows, expected, config):
    metadata = read_json(output / "generation.json")
    if (metadata["smoke"] or metadata["test"] != expected or metadata["examples"] != len(rows)
            or metadata["config"] != config):
        raise ValueError("Scoring and human review require complete, matching held-out generations")
    return {method: predictions_for(output, method, rows, config["batch_size"]) for method in MODELS}


def score(output, rows, expected, config, device):
    from bert_score import BERTScorer
    from huggingface_hub import snapshot_download
    from rouge_score.rouge_scorer import RougeScorer
    from sacrebleu.metrics import BLEU

    predictions = completed_predictions(output, rows, expected, config)
    references = [row["reference"] for row in rows]
    spec = config["bertscore"]
    snapshot = snapshot_download(spec["model"], revision=spec["revision"],
                                 allow_patterns=["*.json", "*.txt", "model.safetensors"])
    scorer = BERTScorer(model_type=snapshot, num_layers=spec["layers"], device=device,
                        batch_size=spec["batch_size"], idf=False, rescale_with_baseline=False)
    rouge_types = ("rouge1", "rouge2", "rougeL")
    rouge = RougeScorer(rouge_types, use_stemmer=True)
    result = {"examples": len(rows), "bertscore_revision": Path(snapshot).name, "bertscore_hash": scorer.hash,
              "packages": {name: version(name) for name in ("bert-score", "rouge-score", "sacrebleu")},
              "models": {}}
    for method, (generated, shards) in predictions.items():
        replies = [item["reply"] for item in generated]
        bleu = BLEU(tokenize="13a", lowercase=False)
        bleu_score = bleu.corpus_score(replies, [references]).score
        rouge_scores = [rouge.score(ref, reply) for ref, reply in zip(references, replies, strict=True)]
        p, r, f = (tensor.tolist() for tensor in scorer.score(replies, references, batch_size=spec["batch_size"]))
        individual = [{"id": row["id"], **{name: item[name].fmeasure for name in rouge_types},
                       "bert_precision": bp, "bert_recall": br, "bert_f1": bf}
                      for row, item, bp, br, bf in zip(rows, rouge_scores, p, r, f, strict=True)]
        write_json(output / f"{method}-example-scores.json", individual)
        result["models"][method] = {
            "bleu": bleu_score, "bleu_signature": str(bleu.get_signature()),
            **{name: mean(row[name] for row in individual) for name in (*rouge_types, "bert_precision", "bert_recall", "bert_f1")},
            "empty_replies": sum(not row["reply"] for row in generated),
            "hit_cap": sum(row["hit_cap"] for row in generated),
            "generated_tokens": sum(row["generated_tokens"] for row in generated),
            "generation_seconds": sum(shard["generation_seconds"] for shard in shards),
            "peak_allocated_bytes": max((shard["peak_allocated_bytes"] or 0 for shard in shards)),
            "peak_reserved_bytes": max((shard["peak_reserved_bytes"] or 0 for shard in shards)),
        }
    write_json(output / "scores.json", result)


def review_sample(rows, count, seed):
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    categories = defaultdict(list)
    seen = set()
    for row in order:
        key = instruction_key(row["prompt"])
        if key not in seen:
            seen.add(key)
            categories[row["category"]].append(row)
    names = sorted(categories)
    rng.shuffle(names)
    selected = []
    for index in range(max(map(len, categories.values()))):
        for name in names:
            if index < len(categories[name]):
                selected.append(categories[name][index])
                if len(selected) == count:
                    return selected
    raise ValueError("Not enough unique prompts for the review sample")


def export_review(output, rows, expected, config, count):
    predictions = completed_predictions(output, rows, expected, config)
    replies = {method: {row["id"]: row["reply"] for row in generated}
               for method, (generated, _) in predictions.items()}
    sheet = output / "review.csv"
    key = output / "review-key.json"
    if sheet.exists() or key.exists():
        raise FileExistsError("A review sheet or key exists. Preserve the ratings before exporting again")
    selected = review_sample(rows, count, config["seed"])
    cases = [(row, method) for row in selected for method in MODELS]
    random.Random(config["seed"] + 1).shuffle(cases)
    with sheet.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["review_id", "category", "request", "reference", "candidate", "relevance_0_2",
                         "correctness_0_2", "hallucination_yes_no_unclear", "evidence", "reviewer"])
        for index, (row, method) in enumerate(cases, 1):
            writer.writerow([index, row["category"], row["prompt"], row["reference"], replies[method][row["id"]]])
    write_json(key, {"seed": config["seed"], "entries": [
        {"review_id": index, "test_id": row["id"], "model": method}
        for index, (row, method) in enumerate(cases, 1)]})
