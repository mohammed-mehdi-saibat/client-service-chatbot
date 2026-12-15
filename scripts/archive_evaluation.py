"""Archive completed evaluation evidence using the shared checksum verifier."""

import argparse
import json
import tarfile
from pathlib import Path

from archive_training import digest


def write_report(root, run, scores):
    lines = ["# Full held-out evaluation", "", f"Evaluation source commit `{run['environment']['commit']}`.",
             f"Each model answered {scores['examples']:,} prompts with matched BF16 decoding.", "",
             "| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Generation (s) | Tokens/s | Peak allocated / reserved (GiB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metric in scores["models"].items():
        speed = metric["generated_tokens"] / metric["generation_seconds"]
        allocated = metric["peak_allocated_bytes"] / 2**30
        reserved = metric["peak_reserved_bytes"] / 2**30
        lines.append(f"| {name} | {metric['bleu']:.2f} | {metric['rouge1']:.4f} | {metric['rouge2']:.4f} | "
                     f"{metric['rougeL']:.4f} | {metric['bert_f1']:.4f} | {metric['generation_seconds']:.1f} | "
                     f"{speed:.1f} | {allocated:.2f} / {reserved:.2f} |")
    lines += ["", "Human review is pending. Use `full/review.csv` with the model key closed until ratings are locked."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def archive_evaluation(root):
    run = json.loads((root / "full/generation.json").read_text(encoding="utf-8"))
    scores = json.loads((root / "full/scores.json").read_text(encoding="utf-8"))
    review = json.loads((root / "full/review-key.json").read_text(encoding="utf-8"))
    if (run["smoke"] or scores["smoke"] or run["examples"] != scores["examples"]
            or run["examples"] != run["test"]["examples"] or len(review["entries"]) != 180):
        raise ValueError("Incomplete full evaluation or review evidence")
    write_report(root, run, scores)
    paths = sorted(path for path in root.rglob("*") if path.is_file()
                   and path.name != "exit-code" and path.suffix != ".tmp")
    temporary = root.with_suffix(".part")
    entries = []
    with tarfile.open(temporary, "w") as bundle:
        for path in paths:
            name = path.relative_to(root).as_posix()
            with path.open("rb") as stream:
                entries.append({"path": name, "size": path.stat().st_size, "sha256": digest(stream)})
            bundle.add(path, arcname=name, recursive=False)
    with temporary.open("rb") as stream:
        checksum = digest(stream)
    temporary.replace(root.with_suffix(".tar"))
    manifest = {"experiment": "comparative-evaluation", "commit": run["environment"]["commit"],
                "archive_sha256": checksum, "files": entries}
    target = root.with_suffix(".manifest-part")
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    target.replace(root.with_suffix(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    archive_evaluation(parser.parse_args().run)
