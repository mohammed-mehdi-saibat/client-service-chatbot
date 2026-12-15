"""Generate, score, and prepare human review for the held-out Bitext split."""

import argparse
from pathlib import Path

from customer_support.eval_data import load_test, prepare_adapter, read_json
from customer_support.eval_generate import generate
from customer_support.eval_score import export_review, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "generate", "score", "score-smoke", "review"))
    parser.add_argument("--config", type=Path, default=Path("configs/evaluation.json"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/held-out-evaluation"))
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke-limit", type=int)
    parser.add_argument("--batch-budget", type=int, help="Pause after saving this many new smoke batches")
    args = parser.parse_args()
    config = read_json(args.config)
    expected = read_json(Path("configs/bitext-splits.json"))["test"]
    rows = load_test(args.test, expected)
    archives = args.archives or Path("artifacts") / f"full-{config['training_commit']}"
    if args.smoke_limit is not None and (args.stage != "generate" or not 0 < args.smoke_limit < len(rows)):
        parser.error("--smoke-limit requires generate and a strictly smaller positive example count")
    if args.batch_budget is not None and (args.smoke_limit is None or args.batch_budget < 1):
        parser.error("--batch-budget requires a positive number and --smoke-limit")
    if args.stage == "verify":
        print(f"Verified {len(rows)} held-out examples")
        for method in ("lora", "qlora"):
            path, info = prepare_adapter(archives, archives / "evaluation-adapters", method, config)
            print(f"{method}: {info['checkpoint']} verified at {path}")
    elif args.stage == "generate":
        generate(rows, expected, config, archives, args.output, args.device, args.smoke_limit,
                 batch_budget=args.batch_budget)
    elif args.stage in ("score", "score-smoke"):
        score(args.output, rows, expected, config, args.device, smoke=args.stage == "score-smoke")
    else:
        export_review(args.output, rows, expected, config, count=60)


if __name__ == "__main__":
    main()
