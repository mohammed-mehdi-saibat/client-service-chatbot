"""Summarize epoch metrics directly from the verified training archives."""

import argparse
import json
import statistics
import tarfile
from pathlib import Path


def summarize(path):
    with tarfile.open(path) as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)

        history = read("trainer_state.json")["log_history"]
        epochs = []
        previous = 0
        for row in history:
            if "eval_loss" not in row:
                continue
            losses = [entry["loss"] for entry in history if "loss" in entry
                      and previous < entry["step"] <= row["step"]]
            epochs.append({"epoch": int(row["epoch"]), "step": row["step"],
                           "mean_logged_train_loss": statistics.mean(losses),
                           "validation_loss": row["eval_loss"],
                           "validation_token_accuracy": row["eval_mean_token_accuracy"]})
            previous = row["step"]
        config = read("experiment.json")
        return {"source_commit": config["git_commit"], "configuration": {
                    key: config["training_args"][key] for key in (
                        "per_device_train_batch_size", "gradient_accumulation_steps", "gradient_checkpointing",
                        "learning_rate", "optim", "lr_scheduler_type", "max_length", "num_train_epochs")},
                "quantization": config["quantization"], "epochs": epochs,
                "training": read("train_results.json"), "final_validation": read("eval-final_results.json"),
                "completion": read("complete.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {method: summarize(args.archives / f"{method}.tar") for method in ("lora", "qlora")}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "full-training.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method, result in results.items():
        epochs = result["epochs"]
        for axis, key in zip(axes, ("mean_logged_train_loss", "validation_loss"), strict=True):
            axis.plot([row["epoch"] for row in epochs], [row[key] for row in epochs], marker="o", label=method.upper())
            axis.set(xticks=range(1, 11), xlabel="Epoch")
            axis.grid(alpha=0.25)
        best = min(epochs, key=lambda row: row["validation_loss"])
        axes[1].scatter(best["epoch"], best["validation_loss"], marker="*", s=120, zorder=3)
    axes[0].set_ylabel("Mean logged training loss")
    axes[1].set_ylabel("Validation loss")
    axes[0].legend()
    figure.savefig(args.output / "full-training-loss.png", dpi=150)


if __name__ == "__main__":
    main()
