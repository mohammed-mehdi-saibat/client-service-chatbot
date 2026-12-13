"""Plot training and validation loss from a completed Trainer state."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(experiment):
    history = json.loads((experiment / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    for axis, key, title in zip(axes, ("loss", "eval_loss"), ("Training loss", "Validation loss"), strict=True):
        points = [(row["step"], row[key]) for row in history if key in row]
        if points:
            steps, losses = zip(*points, strict=True)
            axis.plot(steps, losses, marker="o" if key == "eval_loss" else None, linewidth=1.2)
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Optimizer step")
    figure.savefig(experiment / "loss-curves.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    plot(parser.parse_args().experiment)
