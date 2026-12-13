"""Run one approved 10-epoch adapter experiment with resumable checkpoints."""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
from transformers import TrainerCallback, set_seed

from customer_support.eda import DATASET_ID, REVISION
from customer_support.train_lora import (
    MODEL_ID, MODEL_REVISION, build_trainer, load_base_model, load_conversations, load_tokenizer,
)

SETTINGS = {"lora": (2, 8, False), "qlora": (4, 4, True)}
CHECKPOINT_FILES = (
    "adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
    "scheduler.pt", "trainer_state.json", "rng_state.pth",
)


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def split_fingerprint(path):
    digest = hashlib.sha256()
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            messages = json.loads(line)["messages"]
            digest.update(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            digest.update(b"\n")
            count += 1
    return {"examples": count, "messages_sha256": digest.hexdigest()}


def training_overrides(method):
    batch, accumulation, checkpointing = SETTINGS[method]
    return {
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": accumulation,
        "gradient_checkpointing": checkpointing,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "save_total_limit": None,
    }


def valid_checkpoint(path):
    if not all((path / name).is_file() and (path / name).stat().st_size for name in CHECKPOINT_FILES):
        return False
    try:
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        return state["global_step"] == int(path.name.split("-")[-1])
    except (ValueError, KeyError):
        return False


def checkpoints(output):
    candidates = (path for path in output.iterdir() if re.fullmatch(r"checkpoint-\d+", path.name))
    return sorted(filter(valid_checkpoint, candidates), key=lambda path: int(path.name.split("-")[-1]))


class TrainingHistory(TrainerCallback):
    def __init__(self, output):
        self.output = output
        self.last_time = None
        self.last_tokens = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        metrics = dict(logs or {})
        tokens = metrics.get("num_tokens")
        now = time.monotonic()
        if tokens is not None:
            if self.last_time is not None and tokens > self.last_tokens:
                metrics["tokens_per_second_since_last_log"] = (tokens - self.last_tokens) / (now - self.last_time)
            self.last_tokens, self.last_time = tokens, now
        with (self.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"global_step": state.global_step, "epoch": state.epoch, **metrics}) + "\n")

    def on_save(self, args, state, control, **kwargs):
        saved = checkpoints(self.output)
        if not saved or saved[-1].name != f"checkpoint-{state.global_step}":
            raise RuntimeError("Trainer did not write a complete resumable checkpoint")
        retained = set(saved[-2:])
        if state.best_model_checkpoint:
            retained.add(self.output / Path(state.best_model_checkpoint).name)
        for old in saved:
            if old not in retained:
                shutil.rmtree(old)


def verify_splits(data_dir, split_manifest):
    expected = json.loads(split_manifest.read_text(encoding="utf-8"))
    actual = {name: split_fingerprint(data_dir / f"{name}.jsonl") for name in ("train", "validation")}
    if any(actual[name] != expected[name] for name in actual):
        raise ValueError(f"Processed training split fingerprint mismatch: {actual}")
    return expected


def run(method, output, data_dir, split_manifest, source_commit):
    expected = verify_splits(data_dir, split_manifest)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The approved run requires one BF16-capable CUDA device")

    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        raise RuntimeError("Experiment already completed")
    old_checkpoints = checkpoints(output)
    latest = old_checkpoints[-1] if old_checkpoints else None
    set_seed(42)
    tokenizer = load_tokenizer()
    data = load_conversations(data_dir, pilot=False)
    overrides = training_overrides(method)
    if any(len(split) != expected[name]["examples"] for name, split in data.items()):
        raise RuntimeError("Full training did not load the verified splits")
    model = load_base_model(quantized=method == "qlora", checkpointing=overrides["gradient_checkpointing"])
    trainer = build_trainer(data, tokenizer, model, output, pilot=False, training_overrides=overrides)
    if trainer.args.max_steps != -1 or trainer.args.num_train_epochs != 10:
        raise RuntimeError("Expected 10 complete epochs without a maximum-step override")
    if trainer.args.per_device_train_batch_size * trainer.args.gradient_accumulation_steps != 16:
        raise RuntimeError("Expected effective batch size 16")
    config = {
        "method": method, "git_commit": source_commit,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {"id": DATASET_ID, "revision": REVISION, "splits": expected},
        "chat_template": tokenizer.chat_template,
        "adapter": trainer.model.peft_config["default"].to_dict(),
        "adapter_target_selector": "all-linear",
        "quantization": {"bits": 4, "type": "nf4", "double": True, "compute_dtype": "bfloat16"}
        if method == "qlora" else None,
        "training_args": trainer.args.to_dict(),
        "versions": {name: version(name) for name in
                     ("torch", "transformers", "accelerate", "peft", "trl", "datasets", "bitsandbytes")},
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip(),
    }
    if isinstance(config["adapter"]["target_modules"], set):
        config["adapter"]["target_modules"] = sorted(config["adapter"]["target_modules"])
    config = json.loads(json.dumps(config))
    config_path = output / "experiment.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise RuntimeError("Experiment configuration changed. Use the original source and settings to resume")
    else:
        if latest:
            raise RuntimeError("Checkpoint lacks a matching experiment configuration")
        write_json(config_path, config)
    trainer.add_callback(TrainingHistory(output))
    print(f"{method}: {len(data['train']):,} training examples, 10 epochs, resume={latest}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    metrics = trainer.train(resume_from_checkpoint=str(latest) if latest else None).metrics
    metrics.update(peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   peak_cuda_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    trainer.save_model(str(output / "adapter-final"))
    trainer.save_metrics("eval-final", trainer.evaluate(metric_key_prefix="eval_final"))
    best = trainer.state.best_model_checkpoint
    if best:
        best_path = output / Path(best).name
        best_adapter = output / "adapter-best"
        best_adapter.mkdir(exist_ok=True)
        for file in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(best_path / file, best_adapter / file)
    write_json(output / "complete.json", {
        "epoch": trainer.state.epoch, "global_step": trainer.state.global_step,
        "final_adapter": "adapter-final", "best_checkpoint": Path(best).name if best else None,
        "best_validation_loss": trainer.state.best_metric,
        "latest_checkpoint": checkpoints(output)[-1].name,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=SETTINGS, nargs="?")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    data = Path("data/processed")
    manifest = Path("configs/bitext-splits.json")
    if args.verify_only:
        print(json.dumps(verify_splits(data, manifest), indent=2))
        return
    if args.method is None or args.output_dir is None or args.source_commit is None:
        parser.error("Training requires a method, output directory, and source commit")
    run(args.method, args.output_dir, data, manifest, args.source_commit)


if __name__ == "__main__":
    main()
