"""Compare short adapter-training runs on one CUDA GPU."""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import TrainerCallback, set_seed

from customer_support.train_lora import (
    build_trainer, load_base_model, load_conversations, load_tokenizer,
)


class StepTimer(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        if state.global_step == 1:
            self.start = time.perf_counter()
        if state.global_step == state.max_steps:
            self.seconds = time.perf_counter() - self.start


def verify_nf4():
    from bitsandbytes.nn import Linear4bit

    layer = Linear4bit(128, 64, bias=False, compute_dtype=torch.bfloat16,
                       compress_statistics=True, quant_type="nf4").cuda()
    inputs = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    outputs = layer(inputs)
    outputs.float().square().mean().backward()
    quantization = layer.weight.quant_state
    if (quantization.quant_type != "nf4" or quantization.state2 is None
            or outputs.dtype != torch.bfloat16 or not torch.isfinite(inputs.grad).all()):
        raise RuntimeError("NF4 double-quantized BF16 forward/backward verification failed")


def get_benchmark_data(tokenizer, longest, steps):
    data = load_conversations(Path("data/processed"), pilot=True)
    if not longest:
        return data

    full_train = load_conversations(Path("data/processed"), pilot=False)["train"]
    lengths = []
    for batch in full_train.iter(batch_size=256):
        conversations = [prompt + completion for prompt, completion in
                         zip(batch["prompt"], batch["completion"], strict=True)]
        lengths.extend(map(len, tokenizer.apply_chat_template(conversations, tokenize=True)))
    indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    data["train"] = full_train.select(indices[:steps * 16])
    return data


def benchmark(batch, checkpointing, quantized, steps, output_dir, *, longest=False):
    set_seed(42)
    if quantized:
        verify_nf4()
        print("NF4 double-quantized BF16 forward/backward passed", flush=True)
    model = load_base_model(quantized=quantized, checkpointing=checkpointing)
    tokenizer = load_tokenizer()
    trainer = build_trainer(
        get_benchmark_data(tokenizer, longest, steps), tokenizer,
        model, output_dir, pilot=True, training_overrides={
            "per_device_train_batch_size": batch,
            "gradient_accumulation_steps": 16 // batch,
            "gradient_checkpointing": checkpointing,
            "max_steps": steps,
            "eval_strategy": "no",
            "save_strategy": "no",
        },
    )
    timer = StepTimer()
    trainer.add_callback(timer)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    training = trainer.train().metrics
    metrics = {
        "method": "qlora" if quantized else "lora",
        "longest_examples": longest,
        "batch": batch,
        "accumulation": 16 // batch,
        "gradient_checkpointing": checkpointing,
        "optimizer_steps": steps,
        "timed_steps": steps - 1,
        "seconds_per_step": timer.seconds / (steps - 1),
        "examples_per_second": 16 * (steps - 1) / timer.seconds,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "train_loss": training["train_loss"],
        "validation_loss": trainer.evaluate()["eval_loss"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if quantized and not longest:
        trainer.save_model(str(output_dir / "adapter"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(2, 4, 8, 16), required=True)
    parser.add_argument("--steps", type=int, default=7, choices=range(2, 21))
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--longest", action="store_true", help="Stress-test the longest training examples")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.batch, not args.no_checkpointing, args.qlora, args.steps, args.output_dir,
              longest=args.longest)


if __name__ == "__main__":
    main()
