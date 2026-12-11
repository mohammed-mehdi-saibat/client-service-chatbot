"""Run supervised LoRA fine-tuning on the processed Bitext dataset."""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

from customer_support.preprocessing import MODEL_ID, MODEL_REVISION, load_tokenizer


def load_conversations(data_dir, pilot):
    splits = {}
    for name, pilot_size in (("train", 320), ("validation", 32)):
        conversations = []
        with (data_dir / f"{name}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                user, assistant = json.loads(line)["messages"]
                if (user["role"], assistant["role"]) != ("user", "assistant"):
                    raise ValueError("Expected one user message followed by one assistant reply")
                conversations.append({"prompt": [user], "completion": [assistant]})
        if not conversations:
            raise ValueError(f"The {name} split is empty")
        data = Dataset.from_list(conversations)
        splits[name] = data.shuffle(seed=42).select(range(min(pilot_size, len(data)))) if pilot else data
    return splits


def build_trainer(data, tokenizer, model, output_dir, pilot):
    model.config.use_cache = False
    return SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        peft_config=LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
        ),
        args=SFTConfig(
            output_dir=str(output_dir),
            seed=42,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=768,
            completion_only_loss=True,
            eos_token="<|im_end|>",
            learning_rate=1e-4,
            num_train_epochs=10,
            max_steps=20 if pilot else -1,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            logging_steps=1 if pilot else 10,
            eval_strategy="steps" if pilot else "epoch",
            save_strategy="steps" if pilot else "epoch",
            eval_steps=10 if pilot else None,
            save_steps=10,
            save_total_limit=2,
            report_to="none",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = args.resume_from_checkpoint
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Training requires a CUDA GPU with BF16 support")
    if checkpoint and not (checkpoint / "trainer_state.json").is_file():
        parser.error("Resume requires a Trainer checkpoint directory")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory, including when resuming")

    pilot = args.mode == "pilot"
    data = load_conversations(args.data_dir, pilot)
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, use_safetensors=True
    )
    trainer = build_trainer(data, tokenizer, model, args.output_dir, pilot)
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    result.metrics["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result.metrics["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    trainer.save_state()
    trainer.save_model(str(args.output_dir / "adapter"))


if __name__ == "__main__":
    main()
