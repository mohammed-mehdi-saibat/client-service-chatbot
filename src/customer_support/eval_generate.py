"""Generate assistant replies with matched decoding for all three models."""

import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from customer_support.eval_data import MODELS, prepare_adapter, read_json, sample_unique_prompts, write_json
from customer_support.preprocessing import MODEL_ID, MODEL_REVISION


def base_snapshot():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"revision": MODEL_REVISION, "allow_patterns": ["*.json", "*.txt", "model.safetensors"]}
    try:
        cached = Path(snapshot_download(MODEL_ID, local_files_only=True, **options))
        required = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
        if all((cached / file).is_file() for file in required):
            return cached
    except LocalEntryNotFoundError:
        pass
    return Path(snapshot_download(MODEL_ID, **options))


def shard_path(output, model, start):
    return output / model / f"{start:05d}.json"


def read_shard(path, rows):
    payload = read_json(path)
    if [item["id"] for item in payload["predictions"]] != [row["id"] for row in rows]:
        raise ValueError(f"Unexpected prediction IDs in {path}")
    return payload


def decode_batch(model, tokenizer, rows, config, device):
    import torch
    from transformers import GenerationConfig

    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                             tokenize=False, add_generation_prompt=True) for row in rows]
    inputs = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    width = inputs.input_ids.shape[1]
    if width > config["max_input_tokens"]:
        raise ValueError("A chat-formatted prompt exceeds the input token limit")
    eos_ids = [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")]
    settings = GenerationConfig(do_sample=config["do_sample"], num_beams=config["num_beams"],
                                max_new_tokens=config["max_new_tokens"], eos_token_id=eos_ids,
                                pad_token_id=tokenizer.pad_token_id, use_cache=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, generation_config=settings)[:, width:].tolist()
    elapsed = time.perf_counter() - start
    predictions = []
    for row, tokens in zip(rows, generated, strict=True):
        stop = next((index for index, token in enumerate(tokens) if token in eos_ids), None)
        predictions.append({"id": row["id"], "reply": tokenizer.decode(tokens[:stop], skip_special_tokens=True).strip(),
                            "generated_tokens": len(tokens) if stop is None else stop + 1,
                            "hit_cap": stop is None and len(tokens) == config["max_new_tokens"]})
    return {"predictions": predictions, "generation_seconds": elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def source_commit():
    exported = Path("EVALUATION_SOURCE_COMMIT")
    if exported.is_file():
        return exported.read_text(encoding="ascii").strip()
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def generate(rows, expected, config, archives, output, device_name, limit, *, batch_budget=None):
    import torch
    from peft import PeftModel
    from peft.tuners.lora import model as lora_backend
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    device = torch.device(device_name)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("This evaluation needs a BF16-capable CUDA device")
    selected = rows if limit is None else sample_unique_prompts(rows, limit, config["seed"])
    output.mkdir(parents=True, exist_ok=True)
    adapters = {method: prepare_adapter(archives, archives / "evaluation-adapters", method, config)
                for method in MODELS if method != "base"}
    metadata = {"model": {"id": MODEL_ID, "revision": MODEL_REVISION}, "test": expected,
                "config": config, "examples": len(selected), "smoke": limit is not None,
                "sample_ids": [row["id"] for row in selected] if limit is not None else None,
                "adapters": {method: info for method, (_, info) in adapters.items()},
                "environment": {"device": device_name, "gpu": torch.cuda.get_device_name(device)
                                if device.type == "cuda" else None, "cuda": torch.version.cuda,
                                "python": platform.python_version(),
                                "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
                                "commit": source_commit()}}
    manifest = output / "generation.json"
    if manifest.exists() and read_json(manifest) != metadata:
        raise ValueError("Generation configuration changed. Use a new output directory")
    write_json(manifest, metadata)
    snapshot = base_snapshot()
    print(f"Loading tokenizer from pinned snapshot {MODEL_REVISION}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.padding_side = "left"
    batch = config["batch_size"]
    for method in MODELS:
        pending = []
        for start in range(0, len(selected), batch):
            path = shard_path(output, method, start)
            chunk = selected[start:start + batch]
            if path.exists():
                read_shard(path, chunk)
            else:
                pending.append((path, chunk))
        if not pending:
            continue
        print(f"{method}: initializing BF16 model", flush=True)
        set_seed(config["seed"])
        model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                    dtype=torch.bfloat16, use_safetensors=True).to(device)
        if method in adapters:
            # A dense BF16 base needs no optional TorchAO adapter dispatcher.
            with patch.object(lora_backend, "dispatch_torchao", return_value=None):
                model = PeftModel.from_pretrained(model, adapters[method][0], is_trainable=False)
        model.eval()
        for path, chunk in pending:
            path.parent.mkdir(exist_ok=True)
            write_json(path, decode_batch(model, tokenizer, chunk, config, device))
            print(f"{method}: {int(path.stem) + len(chunk)}/{len(selected)}", flush=True)
            if batch_budget is not None:
                batch_budget -= 1
                if batch_budget == 0:
                    print("Paused after saving a complete batch", flush=True)
                    return
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def predictions_for(output, method, rows, batch_size):
    shards = [read_shard(shard_path(output, method, start), rows[start:start + batch_size])
              for start in range(0, len(rows), batch_size)]
    return [item for shard in shards for item in shard["predictions"]], shards
