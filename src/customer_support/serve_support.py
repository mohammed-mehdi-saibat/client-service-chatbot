"""Serve the verified QLoRA adapter for local deployment validation."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from customer_support.eval_data import prepare_adapter, read_json
from customer_support.eval_generate import base_snapshot

MODEL = "support-qlora"
STOP_IDS = [151645, 151643]


def stage(mounted_adapter=None):
    config = read_json(Path("configs/evaluation.json"))
    expected = read_json(Path("reports/held-out-results.json"))["generation"]["adapters"]["qlora"]
    if mounted_adapter is None:
        archives = Path("artifacts") / f"full-{config['training_commit']}"
        adapter, identity = prepare_adapter(archives, archives / "evaluation-adapters", "qlora", config)
    else:
        adapter = mounted_adapter
        identity = dict(expected)
        for name, key in (("adapter_config.json", "config_sha256"),
                          ("adapter_model.safetensors", "weights_sha256")):
            with (adapter / name).open("rb") as handle:
                identity[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    if identity != expected or identity["checkpoint"] != "checkpoint-5376":
        raise ValueError("Adapter identity differs from the evaluated QLoRA checkpoint")
    return config, base_snapshot(), adapter.resolve()


def vllm_command(config, base, adapter, port, utilization, host="127.0.0.1"):
    context = config["max_input_tokens"] + config["max_new_tokens"]
    generation = json.dumps({"temperature": 0, "max_new_tokens": config["max_new_tokens"],
                             "eos_token_id": STOP_IDS, "repetition_penalty": 1.0})
    return ["vllm", "serve", str(base), "--host", host, "--port", str(port),
            "--dtype", config["dtype"], "--seed", str(config["seed"]),
            "--max-model-len", str(context), "--max-num-seqs", "16",
            "--gpu-memory-utilization", str(utilization), "--enforce-eager", "--no-enable-prefix-caching",
            "--generation-config", "vllm", "--override-generation-config", generation,
            "--enable-lora", "--max-lora-rank", "16",
            "--lora-modules", f"{MODEL}={adapter}"]


def transformers_api(config, base, adapter):
    from unittest.mock import patch

    import torch
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from peft import PeftModel
    from peft.tuners.lora import model as lora_backend
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TextIteratorStreamer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The comparison requires a BF16 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")] != STOP_IDS:
        raise ValueError("Unexpected stop tokens in the pinned tokenizer")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, use_safetensors=True).to("cuda")
    with patch.object(lora_backend, "dispatch_torchao", return_value=None):
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
    worker = ThreadPoolExecutor(max_workers=1)
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def complete(body: dict):
        messages = body.get("messages")
        if (body.get("model") != MODEL or not isinstance(messages, list) or len(messages) != 1
                or not isinstance(messages[0], dict) or messages[0].get("role") != "user"
                or not isinstance(messages[0].get("content"), str)
                or body.get("temperature", 0) != 0 or body.get("max_tokens", 256) != 256
                or body.get("stop_token_ids", STOP_IDS) != STOP_IDS):
            raise HTTPException(400, "Expected the pinned model, one user turn, and matched decoding settings")
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        width = inputs.input_ids.shape[1]
        if width > config["max_input_tokens"]:
            raise HTTPException(400, "Prompt exceeds the configured token limit")
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=540)
        identity = {"id": f"chatcmpl-{uuid4().hex}", "model": MODEL, "created": int(time.time())}
        settings = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=config["max_new_tokens"],
                                    eos_token_id=STOP_IDS, pad_token_id=tokenizer.pad_token_id, use_cache=True)

        def generate():
            try:
                with torch.inference_mode():
                    return model.generate(**inputs.to("cuda"), generation_config=settings, streamer=streamer)[0, width:].tolist()
            except Exception:
                streamer.on_finalized_text("", stream_end=True)
                raise

        future = worker.submit(generate)

        def events():
            for text in streamer:
                if text:
                    yield {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
            tokens = future.result()
            reason = "stop" if tokens and tokens[-1] in STOP_IDS else "length"
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
            yield {"choices": [], "usage": {"prompt_tokens": width, "completion_tokens": len(tokens),
                                             "total_tokens": width + len(tokens)}}

        if body.get("stream", False):
            def stream():
                for event in events():
                    yield "data: " + json.dumps({**identity, "object": "chat.completion.chunk", **event}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(stream(), media_type="text/event-stream")
        chunks = list(events())
        reply = "".join(event["choices"][0]["delta"].get("content", "") for event in chunks[:-1])
        return {**identity, "object": "chat.completion", "usage": chunks[-1]["usage"], "choices": [{
            "index": 0, "message": {"role": "assistant", "content": reply},
            "finish_reason": chunks[-2]["choices"][0]["finish_reason"]}]}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("stage", "vllm", "transformers"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--mounted-adapter", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    args = parser.parse_args()
    config, base, adapter = stage(args.mounted_adapter)
    if args.backend == "stage":
        print(f"Base: {base}\nVerified adapter: {adapter}")
    elif args.backend == "vllm":
        command = vllm_command(config, base, adapter, args.port, args.gpu_memory_utilization, args.host)
        os.execvp(command[0], command)
    else:
        import uvicorn

        uvicorn.run(transformers_api(config, base, adapter), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
