"""Compare local OpenAI-compatible streaming endpoints with fixed prompts."""

import argparse
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from urllib.request import ProxyHandler, Request, build_opener

from customer_support.serve_support import MODEL, STOP_IDS

PROMPTS = (
    "My order has not arrived. What information should I collect before contacting support?",
    "How do I check whether my refund has been processed?",
    "I moved and need to change the shipping address on an order I just placed.",
    "I see a duplicate card charge. What should I do?",
    "How can I reset my account password?",
    "A product arrived damaged. How should I ask for a replacement?",
    "Where can I download an invoice for my latest purchase?",
    "I ordered the wrong size. Can you help me understand my exchange options?",
)


def request(port, prompt):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 256, "stop_token_ids": STOP_IDS,
               "stream": True, "stream_options": {"include_usage": True}}
    call = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                   {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = usage = reason = None
    finished = False
    with build_opener(ProxyHandler({})).open(call, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                finished = True
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if first is None and choice.get("delta", {}).get("content"):
                    first = time.perf_counter() - start
                reason = choice.get("finish_reason") or reason
    elapsed = time.perf_counter() - start
    if not finished or usage is None or first is None:
        raise ValueError("Incomplete stream or missing first text or usage")
    tokens = usage["completion_tokens"]
    return {"seconds": elapsed, "first_text_seconds": first, "input_tokens": usage["prompt_tokens"], "output_tokens": tokens,
            "finish_reason": reason, "tpot_seconds": (elapsed - first) / (tokens - 1) if tokens > 1 else None}


def gpu_memory():
    output = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"], text=True, timeout=5)
    return int(output.strip())


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p / 100 * len(values)) - 1] for p in (50, 95)} if values else {}


def benchmark(port, concurrency, repeats, idle):
    request(port, PROMPTS[0])
    stopped = Event()
    samples = [gpu_memory()]

    def sample():
        while not stopped.wait(0.25):
            try:
                samples.append(gpu_memory())
            except (OSError, ValueError, subprocess.SubprocessError):
                break

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    completed = []
    errors = []
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(request, port, prompt) for prompt in PROMPTS * repeats]
            for index, future in enumerate(futures):
                try:
                    completed.append({"request_index": index, **future.result()})
                except (OSError, ValueError) as error:
                    errors.append({"request_index": index, "error": str(error)})
    finally:
        stopped.set()
        sampler.join()
    elapsed = time.perf_counter() - start
    return {"concurrency": concurrency, "wall_seconds": elapsed, "idle_gpu_mib": idle,
            "peak_gpu_mib": max(samples), "peak_above_idle_mib": max(samples) - idle,
            "memory_samples": len(samples), "successful_requests": len(completed),
            "requests_per_second": len(completed) / elapsed,
            "output_tokens_per_second": sum(item["output_tokens"] for item in completed) / elapsed,
            "latency": percentiles(item["seconds"] for item in completed),
            "ttft_first_text": percentiles(item["first_text_seconds"] for item in completed),
            "tpot": percentiles(item["tpot_seconds"] for item in completed if item["tpot_seconds"] is not None),
            "requests": completed, "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("vllm", "transformers"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--idle-mib", type=int, required=True)
    args = parser.parse_args()
    result = benchmark(args.port, args.concurrency, args.repeats, args.idle_mib)
    result.update(backend=args.backend, prompts=PROMPTS, repeats=args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    if result["errors"]:
        raise SystemExit("Some benchmark requests failed. Check the saved results.")
