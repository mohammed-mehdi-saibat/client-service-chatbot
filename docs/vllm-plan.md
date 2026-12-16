# vLLM deployment and benchmark plan

**Deployment validation candidate** is Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` with QLoRA checkpoint 5,376, rank 16, on the dense BF16 base used for evaluation. LoRA led the automatic metrics. QLoRA led judged correctness, the priority for support replies. The blinded human spot check remains pending. Use the [judge report](llm-judge.md) and adapter SHA-256 from [the evaluation record](../reports/held-out-results.json).

## Local feasibility

Ubuntu 24.04 runs on WSL2 and sees the RTX 2000 Ada through `nvidia-smi` with about 7.5 GiB free. Driver 573.44 reports CUDA 12.8 support. Docker Desktop's Linux engine was stopped during inspection. Use a separate Linux environment and the published vLLM 0.11.2 CUDA 12.8 build for validation. The earlier Transformers inference fit in about 3.27 GiB reserved. vLLM still needs room for its runtime and KV cache, so start with a 1,024-token context, eager execution, and a 65% GPU memory budget. [vLLM CUDA 12.8 install guide](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/)

```bash
# From the repository root in Ubuntu WSL2
python3 -m venv ~/.venvs/chatbot-vllm
source ~/.venvs/chatbot-vllm/bin/activate
python -m pip install -r requirements-serving.txt --extra-index-url https://download.pytorch.org/whl/cu128
export PYTHONPATH="$PWD/src"
python -m customer_support.serve_support stage
python -m customer_support.serve_support vllm
```

The launcher verifies the QLoRA adapter hashes against the full evaluation record, reuses the pinned base snapshot, and serves the adapter as `support-qlora` on loopback. Both trained adapters and the evaluation archives stay in their existing locations. To reuse a complete Windows Hugging Face cache, set `HF_HOME` to its `/mnt/c/.../.cache/huggingface` path and `HF_HUB_OFFLINE=1` before launch. [vLLM LoRA serving](https://docs.vllm.ai/en/stable/features/lora/)

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"support-qlora","messages":[{"role":"user","content":"How can I check my refund status?"}],"temperature":0,"max_tokens":256,"stop_token_ids":[151645,151643]}'
```

The pinned Qwen template, BF16 base, one user turn, greedy decoding, 768-token prompt budget and 256-token generation cap match the evaluation. The two EOS IDs are pinned. The benchmark disables vLLM prefix caching to avoid rewarding repeated prompts. Engine kernels and adapter math can still lead to different outputs, so verify parity on a few fixed prompts before interpreting timing.

## Consume the REST API

External applications on this computer can use the OpenAI client with the loopback URL. This example uses the local adapter alias and the evaluation decoding options.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
reply = client.chat.completions.create(
    model="support-qlora",
    messages=[{"role": "user", "content": "How can I check my refund status?"}],
    temperature=0,
    max_tokens=256,
    extra_body={"stop_token_ids": [151645, 151643]},
)
print(reply.choices[0].message.content)
```

Set `stream=True` and `stream_options={"include_usage": True}` to receive text deltas followed by token usage. Discover the model alias through `GET /v1/models`. The development server binds to loopback and the example key is a placeholder. [vLLM OpenAI-compatible quickstart](https://docs.vllm.ai/en/v0.11.2/getting_started/quickstart/)

## Transformers versus vLLM

Run the suite from the same WSL environment as above. It keeps each server alive until its last client finishes, runs only one backend at a time, and benchmarks 1, 2 and 4 concurrent requests. The Transformers endpoint queues work through a single generation worker. The eight benchmark prompts are synthetic. The suite verifies the model list and non-streaming completion before measuring streaming requests.

```bash
bash scripts/run_serving_benchmark.sh runs/serving/final-grid
# Run with a Python environment that has matplotlib installed.
python scripts/report_serving.py runs/serving/final-grid reports
```

See the [measured comparison](../reports/serving-benchmark.md) for latency, throughput, device VRAM and output lengths. TTFT includes queueing and HTTP overhead up to the first visible text. Transformers may wait for a complete word before emitting text. The GPU samples include engine allocations, including vLLM?s KV cache pool. Keep other GPU workloads closed when reproducing the comparison.

## Debriefing concepts

- **KV cache** stores attention keys and values for tokens already processed so successive decoding steps can reuse them. Cache memory grows with the number and length of active sequences.
- **PagedAttention** maps sequences to fixed-size blocks of KV cache that can occupy noncontiguous physical memory. Allocating and recycling blocks as sequences grow and finish reduces fragmentation. [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- **Continuous batching** updates the active batch between generation steps. When one sequence finishes, the scheduler can admit another while other sequences continue decoding. More work per GPU step can raise aggregate throughput, while waiting, longer outputs and contention can still raise individual latency. [vLLM overview](https://docs.vllm.ai/en/v0.11.0/index.html)

The [Relay Desk launch guide](support-chat.md) configures the separate Streamlit client for this API.
