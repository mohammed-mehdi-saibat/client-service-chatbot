# vLLM deployment and benchmark plan

**Deployment validation candidate** is Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` with QLoRA checkpoint 5,376, rank 16, on the dense BF16 base used for evaluation. LoRA led the automatic metrics. QLoRA led judged correctness, the priority for support replies. The blinded human spot check remains pending. Use the [judge report](llm-judge.md) and adapter SHA-256 from [the evaluation record](../reports/held-out-results.json).

## First approved deployment run

1. Choose a supported Linux vLLM release and container for the target NVIDIA driver and Blackwell compute capability. Record the container digest, vLLM and CUDA versions, GPU and driver. Keep deployment separate from the evaluation environment. Verify the pinned base and adapter, including target modules, before serving. [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
2. Stage the pinned base snapshot and statically register the verified adapter. Bind to loopback for the benchmark. Query `/v1/models` and send a chat request with `model: support-lora`. Check that startup reports adapter attachment and that serving honors the pinned Qwen chat template, BF16, greedy decoding and the shared stop tokens. Compare a few local fixtures against the Transformers path to catch a wrong adapter, template or stop condition before timing. [vLLM LoRA serving](https://docs.vllm.ai/en/stable/features/lora/) · [Server flags](https://docs.vllm.ai/en/stable/cli/serve/)

```bash
vllm serve "$PINNED_QWEN_SNAPSHOT" \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --max-model-len 1024 \
  --generation-config vllm --enable-lora --max-lora-rank 16 \
  --lora-modules "support-lora=$VERIFIED_LORA_ADAPTER"
```

Use `temperature: 0` and `max_tokens: 256` in comparable requests. Derive EOS and stop tokens from the pinned tokenizer. A 1,024-token server context accommodates the evaluation protocol's 768-token input limit plus the 256-token completion cap.

## Transformers vs vLLM comparison

Run one backend at a time on the same GPU. Start with concurrency **1, 4, 8 and 16**. Use an identical fixed mix of prompts, cap, tokenizer, adapter, precision, and client streaming protocol. Include warm-up, keep cold-start timing separate, and report the number of timed repeats and successful requests. Record output length and cap rate. Benchmark sequential Transformers generation separately from any batching or queueing variant you give it. Compare both through the same client-side timing boundary or label in-process measurements separately. Use the vLLM serving harness for vLLM-specific checks. [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)

Report p50 and p95 end-to-end latency and time to first token, time per output token after the first token, successful requests/sec, generated tokens/sec, errors, and peak process VRAM above the idle baseline. TPOT divides time after the first token by the number of remaining generated tokens, so it is undefined for one-token replies. Store raw request timings, settings, warm-up boundaries and environment details outside Git. Publish lightweight tables and charts.

For the debriefing, explain how the KV cache reuses attention state, how PagedAttention allocates that state in blocks, and how continuous batching lets requests enter and leave the batch between decoding steps. Explain why concurrency can raise throughput and also increase tail latency. The Streamlit app can use the selected model through the OpenAI-compatible endpoint after the serving and comparison checks pass.

Deployment, GPU benchmarking and public exposure are pending approval. No vLLM runtime was installed or started for this plan.
