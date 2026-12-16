# Local serving benchmark

RTX 2000 Ada Laptop GPU, 8 GiB, WSL2 Ubuntu 24.04, PyTorch 2.9.0+cu128 and vLLM 0.11.2. Both backends use the pinned Qwen2.5-1.5B BF16 base and verified QLoRA checkpoint 5376.

Eight fixed customer-support prompts ran at each concurrency after one untimed warm-up. The client used the same chat payload, greedy decoding, 256-token cap and stop IDs. Every paired request had the same input token count. The Transformers endpoint queues requests through one generation worker, and vLLM uses continuous batching.

| Backend | Concurrency | TTFT p50 / p95 (s) | End-to-end p50 / p95 (s) | Replies/s | Output tokens/s | Peak VRAM total / above idle (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| vllm | 1 | 0.102 / 0.126 | 7.83 / 15.76 | 0.109 | 15.13 | 5,787 / 5,583 |
| transformers | 1 | 0.257 / 0.356 | 8.20 / 22.62 | 0.080 | 11.15 | 3,570 / 3,366 |
| vllm | 2 | 0.143 / 0.187 | 5.67 / 17.04 | 0.210 | 28.87 | 5,787 / 5,583 |
| transformers | 2 | 7.666 / 24.437 | 23.54 / 39.14 | 0.076 | 10.53 | 3,570 / 3,366 |
| vllm | 4 | 0.141 / 0.260 | 8.03 / 16.11 | 0.386 | 51.44 | 5,787 / 5,583 |
| transformers | 4 | 44.515 / 60.523 | 57.59 / 72.98 | 0.058 | 8.09 | 3,570 / 3,366 |

At concurrency 4, vLLM delivered 6.36× the output tokens/sec and 6.62× the replies/sec of the single-worker Transformers baseline.

![Measured latency, throughput and VRAM by concurrency](serving-benchmark.png)

## Generated lengths

| Backend | Concurrency | Total tokens | Mean | Min–max | At cap | Per-request token counts |
|---|---:|---:|---:|---:|---:|---|
| vllm | 1 | 1,115 | 139.4 | 69–245 | 0 | 79, 245, 69, 210, 191, 117, 127, 77 |
| transformers | 1 | 1,110 | 138.8 | 72–256 | 1 | 79, 244, 72, 256, 175, 80, 127, 77 |
| vllm | 2 | 1,100 | 137.5 | 69–245 | 0 | 79, 245, 69, 242, 181, 80, 127, 77 |
| transformers | 2 | 1,110 | 138.8 | 72–256 | 1 | 79, 244, 72, 256, 175, 80, 127, 77 |
| vllm | 4 | 1,065 | 133.1 | 72–234 | 0 | 81, 174, 72, 234, 183, 117, 127, 77 |
| transformers | 4 | 1,110 | 138.8 | 72–256 | 1 | 79, 244, 72, 256, 175, 80, 127, 77 |

Greedy decoding chooses the highest-scoring token. Small numeric differences between engine kernels, adapter arithmetic and batch shapes can change that choice and subsequent stop position. Report both replies/sec and tokens/sec because changing response length changes the workload. The measurements do not isolate which implementation difference caused a particular output.

TTFT is client time to first nonempty streamed text. With eight prompts, nearest-rank p95 is the slowest observation. VRAM is sampled at device level. The above-idle figure subtracts the baseline measured before each server started. Raw streams are discarded and timing records stay under `runs/serving/`.

## REST verification

Both backends listed `support-qlora` and returned a valid non-streaming chat completion for the same refund prompt. The replies used 105 vLLM and 105 Transformers output tokens. The response text was identical. All 48 timed streaming requests returned usage and a completion marker.
