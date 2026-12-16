# Relay Desk

**An end-to-end LLM engineering project for customer support.**

Relay Desk adapts Qwen2.5-1.5B-Instruct to assist with orders, refunds, deliveries, payments and account management. It brings together reproducible fine-tuning, model evaluation, optimized inference and a polished conversational interface.

**Status:** Local deployment validated · Public demo deferred · Human verification pending

![Relay Desk — final desktop interface](reports/relay-desk-desktop.png)

[Conversation screenshot](reports/relay-desk-conversation.png) · [Mobile screenshot](reports/relay-desk-mobile.png) · [Jira planning](https://commongroundproject.atlassian.net/jira/software/projects/LLM/boards/34/backlog)

## Highlights

- 26,872 customer-support examples; independent LoRA and QLoRA experiments of 10 epochs each.
- 8,061 generated responses evaluated using BLEU, ROUGE and BERTScore.
- 180 blinded automated qualitative ratings using a separate Ollama model.
- OpenAI-compatible vLLM API serving QLoRA checkpoint 5376.
- Responsive Streamlit interface with streaming, persistent conversations, Markdown, copying and retry.
- Docker Compose deployment validated on Windows/WSL2 with an NVIDIA RTX 2000 Ada 8 GiB GPU.

## Architecture

```mermaid
flowchart LR
    A[Bitext dataset] --> B[Preprocessing and tokenization]
    B --> C[Train and validation]
    C --> D[LoRA]
    C --> E[QLoRA]
    B --> F[Held-out test]
    D --> G[Comparative evaluation]
    E --> G
    F --> G
    G --> H[QLoRA checkpoint 5376]
    H --> I[vLLM API]
    I <--> J[Relay Desk / Streamlit]
    I <--> K[External FastAPI client]
    J <--> L[(SQLite history)]
```

Streamlit and the inference server are independent services. The frontend never loads model weights. External applications, including SDMS, can consume the same inference API independently.

## Quick start — Docker Compose

**Prerequisites:** Git, Docker Desktop with WSL2/Linux containers, a compatible NVIDIA driver and GPU access, and sufficient disk space for container images and model assets. The tested configuration uses an 8 GiB Ada GPU, BF16 and a 1,024-token context.

```powershell
git clone https://github.com/mohammed-mehdi-saibat/client-service-chatbot.git
cd client-service-chatbot
Copy-Item .env.example .env
```

Before launch, obtain the pinned Qwen snapshot and stage the verified QLoRA adapter (checkpoint 5376) using the [vLLM guide](docs/vllm-plan.md) and [training runbook](docs/full-training.md). The trained weights and full archives are intentionally excluded from Git. A fresh clone alone cannot serve the fine-tuned model: reproduce training or obtain the verified artifacts from the author.

Set `HF_CACHE_HOST` in `.env` to the Hugging Face **hub** directory containing the pinned snapshot. Set `QLORA_ADAPTER_HOST` if the extracted adapter is outside the default path. Never commit `.env`.

```powershell
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 300
docker compose ps
```

| Service | Default local URL |
| --- | --- |
| Relay Desk | http://127.0.0.1:8501 |
| Inference API | http://127.0.0.1:8000/v1 |

The first build downloads several gigabytes. If ports are occupied, set `FRONTEND_PORT` and `INFERENCE_PORT` in `.env`. The inference image pins CUDA 12.8 for the tested driver. Consult the [Docker guide](docs/docker.md) for setup, integration checks and troubleshooting.

```powershell
docker compose logs --tail 80 inference frontend
docker compose down
```

Ordinary shutdown preserves the named history volume. Stop competing inference processes before starting the stack.

### Independent API integration

From a local Python environment with `httpx` installed:

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "support-qlora",
        "messages": [
            {"role": "user", "content": "How can I check my refund status?"}
        ],
        "temperature": 0,
        "max_tokens": 256,
        "stop_token_ids": [151645, 151643],
    },
    timeout=90.0,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Discover the model using `GET /v1/models`. Set `stream` to `true` in the JSON payload for server-sent events. See the [API guide](docs/vllm-plan.md#consume-the-rest-api). The local API is not public; external deployments need an authenticated network route.

## Dataset and training

[Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). Prompt variants are grouped to prevent overlap across splits.

| Split | Examples |
| --- | ---: |
| Train | 21,498 |
| Validation | 2,687 |
| Test | 2,687 |
| **Total** | **26,872** |

Both experiments started independently from the same [pinned Qwen2.5-1.5B-Instruct revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), using rank 16, alpha 32, dropout 0.05, a 768-token limit, assistant-completion loss, effective batch size 16, 10 epochs and 13,440 optimizer steps on an RTX 3090.

| Measured result | LoRA | QLoRA |
| --- | ---: | ---: |
| Frozen base / compute | BF16 | NF4 + double quantization / BF16 |
| Microbatch × accumulation | 2 × 8 | 4 × 4 |
| Gradient checkpointing | Off | On |
| Runtime | 10h 12m | 10h 17m |
| Best checkpoint | Epoch 3 / 4032 | Epoch 4 / 5376 |
| Best validation loss | **0.576394** | 0.580164 |
| Final validation loss | 0.753959 | **0.603962** |
| Peak allocated VRAM | 8.68 GiB | **5.99 GiB** |
| Peak reserved VRAM | **15.70 GiB** | 22.42 GiB |

Validation loss increased after the best checkpoint in both runs, consistent with overfitting. QLoRA used less allocated memory but more reserved memory under the tested configuration. The best-validation checkpoints were selected before held-out evaluation.

![Training and validation loss curves](reports/full-training-loss.png)

[Measured training report](reports/full-training.md) · [Reproduction runbook](docs/full-training.md)

## Held-out evaluation

All three configurations answered the same 2,687 test rows with matched greedy decoding, chat template and a common dense BF16 inference base. This compares learned adapters rather than native NF4 inference.

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Qwen | 5.590 | 0.2871 | 0.0800 | 0.1806 | 0.7658 |
| LoRA | **34.599** | **0.6100** | **0.3562** | **0.4586** | **0.8821** |
| QLoRA | 31.894 | 0.5934 | 0.3337 | 0.4381 | 0.8762 |

![Held-out comparison](reports/held-out-comparison.png)

BLEU measures clipped n-gram precision with a brevity penalty; ROUGE measures reference overlap; BERTScore measures contextual token similarity. None alone establishes factual correctness.

### Automated qualitative evaluation

A separate Qwen3.5:4B model via Ollama rated 180 blinded responses across 60 unique requests before unblinding.

| Model | Relevance / 2 | Correctness / 2 | Hallucination yes / no / unclear |
| --- | ---: | ---: | --- |
| Base Qwen | 1.38 | 1.17 | 1 / 11 / 48 |
| LoRA | 2.00 | 1.43 | 1 / 26 / 33 |
| QLoRA | 2.00 | **1.70** | 1 / 42 / 17 |

**Deployment choice for the current local release:** QLoRA checkpoint 5376. LoRA led all five automatic metrics; QLoRA led judged correctness. This is a pragmatic deployment decision, not proof of superior quality. The judge shares the Qwen model family, uncertainty counts are substantial, and the blinded 33-response human verification is pending. All models received one explicit hallucination flag, so a lower hallucination rate has not been established.

[Evaluation protocol](docs/evaluation.md) · [Held-out results](reports/held-out-results.md) · [Judge methodology and limitations](docs/llm-judge.md)

## Inference optimization

Eight fixed prompts per backend and concurrency level; 48 timed requests on the RTX 2000 Ada 8 GiB. Both engines used the same BF16 base and QLoRA adapter.

| Concurrency | Output tokens/s (vLLM / Transformers) | Median first text (s) | Median end-to-end (s) |
| ---: | ---: | ---: | ---: |
| 1 | 15.13 / 11.15 | 0.102 / 0.257 | 7.83 / 8.20 |
| 2 | 28.87 / 10.53 | 0.143 / 7.666 | 5.67 / 23.54 |
| 4 | 51.44 / 8.09 | 0.141 / 44.515 | 8.03 / 57.59 |

At concurrency 4, vLLM delivered **6.36× output token throughput** and **6.62× replies/sec** relative to the single-worker Transformers baseline. Peak device VRAM was 5,787 MiB vs 3,570 MiB. Response lengths varied, and these measurements are specific to this benchmark.

![Serving benchmark](reports/serving-benchmark.png)

vLLM uses a KV cache, block-based cache management (PagedAttention) and continuous batching to improve serving efficiency. See the [benchmark report](reports/serving-benchmark.md) and [deployment guide](docs/vllm-plan.md).

## Development and reproducibility

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use a compatible PyTorch CUDA build and stage-specific requirements for GPU operations. See the [non-Docker launch guide](docs/support-chat.md) for the WSL2 inference server and separate Streamlit client.

| Resource | Purpose |
| --- | --- |
| [notebooks/](notebooks/) | Dataset exploration, preprocessing and Transformer/Qwen baseline |
| [src/customer_support/](src/customer_support/) | Reusable training, evaluation and serving modules |
| [scripts/](scripts/) | Orchestration, reporting and application entry points |
| [configs/](configs/) | Reproducible settings and split fingerprints |
| [tests/](tests/) | Unit tests |
| [docs/](docs/) | Training, evaluation, deployment and API guides |
| [reports/](reports/) | Measured results, charts and screenshots |

Recorded validation: 23 unit tests and 3 live Docker integration tests passed; both containers reached healthy; the API responded independently of Streamlit; SQLite history survived a frontend restart. Both training archives (40 files each) and the evaluation archive (1,041 files) passed SHA-256 verification. These are recorded results, not a new execution of tests for this README.

## Limitations and future work

- Local single-user demo: history is shared across browsers connected to the same app instance. Public hosting requires isolation, authentication and rate limits.
- No live order, account or refund-system access. Responses provide general guidance, not confirmation of transactions.
- The 1,024-token context includes instructions, history and output.
- Human spot-check and definitive comparative quality confirmation remain pending.
- Public deployment is deferred. A potential free browser-based approach uses ONNX conversion and WebGPU; export, quantization, redistribution review and browser validation remain unfinished.

## Credits and references

**Mohammed Mehdi Saibat** · [Portfolio](https://mehdi-saibat.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/mohammedmehdisaibat/)

Developed as a YouCode AI specialization project with Python, PyTorch, Transformers, PEFT, TRL, BitsAndBytes, vLLM, Streamlit, SQLite and Docker.

Upstream model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0). Dataset: [Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0). Review applicable licenses and notices before redistributing trained or converted weights.

---

### Relay Desk in action

![Relay Desk — active conversation](reports/relay-desk-conversation.png)

[View mobile screenshot](reports/relay-desk-mobile.png)
