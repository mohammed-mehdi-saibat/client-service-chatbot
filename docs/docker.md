# Run Relay Desk with Docker Compose

Compose runs two Linux containers. Streamlit calls the inference service over the Compose network. The OpenAI-compatible vLLM API also has its own loopback port for local applications such as SDMS FastAPI.

## Requirements

- Windows with a CUDA-capable NVIDIA driver, WSL2 and Docker Desktop in Linux-container mode with the WSL2 backend. Enable Docker Desktop's WSL integration for your distro if using its CLI from WSL.
- An Ada-class GPU with 8 GiB VRAM for this configuration. Close other CUDA workloads before launch. The default vLLM memory budget is 65%, with BF16 weights, eager execution and a 1,024-token context.
- The pinned Qwen snapshot already cached under the Hugging Face `hub` directory, and the verified QLoRA adapter extracted into `adapter-best`. See the [vLLM guide](vllm-plan.md) for staging. Mount the whole `hub` directory so snapshot symlinks can reach their blobs.
- Disk space for two container images and the existing model cache. The inference build downloads several gigabytes of CUDA-enabled packages. The Dockerfile pins PyTorch to CUDA 12.8 for driver 573.44. The upstream vLLM 0.11.2 image requests CUDA 12.9 and was rejected by this driver. [Docker Desktop GPU setup](https://docs.docker.com/desktop/features/gpu/) | [vLLM Docker documentation](https://docs.vllm.ai/en/v0.12.0/deployment/docker/)

## Launch

Start Docker Desktop. Copy the example on first setup, set `HF_CACHE_HOST` in `.env`, then validate and launch.

```powershell
Copy-Item .env.example .env
# Edit .env before running the next commands.
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 300
docker compose ps
```

From WSL, use `cp .env.example .env` for first setup and a Linux-form host path in `.env`. The other commands are the same. To use one checkout from both shells, set `HF_CACHE_HOST` in each shell to override the file's path. If the extracted adapter is elsewhere, set `QLORA_ADAPTER_HOST`.

Open <http://127.0.0.1:8501>. Inference serves <http://127.0.0.1:8000/v1> by default. Compose starts the frontend after the inference health check lists `support-qlora`. All model assets are read-only mounts. The launcher checks both adapter files against the evaluation report's SHA-256 hashes and loads the pinned base from the mounted cache offline.

If either host port is already in use, set `FRONTEND_PORT` or `INFERENCE_PORT` in `.env` and use that published port from the host. The frontend-to-inference address inside Compose stays the same.

```text
docker compose logs --tail 80 inference frontend
docker compose down
```

The named `history` volume survives restarts and ordinary `down`. Keep the volume when updating the stack. Use a consistent Compose project name to find the same history.

## Independent API and integration checks

```powershell
curl.exe -fsS http://127.0.0.1:8000/v1/models
Get-Content scripts/test_compose.py -Raw | docker compose exec -T frontend python -
```

From WSL, use `curl` and `docker compose exec -T frontend python - < scripts/test_compose.py`. The suite uses synthetic prompts and temporary databases. It checks SSE chunks, multi-turn frontend behavior, restored SQLite history, missing-model errors and successful retry.

A host FastAPI process can use `http://127.0.0.1:8000/v1` and model `support-qlora`, independently of the frontend. The [OpenAI-compatible example](vllm-plan.md#consume-the-rest-api) uses this URL. A future SDMS container on the same Compose network can use `http://inference:8000/v1`. The current stack binds both published ports to loopback and is designed for a local, single-user demo. A separately deployed client needs its own authenticated network route.

The 1,024-token context includes chat history, instructions and the output. Long conversations can hit this limit. Close competing GPU workloads if inference fails to reserve memory, and inspect the health and startup logs before changing the memory budget.

## Local validation

Docker Desktop 29.9.3 and Compose 5.7.0 ran both services to healthy on Windows with the WSL2 backend. The RTX 2000 Ada Laptop GPU reported 8,188 MiB with driver 573.44. Both default host ports were occupied, so the stack was tested on 18501 and 18000. All 23 unit tests and all three live integration checks passed. The named SQLite volume retained a test conversation through a frontend container restart.

A Windows host client received HTTP 200 from the published inference API with Streamlit stopped. A BF16 matrix multiplication passed inside the inference container using PyTorch 2.9.0+cu128. The test stack was stopped with its history volume retained.
