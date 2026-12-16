FROM python:3.12-slim AS frontend
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
COPY requirements-chat.txt .
RUN pip install --no-cache-dir -r requirements-chat.txt
COPY src/customer_support/ src/customer_support/
COPY scripts/support_chat.py scripts/support_chat.css scripts/
COPY .streamlit/config.toml .streamlit/
ENTRYPOINT ["python", "-m", "streamlit", "run", "scripts/support_chat.py", "--server.address=0.0.0.0", "--server.headless=true"]

FROM python:3.12-slim AS inference
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_CACHE=/models/hub
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libgomp1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-serving.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 \
    'torch==2.9.0+cu128' 'torchvision==0.24.0+cu128' 'torchaudio==2.9.0+cu128' -r requirements-serving.txt
COPY src/customer_support/ src/customer_support/
COPY configs/evaluation.json configs/
COPY reports/held-out-results.json reports/
ENTRYPOINT ["python", "-m", "customer_support.serve_support", "vllm", "--host", "0.0.0.0", "--mounted-adapter", "/models/adapter"]
