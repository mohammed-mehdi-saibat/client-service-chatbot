# Relay Desk

Relay Desk is the local customer-support chat for Qwen2.5-1.5B-Instruct with the verified QLoRA checkpoint 5376. Streamlit sends OpenAI-compatible HTTP requests to vLLM. The Streamlit environment needs no model weights, PyTorch, or GPU. The blinded reviewer remains a separate application.

## Launch

From the repository root in the first Ubuntu WSL2 terminal, activate the [existing vLLM environment](vllm-plan.md) and launch the API.

```bash
source ~/.venvs/chatbot-vllm/bin/activate
export PYTHONPATH=src
python -m customer_support.serve_support vllm
```

If you reused the Windows Hugging Face cache, set `HF_HOME` to the mounted cache location and `HF_HUB_OFFLINE=1` before starting the API. Wait for `GET http://127.0.0.1:8000/v1/models` to list `support-qlora`.

In a **second PowerShell terminal** from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-chat.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run scripts/support_chat.py --server.address 127.0.0.1
```

Or in a **second WSL2 terminal** from the project root:

```bash
python3 -m venv ~/.venvs/relay-desk
source ~/.venvs/relay-desk/bin/activate
python -m pip install -r requirements-chat.txt
PYTHONPATH=src python -m streamlit run scripts/support_chat.py --server.address 127.0.0.1
```

Open <http://127.0.0.1:8501>. Windows normally reaches the WSL2 loopback API through localhost forwarding. If that forwarding is unavailable, run both processes in WSL2.

## Settings and behavior

| Environment variable | Default | Purpose |
|---|---|---|
| `SUPPORT_API_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible API root |
| `SUPPORT_MODEL` | `support-qlora` | Served adapter alias |
| `SUPPORT_TEMPERATURE` | `0` | Greedy decoding by default |
| `SUPPORT_MAX_TOKENS` | `256` | Output budget, subject to server limits |
| `SUPPORT_TIMEOUT` | `90` | HTTP socket timeout in seconds |
| `SUPPORT_HISTORY_TURNS` | `3` | Maximum prior user/assistant turns sent per request |
| `SUPPORT_API_KEY` | Empty | Optional bearer credential |
| `SUPPORT_CHAT_DB` | `artifacts/chat/conversations.sqlite3` | Local conversation database |

Each request includes support instructions, the recent conversation window and the latest user message. The default generation uses the evaluation output cap, temperature and Qwen EOS IDs. System instructions and multi-turn history make app prompts different from held-out evaluation prompts. Very long messages or histories can exceed the 1,024-token local server context. Start a new chat, shorten the message, or lower the history window. A failed reply keeps the user message available for retry.

Conversation history persists in a single local SQLite file and is shared by browsers using the same app instance. Keep the frontend on loopback for this single-user demo. Clipboard support depends on browser permissions. The support model has no account or order-system access, and instructions cannot guarantee factual answers.

## API boundary

The future Smart Delivery FastAPI application can call vLLM directly through `GET /v1/models` and `POST /v1/chat/completions`. It can use the OpenAI client example in the [deployment guide](vllm-plan.md#consume-the-rest-api). Streaming uses server-sent events ending in `[DONE]`. Streamlit is one API client and can be stopped independently. [Streamlit chat input behavior](https://docs.streamlit.io/develop/api-reference/chat/st.chat_input)

[Desktop screenshot](../reports/relay-desk-desktop.png) | [Mobile screenshot](../reports/relay-desk-mobile.png)

For containerized local deployment, see the [Docker Compose guide](docker.md).
