# Customer Support Chatbot

This project adapts Qwen2.5-1.5B-Instruct to answer e-commerce support questions about orders, payments, refunds, deliveries, and account management. It uses the [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

## Local setup

The Windows development environment uses Python 3.13. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Select `.venv\Scripts\python.exe` as the Jupyter kernel in your editor. Use `notebooks/` for exploration and demonstrations and `src/customer_support/` for reusable Python code. Keep datasets, weights, and run outputs in the ignored `data/`, `artifacts/`, `checkpoints/`, and `runs/` directories.

## Dataset exploration

Open [the EDA notebook](notebooks/01_dataset_eda.ipynb), select the project virtual environment, and run all cells. The notebook loads an immutable Bitext revision from Hugging Face and reports label coverage, text lengths, missing values, and duplicate or ambiguous pairs.

Run the test suite from the repository root after installing the requirements. The tests use local sample records and a mocked dataset loader, so they run without downloading Bitext.

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Roadmap

1. Initialize the project and check the environment.
2. Acquire and explore the Bitext dataset.
3. Clean and tokenize text, format conversations with the Qwen chat template, and split data 80/10/10.
4. Study Transformers and establish the Qwen baseline.
5. Fine-tune with PEFT LoRA and TRL SFTTrainer for 10 epochs.
6. Fine-tune with 4-bit BitsAndBytes QLoRA for 10 epochs and measure GPU memory.
7. Compare baseline, LoRA, and QLoRA using BLEU, ROUGE, BERTScore, and human review. Record hallucinations, training and validation losses, and training time.
8. Serve the selected model with vLLM. Compare Transformers and vLLM on response latency, time to first token, throughput, and memory.
9. Build the Streamlit chatbot.
10. Containerize the solution with Docker.
11. Test and audit the project. Deliver the GitHub repository with notebooks, source, and documentation, plus the Jira project tracking link.

## GPU environment

The Windows NVIDIA driver reports CUDA 12.8 and 8 GB of dedicated GPU memory. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for a compatible CUDA wheel, then verify an actual GPU operation. The driver-reported CUDA version describes driver support. The Python package check must also verify the runtime the wheel uses.

[BitsAndBytes](https://huggingface.co/docs/bitsandbytes/installation) provides Windows CUDA builds. Verify NF4 execution before starting QLoRA. For [vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html), use a compatible WSL2 Linux distribution or a remote Linux GPU environment. Track environment checks and reproducibility details in [progress.md](progress.md).
