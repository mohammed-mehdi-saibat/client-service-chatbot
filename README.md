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

Then run [the preprocessing notebook](notebooks/02_conversational_preprocessing.ipynb). It compares whitespace and Qwen token lengths, applies the chat template, and exports JSON Lines files to the ignored `data/processed/` directory. Prompt variants share one split to prevent overlap.

Run the test suite from the repository root after installing the requirements. The tests use local sample records and a mocked dataset loader, so they run without downloading Bitext.

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Transformers and baseline inference

Use [the Qwen baseline notebook](notebooks/03_transformers_qwen_baseline.ipynb) after running preprocessing and installing PyTorch in the project environment. The notebook covers Transformer fundamentals, runs the pinned Qwen checkpoint on one validation example per category, and saves the replies and generation settings to `artifacts/qwen_baseline.json`.

The local Windows baseline uses PyTorch 2.10.0 with CUDA 12.8. Install that build from the [PyTorch wheel index](https://pytorch.org/get-started/previous-versions/) with the project interpreter:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

## LoRA pilot

Use a single BF16-capable CUDA GPU on Vast.ai. Clone the repository into the instance, transfer `data/processed/train.jsonl` and `data/processed/validation.jsonl` from the local project, and use the instance's CUDA-enabled PyTorch environment. The training entry point reads those two splits and applies loss to assistant completions.

From the repository root on the instance:

```bash
python -m pip install -r requirements-training.txt
python -m pip check
export PYTHONPATH="$PWD/src"
python -m customer_support.train_lora pilot --output-dir runs/lora-pilot
python -m customer_support.train_lora pilot --output-dir runs/lora-resume --resume-from-checkpoint runs/lora-pilot/checkpoint-10
```

The pilot uses 320 training rows and 32 validation rows with a fixed sampling seed. It evaluates and saves every 10 optimizer steps and ends at step 20. The resume command continues from step 10 to step 20 in a fresh output directory. Check `trainer_state.json` for loss history, `train_results.json` for run time and peak CUDA memory, and `eval_results.json` for validation loss. Copy the run folders back before releasing the instance.

The [full-training runbook](docs/full-training.md) covers the approved, sequential 10-epoch LoRA and QLoRA experiments, their exact settings, monitoring, checkpoint recovery, and verified backup.

Both full runs are complete. See the [measured training comparison](reports/full-training.md) and the [held-out evaluation protocol](docs/evaluation.md) for checkpoint selection, metric settings, and human review.

The [full held-out results](reports/held-out-results.md) compare all three models on 2,687 test rows each. LoRA led the automatic metrics, and QLoRA led correctness in the [automated qualitative review](docs/llm-judge.md). The [vLLM plan](docs/vllm-plan.md) selects QLoRA for deployment validation. A blinded human spot check is pending.

## Roadmap

1. Initialize the project and check the environment.
2. Acquire and explore the Bitext dataset.
3. Clean and tokenize text, format conversations with the Qwen chat template, and split data 80/10/10.
4. Study Transformers and establish the Qwen baseline.
5. Fine-tune with PEFT LoRA and TRL SFTTrainer for 10 epochs.
6. Fine-tune with 4-bit BitsAndBytes QLoRA for 10 epochs and measure GPU memory.
7. Compare baseline, LoRA, and QLoRA using BLEU, ROUGE, BERTScore, and human review. Record hallucinations, training and validation losses, and training time.
8. Serve the selected model with vLLM. Compare Transformers and vLLM on response latency, time to first token, throughput, and memory.
9. Build the [Relay Desk Streamlit chatbot](docs/support-chat.md).
10. Containerize the solution with Docker.
11. Test and audit the project. Deliver the GitHub repository with notebooks, source, and documentation, plus the Jira project tracking link.

## GPU environment

The Windows NVIDIA driver reports CUDA 12.8 and 8 GB of dedicated GPU memory. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for a compatible CUDA wheel, then verify an actual GPU operation. The driver-reported CUDA version describes driver support. The Python package check must also verify the runtime the wheel uses.

[BitsAndBytes](https://huggingface.co/docs/bitsandbytes/installation) provides Windows CUDA builds. Verify NF4 execution before starting QLoRA. For [vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html), use a compatible WSL2 Linux distribution or a remote Linux GPU environment. Track environment checks and reproducibility details in [progress.md](progress.md).
