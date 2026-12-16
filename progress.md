# Project progress

## Phase 1 — Project initialization

- Read the project requirements and checked the workspace before creating the scaffold.
- Recorded Python 3.13.15, Git 2.56.0, NVIDIA driver 573.44, and RTX 2000 Ada Generation with 8188 MiB VRAM.
- Created a Python virtual environment, direct dependency pins for data exploration, and separate locations for notebooks and reusable code.
- Verified the virtual environment and installed the pinned data and tokenization dependencies. PyTorch CUDA and BitsAndBytes execution are tracked separately.
- Kept the specification and generated artifacts outside Git. WSL inspection returned access denied, so Linux GPU access requires verification before vLLM setup.
- Git initialized on `main` and ignore rules were verified. The project owner pushed the initial commit. The GitHub connector confirmed access to the repository.
- Defer model-stack versions to the first phase that needs them. Verify a small GPU operation and measure peak memory on a short pilot before either 10-epoch training run. Record precision, sequence length, batch size, gradient accumulation, and gradient checkpointing for reproducibility.

## Completed phase — Dataset acquisition and exploration

- Prepared [the EDA notebook](notebooks/01_dataset_eda.ipynb) against Bitext revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`. The publisher lists the CDLA-Sharing-1.0 license, one train split with 26,872 rows, and five text fields.
- Added checks for the expected schema and row count, plus summaries of labels, text lengths, missing values, duplicates, and instructions with multiple responses or labels.
- Moved loading, validation, profiling, and plot creation into reusable functions in `src/customer_support/eda.py`. The notebook calls these functions and displays their results.
- Confirmed the executed notebook reports 26,872 rows, zero nulls or blanks, zero exact duplicate pairs, 989 instructions with multiple responses, and zero instructions with conflicting exact-match labels. The seven Phase 2 tests passed.
- The Jira project destination is pending.

## Completed phase — Conversational preprocessing

- Added a reusable preprocessing module, a notebook, and tests. Preserved placeholders, response line breaks, and distinct answers. Grouped case and whitespace variants of each prompt before splitting.
- Validated the cached Bitext revision. All 26,872 pairs remained after cleaning. Train, validation, and test contain 21,498, 2,687, and 2,687 rows, respectively. Every split includes all 27 intents, with no normalized instruction overlap.
- Installed Transformers 4.57.3 and ran all preprocessing notebook cells with the pinned Qwen tokenizer. Verified the rendered chat example and the three JSONL exports under `data/processed/`. At the 95th percentile, training instructions and responses contained 15 and 255 Qwen tokens, respectively, before chat formatting.
- All 11 tests pass, and pip reports no broken requirements.

## Completed phase — Transformers and the Qwen baseline

- Added the Transformer fundamentals and baseline workflow in [the Qwen baseline notebook](notebooks/03_transformers_qwen_baseline.ipynb). It uses one example per validation category and reserves the test split for final comparison.
- Verified a CUDA operation on the local RTX 2000 Ada Laptop GPU with PyTorch 2.10.0 and CUDA 12.8. Ran the pinned Qwen2.5-1.5B-Instruct checkpoint in FP16 with greedy decoding and a 256-token output cap. Verified all 11 replies in `artifacts/qwen_baseline.json`.
- The smoke test found refusals on routine account and delivery requests, and a refund reply that assumed an employment context. These observations are qualitative and come from one example per category.

## Next phase — LoRA fine-tuning on Vast.ai

- Prepared a TRL/PEFT training command with a 20-step pilot and a separate 10-epoch mode. Verified completion masking, validation loss, adapter export, and resume from step 10 to 20 with a small Qwen test model on local CUDA.
- Checked tokenized lengths across the full training and validation splits. The longest formatted examples were 521 and 507 tokens, respectively, within the configured 768-token limit.
- Run the pilot with the pinned Qwen2.5-1.5B-Instruct weights on Vast.ai to measure VRAM and throughput before starting the full run.

The [roadmap](README.md#roadmap) lists remaining phases and final deliverables.

## Full LoRA and QLoRA preparation

- The Vast.ai RTX 3090 LoRA pilot completed 20 optimizer steps with training loss 1.2182, validation loss 1.2134, and 12.02 GiB peak reserved VRAM. Resuming checkpoint 10 reached step 20 and yielded validation loss 1.2136. The local pilot archive and remote SHA-256 matched.
- The controlled LoRA benchmark selected batch 2 with accumulation 8 and gradient checkpointing disabled. It reached 5.91 examples/second and reserved 14.58 GiB on the longest training examples. Faster configurations had less memory headroom.
- BitsAndBytes 0.51.0 passed NF4 double-quantized BF16 forward/backward. QLoRA batch 4 with accumulation 4 and checkpointing reached 5.63 examples/second and reserved 21.32 GiB on the longest examples.
- The approved full runs use independent base weights, ten epochs, verified ordered conversation fingerprints, and a sequential launcher with same-configuration resume. See the [training and recovery runbook](docs/full-training.md).
- Full LoRA started on 2026-12-13 at 14:23:34 UTC from source commit `d393579fcc41b926ca125484c4fede252862b8ea`. Optimizer step 10 of 13,440 was observed on the RTX 3090. QLoRA is queued after successful LoRA and remote artifact packaging. The source export needed a Bash line-ending fix, and the first LoRA initialization exposed a duplicate checkpoint-retention argument. Both were corrected before the successful launch.
- Pending after the full runs and verified local backups: base/LoRA/QLoRA test-set generation, BLEU/ROUGE/BERTScore and human evaluation, vLLM benchmark, Streamlit, Docker, documentation and Jira delivery.

## Comparative evaluation preparation

- Both full 10-epoch jobs completed, and both local backup archives and all manifest members passed SHA-256 verification. The adapters for the lowest validation loss were LoRA checkpoint 4,032 and QLoRA checkpoint 5,376. The step-13,440 adapters are retained separately.
- Generated the [measured training report](reports/full-training.md) from the verified archives. Validation loss increased after the early minimum in each run, with a larger increase for LoRA.
- Verified the 2,687-row held-out fingerprint and extracted both best-validation adapters under ignored artifacts. The [evaluation protocol](docs/evaluation.md) specifies matched BF16 generation, SacreBLEU, ROUGE, BERTScore, and blinded review.

- Completed all 8,061 held-out generations and automatic scores on the RTX 5090. The local result archive passed SHA-256 checks on all 1,041 members, and every prediction and score ID was present. LoRA led all five automatic metrics. The [measured report](reports/held-out-results.md) separates automatic results from the still-pending blinded ratings.
- Pending: complete blinded human review, finalize model selection, execute the approved [vLLM benchmark plan](docs/vllm-plan.md), then deliver Streamlit, Docker and Jira work.
- The local [blinded reviewer](docs/evaluation.md#blinded-qualitative-review) is ready. Ratings are saved separately and aggregation is gated on a completed, locked review.
- Full manual rating was replaced by [automated qualitative evaluation](docs/llm-judge.md). All 180 local judge ratings were finalized. QLoRA checkpoint 5,376 is the deployment validation candidate based on judged correctness, while LoRA leads the automatic reference metrics. The 11-request blinded manual spot check is pending.
- Completed the [local serving benchmark](reports/serving-benchmark.md) on the RTX 2000 Ada through Ubuntu WSL2. Both backends completed all 48 timed requests combined across concurrency 1, 2 and 4. At concurrency 4, vLLM reached 51.44 output tokens/sec and Transformers reached 8.09. The [deployment guide](docs/vllm-plan.md) documents REST integration and benchmark reproduction. Streamlit is the next phase.

- Implemented [Relay Desk](docs/support-chat.md), a local Streamlit chat client for the existing QLoRA vLLM API with streaming and SQLite conversation history.
