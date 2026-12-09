# Project progress

## Phase 1 — Project initialization

- Read the project requirements and checked the workspace before creating the scaffold.
- Recorded Python 3.13.15, Git 2.56.0, NVIDIA driver 573.44, and RTX 2000 Ada Generation with 8188 MiB VRAM.
- Created a Python virtual environment, direct dependency pins for data exploration, and separate locations for notebooks and reusable code.
- The virtual environment starts. Pip found no package candidates in this session, including when pointed directly at PyPI. Install the pinned dependencies and run import checks when package access is available. PyTorch CUDA and BitsAndBytes execution remain unverified.
- Kept the specification and generated artifacts outside Git. WSL inspection returned access denied, so Linux GPU access requires verification before vLLM setup.
- Git initialized on `main` and ignore rules were verified. The project owner pushed the initial commit. The GitHub connector confirmed access to the repository.
- Defer model-stack versions to the first phase that needs them. Verify a small GPU operation and measure peak memory on a short pilot before either 10-epoch training run. Record precision, sequence length, batch size, gradient accumulation, and gradient checkpointing for reproducibility.

## Current phase — Dataset acquisition and exploration

- Prepared [the EDA notebook](notebooks/01_dataset_eda.ipynb) against Bitext revision `430d1a89bd93bd1fa23c16f29dd53e73f0087443`. The publisher lists the CDLA-Sharing-1.0 license, one train split with 26,872 rows, and five text fields.
- Added checks for the expected schema and row count, plus summaries of labels, text lengths, missing values, duplicates, and instructions with multiple responses or labels.
- Moved loading, validation, profiling, and plot creation into reusable functions in `src/customer_support/eda.py`. The notebook calls these functions and displays their results.
- Added a notebook syntax test and unit tests for dataset revision handling, label counts, missing values, duplicates, and text lengths. The notebook syntax test passed. The EDA unit tests still require the project dependencies.
- Pip still found no candidates in this session. Execute the notebook from a clean kernel once dependencies are available, record the measured findings, and carry the confirmed cleaning and split decisions into phase 3.
- The Jira project destination is pending.

The [roadmap](README.md#roadmap) lists remaining phases and final deliverables.
