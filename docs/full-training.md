# Full adapter training on Vast.ai

The two experiments start independently from the pinned Qwen2.5-1.5B-Instruct base revision. Both use the 21,498 training and 2,687 validation conversations for ten epochs. The 2,687 held-out test conversations stay local. `configs/bitext-splits.json` fingerprints the ordered role/content messages for each split. The source export identifies the Git commit in `SOURCE_COMMIT`.

| Setting | LoRA | QLoRA |
|---|---|---|
| Training microbatch × accumulation | 2 × 8 | 4 × 4 |
| Gradient checkpointing | Off | On, non-reentrant |
| Base weights and compute | BF16 | NF4, double quantization, BF16 compute |
| Projected runtime / compute at $0.20/h | 10.6 h / $2.12 | 11.1 h / $2.22 |

Both runs use seed 42, a 768-token limit, assistant-completion loss, LoRA rank 16, alpha 32, dropout 0.05 and all linear layers. The configured learning rate is `1e-4`, with a linear schedule and zero warmup. Transformers uses its fused AdamW default on this PyTorch build. The resolved Trainer and PEFT settings, chat template, software versions, driver and split hashes are written to `experiment.json`.

The [measured pilot and benchmark results](../reports/adapter-pilots.json) record losses, throughput, and memory separately from the projected full-run costs.

## Monitoring and recovery

From the remote project root, substitute the pre-training Git SHA for `COMMIT`.

```bash
R=runs/full-COMMIT
tmux ls
tail -f "$R/lora/train.log"     # use qlora/train.log after LoRA completes
tail -n 3 "$R/lora/history.jsonl"
cat "$R"/*/status.tsv "$R"/*/exit-code
nvidia-smi
df -h .
find "$R" -type d -name 'checkpoint-*' | sort
```

Trainer progress shows global steps and ETA. The JSONL history stores optimizer step, epoch and available training and validation metrics. Its token rate is a wall-clock rate between log events and can include validation or checkpoint work. After an interruption the history can contain multiple attempts. The final Trainer state is the canonical history for the completed run and produces the loss curves. Use the timestamps in `status.tsv` to distinguish per-attempt runtime from rental time across attempts.

`tmux attach -t chatbot-full` opens the session. Press `Ctrl+b`, then `d`, to detach. Closing SSH also leaves the job running. Exit code `0` with `complete.json` confirms success. A nonzero exit stops the sequence. After diagnosing an interruption, relaunch the same script and commit in a detached session. It skips completed runs and resumes from the newest complete same-configuration checkpoint. Two recent checkpoints and the best validation checkpoint are retained. The final adapter and the lowest-validation-loss adapter are saved separately.

If QLoRA runs out of memory, stop and inspect the failed attempt. Batch 2 with accumulation 8 retains the effective batch size, but changes microbatch grouping and can change the data cursor and random trajectory. The same-run compatibility check rejects a silent configuration change. A fresh fallback attempt in a separate directory is the reproducible default unless optimizer/scheduler and sampler replay compatibility have been verified.

## Backup and loading

After each successful stage, the runner creates a `.tar` and `.json` manifest next to the experiment directories. Each includes the final and best adapters, the latest resumable checkpoint, configuration, history, metrics, loss curves and logs. The manifest records experiment ID, Git commit, sizes and SHA-256 hashes. From local PowerShell, run the following for each completed method, supplying the same verified SSH connection and source commit.

```powershell
.\scripts\sync_training.ps1 -SshHost HOST -Port PORT -Commit COMMIT -Method lora
.\scripts\sync_training.ps1 -SshHost HOST -Port PORT -Commit COMMIT -Method qlora
```

The same command resumes interrupted transfers. It verifies the archive and all members before reporting success. Keep these archives outside Git and distribute them through access-controlled storage with their manifests. For inference, load the pinned base revision from `experiment.json` and attach `adapter-final` or `adapter-best` with PEFT. Use the recorded quantization settings to reproduce the QLoRA runtime. Keep the instance until essential archives have been verified locally.

## Debriefing notes

- Verify an SSH host fingerprint before connecting. An interrupted transfer once failed its checksum, so the remote splits were reconstructed with the pinned data and existing preprocessing. The training workflow compares their message fingerprints with the local exports. A later interrupted pilot backup resumed through SFTP and matched SHA-256.
- Transformers attempted a tokenizer metadata lookup with offline mode enabled. Removing the flag restored initialization while keeping the model revision pinned. Recovering the first LoRA run from optimizer step 10 reached step 20 with nearly identical validation loss. The exported weights were not byte-identical.
- Explain why gradient accumulation preserves the number of examples per update while microbatch size changes GPU parallelism. Explain why checkpointing trades recomputation for memory, and why allocator reservations are larger than live tensor allocations. The fastest LoRA settings had limited headroom. The recommended LoRA configuration reserved 14.58 GiB on the longest examples. The QLoRA configuration reserved 21.32 GiB on those examples, so its memory fallback matters.
- Explain how NF4 represents frozen weights, how double quantization compresses quantization statistics, and why BF16 still matters for computation. BitsAndBytes 0.51.0 passed an actual quantized forward/backward test. The pilots measured speed and memory. Held-out generated responses will establish quality.
- Explain why evaluation and checkpointing happen after each epoch and why the best validation adapter can occur before the final epoch. Token prediction accuracy measures the training objective. Relevance, factual accuracy, coherence, completeness and hallucinations require evaluation of actual responses.

Next stage after verified backups consists of a shared held-out generation and evaluation plan for base Qwen, LoRA and QLoRA, followed by the approved vLLM comparison, Streamlit, Docker and delivery work.
