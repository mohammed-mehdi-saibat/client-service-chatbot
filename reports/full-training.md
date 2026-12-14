# LoRA vs QLoRA training results

Both runs completed 10 epochs and 13,440 optimizer steps on the same RTX 3090. They used the pinned Qwen2.5-1.5B-Instruct base, the same Bitext training and validation split, a 768-token limit, assistant-completion loss and an effective batch size of 16. LoRA used BF16 weights with 2 × 8 accumulation and checkpointing disabled. QLoRA used frozen NF4 base weights, double quantization and BF16 compute with 4 × 4 accumulation and checkpointing enabled. Both used rank 16, alpha 32, dropout 0.05, all linear layers, fused AdamW and a linear schedule from `1e-4` with no warmup.

| Measured result | LoRA | QLoRA |
|---|---:|---:|
| Trainer runtime | 10 h 12 m 04 s | 10 h 17 m 23 s |
| Examples/sec | 5.854 | 5.804 |
| Optimizer steps/sec | 0.366 | 0.363 |
| Mean training loss over the run | 0.4515 | 0.5022 |
| Best validation checkpoint | Epoch 3 / step 4,032 | Epoch 4 / step 5,376 |
| Best validation loss | 0.576394 | 0.580164 |
| Validation token accuracy at best-loss checkpoint | 80.86% | 80.89% |
| Final checkpoint | Epoch 10 / step 13,440 | Epoch 10 / step 13,440 |
| Final validation loss | 0.753959 | 0.603962 |
| Final validation token accuracy | 79.63% | 80.73% |
| Final validation runtime | 172.17 s | 219.41 s |
| Peak PyTorch allocated VRAM | 8.68 GiB | 5.99 GiB |
| Peak PyTorch reserved VRAM | 15.70 GiB | 22.42 GiB |

![Training and validation loss curves from saved Trainer logs](full-training-loss.png)

The plotted training points average the logged loss windows ending in each epoch. The run-level training loss is the Trainer's own aggregate. Full-precision epoch values, recorded settings and run results are in [full-training.json](full-training.json). Regenerate the figure and JSON with `python scripts/report_training.py ARTIFACT_DIRECTORY reports` using the two verified archives.

## Checkpoint comparison and overfitting

- **LoRA.** Mean logged training loss fell from 0.6744 in epoch 1 to 0.2988 in epoch 10. Validation reached 0.576394 at epoch 3, stayed nearly level at epoch 4, then rose in every remaining epoch. The final validation loss was **30.8% higher** than the minimum. The gap between falling training loss and rising validation loss is consistent with overfitting after the early plateau.
- **QLoRA.** Mean logged training loss fell from 0.6830 to 0.4317. Validation reached 0.580164 at epoch 4 and rose more gradually thereafter. The final validation loss was **4.1% higher** than the minimum. This run shows a smaller train–validation divergence. Quantization, checkpointing and microbatch size changed together, so the experiments cannot isolate which change caused the difference.
- **Efficiency.** QLoRA used about **31% less peak allocated VRAM**, but its larger microbatch and allocation patterns coincided with **higher peak reserved VRAM**. Allocated memory measures live tensors. Reserved memory includes memory retained by PyTorch's caching allocator. QLoRA took 5m 19s longer than LoRA on this setup. NF4 reduces weight storage, while dequantization and checkpoint recomputation can add work. These are whole-run measurements under the chosen configurations.

The best-loss LoRA checkpoint led by 0.00377 on validation, while QLoRA finished with a lower epoch-10 validation loss. These losses score teacher-forced reference tokens, so they do not establish which model writes better support replies. The primary evaluation will compare both best-validation adapters against the base model. Final adapters remain available for a separately declared comparison if needed.
