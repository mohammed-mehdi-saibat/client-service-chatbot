# Full held-out comparative evaluation

**LoRA led all five automatic metrics** on the 2,687 held-out Bitext rows. The comparison used base Qwen2.5-1.5B-Instruct, LoRA checkpoint 4,032 and QLoRA checkpoint 5,376. All three used the same pinned BF16 base, chat template, greedy decoding, batch size of eight and 256-new-token cap. The QLoRA result measures an adapter trained with NF4 on the shared BF16 inference base.

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|
| Base Qwen | 5.590 | 0.2871 | 0.0800 | 0.1806 | 0.7658 |
| **LoRA** | **34.599** | **0.6100** | **0.3562** | **0.4586** | **0.8821** |
| QLoRA | 31.894 | 0.5934 | 0.3337 | 0.4381 | 0.8762 |

LoRA gained 29.01 BLEU points over the base and 2.71 over QLoRA. Its BERTScore F1 was 0.0059 above QLoRA. These are paired point estimates on the same rows. The experiment did not test statistical significance. Reference overlap and semantic similarity can reward plausible wording even when a reply invents an order status or a refund promise. The blinded human review remains unscored and will inform the final model selection.

![Five automatic metrics and measured generation time by model](held-out-comparison.png)

## Measured execution

| Model | Generation time | Output tokens/sec | Peak allocated / reserved VRAM | Replies at token cap |
|---|---:|---:|---:|---:|
| Base Qwen | 37 m 49 s | 120.79 | 3.02 / 3.20 GiB | 336 |
| LoRA | 51 m 18 s | 102.76 | 3.09 / 3.29 GiB | 100 |
| QLoRA | 52 m 02 s | 100.37 | 3.09 / 3.28 GiB | 101 |

Generation timings sum the measured batch spans and exclude model loading and scoring. No reply was empty. The remote phase log records **2 h 21 m 24 s** for full generation and **1 m 32 s** for scoring. From preflight through packaging, the detached job took **2 h 25 m 37 s**, about **$1.40 at $0.575/hour** before setup time, separately billed storage or bandwidth, and idle time. This is a rate-times-duration calculation, not an invoice total.

The [structured results](held-out-results.json) keep the evaluation commit, model and adapter fingerprints, metric signatures and measured timings. The local backup archive passed SHA-256 verification for all 1,041 members. All three models have IDs 0 through 2,686 in both predictions and per-example scores. The 60-request worksheet was rated by an automated judge. QLoRA checkpoint 5,376 is the provisional deployment validation candidate based on judged correctness. The 11-request human spot check remains pending. Raw outputs and the answer key stay in ignored local artifacts. See the [automated qualitative evaluation](../docs/llm-judge.md).
