# Held-out model comparison

## Experiment design

Compare base Qwen2.5-1.5B-Instruct, the best-validation LoRA adapter (epoch 3), and the best-validation QLoRA adapter (epoch 4) on all **2,687 original test rows**. The test fingerprint checks the ordered conversations against the pre-training record. Validation loss selected both adapters before the held-out evaluation. Each test row retains its original reference and ID, including rows whose prompt has another valid reference in the same split.

The primary comparison uses the same pinned **BF16 base** for all three models, including the adapter trained with NF4. This controls inference weight precision while comparing the learned adapters. It does not measure QLoRA in its native NF4 runtime. A future deployment comparison can measure that separately. All three models use the same chat template, greedy decoding, beam count 1, 256 new tokens maximum, matching end tokens, a batch of eight, and no prompt truncation. Only the user turn enters generation. References are used only for scoring and review. A separate output directory is required if a run setting changes.

## Reproduce the pipeline

Activate the project environment with a compatible PyTorch build already installed. In Windows PowerShell from the repository root:

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m pip install -r requirements-evaluation.txt
python -m customer_support.evaluate verify
# After approval, a bounded smoke run can check GPU fit and wall time.
python -m customer_support.evaluate generate --smoke-limit 32 --output runs/eval-smoke
# After approval for the full evaluation:
python -m customer_support.evaluate generate
python -m customer_support.evaluate score
python -m customer_support.evaluate review
```

`verify` checks the test fingerprint and hashes the adapter weights and configs against the verified training manifests. It extracts just the required files under the ignored `artifacts/` directory. `generate` writes a manifest and atomic prediction batches. Rerun the same command to skip completed batches. The score and review commands require complete predictions for every test row and refuse smoke runs. `score --device cpu` can score copied generations locally without a rental. `runs/held-out-evaluation` holds raw predictions, per-example scores, runtime and GPU memory measurements, aggregate scores and reviewer files. Publish aggregate results and approved examples, and leave raw dumps and binary weights outside Git.

- **BLEU** uses case-sensitive corpus SacreBLEU with tokenizer `13a`. The score is on a 0–100 scale and records the SacreBLEU signature. It rewards clipped n-gram precision and penalizes short outputs. [SacreBLEU](https://github.com/mjpost/sacrebleu)
- **ROUGE** reports mean per-example ROUGE-1, ROUGE-2 and ROUGE-L F1 with stemming. ROUGE-L measures longest-common-subsequence overlap. The scores are on a 0–1 scale. [ROUGE score](https://pypi.org/project/rouge-score/)
- **BERTScore** reports mean precision, recall and F1 from contextual token similarities, using layer 5 of the pinned English DistilBERT snapshot with IDF and baseline rescaling off. Record the resolved snapshot and scorer hash. Semantically similar answers can score well even when they add unsupported claims. [BERTScore paper](https://arxiv.org/abs/1904.09675) · [DistilBERT revision](https://huggingface.co/distilbert/distilbert-base-uncased/commit/12040accade4e8a0f71eabdb258fecc2e7e948be)

One reference per row can penalize other reasonable answers. Multiple reference rows with the same prompt are also correlated. Use paired comparisons on identical row IDs and group by normalized prompt if estimating confidence intervals. Inspect empty outputs and responses that hit the token cap alongside aggregate scores.

## Blinded qualitative review

The review export selects **60 unique normalized requests** with seed 42, cycling through categories, and shuffles the resulting 180 candidate rows. Review `review.csv` with `review-key.json` closed until all ratings are locked. Give each reviewer a separate copy and preserve their identifiers. A second reviewer can independently rate the same worksheet when available. Report agreement and reconcile disagreements after independent scoring. For a single reviewer, explicitly identify that limitation.

| Dimension | Rubric |
|---|---|
| Relevance | 0 off-topic, 1 addresses part of the request, 2 directly addresses the full request. |
| Correctness | 0 wrong or materially misleading, 1 partly correct or missing a material next step, 2 correct and actionable given the request and available information. |
| Hallucination | `yes` for an unsupported factual claim, action or guarantee, `no` if none, `unclear` if evidence is insufficient. Record the exact claim and rationale. |

Distinguish generic guidance or a request for missing details from invented order statuses, refund promises, policies or claims that an action was already performed. The reference is a guide. Accept a different valid workflow where the request supports it. Include coherence and completeness observations in the evidence field. After unblinding, report per-model score distributions and mean ratings, hallucination counts with the `unclear` count separate, category coverage, and representative examples. Use these judgments and the automatic results together for model selection.

## GPU and budget estimate

One BF16-capable GPU is sufficient because generation loads one model at a time. The BF16 base alone is roughly 3 GB of weights. The adapter, padded batches, KV cache and CUDA workspaces add memory. **12–16 GiB** is a practical starting estimate for batch eight, and a 24 GiB RTX 3090 provides room. The local 8 GiB GPU is a candidate for the 32-row fit check. If it needs a smaller batch, rerun the full comparison with the same batch setting across all three models and a fresh output directory.

**Forecast, not a measurement.** Three passes produce 8,061 replies. At 192 generated tokens per reply and an assumed aggregate 100–300 tokens/sec, decoding takes about 1.4–4.3 hours. If replies average closer to the 256-token cap, decoding can take up to 5.7 hours at the low end of that assumed rate. Allow **2–7 GPU hours** including setup and scoring, or approximately **$0.40–$1.40** at the previous provisional $0.20/hour, plus any storage and bandwidth. Local hardware may take longer and incurs no GPU rental. Use the 32-row smoke timings and observed response lengths to narrow the forecast before approving a rental. Qualitative review time is separate.

For the debriefing, explain teacher forcing versus free generation, validation checkpoint selection, precision controls, paired test alignment, and why semantic similarity does not verify a claim about an order or refund.
