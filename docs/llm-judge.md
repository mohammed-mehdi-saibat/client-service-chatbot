# Automated qualitative evaluation

The judge is the locally cached Ollama `qwen3.5:4b` Q4_K_M model. It is a different checkpoint from the three evaluated Qwen2.5-1.5B configurations. The shared Qwen family can still introduce correlated preferences. The local runtime records the exact model digest, Ollama version, worksheet fingerprint, decoding settings and [judge prompt](judge-prompt.txt). There are no API or rental charges. The first rating took 15.5 seconds including initialization. The next two took 6.6 and 4.1 seconds. The initial estimate was 15–20 minutes for all 180 ratings.

The judge receives one anonymous candidate, the request and its reference in each independent call. The output schema requires relevance and correctness scores, a hallucination label, and three separate justifications. Each valid JSON file is saved immediately. The script resumes by validating and skipping saved files. A truncated 256-token output is retried once with a 512-token cap and the same prompt and scoring settings. The aggregation step opens the original answer key only after all 180 ratings have been finalized for the matching worksheet. Aggregate outputs contain model means and counts alongside the measured automatic metrics, with no individual response mapping.

Scores are **automated judge ratings**. A single small quantized judge may favor fluent style or phrasing close to the reference, miss unsupported claims, or penalize a valid alternative workflow. A reference cannot verify a real order status, company policy, refund action or guarantee. Schema validation guarantees the shape of the output. It does not verify the justification. The single-candidate design removes direct A/B position effects but does not establish agreement with people.

The local `artifacts/human-review/judge-verification.csv` contains one seeded request per category, with all three replies for each of the 11 requests. Rate the 33 responses using the existing [rubric](evaluation.md#blinded-qualitative-review), before viewing judge outputs or model identities. Then compare ratings per anonymous response and review disagreements, especially unsupported claims and `unclear` labels. Human verification remains pending until a reviewer submits ratings.

From the project root with Ollama running locally:

```powershell
.\.venv\Scripts\python.exe scripts/judge_review.py
.\.venv\Scripts\python.exe scripts/judge_review.py --aggregate artifacts/comparative-0a80cdffa20b53def7347d8e2d0ce5282ff53ebb.tar
```

The blinded ratings, run manifest and aggregate report are in `artifacts/human-review/llm-judge/`. The original worksheet and manual review database are separate.

The [versioned aggregate](../reports/llm-judge-results.json) contains model-level metrics only.

## Completed results

All 180 ratings were finalized before opening the key. Saved calls total 22.6 minutes, excluding the first interrupted attempt and idle time. Two responses needed the larger output cap. Ollama version was `0.40.22`, with model digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.

| Model | Relevance / 2 | Correctness / 2 | Hallucination yes / no / unclear | BLEU | ROUGE-1 / 2 / L | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1.38 | 1.17 | 1 / 11 / 48 | 5.59 | .287 / .080 / .181 | .7658 |
| LoRA | 2.00 | 1.43 | 1 / 26 / 33 | 34.60 | .610 / .356 / .459 | .8821 |
| QLoRA | 2.00 | 1.70 | 1 / 42 / 17 | 31.89 | .593 / .334 / .438 | .8762 |

The judge scored 60 responses per model. The automatic metrics cover 2,687 rows per model. Both evaluations favor the adapters over the base. LoRA led reference overlap and contextual similarity. QLoRA tied LoRA on relevance, led judged correctness by 0.27 points, and received 16 fewer `unclear` labels. All models received one explicit `yes`, so this run does not establish a lower hallucination rate for QLoRA. Relevance hit the ceiling for both adapters, and the high uncertainty counts warrant human spot checks.

Select **QLoRA checkpoint 5,376** for the next deployment validation. This decision prioritizes correct, actionable support replies over closer reference phrasing and records the disagreement with the larger automatic evaluation. Keep the selection provisional until the 11-request blind verification checks judge disagreements. The evaluated configuration used the QLoRA adapter on the shared dense BF16 base.
