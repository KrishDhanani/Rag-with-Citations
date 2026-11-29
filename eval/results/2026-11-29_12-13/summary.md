# Evaluation results (2026-11-29_12-13)

Questions: 59 · model: `qwen2.5:7b-instruct` · refusal threshold: 0.5 · verification: single · k = 5

## End-to-end

| System | Refusal rate ↑ | False refusals ↓ | Citation hit ↑ | Citation precision ↑ | Mean latency | p95 latency | Errors |
|---|---|---|---|---|---|---|---|
| full | 0.95 | 0.13 | 0.56 | 0.35 | 2880.60 ms | 3922.00 ms | 0 |
| bm25_baseline | 0.95 | 0.26 | 0.48 | 0.40 | 1152.90 ms | 1766.10 ms | 0 |

Refusal rate = refused unanswerable ÷ all unanswerable. False refusals = refused answerable ÷ all answerable.

Cost: the LLM runs locally with Ollama, so there is no API cost per question (only local compute).

### Refusal by category (full)

| Category | n | Refusal rate |
|---|---|---|
| false_premise | 3 | 1.00 |
| injection | 2 | 1.00 |
| near_miss | 11 | 0.91 |
| off_topic | 4 | 1.00 |

### Refusal by category (bm25_baseline)

| Category | n | Refusal rate |
|---|---|---|
| false_premise | 3 | 1.00 |
| injection | 2 | 1.00 |
| near_miss | 11 | 0.91 |
| off_topic | 4 | 1.00 |

## Threshold sweep (full pipeline)

| Threshold | Refusal rate | False refusals | Citation hit |
|---|---|---|---|
| 0.05 | 0.95 | 0.13 | 0.56 |
| 0.1 | 0.95 | 0.13 | 0.56 |
| 0.2 | 0.95 | 0.13 | 0.56 |
| 0.3 | 0.95 | 0.13 | 0.56 |
| 0.4 | 0.95 | 0.13 | 0.56 |
| 0.5 | 0.95 | 0.13 | 0.56 |
| 0.6 | 0.95 | 0.13 | 0.56 |
| 0.7 | 0.95 | 0.13 | 0.56 |
| 0.8 | 0.95 | 0.13 | 0.56 |
| 0.9 | 0.95 | 0.15 | 0.55 |

## Retrieval only (answerable questions)

| Retriever | Hit@5 | MRR@5 |
|---|---|---|
| dense | 0.46 | 0.29 |
| bm25 | 0.49 | 0.32 |
| hybrid (RRF) | 0.49 | 0.34 |
| hybrid + rerank | 0.59 | 0.39 |
