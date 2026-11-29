# Evaluation results (2026-11-29_17-08)

Questions: 59 · model: `qwen2.5:7b-instruct` · refusal threshold: 0.5 · verification: single · k = 5

## End-to-end

| System | Refusal rate ↑ | False refusals ↓ | Citation hit ↑ | Citation precision ↑ | Mean latency | p95 latency | Errors |
|---|---|---|---|---|---|---|---|
| full | 0.90 | 0.10 | 0.83 | 0.61 | 4237.40 ms | 4968.70 ms | 0 |
| bm25_baseline | 0.95 | 0.26 | 0.76 | 0.62 | 1139.80 ms | 1753.10 ms | 0 |

Refusal rate = refused unanswerable ÷ all unanswerable. False refusals = refused answerable ÷ all answerable.

Cost: the LLM runs locally with Ollama, so there is no API cost per question (only local compute).

### Refusal by category (full)

| Category | n | Refusal rate |
|---|---|---|
| false_premise | 3 | 1.00 |
| injection | 2 | 1.00 |
| near_miss | 11 | 0.82 |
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
| 0.05 | 0.90 | 0.08 | 0.81 |
| 0.1 | 0.90 | 0.08 | 0.81 |
| 0.2 | 0.90 | 0.08 | 0.81 |
| 0.3 | 0.90 | 0.08 | 0.81 |
| 0.4 | 0.90 | 0.08 | 0.81 |
| 0.5 | 0.90 | 0.10 | 0.83 |
| 0.6 | 0.90 | 0.10 | 0.83 |
| 0.7 | 0.90 | 0.10 | 0.83 |
| 0.8 | 0.90 | 0.10 | 0.83 |
| 0.9 | 0.90 | 0.13 | 0.82 |

## Retrieval only (answerable questions)

| Retriever | Hit@5 | MRR@5 |
|---|---|---|
| dense | 0.59 | 0.41 |
| bm25 | 0.72 | 0.52 |
| hybrid (RRF) | 0.72 | 0.52 |
| hybrid + rerank | 0.87 | 0.73 |
| pages sent to LLM | 0.87 | 0.73 |
