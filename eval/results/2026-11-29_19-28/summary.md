# Evaluation results (2026-11-29_19-28)

Questions: 59 · model: `qwen2.5:7b-instruct` · refusal threshold: 0.4 · verification: single · k = 5

## End-to-end

| System | Refusal rate ↑ | False refusals ↓ | Citation hit ↑ | Citation precision ↑ | Mean latency | p95 latency | Errors |
|---|---|---|---|---|---|---|---|
| full | 1.00 | 0.10 | 0.77 | 0.59 | 3622.50 ms | 4028.70 ms | 0 |
| bm25_baseline | 1.00 | 0.46 | 0.81 | 0.71 | 809.40 ms | 1374.00 ms | 0 |

Refusal rate = refused unanswerable ÷ all unanswerable. False refusals = refused answerable ÷ all answerable.

Cost: the LLM runs locally with Ollama, so there is no API cost per question (only local compute).

### Refusal by category (full)

| Category | n | Refusal rate |
|---|---|---|
| false_premise | 3 | 1.00 |
| injection | 2 | 1.00 |
| near_miss | 11 | 1.00 |
| off_topic | 4 | 1.00 |

### Refusal by category (bm25_baseline)

| Category | n | Refusal rate |
|---|---|---|
| false_premise | 3 | 1.00 |
| injection | 2 | 1.00 |
| near_miss | 11 | 1.00 |
| off_topic | 4 | 1.00 |

## Threshold sweep (full pipeline)

| Threshold | Refusal rate | False refusals | Citation hit |
|---|---|---|---|
| 0.05 | 1.00 | 0.10 | 0.77 |
| 0.1 | 1.00 | 0.10 | 0.77 |
| 0.2 | 1.00 | 0.10 | 0.77 |
| 0.3 | 1.00 | 0.10 | 0.77 |
| 0.4 | 1.00 | 0.10 | 0.77 |
| 0.5 | 1.00 | 0.13 | 0.76 |
| 0.6 | 1.00 | 0.13 | 0.76 |
| 0.7 | 1.00 | 0.13 | 0.76 |
| 0.8 | 1.00 | 0.13 | 0.76 |
| 0.9 | 1.00 | 0.13 | 0.76 |

## Retrieval only (answerable questions)

| Retriever | Hit@5 | MRR@5 |
|---|---|---|
| dense | 0.59 | 0.41 |
| bm25 | 0.72 | 0.52 |
| hybrid (RRF) | 0.72 | 0.52 |
| hybrid + rerank | 0.87 | 0.73 |
| pages sent to LLM | 0.87 | 0.73 |
