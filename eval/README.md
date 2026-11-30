# Test results

## Context size: 3 pages versus 5 pages

Same five selected failure cases, same ranked pages, Qwen2.5 7B, single-call generation.

| Context | Satisfactory responses | Rate | Median generation + validation |
| --- | ---: | ---: | ---: |
| 5 full pages | 0/5 | 0% | 2.43 s |
| 3 full pages | 2/5 | 40% | 0.29 s |

[Saved comparison](results/llm_context_3_vs_5_2026-11-29_17-47-51/summary.md). Selected failures, not overall accuracy; the first 5-page request included possible cold-start overhead.

## Chunks and pages: full evaluation runs

59 questions per system: 39 answerable and 20 unanswerable. Qwen2.5 7B, single-call generation.

| Run | System / context | Cutoff | Correct refusals | False refusals | Citation hit | Citation precision | Mean time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [17:08](results/2026-11-29_17-08/summary.md) | Full / up to 5 expanded pages | 0.5 | 18/20 | 4/39 | 82.86% | 60.94% | 4.24 s |
| [17:08](results/2026-11-29_17-08/summary.md) | BM25 / 5 chunks | — | 19/20 | 10/39 | 75.86% | 61.70% | 1.14 s |
| [19:28](results/2026-11-29_19-28/summary.md) | Full / 3 distinct pages | 0.4 | 20/20 | 4/39 | 77.14% | 59.26% | 3.62 s |
| [19:28](results/2026-11-29_19-28/summary.md) | BM25 / 3 chunks | — | 20/20 | 18/39 | 80.95% | 70.97% | 0.81 s |

These historical runs also changed prompts/retrieval/settings; differences cannot be attributed to context size alone. BM25 has no reranker cutoff. Citation scores are page matches, not answer accuracy.

## Satisfactory responses: final full pipeline

| Measure | Result |
| --- | ---: |
| Reported manual satisfactory responses, including correct refusals | 48/59 (81.36%) |
| Correct refusals | 20/20 (100%) |
| Satisfactory answers implied by the manual total | 28/39 (71.79%) |

The 48/59 manual count is reported in the root README; completed per-question verdicts are not stored in the run summary.

## Retrieval comparison

[Final run](results/2026-11-29_19-28/summary.json), 39 answerable questions, cutoff k=5.

| Retriever | Hit@5 | MRR@5 |
| --- | ---: | ---: |
| Dense | 58.97% | 0.4060 |
| BM25 | 71.79% | 0.5179 |
| Hybrid RRF | 71.79% | 0.5244 |
| Hybrid + reranker | 87.18% | 0.7291 |
| Expanded pages at evaluation k=5 | 87.18% | 0.7291 |

## Refusal cutoff comparison

Replayed on the same [final-run outputs](results/2026-11-29_19-28/summary.json).

| Cutoff | Correct refusals | False refusals | Citation hit |
| --- | ---: | ---: | ---: |
| 0.4 | 20/20 | 4/39 | 77.14% |
| 0.5 | 20/20 | 5/39 | 76.47% |
