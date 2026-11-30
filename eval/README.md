# Evaluation guide

Every quill needs an examination. The current seven-book dataset contains **59 questions: 39 answerable and 20 unanswerable**. It is stored in `questions.jsonl`, with one JSON object per line.

## Question fields

| Field | Meaning |
| --- | --- |
| `id` | Unique question identifier |
| `question` | User question |
| `answerable` | Whether the indexed corpus contains an answer |
| `gold_pages` | One-based PDF pages supporting the expected answer |
| `gold_source` | PDF filename for those pages |
| `also_in` | Additional references: `[{"source": "book.pdf", "pages": [42]}]` |
| `answer_terms` | Patterns used by the gold-page checker |
| `category` | Factual/typo, near miss, false premise, off topic, or injection |
| `notes` | Expected answer and review notes |

Gold references must match the active PDF edition. Check the source text rather than using the generated answer as ground truth. Keyword matches alone do not establish support. Avoid question-specific rules in runtime code. Since this set has been used for development, use a separate held-out set for an independent accuracy estimate.

## Run

From the repository root, with Ollama running and the index available:

```powershell
python -m scripts.evaluate_rag --model qwen2.5:7b-instruct
```

Useful options:

```powershell
python -m scripts.evaluate_rag --limit 5
python -m scripts.evaluate_rag --systems full
python -m scripts.evaluate_rag --retrieval-only
python -m scripts.evaluate_rag --skip-retrieval
python -m scripts.check_gold_pages --show
```

The evaluator compares `full` and `bm25_baseline`. Both use the same generation code and model. Full retrieval sends 3 distinct full pages; BM25 sends 3 matching chunks without page expansion. Check the configuration used for each saved run before comparing results.

`--k` controls the retrieval-metric cutoff, not the end-to-end number of passages. The retrieval ablation explicitly calls retrieval with that cutoff; its report row is not a record of the exact context size used by the end-to-end run.

## Reports

Results are written to `eval/results/<timestamp>/`:

- `raw_outputs.jsonl`: answers, citations, retrieved references, status, and latency for every question/system.
- `review_sample.md`: up to 50 sampled outputs for inspection.
- `summary.json`: machine-readable metrics and settings.
- `summary.md`: human-readable tables.

Use all raw outputs for a complete answer review. The latest retained baseline is [2026-11-29_19-28](results/2026-11-29_19-28/summary.md).

## Read the scorecard

- Refusal rate: refused unanswerable questions divided by all unanswerable questions.
- False-refusal rate: refused answerable questions divided by all answerable questions.
- Citation hit: fraction of answered answerable questions with at least one citation on a listed gold page.
- Citation precision: fraction of citations on listed gold pages among answered answerable questions.
- Hit@k and MRR@k: retrieval ranking against gold references.
- Latency: mean, median, and p95 end-to-end time per question.
- Threshold sweep: rescored decisions over a range of refusal thresholds.

Local Ollama has no per-question API charge; hardware and electricity still have costs. Citation/page matches do not measure factual answer correctness. Review wrong or incomplete answers, false refusals, and unsupported answers separately. A structurally valid citation can still support the wrong person, action, or event.

## What the tests measure

These are pipeline evaluations, not unit tests. The runner in [evaluate_rag.py](../scripts/evaluate_rag.py) asks the dataset questions and scores the outputs using [metrics.py](../src/evaluation/metrics.py).

| Test | What it checks |
| --- | --- |
| End-to-end | Answers, refusals, citations, and elapsed time for full retrieval versus BM25 |
| Retrieval ablation | Dense, BM25, RRF, reranking, and expanded-page rankings against gold references |
| Threshold sweep | How refusal decisions change as the relevance cutoff changes |
| Gold-page check | Whether annotated pages contain expected answer-term patterns; inspect the text to confirm support |
| Manual review | Whether each answer is correct, sufficiently complete, and supported by its citations |

The unanswerable set includes 11 near misses, 3 false premises, 4 off-topic questions, and 2 injection questions. These test whether the assistant refuses unsupported requests.

## How the numbers are calculated

The following examples use the saved [full-pipeline run](results/2026-11-29_19-28/summary.json): 39 answerable questions, 20 unanswerable questions, and no execution errors.

| Metric | Calculation | Example |
| --- | --- | --- |
| Refusal rate | Correctly refused unanswerable / all unanswerable | 20 / 20 = **100%** |
| False-refusal rate | Refused answerable / all answerable | 4 / 39 = **10.26%** |
| Answer rate | Answered answerable / all answerable | 35 / 39 = **89.74%**; this does not mean those answers were correct |
| Citation hit | Answered answerable questions with at least one gold citation / answered answerable questions | 27 / 35 = **77.14%** |
| Citation precision | Gold-matching citations / all citations on answered answerable questions | **59.26%**; each citation counts separately |
| Hit@k | Questions with a gold match in the first k results / scored questions | At k=5, reranked retrieval reports approximately **87%** |
| MRR@k | Average of 1 / rank of the first gold match; 0 if absent from the first k | First matches at ranks 1, 2, and no match give (1 + 0.5 + 0) / 3 = **0.5** |

A gold match requires the annotated PDF page and source, including alternatives in `also_in`. This is page-level matching, not a check of the answer's meaning. Retrieval metrics include only answerable questions with gold pages. End-to-end metrics exclude execution errors and report the error count separately; empty denominators produce `null`.

Mean latency is the average elapsed retrieval-and-generation time; median is the middle value. The code computes p95 by sorting times and selecting index `max(0, round(0.95 * n) - 1)`. Model startup is outside this measurement. During full evaluation, generation runs before the threshold is replayed, so timings can exceed a live API refusal that stops before generation.

## Accuracy and satisfactory answers

The evaluator does **not** automatically calculate factual answer accuracy. `answer_rate`, citation hit, and citation precision must not be presented as accuracy.

The repository README reports a manual review of **48 / 59 satisfactory responses = 81.36%**, including correct refusals. Given the 20 correct refusals, that total implies 28 satisfactory answers to the 39 answerable questions:

| Manual measure | Calculation |
| --- | --- |
| Overall satisfactory responses | (28 satisfactory answers + 20 correct refusals) / 59 = **81.36%** |
| Satisfactory answers across answerable questions | 28 / 39 = **71.79%** |
| Satisfactory answers among answers actually returned | 28 / 35 = **80%** |

These figures describe different denominators. The 48/59 count is a reported manual result, not a value produced by `metrics.py`; per-question completed verdicts are not stored in the referenced summary. Treat the derived breakdown above as an explanation of that reported total, not an independently reproduced review.

To make a manual score reproducible, review every full-system record in `raw_outputs.jsonl`, compare it with the question's expected answer and original source, and save one verdict per question. Count an answer as satisfactory only when it answers the question correctly and its citations support the claims. Count a refusal as satisfactory only for an unanswerable question. The generated `review_sample.md` contains at most 50 outputs across systems, so that sample alone cannot establish a 59-question score.

## Understanding the threshold comparison

The reranker's sigmoid score measures relevance, not a calibrated probability of answer correctness. The default API cutoff is 0.4. In this saved run, 0.4 produced 4/39 false refusals; 0.5 produced 5/39. Both refused all 20 unanswerable questions. This supports using 0.4 for this run, but does not establish an optimal cutoff for new questions.

The sweep reuses saved scores and generation decisions rather than rerunning the model for every threshold. Raising the cutoff can force additional refusals; lowering it cannot reverse a model or validation refusal. Use a separate held-out dataset to select and validate future settings.
