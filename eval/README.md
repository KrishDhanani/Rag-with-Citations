# Quill and Queries: the examination ledger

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
