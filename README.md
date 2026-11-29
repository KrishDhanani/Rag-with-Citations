# RAG with Citations

Local Harry Potter Q&A with citations to the original PDF pages. The active corpus is the seven clean, split books in `src/Data1`; its separate index is `src/NewVectorstore`. The previous PDFs in `src/Data` and their existing `src/Vectorstore` index are preserved.

The pipeline searches paragraph chunks with dense embeddings and BM25, merges rankings with Reciprocal Rank Fusion, and reranks candidates with a cross-encoder. Cached, source-extracted page context enriches both search indexes. Local Ollama generates and verifies the answer; selected evidence paragraphs determine the citation text and page numbers.

## Run locally

Use Python 3.12 and Ollama. Run the commands from the repository root on the `para-chunk` branch:

```bash
git switch para-chunk
```

On Windows, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, create and activate the environment with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open the Ollama app, or run `ollama serve` in a separate terminal if the server isn't running. Pull the model once, then start the demo:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull qwen3:1.7b
python -m scripts.ingest_data
python -m scripts.ask
```

Type a question and press Enter. Type `exit` to quit. For a single question, run:

```bash
python -m scripts.ask "Who is Nicolas Flamel?"
```

After indexing the new corpus, questions about later books, including Polyjuice
Potion, can be answered when their supporting passages are retrieved. No OpenAI
API key is needed. The first run may download retrieval models from Hugging Face.
The CLI supports `--model` and `--threshold`; the `0.5` cutoff is provisional.

## Separate corpus and vector store

The defaults are paired deliberately:

| Purpose | PDF directory | Vector store |
| --- | --- | --- |
| Active clean corpus | `src/Data1` | `src/NewVectorstore` |
| Preserved previous corpus | `src/Data` | `src/Vectorstore` |

From the repository root, run `python -m scripts.ingest_data` to build the new
store, then `python -m scripts.ask` in a fresh session. The new store is not
created until ingestion runs, and Q&A reports a missing index rather than silently
using the legacy one. New vector-store files are ignored by Git.

Explicit paths are also supported:

```powershell
python -m scripts.ingest_data --data-dir src/Data1 --vector-db-dir src/NewVectorstore
python -m scripts.ask --data-dir src/Data1 --vector-db-dir src/NewVectorstore
# Read the preserved old index with its own matching PDF files:
python -m scripts.ask --data-dir src/Data --vector-db-dir src/Vectorstore
```

Do not point Data1 ingestion at the old Vectorstore: that combination is rejected
to protect the previous index. Citation chapter lookup uses the selected PDF
directory; page numbers refer to those split PDFs, not the old editions or the
combined collection. Exit and restart Q&A after rebuilding an index.

## Checks and evaluation

```bash
python -m pytest tests -q
python -m scripts.eval_retrieval
# Live checks need gold answers/pages updated for the active PDF edition.
```

Historical Book 1 validation before the corpus replacement: **59 automated tests
passed**, and three live regression checks passed with `qwen2.5:7b-instruct`:

| Question | Verified result |
| --- | --- |
| Who is Harry's mother? | Lily Potter; supporting PDF pages 42 and 10 |
| What is Harry's wand made of? | Holly and phoenix feather; PDF page 67 |
| What is Polyjuice Potion? | Refused on the historical Book 1-only corpus |

These three live checks cover the reported regressions, not overall universe-wide
accuracy. Mocked tests verify program behavior; they do not establish whether the
local model correctly interprets every passage.

The retrieval benchmark compares dense search, BM25, hybrid search, and reranking using Hit@5 and mean reciprocal rank at five. The course brief also calls for an end-to-end comparison of BM25 with a plain generation prompt against the full pipeline. Use the same questions and local model for both.

Commit a hand-labeled question set for the final public corpus. Include answerable questions with supporting passages or pages, and unanswerable questions including ones that sound relevant to the corpus. Read 50 raw outputs before scoring. Report the refusal rate as **refused unanswerable questions ÷ all unanswerable questions**, alongside false refusals on answerable questions, citation quality, latency, and cost.

## Submission and API status

The brief requires a deployed `POST /ask` that returns an answer and citations over a public corpus, plus the question set in the repository. A separate frontend is optional under the supplied brief. Confirm that the final corpus can be shared before deploying it. The bundled Harry Potter PDF is currently used for local development.

Deployment is still open: the API needs Ollama running on the same host.

## API (Dev 4)

Start the API from the repository root while Ollama is running:

```bash
python -m uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try it in the browser, or call it directly:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Who is Nicolas Flamel?"}'
```

Response:

```json
{
  "answer": "Nicolas Flamel is ... [1].",
  "status": "answered",
  "citations": [{"id": "[1]", "document": "...pdf", "page": 177, "section": "...", "snippet": "..."}],
  "mode": "full",
  "latency_ms": 2140.5
}
```

`status` is `answered` or `refused`. Refusals return an empty citation list. Set `"mode": "bm25_baseline"` to answer with BM25 retrieval only, for comparison. `GET /health` reports whether the models loaded. The environment variables `RAG_LLM_MODEL` and `RAG_REFUSAL_THRESHOLD` (default `0.5`) override the model and the refusal cutoff.

## Evaluation (Dev 4)

```bash
python -m scripts.evaluate_rag --limit 5   # quick check
python -m scripts.evaluate_rag             # full run
```

This runs every question in `eval/questions.jsonl` through the full pipeline and the BM25 baseline. It reports the refusal rate, false refusals, citation accuracy, latency, a threshold sweep, and retrieval Hit@5 and MRR. Results go to `eval/results/<timestamp>/`. Read `review_sample.md` before trusting `summary.md`. See `eval/README.md` for the question format and metric definitions.

For the API integration, create the retrieval and generation engines once and pass each retrieval result to generation:

```python
from src.generation.generator import GenerationEngine
from src.generation.llm_client import LLMClient
from src.retrieval.retriever import RetrievalEngine

retriever = RetrievalEngine()
generator = GenerationEngine(LLMClient.from_ollama("qwen2.5:7b-instruct"), threshold=0.5)

result = generator.generate(retriever.retrieve("Who is Nicolas Flamel?"))
```

The result contains `answer`, `status` (`answered` or `refused`), and `citations`. Each citation includes its ID, document, PDF page, section, and snippet. Refusals return an empty citation list.

Retrieval uses dense search and BM25, combines their rankings, and reranks the
candidates against the original question. Selected chunks include their original
page context. Entity/alias follow-up searches are disabled. Citation support still
depends on the model and needs evaluation beyond unit tests. No reindexing is required.

`scripts.check_answers` contains historical Book 1 gold answers and page numbers.
Update those fixtures before using it with the new seven-book PDF edition;
Polyjuice Potion is now answerable and page numbers have changed. Its old results
are not evidence of accuracy on the new corpus.

The default `RAG_VERIFY=single` uses one LLM call: the model selects original
paragraph IDs and writes up to three short claims. Code validates each ID and maps
each claim to original text and pages, without a second verification call.
Short source quotes and inline paragraph IDs are also accepted without a retry.
Whether a paragraph supports a claim still depends on the model's judgment; these
structural checks do not prove semantic support. `RAG_VERIFY=always` retains the
slower second-call verifier. `fallback` and `off` retain the legacy quote checks.
If you previously set `RAG_VERIFY` in PowerShell, use `$env:RAG_VERIFY = "single"`
before restarting Q&A to select the faster path.
Inline paragraph references are mapped to citation labels only when they identify
selected, valid evidence paragraphs. Retrieval has no character-specific query expansion.
Search uses 20 dense and 20 BM25 results, reranks at most 20 candidates, and
retains up to 5 chunks. There is no entity/alias expansion or second retrieval pass.

## Team

| Role | Developer | Responsibility |
| --- | --- | --- |
| Dev 1 | Krish Dhanani | Parsing, chunking, and vector storage |
| Dev 2 | Areej Anjum | Hybrid retrieval, reranking, and citation tagging |
| Dev 3 | Suhaim Manna | Ollama generation, citation validation, and refusal logic |
| Dev 4 | Muhammad Talha Khan | API, deployment, and evaluation |

## Add more books

Place each book in a separate PDF file in `src/Data1`, with a distinct filename. Stop the interactive question session before indexing. From the repository root, run:

```powershell
ollama pull qwen3:1.7b
python -m scripts.ingest_data
python -m scripts.ask
```

The ingestion command scans the folder, embeds documents in batches, and updates the shared Chroma collection. Re-running it replaces the processed source's obsolete records and removes its legacy duplicates. Run one ingestion process at a time. If ingestion fails, rerun it to finish before restarting the question service. Removing a file from the folder does not remove that source from the index.

PDF chapter bookmarks are stored as chapter and section metadata where available. PDFs without chapter bookmarks use the existing text-heading fallback. Scanned PDFs require text extraction/OCR before ingestion. Restart the CLI after indexing so its BM25 index includes the added books.

### Paragraph chunks and contextual search

Ingestion now preserves PDF text blocks as paragraphs, groups short paragraphs
into chunks of up to 180 embedding-model tokens, and overlaps whole paragraphs
up to 30 tokens. Oversized paragraphs use token-measured sentence/word splitting.
The token budget leaves room for contextual phrases and special tokens within
the embedding model's 256-token input limit. Chunks stay within
one PDF page so citations retain exact page numbers.

By default, local Ollama selects short context phrases for each page using that
page and its immediate neighbors within the same chapter. Each selected phrase
must occur in the source text; invented phrases are discarded. If none match,
an original page excerpt is used instead. All chunks on the page share this
context. This is page-level extractive contextual enrichment, rather than a
separate generated summary for every chunk. Context is selected only at ingestion,
cached under `.cache/contextual`, and prepended for embedding and BM25 indexing.
Original passages alone are stored as evidence and used for reranking, answers,
and citations. Selected context can still influence retrieval incorrectly;
evaluate its quality on your question set before claiming an accuracy gain.

```powershell
# Ollama must be running. Resume an interrupted run with the same command.
ollama pull qwen3:1.7b
python -m scripts.ingest_data
# Override the local model used for context generation.
python -m scripts.ingest_data --context-model qwen2.5:7b-instruct
# Ablation: paragraph chunks with no generated contextual descriptions.
python -m scripts.ingest_data --no-context
```

The first contextual run is slower; unchanged pages reuse cached descriptions.
Changes to the prompt, model name, or input text invalidate the relevant cache.
Incomplete or malformed model output falls back to an original page excerpt.
Connection failures stop ingestion before replacing that source's index.
Reindexing replaces the old chunks for each processed source; restart the question
session afterward. After reranking paragraph chunks, matches on the same page are
deduplicated and the generator receives the complete original page dialogue with
repeated paragraphs removed. This retains narrative context for trials, choices,
and relationships. Legacy indexes remain readable, but must be rebuilt to benefit
from the new chunking and embeddings.

Run the focused checks with
`python -m pytest tests/test_ingestion.py tests/test_retrieval.py tests/test_generation.py -q`.

All seven split books are available in `src/Data1`. Rebuild the separate new index when ready, then relabel evaluation questions and citation pages against these exact files. Correct extraction and token limits do not guarantee correct model answers; retrieval, citation support, and refusals still need evaluation.
