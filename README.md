# Quill and Queries

*Seven books. One enchanted desk. A source behind every citation.*

Welcome to **Quill and Queries**, a local Harry Potter book assistant for curious witches, wizards, and Muggles alike. Ask a question, follow the quill through the library, and inspect the original PDF passages behind its answer.

The atmosphere is magical; the machinery is practical: hybrid retrieval, a cross-encoder reranker, and local Ollama generation. When the supplied evidence is insufficient, the quill is instructed to leave the answer unwritten.


## Gather your supplies

Use Python 3.12 and Ollama. Run commands from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.
Keep Ollama running. If your library already has an active index, skip ingestion and open the desk.

To build or update the index:

```powershell
ollama pull qwen3:1.7b
python -m scripts.ingest_data
```

The smaller model selects source phrases during ingestion; Qwen2.5 answers questions. No OpenAI API key is required. Retrieval models download from Hugging Face on first use.

## Open the enchanted desk

```powershell
python -m uvicorn src.api.main:app --reload
```

Open [Quill and Queries](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs). Models load once at startup.

## Ask through the terminal

```powershell
python -m scripts.ask
python -m scripts.ask "Who is Nicolas Flamel?"
```

Type `exit` to close the interactive session. The CLI accepts `--model` and `--threshold`.

## Behind the enchantment

1. Parse PDF text into paragraph chunks of up to 180 embedding tokens, with up to 30 tokens of overlap. Each chunk belongs to one PDF page.
2. Add cached, source-extracted context phrases for embedding and keyword search.
3. Retrieve 50 dense and 50 BM25 matches, merge with reciprocal rank fusion, and rerank up to 50 candidates. Scene search reserves candidate slots for matches identified through adjacent pages in the same chapter.
4. Expand selected matches into the top **3 distinct full pages**, removing repeated paragraphs.
5. Qwen2.5 selects evidence paragraph IDs and answers in one call. Code maps those IDs to original text and page citations.

Defaults: `qwen2.5:7b-instruct`, `RAG_VERIFY=single`, refusal threshold `0.4`. Ollama thinking is disabled. The embedding model is `all-MiniLM-L6-v2`; the reranker is `ms-marco-MiniLM-L-12-v2`.

### Question-to-answer flow

The diagram shows the default `full` API pipeline. The terminal CLI calls the pipeline directly, without an HTTP request.

```mermaid
flowchart LR
    question["You ask a question<br/>Web UI or API client"]
    api["API: POST /ask<br/>routes.py → pipeline.py"]
    dense["Meaning search<br/>all-MiniLM-L6-v2 + Chroma<br/>Top 50 matches per query"]
    sparse["Word search<br/>BM25 — no language model<br/>Top 50 matches per query"]
    fusion["Merge with reciprocal rank fusion<br/>Combine dense, keyword, and query-variant rankings"]
    scene["Scene search<br/>BM25 over neighboring pages in the same section<br/>Reserve up to 10 candidate slots"]
    rerank["Cross-encoder reranker<br/>ms-marco-MiniLM-L-12-v2<br/>Score up to 50 candidates"]
    pages["Expand ranked matches<br/>Top 3 distinct full pages<br/>Remove repeated paragraphs and attach source IDs"]
    gate{"Nonempty context and valid<br/>best relevance score ≥ 0.4?<br/>generator.py → refusal.py"}
    llm["Local Ollama: qwen2.5:7b-instruct<br/>Select evidence paragraph IDs and answer<br/>One model call by default"]
    check{"Valid answer structure,<br/>source evidence, and citation IDs?<br/>llm_client.py + citations.py + generator.py"}
    refuse["Refuse<br/>Insufficient or invalid evidence<br/>No citations"]
    answer["Answer + citations as JSON<br/>Document, PDF page, section, and supporting snippet"]
    ui["API returns the result to the UI or client"]

    question --> api
    api --> dense
    api --> sparse
    api --> scene
    dense --> fusion
    sparse --> fusion
    fusion --> rerank
    scene --> rerank
    rerank --> pages
    pages --> gate
    gate -->|Yes| llm
    gate -->|No| refuse
    llm --> check
    check -->|Yes| answer
    check -->|No or model refuses| refuse
    answer --> ui
    refuse --> ui

    classDef neutral fill:#f1efe7,stroke:#b8b4a8,color:#292929;
    classDef search fill:#e0f4ed,stroke:#73b6a3,color:#064e3b;
    classDef process fill:#eeecff,stroke:#a49cdd,color:#3730a3;
    classDef refusal fill:#fcece6,stroke:#d9a08c,color:#9a3412;
    class question,gate,answer,ui neutral;
    class dense,scene,rerank,llm search;
    class api,sparse,fusion,pages,check process;
    class refuse refusal;
```

The relevance score is a sigmoid-transformed reranker output, not a calibrated probability of correctness. A refusal can mean retrieval or validation failed; it does not establish that the answer is absent from the books.

Even an enchanted quill can misread a passage. Citation validation checks source references; it does not prove that the evidence supports the answer. Retrieval misses and factual errors remain, so inspect the cited text when accuracy matters.

## Stock the seven-book library

| Purpose | PDFs | Index |
| --- | --- | --- |
| Active corpus | `src/Data1` | `src/NewVectorstore` |
| Legacy corpus | `src/Data` | `src/Vectorstore` |

Page numbers refer to the selected PDF edition. Keep each corpus paired with its own index.

```powershell
python -m scripts.ingest_data --data-dir src/Data1 --vector-db-dir src/NewVectorstore
python -m scripts.ask --data-dir src/Data1 --vector-db-dir src/NewVectorstore
```

To add books, put separate PDFs in `src/Data1`, rerun ingestion, then restart the API/CLI. Ingestion replaces records for processed sources; deleting a PDF does not remove its indexed records. Run only one ingestion process at a time. Context descriptions are cached in `.cache/contextual`.

## The service entrance: API

`POST /ask` accepts:

```json
{"question": "Who is Nicolas Flamel?", "mode": "full"}
```

The response contains `answer`, `status`, `citations`, `mode`, and `latency_ms`. Each citation includes an ID, document, PDF page, section, and source snippet. Refusals have no citations.

`GET /health` reports pipeline readiness. `bm25_baseline` is available through the API and evaluator for comparison; it uses keyword retrieval and the same generator. The frontend always uses `full`.

Set `RAG_LLM_MODEL` and `RAG_REFUSAL_THRESHOLD` to override API defaults before startup. Legacy verification modes `fallback`, `always`, and `off` remain available; `fallback` and `always` can make a second model call.

## Examine the quill: evaluation

```powershell
python -m scripts.evaluate_rag --model qwen2.5:7b-instruct
```

The question set contains **39 answerable and 20 unanswerable questions**. Reports and raw outputs are saved under `eval/results/<timestamp>/`. See [evaluation documentation](eval/README.md) for options and metric definitions.

The saved [final Qwen2.5 run](eval/results/2026-11-29_19-28/summary.md) averaged 3.62 seconds per full-pipeline question, refused all 20 unanswerable questions, and falsely refused 4 of 39 answerable questions. A manual review counted 48/59 satisfactory responses, including correct refusals. This is a review of one run, not a guarantee of answer accuracy; citation metrics measure something different.

## The keepers of the library

| Developer | Responsibility |
| --- | --- |
| Krish Dhanani | Parsing, chunking, vector storage |
| Areej Anjum | Hybrid retrieval, reranking, citation tagging |
| Suhaim Manna | Generation, citation validation, refusal logic |
| Muhammad Talha Khan | API, deployment, evaluation |
