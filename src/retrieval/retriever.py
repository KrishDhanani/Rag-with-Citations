import re
import sys

from rank_bm25 import BM25Okapi

from src import config
from src.retrieval.dense_search import DenseSearch
from src.retrieval.sparse_search import SparseSearch
from src.retrieval.hybrid_fusion import reciprocal_rank_fusion
from src.retrieval.reranker import Reranker
from src.retrieval.sparse_search import tokenize


def make_snippet(text, max_chars=200):
    """Short one-line preview of a chunk for the citation list."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def tag_citations(chunks):
    """Give every retrieved chunk a citation number ([1], [2], ...) and collect
    the fields needed to show the source to the user."""
    tagged = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        # section titles from the PDF can contain line breaks
        section = re.sub(r"\s+", " ", str(meta.get("section", ""))).strip() or None
        tagged.append({
            **chunk,
            "citation_id": f"[{i}]",
            "document": meta.get("source", "unknown"),
            "page": meta.get("page"),
            "section": section,
            "snippet": make_snippet(chunk["text"]),
        })
    return tagged


def build_context(tagged_chunks):
    """Assemble the context block for the LLM prompt. Each passage starts with
    its citation tag so the model can refer to it in the answer."""
    blocks = []
    for c in tagged_chunks:
        header = f"{c['citation_id']} Source: {c['document']}, page {c['page']}"
        blocks.append(f"{header}\n{c['text'].strip()}")
    return "\n\n".join(blocks)


class RetrievalEngine:
    """
    Full retrieval pipeline:
        query -> dense search + BM25 -> RRF fusion -> cross-encoder rerank
              -> citation tagging -> context string

    Usage:
        engine = RetrievalEngine()
        result = engine.retrieve("Who is Hagrid?")
        result["context"]    -> text to put in the prompt
        result["chunks"]     -> list of chunks with citation_id, document, page, snippet
        result["top_score"]  -> confidence (0..1) of the best chunk, for the refusal check
    """

    def __init__(self, dense=None, sparse=None, reranker=None):
        self.dense = dense or DenseSearch()
        self.sparse = sparse or SparseSearch()
        self.reranker = reranker or Reranker()
        self.pages = {}
        for chunk in self.sparse.chunks:
            meta = chunk["metadata"]
            if meta.get("file_type") == "pdf" and "chunk_index" in meta:
                self.pages.setdefault((meta["source"], meta["page"]), []).append(chunk)
        for page_chunks in self.pages.values():
            page_chunks.sort(key=lambda item: item["metadata"]["chunk_index"])
        # Search local scenes as well as individual chunks. A named entity can
        # appear on one page while its action is described on the next page.
        self.scene_keys = list(self.pages)
        self.page_texts = {
            key: "\n\n".join(dict.fromkeys(
                p for chunk in chunks for p in chunk["text"].split("\n\n")
            )) for key, chunks in self.pages.items()
        }
        scenes = []
        for source, page in self.scene_keys:
            section = self.pages[(source, page)][0]["metadata"].get("section")
            neighbors = [self.page_texts[(source, number)]
                         for number in (page - 1, page, page + 1)
                         if (source, number) in self.pages
                         and self.pages[(source, number)][0]["metadata"].get("section") == section]
            scenes.append(tokenize("\n".join(neighbors)))
        self.scene_bm25 = BM25Okapi(scenes) if scenes else None

    def _scene_candidates(self, query, limit):
        """Recover passages whose identifying terms are on neighboring pages."""
        if self.scene_bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.scene_bm25.get_scores(tokens)
        chunk_scores = self.sparse.bm25.get_scores(tokens)
        by_id = {chunk["chunk_id"]: float(score)
                 for chunk, score in zip(self.sparse.chunks, chunk_scores)}
        candidates = []
        for index in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True):
            if scores[index] <= 0 or len(candidates) >= limit:
                break
            key = self.scene_keys[index]
            chunk = max(self.pages[key], key=lambda c: by_id.get(c["chunk_id"], 0))
            candidates.append({**chunk, "scene_score": float(scores[index])})
        return candidates

    @staticmethod
    def _query_variants(query):
        """Add an identifying-description search without supplying entity facts."""
        variants = [query]
        match = re.fullmatch(r"\s*who\s+(?:is|was)\s+(.+?)\s*[?!.]*\s*", query, re.IGNORECASE)
        if match:
            subject = match[1].strip().rstrip("?!.").strip()
            if subject:
                variants.append(f"Identity and background of {subject}. Who is {subject}, and what are they known for?")
        return variants

    def _search_queries(self, queries):
        """Fuse query variants without discarding the original question."""
        dense, sparse = None, None
        for query in dict.fromkeys(queries):
            next_dense = self.dense.search(query, config.DENSE_TOP_K)
            next_sparse = self.sparse.search(query, config.SPARSE_TOP_K)
            dense = next_dense if dense is None else reciprocal_rank_fusion(dense, next_dense)
            sparse = next_sparse if sparse is None else reciprocal_rank_fusion(sparse, next_sparse)
        return reciprocal_rank_fusion(dense or [], sparse or [])

    def _expand_pages(self, chunks):
        expanded, seen = [], set()
        for chunk in chunks:
            meta = chunk["metadata"]
            key = (meta.get("source"), meta.get("page", chunk["chunk_id"]))
            if key in seen:
                continue
            seen.add(key)
            page_chunks = self.pages.get(key)
            if page_chunks:
                paragraphs = list(dict.fromkeys(
                    p for item in page_chunks for p in item["text"].split("\n\n")
                ))
                chunk = {**chunk, "text": "\n\n".join(paragraphs)}
            expanded.append(chunk)
        return expanded

    def retrieve(self, query, top_k=config.FINAL_TOP_K, use_reranker=True):
        query = query.strip()
        if not query or top_k <= 0:
            return {"query": query, "chunks": [], "context": "", "top_score": 0.0}
        fused = self._search_queries(self._query_variants(query))
        if use_reranker:
            # Reserve a small part of the existing budget for scene matches;
            # otherwise chunk-level fusion can discard them before reranking.
            scene_limit = min(10, config.RERANK_TOP_N // 5)
            scenes = self._scene_candidates(query, scene_limit)
            scene_ids = {item["chunk_id"] for item in scenes}
            candidates = [item for item in fused if item["chunk_id"] not in scene_ids]
            candidates = candidates[:config.RERANK_TOP_N - len(scenes)] + scenes
            ranked = self.reranker.rerank(query, candidates, config.RERANK_TOP_N)
        else:
            ranked = fused[:config.RERANK_TOP_N]
        # Merge matches on the same page and send the top distinct full pages.
        selected = self._expand_pages(ranked)[:top_k]
        chunks = tag_citations(selected)
        return {"query": query, "chunks": chunks, "context": build_context(chunks),
                "top_score": ranked[0].get("confidence") if ranked else 0.0}


if __name__ == "__main__":
    # quick manual check:  python -m src.retrieval.retriever "Who gave Harry the invisibility cloak?"
    question = " ".join(sys.argv[1:]) or "Who gave Harry the invisibility cloak?"
    result = RetrievalEngine().retrieve(question)

    print(f"\nQuestion: {question}")
    print(f"Top confidence: {result['top_score']:.3f}\n")
    for c in result["chunks"]:
        print(f"{c['citation_id']} p.{c['page']}  rerank={c['rerank_score']:.2f}  "
              f"dense_rank={c.get('dense_rank')}  bm25_rank={c.get('sparse_rank')}")
        print(f"    {c['snippet']}\n")
