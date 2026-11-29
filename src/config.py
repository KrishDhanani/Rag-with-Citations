import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# The clean, split corpus has its own index. Keep the legacy Data/Vectorstore
# pair intact; never mix their different PDF page numbering with this corpus.
DATA_DIR = BASE_DIR / "Data1"
VECTOR_DB_DIR = BASE_DIR / "NewVectorstore"
COLLECTION_NAME = "rag_collection"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
CONTEXT_MODEL = os.getenv("CONTEXT_MODEL", "qwen3:1.7b")

DENSE_TOP_K = 50      # candidates taken from vector search (12k chunks in 7 books)
SPARSE_TOP_K = 50     # candidates taken from BM25
RRF_K = 60            # constant from the RRF paper (Cormack et al., 2009)
RERANK_TOP_N = 50     # how many fused candidates go to the cross-encoder
FINAL_TOP_K = 3       # full retrieval sends this many distinct full pages


def require_vector_store():
    """Read paths must not create an empty index or fall back to legacy data."""
    if not (Path(VECTOR_DB_DIR) / "chroma.sqlite3").is_file():
        raise FileNotFoundError(
            f"No index found in {VECTOR_DB_DIR}. Run python -m scripts.ingest_data first."
        )
