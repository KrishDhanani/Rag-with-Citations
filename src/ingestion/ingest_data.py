from pathlib import Path

from src import config
from src.ingestion.parser import Parser
from src.ingestion.chunker import Chunking
from src.ingestion.vector_store import Vector_Database
from src.ingestion.contextualizer import Contextualizer

DATA_DIR = config.DATA_DIR


def run_ingestion(data_dir: Path = DATA_DIR, *, contextual=True,
                  context_model=config.CONTEXT_MODEL, vector_db_dir=None):
    data_dir = Path(data_dir).resolve()
    vector_db_dir = Path(vector_db_dir or config.VECTOR_DB_DIR).resolve()
    if (data_dir == (config.BASE_DIR / "Data1").resolve()
            and vector_db_dir == (config.BASE_DIR / "Vectorstore").resolve()):
        raise ValueError("Data1 must use a separate index; the legacy Vectorstore is protected")
    print(f"Corpus: {data_dir}\nVector store: {vector_db_dir}", flush=True)
    files = sorted(
        path for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".markdown", ".txt"}
    )
    if not files:
        raise ValueError(f"No supported documents found in {data_dir}")

    parser = Parser()
    chunker = Chunking()
    database = Vector_Database(directory=vector_db_dir)
    for path in files:
        documents = parser.parse_document(path)
        chunks = chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError(f"No text extracted from {path.name}; check whether it needs OCR")
        if contextual:
            Contextualizer(context_model, config.BASE_DIR.parent / ".cache" / "contextual").enrich(documents, chunks)
        database.store_data(chunks)
        print(f"Indexed {path.name}: {len(documents)} pages/documents, {len(chunks)} chunks")
    print(f"Complete: {len(files)} files indexed.")


if __name__ == "__main__":
    run_ingestion()
