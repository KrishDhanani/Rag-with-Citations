from unittest.mock import Mock

import pymupdf
import pytest

from src import config
from src.ingestion import ingest_data
from scripts.ask import _chapter_bookmarks


def test_clean_corpus_and_index_defaults_are_separate():
    assert config.DATA_DIR == config.BASE_DIR / "Data1"
    assert config.VECTOR_DB_DIR == config.BASE_DIR / "NewVectorstore"
    assert ingest_data.DATA_DIR == config.DATA_DIR


def test_missing_new_index_does_not_create_one_or_fall_back(tmp_path, monkeypatch):
    target = tmp_path / "NewVectorstore"
    monkeypatch.setattr(config, "VECTOR_DB_DIR", target)
    with pytest.raises(FileNotFoundError, match="ingest_data"):
        config.require_vector_store()
    assert not target.exists()


def test_new_corpus_cannot_overwrite_legacy_index():
    with pytest.raises(ValueError, match="legacy Vectorstore is protected"):
        ingest_data.run_ingestion(config.DATA_DIR, vector_db_dir=config.BASE_DIR / "Vectorstore")


def test_ingestion_passes_selected_store_to_database(tmp_path, monkeypatch):
    corpus = tmp_path / "Data1"
    corpus.mkdir()
    (corpus / "book.txt").write_text("Evidence.", encoding="utf-8")
    destination = tmp_path / "NewVectorstore"
    document = Mock()
    parser = Mock()
    parser.parse_document.return_value = [document]
    chunker = Mock()
    chunker.chunk_documents.return_value = [document]
    database = Mock()
    factory = Mock(return_value=database)
    monkeypatch.setattr(ingest_data, "Parser", Mock(return_value=parser))
    monkeypatch.setattr(ingest_data, "Chunking", Mock(return_value=chunker))
    monkeypatch.setattr(ingest_data, "Vector_Database", factory)
    ingest_data.run_ingestion(corpus, contextual=False, vector_db_dir=destination)
    factory.assert_called_once_with(directory=destination.resolve())
    database.store_data.assert_called_once_with([document])
    assert not destination.exists()  # Mocked test never ingests or writes a DB.


def test_chapter_bookmarks_use_matching_pdf_directory(tmp_path):
    old, new = tmp_path / "Data", tmp_path / "Data1"
    old.mkdir()
    new.mkdir()
    for folder, title in [(old, "Chapter 1 - OLD"), (new, "Chapter 1 - NEW")]:
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.set_toc([[1, title, 1]])
            pdf.save(folder / "book.pdf")
    assert _chapter_bookmarks("book.pdf", new) == [(1, "Chapter 1 - NEW")]
    assert _chapter_bookmarks("book.pdf", old) == [(1, "Chapter 1 - OLD")]
