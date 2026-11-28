"""Group paragraphs within token budgets while retaining page-local citations.

Defaults reserve embedding input space for context and special tokens.
"""
import re
from langchain_core.documents import Document
from transformers import AutoTokenizer
from src import config
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunking:
    def __init__(self, chunk_size=180, chunk_overlap=30):
        if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        self.tokenizer = AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.fallback = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            length_function=self.token_length,
            separators=[". ", "! ", "? ", "; ", " ", ""],
        )

    def token_length(self, text):
        return len(self.tokenizer.encode(
            text, add_special_tokens=False, truncation=False, verbose=False,
        ))

    def chunk_documents(self, documents):
        chunks = []
        for doc in documents:
            paragraphs = [re.sub(r"\s+", " ", p).strip()
                          for p in re.split(r"\n\s*\n", doc.page_content) if p.strip()]
            groups, current = [], []
            for paragraph in paragraphs:
                if self.token_length(paragraph) > self.chunk_size:
                    if current:
                        groups.append("\n\n".join(current))
                        current = []
                    groups.extend(self.fallback.split_text(paragraph))
                    continue
                if current and self.token_length("\n\n".join(current + [paragraph])) > self.chunk_size:
                    groups.append("\n\n".join(current))
                    overlap = []
                    for previous in reversed(current):
                        if self.token_length("\n\n".join([previous] + overlap)) > self.chunk_overlap:
                            break
                        overlap.insert(0, previous)
                    current = overlap
                    while current and self.token_length("\n\n".join(current + [paragraph])) > self.chunk_size:
                        current.pop(0)
                current.append(paragraph)
            if current:
                groups.append("\n\n".join(current))
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", 1)
            for index, text in enumerate(groups, 1):
                chunks.append(Document(page_content=text, metadata={
                    **doc.metadata,
                    "chunk_id": f"{source}_p{page}_c{index}",
                    "chunk_index": index,
                    "char_count": len(text),
                    "token_count": self.token_length(text),
                    "chunk_size_unit": "tokens",
                    "chunking_version": "paragraph-v1",
                }))
        return chunks