# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/indexing.py).
"""Build the dense (Chroma) and sparse (BM25) indexes from the same chunks.

Run:  uv run python scripts/build_index.py
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from supportsage_agent.retrieval.chunking import chunk_documents, chunk_stats
from supportsage_agent.config import Settings, get_settings
from supportsage_agent.retrieval.embeddings import get_embeddings
from supportsage_agent.retrieval.ingest import DEFAULT_MANIFEST, ingest, load_documents

COLLECTION = "supportsage_fixed"

# Lower-cased word tokens; hyphenated identifiers such as BIL-3021 stay whole so exact codes match.
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Keyword index over chunks. Uses rank_bm25 directly so scores are available
    (LangChain's BM25Retriever hides them)."""

    def __init__(self, chunks: list[Document], k: int = 20):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.k = k
        self._bm25 = BM25Okapi([bm25_tokenize(c.page_content) for c in chunks])

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        """Top-k chunks by BM25 score; chunks with no query-term overlap are dropped."""
        scores = self._bm25.get_scores(bm25_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.chunks[i], float(scores[i])) for i in order[: (k or self.k)] if scores[i] > 0]

    def invoke(self, query: str) -> list[Document]:
        return [doc for doc, _ in self.search(query)]


def build_bm25(chunks: list[Document], k: int = 20) -> BM25Index:
    return BM25Index(chunks, k=k)


def open_vectorstore(settings: Settings, embeddings: Embeddings) -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_chunks(settings: Settings | None = None) -> list[Document]:
    """Chunks for the current corpus (needed to build the BM25 index; no API calls)."""
    settings = settings or get_settings()
    docs = load_documents(settings.raw_data_dir)
    return chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)


def build_index(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> dict:
    """Ingest, chunk, embed and write the Chroma index from scratch (the corpus is small).

    Embeddings are cached on disk, so rebuilding only pays for chunks whose text changed."""
    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)

    result = ingest(settings, manifest_path=manifest_path)
    chunks = chunk_documents(result.documents, settings.chunk_size, settings.chunk_overlap)

    # Full rebuild avoids stale or duplicated chunks. Drop the collection through the client
    # (deleting the folder fails on Windows while the index files are open).
    open_vectorstore(settings, embeddings).delete_collection()
    store = open_vectorstore(settings, embeddings)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])

    stats = chunk_stats(chunks)
    stats.update(ingest=result.summary(), chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    if hasattr(embeddings, "stats"):
        stats["embedding_cache"] = embeddings.stats()
    return stats


if __name__ == "__main__":
    for key, value in build_index().items():
        print(f"{key}: {value}")
