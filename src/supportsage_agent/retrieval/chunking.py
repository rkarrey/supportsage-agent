# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/chunking.py).
"""Fixed-size recursive chunking (the chosen strategy, see docs/decision-log.md D-005 and D-009)."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split documents into chunks. Each chunk keeps its document's metadata plus
    chunk_id (``<source_id>#<index>``), chunk_index and n_chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for document in documents:
        pieces = splitter.split_text(document.page_content)
        for i, piece in enumerate(pieces):
            meta = dict(document.metadata)
            meta.update(
                chunk_id=f"{meta['source_id']}#{i}",
                chunk_index=i,
                n_chunks=len(pieces),
            )
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks


def chunk_stats(chunks: list[Document]) -> dict:
    """Summary numbers used in the report and in chunk-size decisions."""
    lengths = [len(c.page_content) for c in chunks]
    per_doc: dict[str, int] = {}
    for c in chunks:
        per_doc[c.metadata["source_id"]] = c.metadata["n_chunks"]
    return {
        "n_documents": len(per_doc),
        "n_chunks": len(chunks),
        "single_chunk_documents": sum(1 for n in per_doc.values() if n == 1),
        "min_chars": min(lengths) if lengths else 0,
        "avg_chars": round(sum(lengths) / len(lengths)) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
    }
