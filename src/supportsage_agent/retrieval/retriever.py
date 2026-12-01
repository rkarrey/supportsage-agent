# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/retrieval.py).
"""Retrieval with three switchable modes (see docs/design.md section 6, iterations 0-2):

  dense          Chroma similarity only                      (iteration 0, baseline)
  hybrid         dense + BM25 fused with weighted RRF        (iteration 1)
  hybrid_rerank  hybrid candidates re-scored by a cross-encoder (iteration 2)

Every result carries the per-stage scores and timings, which the confidence gate and the
evaluation tables need.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from langchain_core.documents import Document

from supportsage_agent.config import Settings, get_settings
from supportsage_agent.retrieval.indexing import BM25Index, load_chunks, open_vectorstore

MODES = ("dense", "hybrid", "hybrid_rerank")


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass
class RetrievedChunk:
    doc: Document
    dense_score: float | None = None   # cosine similarity
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]

    @property
    def source_id(self) -> str:
        return self.doc.metadata["source_id"]

    @property
    def text(self) -> str:
        return self.doc.page_content


@dataclass
class RetrievalResult:
    mode: str
    chunks: list[RetrievedChunk]
    timings: dict[str, float] = field(default_factory=dict)


def rrf_fuse(rankings: list[list[str]], weights: list[float], k: int = 60) -> list[tuple[str, float]]:
    """Weighted Reciprocal Rank Fusion. ``rankings`` are lists of ids, best first.
    score(id) = sum over lists of weight / (k + rank), rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class CrossEncoderReranker:
    """Local cross-encoder (sentence-transformers). Loaded lazily on first use."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self._load().predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]


DenseSearch = Callable[[str, int], list[tuple[Document, float]]]


class Retriever:
    def __init__(self, dense_search: DenseSearch, bm25: BM25Index, reranker: Reranker | None, settings: Settings):
        self.dense_search = dense_search
        self.bm25 = bm25
        self.reranker = reranker
        self.s = settings

    def retrieve(self, query: str, mode: str = "hybrid_rerank") -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        if mode == "hybrid_rerank" and self.reranker is None:
            raise RuntimeError("hybrid_rerank needs a reranker (install the 'rerank' extra)")

        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        t = time.perf_counter()
        dense_hits = self.dense_search(query, self.s.top_k_candidates)
        timings["dense_ms"] = (time.perf_counter() - t) * 1000

        if mode == "dense":
            chunks = [RetrievedChunk(doc=d, dense_score=s) for d, s in dense_hits[: self.s.top_k_final]]
            timings["total_ms"] = (time.perf_counter() - t_start) * 1000
            return RetrievalResult(mode, chunks, timings)

        t = time.perf_counter()
        bm25_hits = self.bm25.search(query, self.s.top_k_candidates)
        timings["bm25_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        by_id: dict[str, RetrievedChunk] = {}
        for d, s in dense_hits:
            by_id.setdefault(d.metadata["chunk_id"], RetrievedChunk(doc=d)).dense_score = s
        for d, s in bm25_hits:
            by_id.setdefault(d.metadata["chunk_id"], RetrievedChunk(doc=d)).bm25_score = s
        fused = rrf_fuse(
            [[d.metadata["chunk_id"] for d, _ in dense_hits], [d.metadata["chunk_id"] for d, _ in bm25_hits]],
            weights=[self.s.dense_weight, self.s.bm25_weight],
            k=self.s.rrf_k,
        )
        candidates = []
        for cid, score in fused[: self.s.top_k_candidates]:
            by_id[cid].rrf_score = score
            candidates.append(by_id[cid])
        timings["fuse_ms"] = (time.perf_counter() - t) * 1000

        if mode == "hybrid":
            timings["total_ms"] = (time.perf_counter() - t_start) * 1000
            return RetrievalResult(mode, candidates[: self.s.top_k_final], timings)

        t = time.perf_counter()
        scores = self.reranker.score(query, [c.text for c in candidates])
        for c, sc in zip(candidates, scores):
            c.rerank_score = sc
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        timings["rerank_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        return RetrievalResult(mode, candidates[: self.s.top_k_final], timings)


def build_retriever(settings: Settings | None = None, embeddings=None, with_reranker: bool = True) -> Retriever:
    """Wire the real components: Chroma (needs a built index), BM25 over the same chunks, optional reranker."""
    from supportsage_agent.retrieval.embeddings import get_embeddings

    settings = settings or get_settings()
    embeddings = embeddings or get_embeddings(settings)
    store = open_vectorstore(settings, embeddings)

    def dense_search(query: str, k: int):
        # Chroma returns cosine distance; convert to similarity
        return [(doc, 1.0 - dist) for doc, dist in store.similarity_search_with_score(query, k=k)]

    bm25 = BM25Index(load_chunks(settings), k=settings.top_k_candidates)
    reranker = CrossEncoderReranker(settings.reranker_model) if with_reranker else None
    return Retriever(dense_search, bm25, reranker, settings)
