# Adapted from Week 2 SupportSage RAG (supportsage-rag/src/supportsage/embeddings.py).
"""Embeddings: Nebius via the OpenAI-compatible client, with a persistent on-disk cache.

The cache avoids paying for the same text twice across rebuilds and evaluation runs.
Cache keys include the model name, so changing the model never returns stale vectors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.embeddings import Embeddings

from supportsage_agent.config import PROJECT_ROOT, Settings, get_settings

DEFAULT_CACHE = PROJECT_ROOT / ".cache" / "embeddings.json"


class CachedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, cache_path: Path = DEFAULT_CACHE, model_name: str = "", cache_queries: bool = True):
        self._inner = inner
        # Set False for latency measurements so query embedding time is not hidden by the cache.
        self._cache_queries = cache_queries
        self._path = Path(cache_path)
        self._model = model_name
        self._cache: dict[str, list[float]] = {}
        if self._path.exists():
            self._cache = json.loads(self._path.read_text(encoding="utf-8"))
        self._hits = 0
        self._misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}\n{text}".encode("utf-8")).hexdigest()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._cache), encoding="utf-8")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        missing = {}
        for k, t in zip(keys, texts):
            if k in self._cache:
                self._hits += 1
            elif k not in missing:
                missing[k] = t
        if missing:
            self._misses += len(missing)
            vectors = self._inner.embed_documents(list(missing.values()))
            for k, v in zip(missing, vectors):
                self._cache[k] = v
            self._save()
        return [self._cache[k] for k in keys]

    def embed_query(self, text: str) -> list[float]:
        if not self._cache_queries:
            self._misses += 1
            return self._inner.embed_query(text)
        k = self._key(text)
        if k in self._cache:
            self._hits += 1
        else:
            self._misses += 1
            self._cache[k] = self._inner.embed_query(text)
            self._save()
        return self._cache[k]

    def stats(self) -> dict:
        return {"hits": self._hits, "misses": self._misses}


def get_embeddings(settings: Settings | None = None, cache_path: Path = DEFAULT_CACHE, cache_queries: bool = True) -> CachedEmbeddings:
    from langchain_openai import OpenAIEmbeddings

    settings = settings or get_settings()
    if settings.missing():
        raise RuntimeError(f"Missing settings in .env: {settings.missing()}")
    inner = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        check_embedding_ctx_length=False,  # send raw text; no OpenAI-specific tokenisation
    )
    return CachedEmbeddings(inner, cache_path=cache_path, model_name=settings.embedding_model, cache_queries=cache_queries)
