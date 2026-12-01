# Adapted from Week 2 SupportSage RAG (supportsage-rag/tests/test_indexing.py).
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from supportsage_agent.retrieval.chunking import chunk_documents, chunk_stats
from supportsage_agent.config import Settings
from supportsage_agent.retrieval.embeddings import CachedEmbeddings
from supportsage_agent.retrieval.indexing import bm25_tokenize, build_bm25, build_index, open_vectorstore


def doc(sid, text, doc_type="faq"):
    return Document(page_content=text, metadata={"source_id": sid, "title": sid, "doc_type": doc_type, "product_area": "general", "updated_at": "2026-01-01", "owner": "x"})


# ---------- chunking ----------

def test_short_document_is_one_chunk():
    chunks = chunk_documents([doc("FAQ-1", "short text")], chunk_size=500, chunk_overlap=100)
    assert len(chunks) == 1
    assert chunks[0].metadata["chunk_id"] == "FAQ-1#0"
    assert chunks[0].metadata["n_chunks"] == 1


def test_long_document_is_split_with_overlap_and_ids():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(8))
    chunks = chunk_documents([doc("MAN-1", text, "manual")], chunk_size=300, chunk_overlap=60)
    assert len(chunks) > 1
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["n_chunks"] == len(chunks) for c in chunks)
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_chunks_keep_document_metadata():
    chunks = chunk_documents([doc("FAQ-2", "hello")], 500, 100)
    assert chunks[0].metadata["doc_type"] == "faq"
    assert chunks[0].metadata["source_id"] == "FAQ-2"


def test_chunk_stats():
    chunks = chunk_documents([doc("A", "x" * 100), doc("B", "y " * 400)], 300, 50)
    st = chunk_stats(chunks)
    assert st["n_chunks"] == len(chunks)
    assert st["n_documents"] == 2
    assert st["single_chunk_documents"] == 1


# ---------- embedding cache ----------

class CountingEmbeddings(DeterministicFakeEmbedding):
    calls: int = 0

    def embed_documents(self, texts):
        self.calls += len(texts)
        return super().embed_documents(texts)

    def embed_query(self, text):
        self.calls += 1
        return super().embed_query(text)


def test_cache_avoids_repeat_calls(tmp_path):
    inner = CountingEmbeddings(size=8)
    emb = CachedEmbeddings(inner, cache_path=tmp_path / "c.json", model_name="m")
    v1 = emb.embed_documents(["a", "b"])
    v2 = emb.embed_documents(["a", "b", "c"])
    assert inner.calls == 3  # a, b, then only c
    assert v1 == v2[:2]
    assert emb.stats() == {"hits": 2, "misses": 3}


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "c.json"
    CachedEmbeddings(CountingEmbeddings(size=8), cache_path=path, model_name="m").embed_documents(["a"])
    inner2 = CountingEmbeddings(size=8)
    CachedEmbeddings(inner2, cache_path=path, model_name="m").embed_documents(["a"])
    assert inner2.calls == 0


def test_cache_key_depends_on_model(tmp_path):
    path = tmp_path / "c.json"
    CachedEmbeddings(CountingEmbeddings(size=8), cache_path=path, model_name="m1").embed_documents(["a"])
    inner2 = CountingEmbeddings(size=8)
    CachedEmbeddings(inner2, cache_path=path, model_name="m2").embed_documents(["a"])
    assert inner2.calls == 1


# ---------- BM25 ----------

def test_tokenizer_keeps_error_codes_whole():
    assert "bil-3021" in bm25_tokenize("Error BIL-3021: card declined.")
    assert "int-4429" in bm25_tokenize("INT-4429?")
    assert bm25_tokenize("Hello, World!") == ["hello", "world"]


def test_bm25_finds_exact_code():
    chunks = chunk_documents(
        [doc("A", "Error BIL-3021 means the card was declined."), doc("B", "Reset your password from settings."), doc("C", "Guests can only comment.")],
        500, 100,
    )
    retriever = build_bm25(chunks, k=2)
    top = retriever.invoke("what is BIL-3021")
    assert top[0].metadata["source_id"] == "A"


# ---------- Chroma index with fake embeddings ----------

def test_build_index_end_to_end_with_fake_embeddings(tmp_path):
    raw = tmp_path / "raw" / "faqs"
    raw.mkdir(parents=True)
    for i in range(3):
        (raw / f"FAQ-90{i}.md").write_text(
            f"---\nsource_id: FAQ-90{i}\ntitle: T{i}\ndoc_type: faq\nproduct_area: general\nupdated_at: 2026-01-01\nowner: x\n---\nBody number {i}", encoding="utf-8")
    s = Settings(api_key="k", chat_model="c", embedding_model="m", raw_data_dir=tmp_path / "raw", chroma_dir=tmp_path / "chroma")
    emb = CachedEmbeddings(DeterministicFakeEmbedding(size=8), cache_path=tmp_path / "e.json", model_name="m")

    stats = build_index(s, embeddings=emb, manifest_path=tmp_path / "m.json")
    assert stats["n_chunks"] == 3
    store = open_vectorstore(s, embeddings=emb)
    assert store._collection.count() == 3

    # rebuilding must not duplicate chunks
    build_index(s, embeddings=emb, manifest_path=tmp_path / "m.json")
    assert open_vectorstore(s, embeddings=emb)._collection.count() == 3
