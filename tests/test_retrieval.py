# Adapted from Week 2 SupportSage RAG (supportsage-rag/tests/test_retrieval.py).
from langchain_core.documents import Document

from supportsage_agent.config import Settings
from supportsage_agent.retrieval.indexing import BM25Index, bm25_tokenize
from supportsage_agent.retrieval.retriever import Retriever, rrf_fuse


def chunk(cid, text, doc_type="faq"):
    sid = cid.split("#")[0]
    return Document(page_content=text, metadata={"chunk_id": cid, "source_id": sid, "doc_type": doc_type})


CHUNKS = [
    chunk("FAQ-004#0", "Error BIL-3021 means the card was declined by the issuer."),
    chunk("FAQ-001#0", "Reset your password from the sign-in page. The link is valid 30 minutes."),
    chunk("FAQ-009#0", "Guests can view and comment only. They cannot edit tasks."),
    chunk("FAQ-010#0", "Guest limits: Free 2, Team 10, Business 50, Enterprise unlimited."),
    chunk("FAQ-011#0", "Exports can contain up to 50,000 rows."),
]
BY_ID = {c.metadata["chunk_id"]: c for c in CHUNKS}


def settings(**kw):
    return Settings(api_key="k", chat_model="c", embedding_model="e", top_k_candidates=4, top_k_final=2, **kw)


def fake_dense(order):
    """A dense search that always returns the given chunk ids in order, with falling similarity."""
    def search(query, k):
        return [(BY_ID[i], 0.9 - 0.1 * n) for n, i in enumerate(order[:k])]
    return search


def make(order, reranker=None):
    return Retriever(dense_search=fake_dense(order), bm25=BM25Index(CHUNKS), reranker=reranker, settings=settings())


# ---------- BM25 ----------

def test_bm25_index_scores_exact_code_first():
    hits = BM25Index(CHUNKS).search("what is BIL-3021", k=2)
    assert hits[0][0].metadata["chunk_id"] == "FAQ-004#0"
    assert hits[0][1] > 0


def test_bm25_index_ignores_zero_score_chunks():
    hits = BM25Index(CHUNKS).search("zzzz qqqq", k=3)
    assert hits == []


# ---------- RRF ----------

def test_rrf_rewards_agreement_between_lists():
    # b is in both lists (2nd and 1st); a and c each appear in only one list
    fused = rrf_fuse([["a", "b"], ["b", "c"]], weights=[0.5, 0.5], k=60)
    order = [cid for cid, _ in fused]
    assert order[0] == "b"
    assert set(order) == {"a", "b", "c"}
    scores = dict(fused)
    assert abs(scores["b"] - (0.5 / 62 + 0.5 / 61)) < 1e-12


def test_rrf_weights_shift_ranking():
    heavy_first = rrf_fuse([["a"], ["b"]], weights=[0.9, 0.1], k=60)
    heavy_second = rrf_fuse([["a"], ["b"]], weights=[0.1, 0.9], k=60)
    assert heavy_first[0][0] == "a"
    assert heavy_second[0][0] == "b"


# ---------- modes ----------

def test_dense_mode_returns_final_k_in_dense_order():
    r = make(["FAQ-001#0", "FAQ-009#0", "FAQ-010#0"]).retrieve("anything", mode="dense")
    assert [c.chunk_id for c in r.chunks] == ["FAQ-001#0", "FAQ-009#0"]
    assert r.chunks[0].dense_score is not None
    assert r.chunks[0].bm25_score is None
    assert "dense_ms" in r.timings and "total_ms" in r.timings


def test_hybrid_rescues_exact_code_that_dense_misses():
    # dense puts the right chunk last (outside top-2); BM25 finds it by the code
    order = ["FAQ-001#0", "FAQ-009#0", "FAQ-010#0", "FAQ-004#0"]
    dense = make(order).retrieve("what does BIL-3021 mean", mode="dense")
    hybrid = make(order).retrieve("what does BIL-3021 mean", mode="hybrid")
    assert "FAQ-004#0" not in [c.chunk_id for c in dense.chunks]
    assert "FAQ-004#0" in [c.chunk_id for c in hybrid.chunks]
    assert hybrid.chunks[0].rrf_score is not None


def test_rerank_reorders_candidates_and_records_scores():
    class Fake:
        def score(self, query, texts):
            return [10.0 if "30 minutes" in t else 0.0 for t in texts]

    order = ["FAQ-009#0", "FAQ-010#0", "FAQ-001#0", "FAQ-004#0"]
    r = make(order, reranker=Fake()).retrieve("password link", mode="hybrid_rerank")
    assert r.chunks[0].chunk_id == "FAQ-001#0"
    assert r.chunks[0].rerank_score == 10.0
    assert len(r.chunks) == 2
    assert "rerank_ms" in r.timings


def test_rerank_mode_without_reranker_raises():
    import pytest

    with pytest.raises(RuntimeError):
        make(["FAQ-001#0"]).retrieve("x", mode="hybrid_rerank")


def test_unknown_mode_raises():
    import pytest

    with pytest.raises(ValueError):
        make(["FAQ-001#0"]).retrieve("x", mode="magic")


def test_results_have_no_duplicate_chunks():
    r = make(["FAQ-004#0", "FAQ-001#0", "FAQ-009#0", "FAQ-010#0"]).retrieve("BIL-3021 password", mode="hybrid")
    ids = [c.chunk_id for c in r.chunks]
    assert len(ids) == len(set(ids))


def test_tokenizer_still_exported():
    assert "bil-3021" in bm25_tokenize("BIL-3021")
