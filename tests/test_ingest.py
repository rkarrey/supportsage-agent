# Adapted from Week 2 SupportSage RAG (supportsage-rag/tests/test_ingest.py).
from pathlib import Path

import pytest

from supportsage_agent.config import Settings
from supportsage_agent.retrieval.ingest import (
    clean_text,
    content_hash,
    ingest,
    load_documents,
    parse_front_matter,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


# ---------- front matter ----------

def test_parse_front_matter_splits_meta_and_body():
    text = "---\nsource_id: FAQ-999\ntitle: A: B title\ndoc_type: faq\n---\n# Body\n\nHello"
    meta, body = parse_front_matter(text)
    assert meta["source_id"] == "FAQ-999"
    assert meta["title"] == "A: B title"  # only the first colon splits
    assert body.startswith("# Body")


def test_parse_front_matter_requires_block():
    with pytest.raises(ValueError):
        parse_front_matter("no front matter here")


# ---------- cleaning ----------

def test_clean_removes_br_tags_and_decodes_entities():
    out = clean_text("Go to Billing &gt; Plans.<br>Next line &amp; more", "ticket")
    assert "<br>" not in out
    assert "Billing > Plans." in out
    assert "&gt;" not in out and "&amp;" not in out
    assert "Next line & more" in out


def test_clean_strips_ticket_footer():
    text = "**Resolution:** Fixed it.\n\n--\nCloudDesk Support | support@clouddesk.example\nThis message and any attachments are confidential. Ticket closed by agent.\n"
    out = clean_text(text, "ticket")
    assert "Fixed it." in out
    assert "confidential" not in out
    assert "support@clouddesk.example" not in out


def test_clean_keeps_content_after_double_dash_in_non_tickets():
    # the footer rule only applies to tickets
    out = clean_text("Intro\n\n--\nImportant text", "faq")
    assert "Important text" in out


def test_clean_collapses_blank_lines_and_trailing_spaces():
    out = clean_text("a   \n\n\n\n\nb  ", "faq")
    assert out == "a\n\nb"


def test_clean_is_idempotent():
    once = clean_text("x &gt; y<br>z\n\n\n\n--\nsig", "ticket")
    assert clean_text(once, "ticket") == once


# ---------- hashing ----------

def test_content_hash_is_stable_and_sensitive():
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("abc") != content_hash("abd")


# ---------- real corpus ----------

def test_load_documents_counts_and_metadata():
    docs = load_documents(RAW)
    assert len(docs) == 40
    types = {}
    for d in docs:
        types[d.metadata["doc_type"]] = types.get(d.metadata["doc_type"], 0) + 1
        for key in ("source_id", "title", "doc_type", "product_area", "updated_at", "owner", "content_hash", "source_path"):
            assert d.metadata.get(key), f"{d.metadata.get('source_id')} missing {key}"
    assert types == {"faq": 12, "manual": 8, "ticket": 20}


def test_loaded_documents_are_clean():
    for d in load_documents(RAW):
        text = d.page_content
        assert "<br>" not in text
        assert "&gt;" not in text and "&amp;" not in text
        assert "This message and any attachments are confidential" not in text
        assert "support@clouddesk.example" not in text or d.metadata["doc_type"] != "ticket"


def test_ticket_gets_title_heading():
    docs = {d.metadata["source_id"]: d for d in load_documents(RAW)}
    assert docs["TCK-1010"].page_content.startswith("# Export fails with EXP-5003")


def test_error_codes_survive_cleaning():
    text = " ".join(d.page_content for d in load_documents(RAW))
    for code in ("BIL-3021", "INT-4401", "INT-4429", "EXP-5003", "EXP-5009"):
        assert code in text


# ---------- freshness / incremental ingest ----------

def test_ingest_reports_new_then_unchanged_then_changed(tmp_path):
    raw = tmp_path / "raw"
    (raw / "faqs").mkdir(parents=True)
    f = raw / "faqs" / "FAQ-900-test.md"
    f.write_text("---\nsource_id: FAQ-900\ntitle: T\ndoc_type: faq\nproduct_area: general\nupdated_at: 2026-01-01\nowner: x\n---\nHello", encoding="utf-8")
    s = Settings(api_key="k", chat_model="c", embedding_model="e", raw_data_dir=raw)
    manifest = tmp_path / "manifest.json"

    r1 = ingest(s, manifest_path=manifest)
    assert (r1.new, r1.changed, r1.unchanged, r1.removed) == (1, 0, 0, 0)

    r2 = ingest(s, manifest_path=manifest)
    assert (r2.new, r2.changed, r2.unchanged, r2.removed) == (0, 0, 1, 0)

    f.write_text(f.read_text(encoding="utf-8") + " edited", encoding="utf-8")
    r3 = ingest(s, manifest_path=manifest)
    assert (r3.new, r3.changed, r3.unchanged, r3.removed) == (0, 1, 0, 0)

    f.unlink()
    r4 = ingest(s, manifest_path=manifest)
    assert r4.removed == 1 and len(r4.documents) == 0
