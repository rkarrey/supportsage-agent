# Adapted from Week 2 SupportSage RAG (supportsage-rag/tests/test_config.py).
from supportsage_agent.config import PROJECT_ROOT, Settings, get_settings


def test_defaults_are_sensible():
    s = Settings(api_key="x", chat_model="c", embedding_model="e")
    assert s.chunk_size == 500
    assert s.chunk_overlap == 100
    assert s.top_k_candidates > s.top_k_final


def test_missing_reports_empty_required_settings():
    s = Settings(api_key="", base_url="https://example.test/v1/", chat_model="", embedding_model="e")
    assert set(s.missing()) == {"NEBIUS_API_KEY", "CHAT_MODEL"}


def test_api_key_not_in_repr():
    s = Settings(api_key="super-secret-value", chat_model="c", embedding_model="e")
    assert "super-secret-value" not in repr(s)


def test_get_settings_returns_settings():
    assert isinstance(get_settings(), Settings)


def test_settings_defaults_match_spec():
    s = Settings(api_key="x", chat_model="c", embedding_model="e")
    assert s.refund_limit == 200.0
    assert s.step_limit == 25
    assert s.search_cap == 3
    assert s.min_rerank_score == -3.0
    assert s.retries == 2
    assert s.backoff_s == (1.0, 2.0)
    assert s.timeout_read_s == 10.0
    assert s.timeout_search_s == 20.0
    assert s.timeout_write_s == 10.0
    assert s.timeout_chat_s == 60.0
    assert s.memory_recall == 5
    assert s.memory_ttl_days == 180
    assert s.kb_cache_ttl_s == 86400
    assert s.read_cache_ttl_s == 60
    assert s.signal_window == 20
    assert s.warn_escalation == 0.5
    assert s.warn_tool_failure == 0.15
    assert s.warn_low_confidence == 0.4
    assert s.warn_override == 0.4
    assert isinstance(s.price_in_per_mtok, float)
    assert isinstance(s.price_out_per_mtok, float)
    for p in (s.mock_dir, s.audit_path, s.state_db, s.memory_db):
        assert PROJECT_ROOT in p.parents


def test_project_root_is_this_repo():
    assert (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8").count("supportsage-agent") >= 1
