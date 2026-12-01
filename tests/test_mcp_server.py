import asyncio
import json
from types import SimpleNamespace

import pytest

from supportsage_agent.audit import AuditLog
from supportsage_agent.config import Settings
from supportsage_agent.results import ToolResult
from supportsage_agent.tool_loader import as_tool_result, open_tools
from supportsage_agent.toolbox import ToolBox

NAMES = {"search_kb", "get_account", "get_ticket_history", "send_reply", "create_ticket", "issue_refund"}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", raising=False)
    from dataclasses import replace

    return replace(Settings(), audit_path=tmp_path / "audit.jsonl")


async def _call(settings, name, args, in_process=False):
    async with open_tools(settings, in_process=in_process) as tools:
        tool = {t.name: t for t in tools}[name]
        return await tool.ainvoke(args)


def test_server_lists_six_tools_with_expected_names(settings):
    async def go():
        async with open_tools(settings) as tools:
            return {t.name: t for t in tools}

    tools = asyncio.run(go())
    assert set(tools) == NAMES
    assert all(t.description.strip() for t in tools.values())
    assert set(tools["issue_refund"].args) == {"customer_id", "ticket_id", "amount", "reason", "idempotency_key"}
    assert set(tools["search_kb"].args) == {"query"}


def test_get_account_over_mcp_returns_structured_result(settings):
    raw = asyncio.run(_call(settings, "get_account", {"customer_id": "CUST-1001"}))
    result = as_tool_result(raw)
    assert result.ok is True
    assert result.data["customer_id"] == "CUST-1001"


def test_failure_flag_reaches_server_process(settings, monkeypatch):
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")
    result = as_tool_result(asyncio.run(_call(settings, "get_account", {"customer_id": "CUST-1001"})))
    assert result.ok is False
    assert result.error == "simulated_failure"
    assert result.retryable is True


def test_audit_and_mock_overrides_reach_server_process(settings, tmp_path):
    AuditLog(settings.audit_path).append("ticket_started", "TCK-9001", customer_id="CUST-1001")
    args = {"ticket_id": "TCK-9001", "text": "hello", "idempotency_key": "k1"}
    result = as_tool_result(asyncio.run(_call(settings, "send_reply", args)))
    assert result.ok is True and result.data["duplicate"] is False
    events = AuditLog(settings.audit_path).read()
    assert [e["type"] for e in events] == ["ticket_started", "write_executed"]


def test_in_process_switch_returns_same_tool_names(settings):
    async def go(in_process):
        async with open_tools(settings, in_process=in_process) as tools:
            return {t.name: (t.description, set(t.args)) for t in tools}

    mcp_tools = asyncio.run(go(False))
    local = asyncio.run(go(True))
    assert set(local) == NAMES == set(mcp_tools)
    for name in NAMES:
        assert local[name][1] == mcp_tools[name][1]
        assert local[name][0] == mcp_tools[name][0]


def test_in_process_uses_given_toolbox(settings):
    class FakeRetriever:
        def retrieve(self, query, mode="hybrid_rerank"):
            return SimpleNamespace(chunks=[SimpleNamespace(source_id="s1", text="t1", rerank_score=1.5)])

    box = ToolBox(settings, FakeRetriever(), AuditLog(settings.audit_path))

    async def go():
        async with open_tools(settings, in_process=True, toolbox=box) as tools:
            t = {x.name: x for x in tools}["search_kb"]
            return await t.ainvoke({"query": "refund policy"})

    raw = asyncio.run(go())
    assert isinstance(raw, dict)
    assert raw["ok"] is True and raw["data"]["best_rerank"] == 1.5


def test_tool_error_is_structured_not_exception(settings):
    for in_process in (False, True):
        raw = asyncio.run(_call(settings, "get_account", {"customer_id": "NOPE"}, in_process=in_process))
        result = as_tool_result(raw)
        assert result.ok is False
        assert result.error == "not_found"
    # a write without a known ticket also comes back structured
    raw = asyncio.run(_call(settings, "send_reply", {"ticket_id": "T", "text": "x", "idempotency_key": "k"}))
    assert as_tool_result(raw).error == "not_found"


def test_search_kb_blank_query_is_structured_over_mcp(settings):
    # blank query is rejected before the retriever is built, so this stays offline
    result = as_tool_result(asyncio.run(_call(settings, "search_kb", {"query": "  "})))
    assert result.ok is False and result.error == "blank_query"


@pytest.mark.live
def test_search_kb_over_mcp_uses_real_index(settings):
    result = as_tool_result(asyncio.run(_call(settings, "search_kb", {"query": "How do I reset my password?"})))
    assert result.ok is True
    assert result.data["passages"]


# ---- as_tool_result ----
def test_as_tool_result_accepts_each_shape():
    tr = ToolResult(ok=True, data={"a": 1})
    d = tr.model_dump()
    assert as_tool_result(tr) == tr
    assert as_tool_result(d) == tr
    assert as_tool_result(json.dumps(d)) == tr
    assert as_tool_result([{"type": "text", "text": json.dumps(d)}]) == tr
    assert as_tool_result([SimpleNamespace(text=json.dumps(d))]) == tr
    assert as_tool_result([{"type": "text", "text": json.dumps(d)[:10]}, {"type": "text", "text": json.dumps(d)[10:]}]) == tr


@pytest.mark.parametrize("raw", [None, "", "not json", "[1, 2]", {"foo": 1}, [], [{"type": "image"}], 42, {"ok": "maybe"}])
def test_as_tool_result_malformed_never_raises(raw):
    r = as_tool_result(raw)
    assert r.ok is False and r.error == "malformed_tool_output" and r.retryable is True


def test_mock_dir_override_reaches_server_process(settings, tmp_path):
    from dataclasses import replace

    mock = tmp_path / "mock"
    mock.mkdir()
    (mock / "accounts.json").write_text(
        json.dumps({"CUST-TMP-1": {"customer_id": "CUST-TMP-1", "name": "Temp Person", "plan": "Test"}}), encoding="utf-8"
    )
    (mock / "tickets.json").write_text("{}", encoding="utf-8")
    custom = replace(settings, mock_dir=mock)
    found = as_tool_result(asyncio.run(_call(custom, "get_account", {"customer_id": "CUST-TMP-1"})))
    assert found.ok is True and found.data["name"] == "Temp Person"
    # a customer from the repo data is unknown in the temporary directory
    other = as_tool_result(asyncio.run(_call(custom, "get_account", {"customer_id": "CUST-1001"})))
    assert other.ok is False and other.error == "not_found"


def test_in_process_without_toolbox_uses_given_settings(settings):
    AuditLog(settings.audit_path).append("ticket_started", "TCK-9001", customer_id="CUST-1001")

    async def go():
        async with open_tools(settings, in_process=True) as tools:
            t = {x.name: x for x in tools}["send_reply"]
            return await t.ainvoke({"ticket_id": "TCK-9001", "text": "hi", "idempotency_key": "k-inproc"})

    raw = asyncio.run(go())
    assert raw["ok"] is True
    events = AuditLog(settings.audit_path).read()
    assert [e["type"] for e in events] == ["ticket_started", "write_executed"]


def test_lazy_retriever_builds_once_under_concurrent_first_calls(monkeypatch):
    """N4: FastMCP runs sync tools in a thread pool; a ticket's first search during the warm-up must not build a
    second retriever."""
    import threading
    import time

    from mcp_server import server
    from supportsage_agent.retrieval import retriever as retriever_module

    builds = []

    class Built:
        def retrieve(self, query, mode="hybrid_rerank"):
            return query

    def slow_build(settings):
        builds.append(1)
        time.sleep(0.3)  # long enough for the second thread to arrive while the first is building
        return Built()

    monkeypatch.setattr(retriever_module, "build_retriever", slow_build)
    lazy = server.LazyRetriever(Settings())
    gate = threading.Barrier(2, timeout=10)
    out = []

    def call():
        gate.wait()
        out.append(lazy.retrieve("q"))

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert out == ["q", "q"] and len(builds) == 1
