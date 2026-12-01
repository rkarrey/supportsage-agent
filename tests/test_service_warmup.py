"""R18 fix B: a best-effort warm-up search after the service is ready, so the first ticket's search_kb does not pay
for building the retriever and loading the reranker. It writes no audit events and close() cancels it."""

import threading
import time

from supportsage_agent.audit import AuditLog
from supportsage_agent.service import WARMUP_QUERY, AgentService
from supportsage_agent.toolbox import ToolBox
from tests.fakes import ScriptedChatModel, StubRetriever, make_settings


class CountingToolBox(ToolBox):
    def __init__(self, *a, gate: threading.Event | None = None, **kw):
        super().__init__(*a, **kw)
        self.queries: list[str] = []
        self.entered = threading.Event()
        self.gate = gate

    def search_kb(self, query: str):
        self.queries.append(query)
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(20)
        return super().search_kb(query)


def wait_for(predicate, limit=20.0):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_warmup_runs_once_after_start_and_writes_no_audit_events(tmp_path):
    settings = make_settings(tmp_path)
    box = CountingToolBox(settings, StubRetriever([[1.0]]), AuditLog(settings.audit_path))
    svc = AgentService(settings, in_process=True, toolbox=box, model=ScriptedChatModel([]), warmup=True)
    try:
        assert wait_for(lambda: svc.warmup_state == "done")
        assert box.queries == [WARMUP_QUERY]
    finally:
        svc.close()
    assert AuditLog(settings.audit_path).read() == []


def test_close_cancels_a_slow_warmup_cleanly(tmp_path):
    settings = make_settings(tmp_path)
    gate = threading.Event()
    box = CountingToolBox(settings, StubRetriever([[1.0]]), AuditLog(settings.audit_path), gate=gate)
    svc = AgentService(settings, in_process=True, toolbox=box, model=ScriptedChatModel([]), warmup=True,
                       close_timeout_s=2.0)
    try:
        assert box.entered.wait(20)
        started = time.monotonic()
        svc.close()
        assert time.monotonic() - started < 10
        assert svc.warmup_state == "cancelled"
    finally:
        gate.set()  # let the tool's executor thread return so the loop can shut down
        svc._thread.join(20)
    assert not svc._thread.is_alive()
    assert AuditLog(settings.audit_path).read() == []


def test_warmup_is_off_by_default_in_process(tmp_path):
    settings = make_settings(tmp_path)
    box = CountingToolBox(settings, StubRetriever(), AuditLog(settings.audit_path))
    svc = AgentService(settings, in_process=True, toolbox=box, model=ScriptedChatModel([]))
    try:
        assert svc.warmup_state == "off"
    finally:
        svc.close()
    assert box.queries == []


class FailingSearchToolBox(ToolBox):
    def search_kb(self, query: str):
        from supportsage_agent.results import ToolResult

        return ToolResult(ok=False, error="index_missing", retryable=False)


def test_warmup_reports_a_failed_search_result_as_failed(tmp_path):
    settings = make_settings(tmp_path)
    box = FailingSearchToolBox(settings, StubRetriever(), AuditLog(settings.audit_path))
    svc = AgentService(settings, in_process=True, toolbox=box, model=ScriptedChatModel([]), warmup=True)
    try:
        assert wait_for(lambda: svc.warmup_state not in ("pending", "running"))
        assert svc.warmup_state == "failed: index_missing"
    finally:
        svc.close()
