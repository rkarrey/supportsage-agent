"""AgentService (Task 14, ruling R17): the sync facade over the agent graph used by the Streamlit pages.

Offline: a scripted fake model, a stub retriever, in-process tools and SQLite files in tmp_path. One test starts the
real MCP server child process (no network: it only reads mock account data).
"""

import json
import re
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from supportsage_agent.agent import Decision
from supportsage_agent.audit import AuditLog
from supportsage_agent.control import ControlFlags
from supportsage_agent.memory import CustomerMemory
from supportsage_agent import service as service_module
from supportsage_agent.service import AgentService
from tests.approval_harness import events_of, reply, search
from tests.fakes import ScriptedChatModel, StubRetriever, ai, make_settings, tool_call

NO_FACTS = {"facts": []}
CUSTOMER = "CUST-1001"
TEXT = "I was charged twice this month. Can you help?"
GOOD = [1.5, -0.5]


@contextmanager
def service(tmp_path, script=(), batches=(GOOD,), structured=None, **kw):
    svc = AgentService(
        make_settings(tmp_path),
        in_process=True,
        model=ScriptedChatModel(list(script), [NO_FACTS] * 4 if structured is None else structured),
        retriever=StubRetriever([list(b) for b in batches]),
        **kw,
    )
    try:
        yield svc
    finally:
        svc.close()


def events(tmp_path):
    return AuditLog(make_settings(tmp_path).audit_path).read()


def approve(card: dict) -> Decision:
    return Decision(approval_id=card["approval_id"], action="approve")


def test_start_ticket_to_approval_card_then_approve_resolves(tmp_path):
    with service(tmp_path, [ai(search()), ai(reply())]) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
        assert result.status == "awaiting_approval"
        assert re.fullmatch(r"TCK-[0-9A-F]{8}", result.ticket_id)
        assert result.pending["tool"] == "send_reply" and result.pending["tier"] == 2
        done = svc.decide(result.ticket_id, approve(result.pending))
        assert done.status == "resolved" and done.ticket_id == result.ticket_id
        assert svc.get_ticket(result.ticket_id).status == "resolved"
        info = svc.run_info(result.ticket_id)
        assert [w["tool"] for w in info["writes"]] == ["send_reply"]
        assert info["finish"]["disposition"] == "resolved"
    evs = events(tmp_path)
    assert len(events_of(evs, "write_executed")) == 1
    assert len(events_of(evs, "ticket_finished")) == 1


def test_run_info_lists_a_create_ticket_write_logged_under_the_new_ticket_id(tmp_path):
    script = [ai(tool_call("create_ticket", "w1", summary="Investigate the double charge", priority="high")),
              ai(text="I opened a follow-up ticket.")]
    with service(tmp_path, script) as svc:
        card = svc.start_ticket(CUSTOMER, TEXT)
        done = svc.decide(card.ticket_id, approve(card.pending))
        assert done.status == "resolved"
        writes = svc.run_info(card.ticket_id)["writes"]
    assert writes == [{"tool": "create_ticket", "args": {"summary": "Investigate the double charge", "priority": "high"}}]
    executed = events_of(events(tmp_path), "write_executed")
    assert len(executed) == 1 and executed[0]["ticket_id"] != card.ticket_id


def test_reject_returns_to_the_agent_with_a_new_card(tmp_path):
    script = [ai(search()), ai(reply()), ai(reply("w2", text="A better draft."))]
    with service(tmp_path, script) as svc:
        first = svc.start_ticket(CUSTOMER, TEXT)
        decision = Decision(approval_id=first.pending["approval_id"], action="reject", feedback="Too vague")
        second = svc.decide(first.ticket_id, decision)
        assert second.status == "awaiting_approval"
        assert second.pending["approval_id"] != first.pending["approval_id"]
        assert second.pending["args"] == {"text": "A better draft."}
        rejected = [m for m in second.messages if isinstance(m, ToolMessage) and m.tool_call_id == "w1"]
        assert "Too vague" in rejected[0].content
    assert not events_of(events(tmp_path), "write_executed")


def test_two_tickets_in_a_row_each_resolve(tmp_path):
    script = [ai(search()), ai(reply()), ai(search("s2")), ai(reply("w2"))]
    with service(tmp_path, script, batches=(GOOD, GOOD)) as svc:
        a = svc.start_ticket(CUSTOMER, TEXT)
        assert svc.decide(a.ticket_id, approve(a.pending)).status == "resolved"
        b = svc.start_ticket("CUST-1003", "How do I export my data?")
        assert b.ticket_id != a.ticket_id
        assert svc.decide(b.ticket_id, approve(b.pending)).status == "resolved"
    finished = events_of(events(tmp_path), "ticket_finished")
    assert {e["ticket_id"] for e in finished} == {a.ticket_id, b.ticket_id}


def test_reused_ticket_id_is_refused_for_finished_pending_and_logged_tickets(tmp_path):
    script = [ai(search()), ai(reply()), ai(search("s2")), ai(reply("w2"))]
    with service(tmp_path, script, batches=(GOOD, GOOD)) as svc:
        done = svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-0001")
        svc.decide("TCK-0001", approve(done.pending))
        with pytest.raises(ValueError, match="already"):
            svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-0001")
        pending = svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-0002")
        with pytest.raises(ValueError, match="already"):
            svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-0002")
        assert svc.get_ticket("TCK-0002").pending["approval_id"] == pending.pending["approval_id"]
        # A ticket id seen only in the audit log (for example a run on another thread id) is refused too.
        AuditLog(make_settings(tmp_path).audit_path).append("ticket_started", "TCK-0003", customer_id=CUSTOMER)
        with pytest.raises(ValueError, match="already"):
            svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-0003")
    started = [e["ticket_id"] for e in events_of(events(tmp_path), "ticket_started")]
    assert started == ["TCK-0001", "TCK-0002", "TCK-0003"]


@pytest.mark.parametrize(
    "customer, text, ticket_id",
    [("", TEXT, None), ("   ", TEXT, None), (CUSTOMER, "", None), (CUSTOMER, "  \n ", None), (CUSTOMER, TEXT, "  ")],
)
def test_blank_inputs_are_refused_before_anything_runs(tmp_path, customer, text, ticket_id):
    with service(tmp_path) as svc:
        with pytest.raises(ValueError):
            svc.start_ticket(customer, text, ticket_id=ticket_id)
    assert events(tmp_path) == []


def test_unknown_customer_is_let_through_and_escalates(tmp_path):
    script = [ai(tool_call("get_account", "r1", customer_id="CUST-9999"))]
    with service(tmp_path, script) as svc:
        result = svc.start_ticket("CUST-9999", "Where is my invoice?")
    assert result.status == "escalated"
    assert result.packet.reason == "customer not found"


def test_wrong_approval_id_raises_and_the_card_stays_pending(tmp_path):
    with service(tmp_path, [ai(search()), ai(reply())]) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
        with pytest.raises(ValueError, match="different or already-decided"):
            svc.decide(result.ticket_id, Decision(approval_id="not-this-card", action="approve"))
        again = svc.get_ticket(result.ticket_id)
        assert again.status == "awaiting_approval"
        assert again.pending["approval_id"] == result.pending["approval_id"]
    assert not events_of(events(tmp_path), "write_executed")


def test_restart_restores_the_pending_card_and_approves_it_once(tmp_path):
    with service(tmp_path, [ai(search()), ai(reply())]) as svc:
        first = svc.start_ticket(CUSTOMER, TEXT)
    with service(tmp_path, batches=()) as svc:
        restored = svc.get_ticket(first.ticket_id)
        assert restored.status == "awaiting_approval" and restored.ticket_id == first.ticket_id
        assert restored.pending == first.pending
        assert svc.list_pending() == [
            {"ticket_id": first.ticket_id, "customer_id": CUSTOMER, "tool": "send_reply", "tier": 2}
        ]
        assert svc.decide(first.ticket_id, approve(restored.pending)).status == "resolved"
        assert svc.list_pending() == []
        assert svc.get_ticket("TCK-NOPE") is None
    assert len(events_of(events(tmp_path), "write_executed")) == 1


def _escalate_weak_evidence(tmp_path):
    with service(tmp_path, [ai(search()), ai(reply())], batches=([-5.0],)) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
    assert result.status == "escalated" and result.packet.low_confidence is True
    return result


def test_record_outcome_after_restart_saves_event_and_memory_fact_once(tmp_path):
    escalated = _escalate_weak_evidence(tmp_path)
    with service(tmp_path, batches=()) as svc:
        with pytest.raises(ValueError, match="unknown outcome"):
            svc.record_outcome(escalated.ticket_id, "maybe")
        packet = svc.record_outcome(escalated.ticket_id, "guess_right", "the draft was fine")
        assert packet.outcome == {"value": "guess_right", "note": "the draft was fine"}
        assert packet.ticket_id == escalated.ticket_id
        with pytest.raises(ValueError, match="already recorded"):
            svc.record_outcome(escalated.ticket_id, "guess_wrong")
        assert svc.get_ticket(escalated.ticket_id).packet.outcome["value"] == "guess_right"
    outcomes = events_of(events(tmp_path), "outcome")
    assert [(e["ticket_id"], e["value"]) for e in outcomes] == [(escalated.ticket_id, "guess_right")]
    memory = CustomerMemory(make_settings(tmp_path).memory_db)
    assert "escalation_outcome: escalation outcome: guess_right" in memory.recall(CUSTOMER)


def test_record_outcome_refuses_tickets_that_are_not_escalated(tmp_path):
    with service(tmp_path, [ai(search()), ai(reply())]) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
        with pytest.raises(ValueError, match="not escalated"):
            svc.record_outcome(result.ticket_id, "reassigned")
        with pytest.raises(ValueError, match="not escalated"):
            svc.record_outcome("TCK-NOPE", "reassigned")


def test_reconcile_records_a_missing_finish_once(tmp_path, monkeypatch):
    with service(tmp_path, [ai(search()), ai(reply())]) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
        svc.decide(result.ticket_id, approve(result.pending))
    path = make_settings(tmp_path).audit_path
    kept = [line for line in path.read_text(encoding="utf-8").splitlines() if '"ticket_finished"' not in line]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    # Reconciling "an hour later": the finish time must come from the checkpoint, not from the clock.
    monkeypatch.setattr(service_module, "time", SimpleNamespace(time=lambda: time.time() + 3600))
    with service(tmp_path, batches=()) as svc:
        assert svc.reconciled_at_start == 1
        assert svc.reconcile_finishes() == 0
    with service(tmp_path, batches=()) as svc:
        assert svc.reconciled_at_start == 0
    finished = events_of(events(tmp_path), "ticket_finished")
    assert len(finished) == 1 and finished[0]["disposition"] == "resolved"
    assert finished[0]["total_seconds"] < 60  # the checkpoint time, not the reconcile time far later


def test_pause_refuses_approve_but_allows_reject(tmp_path):
    script = [ai(search()), ai(reply()), ai(reply("w2", text="Second try."))]
    with service(tmp_path, script) as svc:
        result = svc.start_ticket(CUSTOMER, TEXT)
        svc.pause(True)
        assert svc.is_paused() is True
        assert ControlFlags(make_settings(tmp_path).state_db).is_paused() is True
        with pytest.raises(ValueError, match="pause"):
            svc.decide(result.ticket_id, approve(result.pending))
        assert svc.get_ticket(result.ticket_id).status == "awaiting_approval"
        rejected = svc.decide(result.ticket_id, Decision(approval_id=result.pending["approval_id"], action="reject"))
        assert rejected.status == "escalated"
        assert rejected.packet.reason == "supervisor pause is on"
        svc.pause(False)
        assert svc.is_paused() is False
    assert not events_of(events(tmp_path), "write_executed")


def test_close_is_idempotent_and_later_calls_raise(tmp_path):
    svc = AgentService(make_settings(tmp_path), in_process=True, model=ScriptedChatModel([]), retriever=StubRetriever())
    thread = svc._thread
    svc.close()
    svc.close()
    assert not thread.is_alive()
    for call in (
        lambda: svc.start_ticket(CUSTOMER, TEXT),
        lambda: svc.decide("TCK-1", Decision(approval_id="x", action="approve")),
        lambda: svc.get_ticket("TCK-1"),
        svc.list_pending,
        lambda: svc.record_outcome("TCK-1", "reassigned"),
        svc.reconcile_finishes,
        lambda: svc.pause(True),
        svc.is_paused,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            call()


class PolicyModel(BaseChatModel):
    """Answers from the conversation, not from a script, so concurrent tickets cannot take each other's turns.
    The first call of each ticket waits at the barrier: both tickets are in a model call at the same time."""

    barrier: Any = None

    @property
    def _llm_type(self) -> str:
        return "policy"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if not any(isinstance(m, ToolMessage) for m in messages):
            if self.barrier is not None:
                self.barrier.wait()
            msg = AIMessage(content="", tool_calls=[tool_call("search_kb", "s1", query="duplicate charge")])
        else:
            msg = AIMessage(content="", tool_calls=[tool_call("send_reply", "w1", text="We will fix the charge.")])
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        return RunnableLambda(lambda _: NO_FACTS)


def test_two_threads_start_tickets_concurrently(tmp_path):
    model = PolicyModel(barrier=threading.Barrier(2, timeout=20))
    svc = AgentService(make_settings(tmp_path), in_process=True, model=model, retriever=StubRetriever([GOOD, GOOD]))
    results: dict[int, Any] = {}

    def worker(i: int) -> None:
        try:
            results[i] = svc.start_ticket(CUSTOMER, f"{TEXT} ({i})")
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            results[i] = exc

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads)
        assert all(r.status == "awaiting_approval" for r in results.values()), results
        ids = {r.ticket_id for r in results.values()}
        assert len(ids) == 2
        assert {p["ticket_id"] for p in svc.list_pending()} == ids
    finally:
        svc.close()


def test_two_threads_starting_the_same_ticket_id_run_it_once(tmp_path):
    svc = AgentService(make_settings(tmp_path), in_process=True, model=PolicyModel(), retriever=StubRetriever([GOOD]))
    gate = threading.Barrier(2, timeout=20)
    results: dict[int, Any] = {}

    def worker(i: int) -> None:
        gate.wait()
        try:
            results[i] = svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-SAME")
        except ValueError as exc:
            results[i] = exc

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not any(t.is_alive() for t in threads)
        outcomes = sorted(type(r).__name__ for r in results.values())
        assert outcomes == ["AgentResult", "ValueError"], results
    finally:
        svc.close()
    assert len(events_of(events(tmp_path), "ticket_started")) == 1


def test_service_over_mcp_runs_a_ticket_and_closes(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", raising=False)
    script = [ai(tool_call("get_account", "r1")), ai(reply())]
    svc = AgentService(make_settings(tmp_path), model=ScriptedChatModel(script, [NO_FACTS]))
    try:
        result = svc.start_ticket(CUSTOMER, TEXT)
    finally:
        svc.close()
    assert result.status == "escalated"  # a reply with no search has no evidence
    assert result.packet.customer["name"] == "Maya Okafor"  # read over MCP
    assert json.loads(json.dumps(result.packet.model_dump()))  # serializable for the UI
