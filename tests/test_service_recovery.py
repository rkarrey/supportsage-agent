"""AgentService round 1 (Task 14 fix): page-generated ticket ids, the awaiting-outcome list, and runs that stop
without an approval card or a final status (timed out, or cancelled by close) are escalated, never left orphaned."""

import concurrent.futures
import re
import threading
from typing import Any

import pytest

from supportsage_agent.audit import AuditLog
from supportsage_agent.service import INTERRUPTED_REASON, AgentService
from tests.approval_harness import events_of, reply, search
from tests.fakes import PolicyModel, ScriptedChatModel, StubRetriever, ai, make_settings

CUSTOMER = "CUST-1001"
TEXT = "I was charged twice this month. Can you help?"
GOOD = [1.5, -0.5]
NO_FACTS = {"facts": []}


def events(tmp_path):
    return AuditLog(make_settings(tmp_path).audit_path).read()


def scripted(tmp_path, script, batches=(GOOD,), **kw):
    return AgentService(make_settings(tmp_path), in_process=True, model=ScriptedChatModel(list(script), [NO_FACTS] * 4),
                        retriever=StubRetriever([list(b) for b in batches]), **kw)


def test_new_ticket_id_is_unique_and_accepted_by_start_ticket(tmp_path):
    svc = scripted(tmp_path, [ai(search()), ai(reply())])
    try:
        ids = {svc.new_ticket_id() for _ in range(50)}
        assert len(ids) == 50 and all(re.fullmatch(r"TCK-[0-9A-F]{8}", i) for i in ids)
        tid = svc.new_ticket_id()
        assert svc.start_ticket(CUSTOMER, TEXT, ticket_id=tid).ticket_id == tid
    finally:
        svc.close()


def test_awaiting_outcome_lists_escalated_tickets_until_an_outcome_is_recorded(tmp_path):
    svc = scripted(tmp_path, [ai(search()), ai(reply())], batches=([-5.0],))
    try:
        escalated = svc.start_ticket(CUSTOMER, TEXT)
        assert escalated.status == "escalated"
    finally:
        svc.close()
    svc = scripted(tmp_path, [], batches=())  # after a restart
    try:
        listed = svc.list_awaiting_outcome()
        assert listed == [{"ticket_id": escalated.ticket_id, "customer_id": CUSTOMER, "reason": escalated.packet.reason}]
        svc.record_outcome(escalated.ticket_id, "reassigned")
        assert svc.list_awaiting_outcome() == []
    finally:
        svc.close()


def test_timed_out_start_is_escalated_as_an_interrupted_run(tmp_path):
    model = PolicyModel(entered=threading.Event(), gate=threading.Event())
    svc = AgentService(make_settings(tmp_path), in_process=True, model=model, retriever=StubRetriever([GOOD]),
                       call_timeout_s=1.0)
    try:
        tid = svc.new_ticket_id()
        with pytest.raises(TimeoutError, match="escalated"):
            svc.start_ticket(CUSTOMER, TEXT, ticket_id=tid)
        result = svc.get_ticket(tid)
        assert result.status == "escalated" and result.packet.reason == INTERRUPTED_REASON
        assert svc.list_awaiting_outcome()[0]["ticket_id"] == tid
    finally:
        model.gate.set()
        svc.close()
    evs = events(tmp_path)
    assert len(events_of(evs, "escalation")) == 1
    finished = events_of(evs, "ticket_finished")
    assert len(finished) == 1 and finished[0]["disposition"] == "escalated"


def test_run_cancelled_by_close_is_escalated_at_the_next_start_and_a_running_one_is_not_touched(tmp_path):
    settings = make_settings(tmp_path)
    model = PolicyModel(entered=threading.Event(), gate=threading.Event())
    svc = AgentService(settings, in_process=True, model=model, retriever=StubRetriever([GOOD]), close_timeout_s=0.5)
    outcome: dict[str, Any] = {}

    def worker():
        try:
            outcome["result"] = svc.start_ticket(CUSTOMER, TEXT, ticket_id="TCK-STALL")
        except BaseException as exc:  # noqa: BLE001 - checked below
            outcome["error"] = exc

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert model.entered.wait(20)
        assert svc.reconcile_finishes() == 0  # the run in flight is never touched
        assert svc.get_ticket("TCK-STALL") is None
        svc.close()
    finally:
        model.gate.set()
        t.join(20)
        svc._thread.join(20)
    assert isinstance(outcome.get("error"), concurrent.futures.CancelledError)
    assert not events_of(events(tmp_path), "escalation")

    svc = AgentService(settings, in_process=True, model=PolicyModel(), retriever=StubRetriever())
    try:
        assert svc.reconciled_at_start == 1
        result = svc.get_ticket("TCK-STALL")
        assert result.status == "escalated" and result.packet.reason == INTERRUPTED_REASON
        assert svc.reconcile_finishes() == 0
    finally:
        svc.close()
    evs = events(tmp_path)
    assert len(events_of(evs, "escalation")) == 1 and len(events_of(evs, "ticket_finished")) == 1


def test_a_held_run_completes_normally_after_a_reconcile(tmp_path):
    model = PolicyModel(entered=threading.Event(), gate=threading.Event())
    svc = AgentService(make_settings(tmp_path), in_process=True, model=model, retriever=StubRetriever([GOOD]))
    pool = concurrent.futures.ThreadPoolExecutor(1)
    try:
        fut = pool.submit(svc.start_ticket, CUSTOMER, TEXT, "TCK-HELD")
        assert model.entered.wait(20)
        assert svc.reconcile_finishes() == 0
        model.gate.set()
        assert fut.result(timeout=30).status == "awaiting_approval"
    finally:
        model.gate.set()
        pool.shutdown(wait=True)
        svc.close()
    assert not events_of(events(tmp_path), "escalation")
