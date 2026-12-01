"""Task 12: tool and chat-model failures end in an escalation through `error_fallback`, never in a guess."""

import asyncio
import json
import threading
from contextlib import contextmanager

import pytest
from langchain_core.messages import HumanMessage

from supportsage_agent.agent import _GRAPH_NODES
from supportsage_agent.results import ToolResult
from supportsage_agent.toolbox import ToolBox
from tests.approval_harness import (
    SleepRecorder,
    TICKET,
    assert_messages_valid,
    events_of,
    harness,
    reply,
    search,
    tool_message,
)
from tests.fakes import ai, tool_call

FAKE_KEY = "s" + "k-fake-key-do-not-leak-0123456789"  # built at runtime so scripts/check_secrets.py stays clean


def _escalation(events):
    found = events_of(events, "escalation")
    assert len(found) == 1, found
    return found[0]


# ---- read failures ----


def test_tool_failure_after_retries_escalates_with_failure_in_packet(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")

    async def go():
        sleep = SleepRecorder()
        script = [ai(tool_call("get_account", "r1")), ai(text="Your account looks fine.")]
        async with harness(tmp_path, script, sleep=sleep) as h:
            result = await h.run()
            st = await h.state()
            assert sleep.sleeps == [1.0, 2.0]
            assert result.status == "escalated"
            assert len(h.model.calls) == 1  # the agent never answers "as if" the read had worked
            assert result.packet.reason == "get_account failed after retries: simulated_failure"
            assert result.packet.low_confidence is False
            assert any("get_account failed after retries: simulated_failure" in u for u in result.packet.unresolved)
            assert st["failure"] == {"tool": "get_account", "error": "simulated_failure"}
            fb = events_of(h.events(), "error_fallback")
            assert len(fb) == 1 and fb[0]["tool"] == "get_account" and fb[0]["error"] == "simulated_failure"
            esc = _escalation(h.events())
            assert esc["reason"] == result.packet.reason and esc["low_confidence"] is False
            assert_messages_valid(st)

    asyncio.run(go())


def test_dependent_write_not_proposed_after_get_account_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPPORTSAGE_FAIL_GET_ACCOUNT", "1")

    async def go():
        script = [
            ai(tool_call("get_account", "r1"), tool_call("issue_refund", "w1", amount=49.0, reason="duplicate")),
            ai(tool_call("issue_refund", "w2", amount=49.0, reason="duplicate")),
        ]
        async with harness(tmp_path, script) as h:
            result = await h.run()
            st = await h.state()
            assert result.status == "escalated" and result.pending is None
            assert await h.interrupts() == ()
            assert st["pending"] is None
            assert len(h.model.calls) == 1  # no later step can propose the write
            assert not events_of(h.events(), "approval") and not events_of(h.events(), "write_executed")
            msg = tool_message(st, "w1")
            assert msg.status == "error" and "Not run" in msg.content
            assert_messages_valid(st)

    asyncio.run(go())


def test_failed_search_counts_toward_cap_and_escalates(tmp_path):
    async def go():
        script = [ai(search("s1")), ai(search("s2", "other"))]
        async with harness(tmp_path, script, batches=[RuntimeError("index down")] * 3) as h:
            result = await h.run()
            st = await h.state()
            assert h.env.retriever.queries == ["duplicate charge refund"] * 3
            assert st["search_count"] == 1
            assert result.status == "escalated"
            assert result.packet.reason.startswith("search_kb failed after retries: ")
            assert len(h.model.calls) == 1

    asyncio.run(go())


@pytest.mark.parametrize("tool", ["get_account", "get_ticket_history"])
def test_unknown_customer_escalates_without_invented_data(tmp_path, tool):
    ticket = TICKET.model_copy(update={"customer_id": "CUST-9999"})

    async def go():
        script = [ai(tool_call(tool, "r1")), ai(tool_call("send_reply", "w1", text="Your Pro plan is active."))]
        async with harness(tmp_path, script, ticket=ticket) as h:
            result = await h.run()
            st = await h.state()
            assert result.status == "escalated"
            assert result.packet.reason == "customer not found"
            assert result.packet.customer == {"customer_id": "CUST-9999"}  # nothing invented
            assert st["account"] is None
            assert st["failure"] == {"tool": tool, "error": "not_found"}
            assert len(h.model.calls) == 1
            assert not events_of(h.events(), "approval")
            assert _escalation(h.events())["reason"] == "customer not found"

    asyncio.run(go())


def test_invalid_input_read_error_is_returned_to_agent_as_invalid_call(tmp_path):
    async def go():
        script = [ai(search("s1", query="   ")), ai(text="I cannot tell.")]
        async with harness(tmp_path, script) as h:
            result = await h.run()
            st = await h.state()
            assert st["invalid_calls"] == 1 and st["failure"] is None
            msg = tool_message(st, "s1")
            assert msg.status == "error" and "blank_query" in msg.content
            assert len(h.model.calls) == 2  # returned to the agent
            assert result.packet.reason == "agent could not answer from the retrieved passages"

    asyncio.run(go())


# ---- write failures ----


class MailDownToolBox(ToolBox):
    def send_reply(self, ticket_id, text, idempotency_key):
        return ToolResult(ok=False, error="mail_down", retryable=True)


def test_failed_write_is_not_reproposed_and_packet_says_not_executed(tmp_path):
    async def go():
        script = [ai(search()), ai(reply()), ai(reply("w2", "Trying again."))]
        async with harness(tmp_path, script, toolbox_cls=MailDownToolBox) as h:
            await h.run()
            result = await h.resume(await h.decide())
            st = await h.state()
            assert result.status == "escalated" and result.pending is None
            assert result.packet.reason == "send_reply failed after retries: mail_down"
            assert result.packet.low_confidence is False
            assert "write not executed: send_reply" in result.packet.unresolved
            assert st["blocked_writes"] == ["send_reply"]
            assert len(h.model.calls) == 2  # never asked again, so never re-proposed
            assert len(events_of(h.events(), "approval")) == 1
            assert not events_of(h.events(), "write_executed")
            assert_messages_valid(st)

    asyncio.run(go())


BLOCK_S = 30.0  # upper bound on a held attempt; every test opens its gate when it ends, so none waits this long
WRITE_TIMEOUT_S = 1.0  # generous: a step that must finish within one attempt has about a second to spare


@contextmanager
def gated(cls):
    """A fresh gate (threading.Event) that `cls` holds its attempts on. While it is shut, a held attempt cannot
    return, so it always times out. Use it inside the event loop: it opens on exit, before `asyncio.run` waits for
    the executor's tool threads."""
    cls.gate = threading.Event()
    cls.calls = 0
    try:
        yield cls
    finally:
        cls.gate.set()


class TimesOutNeverWrites(ToolBox):
    gate = threading.Event()

    def send_reply(self, ticket_id, text, idempotency_key):
        type(self).gate.wait(BLOCK_S)  # held until the test ends: every attempt times out
        return ToolResult(ok=False, error="never reached", retryable=True)


class TimesOutAfterWriting(ToolBox):
    gate = threading.Event()

    def send_reply(self, ticket_id, text, idempotency_key):
        result = super().send_reply(ticket_id, text, idempotency_key)
        type(self).gate.wait(BLOCK_S)  # the write is recorded, but the answer never arrives in time
        return result


def test_write_timeout_without_execution_says_outcome_unknown(tmp_path):
    async def go():
        with gated(TimesOutNeverWrites):  # opened before the loop closes, so no tool thread is waited on
            over = {"timeout_write_s": 0.05}  # the attempts are held, so a short timeout cannot be missed
            async with harness(tmp_path, [ai(search()), ai(reply())], toolbox_cls=TimesOutNeverWrites,
                               settings_overrides=over) as h:
                await h.run()
                result = await h.resume(await h.decide())
                assert result.status == "escalated"
                assert result.packet.reason == "send_reply failed after retries: timeout"
                notes = " ".join(result.packet.unresolved)
                assert "UNKNOWN" in notes and "may have executed" in notes
                assert "write not executed: send_reply" not in result.packet.unresolved

    asyncio.run(go())


def test_write_timeout_that_actually_executed_says_executed(tmp_path):
    async def go():
        with gated(TimesOutAfterWriting):  # opened before the loop closes, so no tool thread is waited on
            # the first attempt's write must be recorded within its timeout, so the timeout is generous
            over = {"timeout_write_s": WRITE_TIMEOUT_S}
            async with harness(tmp_path, [ai(search()), ai(reply())], toolbox_cls=TimesOutAfterWriting,
                               settings_overrides=over) as h:
                await h.run()
                result = await h.resume(await h.decide())
                st = await h.state()
                assert len(events_of(h.events(), "write_executed")) == 1
                assert result.status == "escalated"
                assert result.packet.reason == "send_reply failed after retries: timeout"
                notes = " ".join(result.packet.unresolved)
                assert "executed" in notes and "UNKNOWN" not in notes
                assert "write not executed: send_reply" not in result.packet.unresolved
                assert st["executed_writes"][0]["tool"] == "send_reply"

    asyncio.run(go())


class TimesOutThenUnavailable(ToolBox):
    """Attempt 1 is held until the test ends, so it times out (and may still be running); the retries answer
    `unavailable` at once."""

    calls = 0
    gate = threading.Event()

    def send_reply(self, ticket_id, text, idempotency_key):
        type(self).calls += 1
        if type(self).calls == 1:
            type(self).gate.wait(BLOCK_S)
        return ToolResult(ok=False, error="unavailable", retryable=True)


class WritesThenReportsError(ToolBox):
    """The write is recorded, but the answer is an error that is not a timeout."""

    def send_reply(self, ticket_id, text, idempotency_key):
        super().send_reply(ticket_id, text, idempotency_key)
        return ToolResult(ok=False, error="gateway_error", retryable=False)


def test_write_with_a_timeout_on_any_attempt_says_outcome_unknown(tmp_path):
    async def go():
        with gated(TimesOutThenUnavailable):  # opened before the loop closes, so no tool thread is waited on
            # the retries must answer within their timeout, so it is generous; attempt 1 is held and always times out
            async with harness(tmp_path, [ai(search()), ai(reply())], toolbox_cls=TimesOutThenUnavailable,
                               settings_overrides={"timeout_write_s": WRITE_TIMEOUT_S}) as h:
                await h.run()
                result = await h.resume(await h.decide())
                assert TimesOutThenUnavailable.calls == 3
                assert result.packet.reason == "send_reply failed after retries: unavailable"
                notes = " ".join(result.packet.unresolved)
                assert "UNKNOWN" in notes and "may have executed" in notes
                assert "write not executed: send_reply" not in result.packet.unresolved

    asyncio.run(go())


def test_failed_write_found_in_audit_log_says_executed_whatever_the_error(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())], toolbox_cls=WritesThenReportsError) as h:
            await h.run()
            result = await h.resume(await h.decide())
            assert result.packet.reason == "send_reply failed: gateway_error"
            notes = " ".join(result.packet.unresolved)
            assert "executed" in notes and "UNKNOWN" not in notes
            assert "write not executed: send_reply" not in result.packet.unresolved

    asyncio.run(go())


def test_failed_write_without_timeout_or_audit_event_says_not_executed(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())], toolbox_cls=MailDownToolBox) as h:
            await h.run()
            result = await h.resume(await h.decide())
            assert "write not executed: send_reply" in result.packet.unresolved
            assert "UNKNOWN" not in " ".join(result.packet.unresolved)

    asyncio.run(go())


# ---- internal errors never leave a thread stuck ----


class RecallFails:
    def __init__(self, real):
        self.real = real

    def recall(self, customer_id):
        raise OSError("memory db locked")

    def save(self, *a, **kw):
        return self.real.save(*a, **kw)


def test_unexpected_exception_in_a_node_escalates_instead_of_leaving_thread_stuck(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(text="unused")]) as h:
            _GRAPH_NODES[h.graph].memory = RecallFails(h.env.memory)
            result = await h.run()
            st = await h.state()
            assert result.status == "escalated" and st["status"] == "escalated"
            assert result.packet.reason == "internal error: OSError"
            assert len(events_of(h.events(), "escalation")) == 1
            assert (await h.resume(await h.decide())).status == "escalated"  # stored outcome, nothing re-runs
            assert h.model.calls == []

    asyncio.run(go())


def test_unexpected_exception_during_resume_escalates(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            nodes = _GRAPH_NODES[h.graph]

            async def broken(*a, **kw):
                raise KeyError("boom")

            nodes._run_write = broken
            result = await h.resume(await h.decide())
            assert result.status == "escalated" and result.packet.reason == "internal error: KeyError"
            assert await h.interrupts() == ()
            assert not events_of(h.events(), "write_executed")
            assert len(events_of(h.events(), "escalation")) == 1

    asyncio.run(go())


def test_failed_write_after_executed_write_escalates_not_resolves(tmp_path):
    """R11: an executed create_ticket, then a failed send_reply, then a plain reply must not resolve."""

    async def go():
        script = [
            ai(tool_call("create_ticket", "w1", summary="Follow up", priority="low")),
            ai(search()), ai(reply("w2")), ai(text="All done."),
        ]
        async with harness(tmp_path, script, toolbox_cls=MailDownToolBox) as h:
            await h.run()
            await h.resume(await h.decide())
            result = await h.resume(await h.decide())
            assert result.status == "escalated"
            st = await h.state()
            assert st["executed_writes"][0]["tool"] == "create_ticket"
            assert st["blocked_writes"] == ["send_reply"]
            assert len(events_of(h.events(), "escalation")) == 1

    asyncio.run(go())


def test_plain_reply_with_failure_in_state_escalates_not_resolves(tmp_path):
    """The R11 guard in the agent node itself: a failure recorded in state blocks resolution."""

    async def go():
        async with harness(tmp_path, [ai(text="All done.")] * 3) as h:
            nodes = _GRAPH_NODES[h.graph]
            base = {"messages": [HumanMessage("ticket")], "memories": [],
                    "executed_writes": [{"tool": "create_ticket", "ok": True}]}
            for extra in ({"blocked_writes": ["send_reply"]}, {"failure": {"tool": "send_reply", "error": "x"}}):
                upd = await nodes.agent({**base, **extra})
                assert upd.get("status") != "resolved"
                assert upd["escalation"]["low_confidence"] is False
            assert (await nodes.agent(base))["status"] == "resolved"

    asyncio.run(go())


# ---- chat-model failures ----


def test_chat_model_failure_retried_then_escalates_without_leaking_key(tmp_path):
    async def go():
        sleep = SleepRecorder()
        boom = [RuntimeError(f"401 bad key {FAKE_KEY}; headers: Authorization: Bearer {FAKE_KEY}")] * 3
        async with harness(tmp_path, boom, sleep=sleep, settings_overrides={"api_key": FAKE_KEY}) as h:
            result = await h.run()
            st = await h.state()
            assert sleep.sleeps == [1.0, 2.0]
            assert len(h.model.calls) == 3
            assert result.status == "escalated"
            assert result.packet.reason == "chat model unavailable: RuntimeError"
            assert st["failure"]["tool"] == "chat_model"
            assert FAKE_KEY not in json.dumps(st["failure"])
            assert FAKE_KEY not in h.env.settings.audit_path.read_text(encoding="utf-8")
            assert FAKE_KEY not in result.packet.model_dump_json()
            assert FAKE_KEY not in json.dumps([m.content for m in st["messages"]])
            assert h.model.structured_calls == []  # the model is down: no memory extraction call
            assert len(events_of(h.events(), "escalation")) == 1

    asyncio.run(go())


def test_chat_model_recovers_within_retries(tmp_path):
    async def go():
        sleep = SleepRecorder()
        script = [TimeoutError("slow"), ai(text="Not sure.")]
        async with harness(tmp_path, script, sleep=sleep) as h:
            result = await h.run()
            assert sleep.sleeps == [1.0]
            assert result.packet.reason == "agent could not answer from the retrieved passages"

    asyncio.run(go())


class LeakyAccountToolBox(ToolBox):
    def get_account(self, customer_id):
        raise RuntimeError(f"401 bad key {FAKE_KEY}; headers: Authorization: Bearer {FAKE_KEY}")


def test_tool_error_text_is_redacted_before_audit_state_and_packet(tmp_path):
    async def go():
        script = [ai(tool_call("get_account", "r1")), ai(text="unused")]
        async with harness(tmp_path, script, toolbox_cls=LeakyAccountToolBox, sleep=SleepRecorder(),
                           settings_overrides={"api_key": FAKE_KEY}) as h:
            result = await h.run()
            st = await h.state()
            assert result.status == "escalated"
            assert FAKE_KEY not in h.env.settings.audit_path.read_text(encoding="utf-8")
            assert FAKE_KEY not in json.dumps(st["failure"]) and FAKE_KEY not in json.dumps(st["tool_trace"])
            assert FAKE_KEY not in result.packet.model_dump_json()
            assert FAKE_KEY not in json.dumps([m.content for m in st["messages"]])

    asyncio.run(go())
