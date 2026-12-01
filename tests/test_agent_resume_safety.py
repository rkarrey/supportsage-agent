"""Task 11: resume_ticket and run_ticket safety (validation before resuming, stored outcomes, thread reuse)."""

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from supportsage_agent.agent import Decision, resume_ticket, run_ticket
from supportsage_agent.toolbox import ToolBox
from tests.approval_harness import (
    APPROVE, THREAD, TICKET, assert_messages_valid, events_of, harness, reply, search, tool_message,
)
from tests.fakes import ai, tool_call


@pytest.mark.parametrize(
    "edited", [{"text": 123}, {}, {"text": "ok", "bogus": 1}], ids=["wrong-type", "missing-required", "unknown-arg"]
)
def test_invalid_edit_raises_and_thread_stays_awaiting(tmp_path, edited):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            before = await h.state()
            with pytest.raises(ValueError):
                await h.resume(Decision(action="edit", edited_args=edited))
            assert len(await h.interrupts()) == 1
            assert (await h.state())["messages"] == before["messages"]
            assert not events_of(h.events(), "write_executed")
            assert not events_of(h.events(), "approval")
            result = await h.resume(APPROVE)
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


@pytest.mark.parametrize(
    "decision",
    [Decision(action="edit"), Decision(action="approve", edited_args={"text": "x"})],
    ids=["edit-without-args", "approve-with-args"],
)
def test_malformed_decision_raises_before_resuming(tmp_path, decision):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            with pytest.raises(ValueError):
                await h.resume(decision)
            assert len(await h.interrupts()) == 1
            assert not events_of(h.events(), "write_executed")

    asyncio.run(go())


@pytest.mark.parametrize("raw", [{"action": "edit", "edited_args": {"text": 5}}, {"action": "launch"}, "yes"])
def test_bad_resume_value_bypassing_resume_ticket_executes_nothing_and_asks_again(tmp_path, raw):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            out = await h.graph.ainvoke(Command(resume=raw), {"configurable": {"thread_id": THREAD}})
            interrupts = await h.interrupts()
            assert len(interrupts) == 1 and interrupts[0].value["error"]
            assert "__interrupt__" in out
            assert not events_of(h.events(), "write_executed") and not events_of(h.events(), "approval")
            result = await h.resume(APPROVE)
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1
            assert_messages_valid(await h.state())

    asyncio.run(go())


def test_resume_unknown_thread_raises(tmp_path):
    async def go():
        async with harness(tmp_path, []) as h:
            with pytest.raises(ValueError):
                await resume_ticket(h.graph, "no-such-thread", APPROVE, h.env.settings)

    asyncio.run(go())


def test_run_ticket_on_existing_thread_raises_and_changes_nothing(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(reply("w9"))]) as h:
            await h.run()
            before = await h.state()
            started = len(events_of(h.events(), "ticket_started"))
            with pytest.raises(ValueError, match="thread already exists"):
                await h.run()
            after = await h.state()
            assert after["messages"] == before["messages"] and after["pending"] == before["pending"]
            assert len(events_of(h.events(), "ticket_started")) == started
            assert len(await h.interrupts()) == 1

    asyncio.run(go())


@pytest.mark.parametrize("action", ["approve", "edit", "reject"])
def test_every_tool_call_answered_once_after_each_decision(tmp_path, action):
    async def go():
        script = [ai(search()), ai(reply("w1"), tool_call("create_ticket", "w2", summary="s", priority="low")),
                  ai(text="Leaving this to a human.")]
        async with harness(tmp_path, script) as h:
            await h.run()
            edited = {"text": "Edited."} if action == "edit" else None
            await h.resume(Decision(action=action, edited_args=edited, feedback="no"))
            st = await h.state()
            assert_messages_valid(st)
            assert tool_message(st, "w1").status == ("error" if action == "reject" else "success")

    asyncio.run(go())


def test_run_ticket_logs_to_the_audit_given_to_build_agent(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            other = replace(h.env.settings, audit_path=tmp_path / "elsewhere" / "audit.jsonl")
            await run_ticket(h.graph, TICKET, THREAD, other)
            assert events_of(h.events(), "ticket_started")
            assert not other.audit_path.exists()

    asyncio.run(go())


# ---- at-most-once under concurrency, timeouts and crashes (fix round 1, ruling R12) ----


@pytest.mark.parametrize(
    "second", [Decision(action="reject", feedback="no"), APPROVE], ids=["approve-and-reject", "two-approves"]
)
def test_concurrent_resumes_apply_exactly_one_decision(tmp_path, second):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(text="Leaving it to a human.")]) as h:
            await h.run()
            a, b = await asyncio.gather(h.resume(APPROVE), h.resume(second))
            st = await h.state()
            approvals = events_of(h.events(), "approval")
            assert len(approvals) == 1
            executed = 1 if approvals[0]["action"] == "approve" else 0
            assert len(events_of(h.events(), "write_executed")) == executed
            assert len(st["executed_writes"]) == executed
            assert a.status == b.status == st["status"]
            assert st["status"] == ("resolved" if executed else "escalated")
            assert_messages_valid(st)

    asyncio.run(go())


class SlowFirstWrite(ToolBox):
    """The first write's side effect outlasts the write timeout; the retry arrives with the same key."""

    performed = 0

    def _perform(self, tool, ticket_id, args):
        type(self).performed += 1
        if type(self).performed == 1:
            time.sleep(0.3)


def test_write_retry_after_timeout_executes_once(tmp_path):
    SlowFirstWrite.performed = 0

    async def go():
        async with harness(
            tmp_path, [ai(search()), ai(reply())], toolbox_cls=SlowFirstWrite, settings_overrides={"timeout_write_s": 0.2}
        ) as h:
            await h.run()
            result = await h.resume(APPROVE)
            st = await h.state()
            assert len(events_of(h.events(), "write_executed")) == 1
            assert SlowFirstWrite.performed == 1
            trace = [t for t in st["tool_trace"] if t["name"] == "send_reply"][-1]
            assert trace["attempts"] == 2 and trace["ok"] is True
            assert st["executed_writes"][0]["duplicate"] is True  # the retry found the first attempt's write
            assert result.status == "resolved"
            assert_messages_valid(st)

    asyncio.run(go())


class Crash(BaseException):
    """A process dying mid-node: not an Exception, so no retry wrapper catches it."""


class CrashAfterWrite(ToolBox):
    def _write(self, *args, **kwargs):
        super()._write(*args, **kwargs)
        raise Crash("power cut after the write was recorded")


async def _crash_during_approval(tmp_path, db, script, decision=APPROVE):
    """Run to the pause, then crash inside the approval node right after the write executed. Returns the key."""
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        async with harness(tmp_path, script, checkpointer=saver, toolbox_cls=CrashAfterWrite) as h:
            await h.run()
            key = (await h.state())["pending"]["idempotency_key"]
            with pytest.raises(Crash):
                await h.resume(decision)
            assert len(events_of(h.events(), "write_executed")) == 1
            return key


@asynccontextmanager
async def _restarted(tmp_path, db, script):
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        async with harness(tmp_path, script, batches=(), checkpointer=saver) as h:
            assert len(await h.interrupts()) == 1  # the crashed decision was not committed
            yield h


def test_crash_after_write_then_same_decision_completes_once(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        key = await _crash_during_approval(tmp_path, db, [ai(search()), ai(reply())])
        async with _restarted(tmp_path, db, []) as h:
            result = await h.resume(APPROVE)
            st = await h.state()
            assert result.status == "resolved"
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["idempotency_key"] == key
            assert st["executed_writes"][0]["args"]["text"] == writes[0]["args"]["text"]
            assert_messages_valid(st)
            again = await h.resume(APPROVE)
            assert again.status == "resolved" and len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


def test_crash_after_refund_then_same_decision_still_saves_refund_fact(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(tool_call("issue_refund", "w1", amount=20.0, reason="dup"))])
        async with _restarted(tmp_path, db, [ai(text="Refund issued.")]) as h:
            assert (await h.resume(APPROVE)).status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1
            assert any(f.startswith("refund_issued: refund of $20.00") for f in h.env.memory.recall("CUST-1001"))

    asyncio.run(go())


def test_crash_after_write_then_different_edit_never_records_unrun_args(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(search()), ai(reply())])
        async with _restarted(tmp_path, db, [ai(text="I could not send it.")]) as h:
            result = await h.resume(Decision(action="edit", edited_args={"text": "A different reply."}))
            st = await h.state()
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["args"]["text"] == "We have refunded the duplicate charge."
            assert st["executed_writes"] == []
            msg = tool_message(st, "w1")
            assert msg.status == "error" and "idempotency_key_conflict" in msg.content
            assert st["failure"] == {"tool": "send_reply", "error": "idempotency_key_conflict"}
            assert result.status != "resolved"
            assert_messages_valid(st)

    asyncio.run(go())


def test_crash_after_write_then_reject_is_refused_and_thread_stays_resumable(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(search()), ai(reply())])
        async with _restarted(tmp_path, db, []) as h:
            with pytest.raises(ValueError, match="already executed"):
                await h.resume(Decision(action="reject", feedback="changed my mind"))
            assert len(await h.interrupts()) == 1
            assert (await h.resume(APPROVE)).status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())
