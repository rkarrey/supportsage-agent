"""Task 11: resume_ticket and run_ticket safety (validation before resuming, stored outcomes, thread reuse)."""

import asyncio
import threading
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from pydantic import ValidationError
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from supportsage_agent.agent import Decision, resume_ticket, run_ticket
from supportsage_agent.toolbox import ToolBox
from tests.approval_harness import (
    THREAD, TICKET, assert_messages_valid, events_of, harness, reply, search, tool_message,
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
                await h.resume(await h.decide(action="edit", edited_args=edited))
            assert len(await h.interrupts()) == 1
            assert (await h.state())["messages"] == before["messages"]
            assert not events_of(h.events(), "write_executed")
            assert not events_of(h.events(), "approval")
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


@pytest.mark.parametrize(
    "decision",
    [{"action": "edit"}, {"action": "approve", "edited_args": {"text": "x"}}],
    ids=["edit-without-args", "approve-with-args"],
)
def test_malformed_decision_raises_before_resuming(tmp_path, decision):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            with pytest.raises(ValueError):
                await h.resume(await h.decide(**decision))
            assert len(await h.interrupts()) == 1
            assert not events_of(h.events(), "write_executed")

    asyncio.run(go())


@pytest.mark.parametrize(
    "raw",
    [{"action": "edit", "edited_args": {"text": 5}, "_own_card": True}, {"action": "launch", "_own_card": True}, "yes",
     {"action": "approve", "approval_id": "not-this-card", "edited_args": None, "feedback": ""}],
    ids=["invalid-edit", "unknown-action", "not-a-dict", "other-card"],
)
def test_bad_resume_value_bypassing_resume_ticket_executes_nothing_and_asks_again(tmp_path, raw):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            value = raw
            if isinstance(raw, dict) and raw.get("_own_card"):  # carry the card's own approval_id: fail for the intended reason
                card_id = (await h.interrupts())[0].value["approval_id"]
                value = {**{k: v for k, v in raw.items() if k != "_own_card"}, "approval_id": card_id}
            out = await h.graph.ainvoke(Command(resume=value), {"configurable": {"thread_id": THREAD}})
            interrupts = await h.interrupts()
            assert len(interrupts) == 1 and interrupts[0].value["error"]
            assert "__interrupt__" in out
            assert not events_of(h.events(), "write_executed") and not events_of(h.events(), "approval")
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1
            assert_messages_valid(await h.state())

    asyncio.run(go())


def test_resume_unknown_thread_raises(tmp_path):
    async def go():
        async with harness(tmp_path, []) as h:
            with pytest.raises(ValueError):
                await resume_ticket(h.graph, "no-such-thread", Decision(action="approve", approval_id="x"), h.env.settings)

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
                  ai(text="Leaving this to a human."), ai(text="Leaving this to a human.")]  # R18: one nudge
        async with harness(tmp_path, script) as h:
            await h.run()
            edited = {"text": "Edited."} if action == "edit" else None
            await h.resume(await h.decide(action=action, edited_args=edited, feedback="no"))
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
    "second", [{"action": "reject", "feedback": "no"}, {}], ids=["approve-and-reject", "two-approves"]
)
def test_concurrent_resumes_apply_exactly_one_decision(tmp_path, second):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(text="Leaving it to a human.")]) as h:
            await h.run()
            first, other = await h.decide(), await h.decide(**second)
            a, b = await asyncio.gather(h.resume(first), h.resume(other))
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
    """The first write's side effect outlasts the write timeout: it is held until the retry (same key) arrives,
    then finishes, so the retry finds it under the write lock. Deterministic: the first attempt cannot return
    before the retry starts, and the retry has the whole (generous) timeout to finish."""

    performed = 0
    entered = 0
    retry_started = threading.Event()

    def send_reply(self, ticket_id, text, idempotency_key):
        type(self).entered += 1
        if type(self).entered == 2:
            type(self).retry_started.set()  # the retry is here: let the first attempt finish its write
        return super().send_reply(ticket_id, text, idempotency_key)

    def _perform(self, tool, ticket_id, args):
        type(self).performed += 1
        if type(self).performed == 1:
            assert type(self).retry_started.wait(30.0), "the retry never started"


def test_write_retry_after_timeout_executes_once(tmp_path):
    SlowFirstWrite.performed = SlowFirstWrite.entered = 0
    SlowFirstWrite.retry_started = threading.Event()

    async def go():
        async with harness(
            tmp_path, [ai(search()), ai(reply())], toolbox_cls=SlowFirstWrite, settings_overrides={"timeout_write_s": 1.0}
        ) as h:
            await h.run()
            result = await h.resume(await h.decide())
            st = await h.state()
            assert SlowFirstWrite.entered == 2  # the first attempt timed out while held; the retry ran
            assert len(events_of(h.events(), "write_executed")) == 1
            assert SlowFirstWrite.performed == 1
            trace = [t for t in st["tool_trace"] if t["name"] == "send_reply"][-1]
            assert trace["attempts"] == 2 and trace["ok"] is True
            assert st["executed_writes"][0]["duplicate"] is True  # the retry found the first attempt's write
            assert result.status == "resolved"
            assert_messages_valid(st)

    try:
        asyncio.run(go())
    finally:
        SlowFirstWrite.retry_started.set()


class Crash(BaseException):
    """A process dying mid-node: not an Exception, so no retry wrapper catches it."""


class CrashAfterWrite(ToolBox):
    def _write(self, *args, **kwargs):
        super()._write(*args, **kwargs)
        raise Crash("power cut after the write was recorded")


async def _crash_during_approval(tmp_path, db, script):
    """Run to the pause, then crash inside the approval node right after the write executed. Returns the key."""
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        async with harness(tmp_path, script, checkpointer=saver, toolbox_cls=CrashAfterWrite) as h:
            await h.run()
            key = (await h.state())["pending"]["idempotency_key"]
            with pytest.raises(Crash):
                await h.resume(await h.decide())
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
            result = await h.resume(await h.decide())
            st = await h.state()
            assert result.status == "resolved"
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["idempotency_key"] == key
            assert st["executed_writes"][0]["args"]["text"] == writes[0]["args"]["text"]
            assert_messages_valid(st)
            again = await h.resume(await h.decide())
            assert again.status == "resolved" and len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


def test_crash_after_refund_then_same_decision_still_saves_refund_fact(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(tool_call("issue_refund", "w1", amount=20.0, reason="dup"))])
        async with _restarted(tmp_path, db, [ai(text="Refund issued.")]) as h:
            assert (await h.resume(await h.decide())).status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1
            assert any(f.startswith("refund_issued: refund of $20.00") for f in h.env.memory.recall("CUST-1001"))

    asyncio.run(go())


def test_crash_after_write_then_different_edit_never_records_unrun_args(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(search()), ai(reply())])
        async with _restarted(tmp_path, db, [ai(text="I could not send it.")]) as h:
            result = await h.resume(await h.decide(action="edit", edited_args={"text": "A different reply."}))
            st = await h.state()
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["args"]["text"] == "We have refunded the duplicate charge."
            # Task 12 fix round 1: the audit log shows the key executed (before the crash), so the record holds
            # exactly the arguments that ran, never the edited ones that did not.
            assert [w["args"]["text"] for w in st["executed_writes"]] == ["We have refunded the duplicate charge."]
            assert result.status == "escalated"
            assert any("executed" in u and "UNKNOWN" not in u for u in result.packet.unresolved)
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
                await h.resume(await h.decide(action="reject", feedback="changed my mind"))
            assert len(await h.interrupts()) == 1
            assert (await h.resume(await h.decide())).status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())



# ---- decisions are bound to the card they answer (fix round 2, ruling R13) ----


def test_decision_requires_approval_id_and_rejects_extra_fields():
    with pytest.raises(ValidationError):
        Decision(action="approve")
    with pytest.raises(ValidationError):
        Decision(action="approve", approval_id="a", approve_everything=True)


def test_double_approve_of_non_terminal_card_never_approves_the_next_proposal(tmp_path):
    async def go():
        script = [ai(search()), ai(tool_call("create_ticket", "w1", summary="Follow up", priority="low")), ai(reply("w2"))]
        async with harness(tmp_path, script) as h:
            await h.run()
            card = await h.decide()
            a, b = await asyncio.gather(h.resume(card), h.resume(card), return_exceptions=True)
            outcomes = [a, b]
            errors = [o for o in outcomes if isinstance(o, ValueError)]
            results = [o for o in outcomes if not isinstance(o, BaseException)]
            assert len(errors) == 1 and "different or already-decided approval" in str(errors[0])
            assert len(results) == 1 and results[0].status == "awaiting_approval"
            assert results[0].pending["tool"] == "send_reply"
            assert [e["tool"] for e in events_of(h.events(), "write_executed")] == ["create_ticket"]
            assert len(events_of(h.events(), "approval")) == 1
            st = await h.state()
            assert st["pending"]["call_id"] == "w2" and len(await h.interrupts()) == 1

    asyncio.run(go())


def test_queued_approve_after_reject_never_approves_the_reproposal(tmp_path):
    async def go():
        script = [ai(search()), ai(reply("w1", "Refunded.")), ai(reply("w2", "Hello! Your refund is on its way."))]
        async with harness(tmp_path, script) as h:
            await h.run()
            reject, approve = await h.decide("reject", feedback="Too curt."), await h.decide()
            a, b = await asyncio.gather(h.resume(reject), h.resume(approve), return_exceptions=True)
            assert a.status == "awaiting_approval" and a.pending["args"] == {"text": "Hello! Your refund is on its way."}
            assert isinstance(b, ValueError)
            assert not events_of(h.events(), "write_executed")
            assert [e["action"] for e in events_of(h.events(), "approval")] == ["reject"]
            assert (await h.state())["pending"]["call_id"] == "w2"

    asyncio.run(go())


def test_stale_decision_after_reproposal_raises_and_current_card_still_works(tmp_path):
    async def go():
        script = [ai(search()), ai(reply("w1", "Refunded.")), ai(reply("w2", "Hello! Your refund is on its way."))]
        async with harness(tmp_path, script) as h:
            await h.run()
            stale = await h.decide()
            await h.resume(await h.decide("reject", feedback="Too curt."))
            with pytest.raises(ValueError, match="different or already-decided approval"):
                await h.resume(stale)
            assert len(await h.interrupts()) == 1 and not events_of(h.events(), "write_executed")
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["args"]["text"] == "Hello! Your refund is on its way."

    asyncio.run(go())


def test_wrong_approval_id_raises_and_card_stays_resumable(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            with pytest.raises(ValueError, match="different or already-decided approval"):
                await h.resume(Decision(action="approve", approval_id="not-this-card"))
            assert len(await h.interrupts()) == 1
            assert not events_of(h.events(), "write_executed") and not events_of(h.events(), "approval")
            assert (await h.resume(await h.decide())).status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())
