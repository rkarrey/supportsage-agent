"""Task 11: resume_ticket and run_ticket safety (validation before resuming, stored outcomes, thread reuse)."""

import asyncio
from dataclasses import replace

import pytest
from langgraph.types import Command

from supportsage_agent.agent import Decision, resume_ticket, run_ticket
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
