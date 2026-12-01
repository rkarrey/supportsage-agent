"""Ruling R15: while the supervisor pause is on, approve and edit decisions are refused; reject still works."""

import asyncio

import pytest
from langgraph.types import Command

from tests.approval_harness import THREAD, events_of, harness, reply, search
from tests.fakes import ai
from tests.test_agent_resume_safety import _crash_during_approval, _restarted

PAUSE = "supervisor pause is on"


def _nothing_decided(h):
    assert not events_of(h.events(), "approval")
    assert not events_of(h.events(), "write_executed")


def test_approve_while_paused_is_refused_and_card_stays_resumable(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            card = (await h.run()).pending
            h.env.control.set_paused(True)
            with pytest.raises(ValueError, match="pause"):
                await h.resume(await h.decide())
            _nothing_decided(h)
            pending = await h.interrupts()
            assert len(pending) == 1 and pending[0].value["approval_id"] == card["approval_id"]
            assert (await h.state())["status"] == "awaiting_approval"
            h.env.control.set_paused(False)
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


def test_edit_while_paused_is_refused(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            h.env.control.set_paused(True)
            with pytest.raises(ValueError, match="pause"):
                await h.resume(await h.decide(action="edit", edited_args={"text": "Edited."}))
            _nothing_decided(h)
            assert len(await h.interrupts()) == 1

    asyncio.run(go())


def test_reject_while_paused_works_and_next_proposal_escalates(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(reply("w2", "Second try."))]) as h:
            await h.run()
            h.env.control.set_paused(True)
            result = await h.resume(await h.decide(action="reject", feedback="Wrong tone."))
            assert [e["action"] for e in events_of(h.events(), "approval")] == ["reject"]
            assert result.status == "escalated" and result.packet.reason == PAUSE
            assert not events_of(h.events(), "write_executed")
            assert await h.interrupts() == ()

    asyncio.run(go())


def test_crash_replay_while_paused_completes_without_a_second_write(tmp_path):
    db = tmp_path / "checkpoints.sqlite"

    async def go():
        await _crash_during_approval(tmp_path, db, [ai(search()), ai(reply())])
        async with _restarted(tmp_path, db, []) as h:
            h.env.control.set_paused(True)
            result = await h.resume(await h.decide())  # executes nothing: the ToolBox returns the duplicate
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


async def _stale_approve_then(h, later):
    """Approve through the direct graph path while paused (refused), lift the pause, then decide `later`."""
    await h.run()
    stale = await h.decide()
    h.env.control.set_paused(True)
    await h.graph.ainvoke(Command(resume=stale.model_dump()), {"configurable": {"thread_id": THREAD}})
    _nothing_decided(h)
    h.env.control.set_paused(False)
    return await h.resume(await later())


def test_stale_refused_approve_never_overrides_a_later_reject(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(text="Leaving it to a human."), ai(text="Leaving it to a human.")]) as h:
            result = await _stale_approve_then(h, lambda: h.decide(action="reject", feedback="No."))
            assert [e["action"] for e in events_of(h.events(), "approval")] == ["reject"]
            assert not events_of(h.events(), "write_executed")
            assert result.status == "escalated"

    asyncio.run(go())


def test_stale_refused_approve_never_overrides_a_later_edit(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            result = await _stale_approve_then(h, lambda: h.decide(action="edit", edited_args={"text": "Edited."}))
            assert [e["action"] for e in events_of(h.events(), "approval")] == ["edit"]
            writes = events_of(h.events(), "write_executed")
            assert len(writes) == 1 and writes[0]["args"]["text"] == "Edited."
            assert result.status == "resolved"

    asyncio.run(go())


def test_replayed_wrong_id_approve_stays_refused_and_later_reject_applies(tmp_path):
    """The id and malformed-value loops keep their re-interrupt: those checks do not depend on time, so the
    refused value at resume index 0 fails again on replay and the next decision is the one applied."""

    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply()), ai(text="Leaving it to a human."), ai(text="Leaving it to a human.")]) as h:
            await h.run()
            wrong = (await h.decide()).model_copy(update={"approval_id": "another-card"})
            await h.graph.ainvoke(Command(resume=wrong.model_dump()), {"configurable": {"thread_id": THREAD}})
            _nothing_decided(h)
            await h.resume(await h.decide(action="reject", feedback="No."))
            assert [e["action"] for e in events_of(h.events(), "approval")] == ["reject"]
            assert not events_of(h.events(), "write_executed")

    asyncio.run(go())


def test_direct_graph_resume_of_approve_while_paused_executes_nothing(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            decision = await h.decide()
            h.env.control.set_paused(True)
            config = {"configurable": {"thread_id": THREAD}}
            await h.graph.ainvoke(Command(resume=decision.model_dump()), config)
            _nothing_decided(h)
            pending = await h.interrupts()
            assert len(pending) == 1 and "pause" in pending[0].value["error"]
            h.env.control.set_paused(False)
            assert (await h.resume(await h.decide())).status == "resolved"

    asyncio.run(go())
