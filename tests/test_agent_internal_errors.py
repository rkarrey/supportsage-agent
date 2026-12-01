"""Task 12 fix round 2: the internal-error safety net never hides a write that already executed, and a reviewer
decision the checkpointer cannot store is refused up front."""

import asyncio

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from supportsage_agent.agent import _GRAPH_NODES
from tests.approval_harness import events_of, harness, reply, search
from tests.fakes import ai, tool_call


class FailingAudit:
    """Delegates to the real audit log, but `append` raises OSError for one event kind (the agent's own log
    calls; the ToolBox keeps the real log, so `write_executed` is still recorded)."""

    def __init__(self, real, kind, tool=None):
        self.real, self.kind, self.tool = real, kind, tool

    def append(self, event_type, ticket_id, **data):
        if event_type == self.kind and (self.tool is None or data.get("name") == self.tool):
            raise OSError("audit disk full")
        return self.real.append(event_type, ticket_id, **data)

    def read(self):
        return self.real.read()


async def _with_checkpointer(tmp_path, saver, body):
    if saver == "memory":
        return await body(None)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.sqlite")) as cp:
        return await body(cp)


@pytest.mark.parametrize("saver", ["memory", "sqlite"])
def test_exception_after_the_write_executed_reraises_and_card_stays_resumable(tmp_path, saver):
    async def body(cp):
        async with harness(tmp_path, [ai(search()), ai(reply())], checkpointer=cp) as h:
            await h.run()
            nodes = _GRAPH_NODES[h.graph]
            real = nodes.audit
            nodes.audit = FailingAudit(real, "tool_call", tool="send_reply")  # fails after write_executed
            decision = await h.decide()
            with pytest.raises(OSError):
                await h.resume(decision)
            assert len(events_of(h.events(), "write_executed")) == 1
            assert len(await h.interrupts()) == 1  # still awaiting approval: the crash-replay path is open
            assert (await h.state())["status"] == "awaiting_approval"
            assert not events_of(h.events(), "escalation")
            nodes.audit = real
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1
            assert (await h.state())["executed_writes"][0]["duplicate"] is True

    asyncio.run(_with_checkpointer(tmp_path, saver, body))


def test_exception_before_the_write_executes_still_escalates(tmp_path):
    async def go():
        async with harness(tmp_path, [ai(search()), ai(reply())]) as h:
            await h.run()
            nodes = _GRAPH_NODES[h.graph]
            nodes.audit = FailingAudit(nodes.audit, "approval")  # fails before the write runs
            result = await h.resume(await h.decide())
            assert result.status == "escalated" and result.packet.reason == "internal error: OSError"
            assert not events_of(h.events(), "write_executed")
            assert await h.interrupts() == ()
            assert len(events_of(h.events(), "escalation")) == 1

    asyncio.run(go())


# ---- a reviewer value the checkpointer cannot store ----


def test_edit_with_integer_beyond_64_bits_is_refused_and_card_stays_pending(tmp_path):
    async def go():
        script = [ai(tool_call("issue_refund", "w1", amount=40.0, reason="dup")), ai(text="Refund issued.")]
        async with harness(tmp_path, script) as h:
            await h.run()
            with pytest.raises(ValueError, match="too large"):
                await h.resume(await h.decide(action="edit", edited_args={"amount": 10**400, "reason": "dup"}))
            assert len(await h.interrupts()) == 1
            assert not events_of(h.events(), "approval") and not events_of(h.events(), "internal_error")
            result = await h.resume(await h.decide())
            assert result.status == "resolved"
            assert len(events_of(h.events(), "write_executed")) == 1

    asyncio.run(go())


def test_edit_with_large_but_64_bit_integer_is_accepted(tmp_path):
    async def go():
        script = [ai(tool_call("issue_refund", "w1", amount=40.0, reason="dup"))]
        async with harness(tmp_path, script) as h:
            await h.run()
            # within 64 bits: storable; the ToolBox then refuses it as over the limit, and the ticket escalates
            result = await h.resume(await h.decide(action="edit", edited_args={"amount": 2**62, "reason": "dup"}))
            assert result.status == "escalated" and result.packet.reason == "issue_refund failed: over_limit"
            assert not events_of(h.events(), "internal_error")

    asyncio.run(go())
