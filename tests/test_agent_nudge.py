"""R18 fix A: one bounded nudge when the agent answers in plain text although the evidence is good.

Plain text is never delivered to the customer. With good evidence, no failure, no blocked or executed write and no
nudge used yet, the agent is asked once more (a transient prompt addition, never stored) to call send_reply or to
say in one sentence that it cannot answer. A second plain answer escalates as declined.
"""

import asyncio

from langchain_core.messages import HumanMessage

from supportsage_agent.agent import _nodes, initial_state
from supportsage_agent.agent_prompts import NUDGE_PROMPT
from supportsage_agent.agent_state import DECLINED_REASON
from supportsage_agent.escalation import WRITE_FAILED_REASON
from tests.approval_harness import TICKET, events_of, harness, reply, search
from tests.fakes import ai, tool_call

STRONG = ([1.5, -0.5],)
WEAK = ([-5.0],)


def go(tmp_path, script, batches=STRONG, decide=None):
    async def run():
        async with harness(tmp_path, script, batches=batches) as h:
            result = await h.run()
            if decide is not None:
                result = await h.resume(await h.decide(decide))
            return result, await h.state(), h.events(), h.model.calls

    return asyncio.run(run())


def nudge_texts(messages) -> list:
    return [m for m in messages if isinstance(m, HumanMessage) and NUDGE_PROMPT in str(m.content)]


def test_plain_answer_with_good_evidence_is_nudged_once_and_reaches_a_reply_card(tmp_path):
    script = [ai(search()), ai(text="The link is valid for 30 minutes."), ai(reply(text="The link is valid for 30 minutes."))]
    result, state, events, calls = go(tmp_path, script)
    assert result.status == "awaiting_approval" and result.pending["tool"] == "send_reply"
    assert state["plain_nudges"] == 1 and state.get("escalation") is None
    nudges = events_of(events, "nudge")
    assert len(nudges) == 1 and nudges[0]["ticket_id"] == TICKET.ticket_id
    assert not [e for e in events_of(events, "tool_call") if e.get("name") == "nudge"]
    # The corrective text was the last input of the third model call only, and is never stored.
    assert calls[2][-1].content == NUDGE_PROMPT
    assert not nudge_texts(calls[1]) and not nudge_texts(state["messages"])


def test_plain_answer_twice_with_good_evidence_escalates_declined_not_low_confidence(tmp_path):
    script = [ai(search()), ai(text="Thirty minutes."), ai(text="I still think it is thirty minutes.")]
    result, state, events, _ = go(tmp_path, script)
    assert result.status == "escalated"
    assert result.packet.reason == DECLINED_REASON and result.packet.low_confidence is False
    assert result.packet.recommendation == "I still think it is thirty minutes."
    assert len(events_of(events, "nudge")) == 1
    assert not nudge_texts(state["messages"])


def test_plain_answer_with_weak_evidence_escalates_at_once_as_low_confidence(tmp_path):
    result, state, events, calls = go(tmp_path, [ai(search()), ai(text="Maybe restart it.")], batches=WEAK)
    assert result.status == "escalated"
    assert result.packet.reason == DECLINED_REASON and result.packet.low_confidence is True
    assert not events_of(events, "nudge") and len(calls) == 2
    assert state.get("plain_nudges", 0) == 0


def test_plain_answer_without_any_search_is_not_nudged(tmp_path):
    result, _, events, calls = go(tmp_path, [ai(text="I cannot tell.")], batches=())
    assert result.status == "escalated" and result.packet.low_confidence is True
    assert not events_of(events, "nudge") and len(calls) == 1


def test_nudge_then_search_then_plain_answer_is_not_nudged_again(tmp_path):
    script = [ai(search()), ai(text="Thirty minutes."), ai(search("s2", "reset link expiry")), ai(text="Thirty.")]
    result, _, events, calls = go(tmp_path, script, batches=(STRONG[0], STRONG[0]))
    assert result.status == "escalated" and result.packet.reason == DECLINED_REASON
    assert len(events_of(events, "nudge")) == 1 and len(calls) == 4


def test_plain_answer_after_an_executed_write_resolves_without_a_nudge(tmp_path):
    script = [ai(search()), ai(tool_call("create_ticket", "w1", summary="Follow up", priority="high")),
              ai(text="I opened a follow-up ticket.")]
    result, _, events, _ = go(tmp_path, script, decide="approve")
    assert result.status == "resolved"
    assert not events_of(events, "nudge")


def test_plain_answer_after_a_failure_escalates_without_a_nudge(tmp_path):
    async def run():
        async with harness(tmp_path, [ai(text="Done anyway.")], batches=()) as h:
            nodes = _nodes(h.graph)
            state = {**initial_state(TICKET), "best_rerank": 2.0, "failure": {"tool": "send_reply", "error": "timeout"}}
            return await nodes.agent(state), h.events()

    update, events = asyncio.run(run())
    assert update["escalation"]["reason"] == WRITE_FAILED_REASON
    assert "plain_nudges" not in update and not events_of(events, "nudge")
